"""Run with: python -m fusion.run --input path/to/pose_pickles.zip --output output/fusion"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score, roc_curve

from .data import (KEYS, SPLITS, build_features, fit_scalers, join_external, make_windows, metadata_counts,
                   normalize, read_archive, window_counts)
from .model import FusionTransformer, predict, tensors_for_windows


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def choose_threshold(labels, probabilities):
    if len(np.unique(labels)) != 2:
        raise ValueError("Threshold selection needs both classes in validation")
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    valid = np.isfinite(thresholds)
    scores = tpr[valid] - fpr[valid]
    return float(thresholds[valid][np.argmax(scores)])


def metrics(metadata, probabilities, threshold):
    if not len(metadata):
        return {"windows": 0, "status": "no_eligible_windows", "window_auc": None, "track_auc": None}
    frame = metadata.copy()
    frame["p_cross"] = probabilities
    labels = frame.label.to_numpy()
    tracks = frame.groupby(["video_id", "ped_id"], sort=False).agg(label=("label", "first"),
                                                                  p_cross=("p_cross", "mean"))
    two_classes = len(np.unique(labels)) == 2
    predicted = (probabilities >= threshold).astype(int)
    return {
        **metadata_counts(metadata),
        "status": "ok" if two_classes else "single_class_auc_undefined",
        "window_auc": float(roc_auc_score(labels, probabilities)) if two_classes else None,
        "track_auc": float(roc_auc_score(tracks.label, tracks.p_cross)) if two_classes else None,
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)) if two_classes else None,
        "cross_recall": float(recall_score(labels, predicted, zero_division=0)) if (labels == 1).any() else None,
        "cross_f1": float(f1_score(labels, predicted, zero_division=0)) if (labels == 1).any() else None,
        "threshold_selected_on_validation": threshold,
    }


def train_one(train, validation, dimensions, args, seed, checkpoint, scalers):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(getattr(args, 'device', 'cpu'))
    model = FusionTransformer(dimensions, args.length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    x, present, labels = train
    if len(torch.unique(labels)) != 2 or len(torch.unique(validation[2])) != 2:
        raise ValueError("Training and validation must both contain Stay and Cross examples")
    positive_weight = (labels == 0).sum().float() / (labels == 1).sum().float()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight.to(device))
    best_auc, stale, best_state, history = -1, 0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(labels))
        losses = []
        for indices in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model({g: v[indices].to(device) for g, v in x.items()},
                           {g: v[indices].to(device) for g, v in present.items()})
            loss = loss_fn(logits, labels[indices].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()) * len(indices))
        val_probability = predict(model, validation)
        auc = float(roc_auc_score(validation[2].numpy(), val_probability))
        history.append({"epoch": epoch, "training_loss": sum(losses) / len(labels), "validation_auc": auc})
        if auc > best_auc + 1e-6:
            best_auc, stale, best_state = auc, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"  seed={seed} epoch={epoch} validation_auc={auc:.4f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in best_state.items()}, "dimensions": dimensions, "length": args.length,
                "seed": seed, "scalers": {g: {k: torch.from_numpy(v) for k, v in s.items()}
                                           for g, s in scalers.items() if g in dimensions}}, checkpoint)
    return model, history


def prepare(args, out):
    tables = read_archive(args.input)
    video_index_path = getattr(args, "video_index", None)
    fps_by_video = None
    if video_index_path is not None:
        video_index = json.loads(video_index_path.read_text(encoding="utf-8"))
        fps_by_video = {video: float(item["fps"]) for video, item in video_index.items()}
    data = {s: build_features(t, args.stride) for s, t in tables.items()}
    external_coverage = {}
    for group in ["head", "scene"]:
        path = getattr(args, group)
        if path is None:
            continue
        columns = getattr(args, f"{group}_features").split(",")
        coverage = {}
        for split in SPLITS:
            values, present = join_external(tables[split], path, columns)
            data[split].features[group] = values
            data[split].present[group] = present
            data[split].names[group] = columns
            coverage[split] = {"available_rows": int(present.sum()), "total_rows": len(present)}
        if not coverage["train"]["available_rows"]:
            raise ValueError(f"{group} has no usable training matches; check IDs and frame numbering")
        external_coverage[group] = coverage
    windows = {s: make_windows(t, args.length, args.stride, args.fps, fps_by_video=fps_by_video) for s, t in tables.items()}
    fixed = {str(h): {s: make_windows(t, args.length, args.stride, args.fps, horizon=h, fps_by_video=fps_by_video)
                      for s, t in tables.items()} for h in [1, 2, 3]}
    audit = {"source_zip": str(args.input.resolve()),
             "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
             "external_sources": {g: {"path": str(getattr(args, g).resolve()),
                                      "sha256": hashlib.sha256(getattr(args, g).read_bytes()).hexdigest(),
                                      "provenance": getattr(args, f"{g}_provenance", "external feature file")}
                                  for g in ["head", "scene"] if getattr(args, g) is not None},
             "protocol": {"training": "rolling windows strictly before dp", "window_samples": args.length,
                          "sample_stride_frames": args.stride, "fps_assumption": args.fps,
                          "timing_source": str(video_index_path) if video_index_path is not None else "constant FPS assumption",
                          "uses_per_video_fps": fps_by_video is not None,
                          "fixed_horizon": "one window per track, ending no later than dp-horizon*fps; tolerance < stride",
                          "missing_frames": "exact sampled frames required; no interpolation across gaps",
                          "labels": "0=Stay, 1=Cross, -1 excluded (per local project report)",
                          "missing_dp": "dp<0 excluded from early prediction; no synthetic event anchors",
                          "split": "original train/val/test, disjoint videos verified"},
             "available_groups": list(data["train"].features),
             "missing_groups": [g for g in ["head", "scene"] if getattr(args, g) is None],
             "external_coverage": external_coverage, "splits": {},
             "dataset": getattr(args, "dataset", "JAAD"),
             "limitations": ["Fusion over the supplied pose keys and configured external cues.",
                             "Original supplied held-out splits, not grouped cross-validation or a paper reproduction.",
                             "Inspect class balance and uncertainty before interpreting performance.",
                             "Frame numbering must be verified against the external feature producers before joining.",
                             "A missing head/scene file is not replaced by fabricated features."]}
    frame_index = []
    for split, frames in data.items():
        table = frames.table
        track = table.groupby(["video_id", "ped_id"]).first()
        audit["splits"][split] = {"rows": len(table), "videos": int(table.video_id.nunique()),
            "tracks": len(track), "unknown_label_rows": int((table.label == -1).sum()),
            "missing_dp_rows": int((table.dp < 0).sum()), "body_missing_rows": int((~frames.present["body"]).sum()),
            "duplicate_keys": int(table.duplicated(KEYS).sum()), "rolling_early": window_counts(windows[split]),
            "fixed_horizons": {h: window_counts(w[split]) for h, w in fixed.items()}}
        arrays = {**{g: x for g, x in frames.features.items()},
                  **{f"{g}_present": x for g, x in frames.present.items()},
                  **{c: table[c].to_numpy(dtype=str if c in ["video_id", "ped_id"] else np.int64)
                     for c in KEYS + ["dp", "label"]}}
        np.savez_compressed(out / f"frames_{split}.npz", **arrays)
        np.savez_compressed(out / f"windows_{split}.npz", rolling=windows[split].indices,
                            **{f"horizon_{h}s": w[split].indices for h, w in fixed.items()})
        for name, selection in [("rolling", windows[split])] + [(f"{h}s", w[split]) for h, w in fixed.items()]:
            selection.metadata.to_csv(out / f"windows_{split}_{name}.csv", index=False)
        index = table[KEYS + ["dp", "label"]].copy()
        index.insert(0, "split", split)
        index["body_available"] = frames.present["body"]
        frame_index.append(index)
    pd.concat(frame_index, ignore_index=True).to_csv(out / "frame_index.csv", index=False)
    write_json(out / "data_audit.json", audit)
    write_json(out / "feature_schema.json", data["train"].names)
    return data, windows, fixed, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--head-features", default="yaw,p_looking")
    parser.add_argument("--head-provenance", default="external feature file")
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--scene-features", default="on_road,on_sidewalk,on_crosswalk,distance_to_road,depth")
    parser.add_argument("--scene-provenance", default="external feature file")
    parser.add_argument("--video-index", type=Path, help="JSON keyed by video_id, containing each source video's fps")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--length", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="Training device; defaults to the original CPU behavior")
    parser.add_argument("--dataset", choices=["JAAD", "PIE"], default="JAAD")
    args = parser.parse_args(argv)
    if min(args.length, args.stride, args.fps, args.epochs, args.patience, args.batch_size, args.threads) <= 0:
        parser.error("Window, training and timing settings must be positive")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be distinct")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Avoid leaving old training claims next to a new dataset or partial run.
    training_outputs = [out / "results.json", out / "RESULTS.txt", out / "summary.csv"]
    if any(p.exists() for p in training_outputs):
        raise FileExistsError("Use a fresh --output directory for a new run")
    write_json(out / "run_config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    import sklearn
    write_json(out / "environment.json", {"torch": torch.__version__, "numpy": np.__version__,
                                          "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                                          "device": args.device})
    torch.set_num_threads(args.threads)
    data, windows, fixed, audit = prepare(args, out)
    print("Prepared all supplied splits:", {s: len(d.table) for s, d in data.items()}, flush=True)
    print("Eligible rolling windows:", {s: window_counts(w) for s, w in windows.items()}, flush=True)
    if args.prepare_only:
        return
    scalers = fit_scalers(data["train"], windows["train"])
    write_json(out / "scalers.json", {g: {k: a.tolist() for k, a in s.items()} for g, s in scalers.items()})
    normalized = {s: normalize(d, scalers) for s, d in data.items()}
    available = list(data["train"].features)
    variants = {"box_only": ["box"], "box_body": ["box", "body"]}
    for g in ["head", "scene"]:
        if g in available:
            variants[f"box_{g}"] = ["box", g]
    if len(available) > 2:
        variants["full_fusion" if len(available) == 4 else "all_available_cues"] = available
    results = {"full_fusion_status": "complete_inputs" if len(available) == 4 else "waiting_for_" + "_".join(audit["missing_groups"]),
               "audit": audit, "variants": {}}
    summary = []
    for variant, groups in variants.items():
        print(f"Training {variant}: {groups}", flush=True)
        tensors = {s: tensors_for_windows(data[s], normalized[s], windows[s], groups) for s in SPLITS}
        fixed_tensors = {h: tensors_for_windows(data["test"], normalized["test"], selections["test"], groups)
                         for h, selections in fixed.items()}
        dimensions = {g: data["train"].features[g].shape[1] for g in groups}
        predictions = {"validation": [], "test_rolling": [], **{f"test_{h}s": [] for h in fixed}}
        seed_results = []
        for seed in args.seeds:
            model, history = train_one(tensors["train"], tensors["val"], dimensions, args, seed,
                                      out / f"{variant}_seed{seed}.pt", scalers)
            val_probability = predict(model, tensors["val"])
            threshold = choose_threshold(tensors["val"][2].numpy(), val_probability)
            test_probability = predict(model, tensors["test"])
            predictions["validation"].append(val_probability)
            predictions["test_rolling"].append(test_probability)
            for h in fixed:
                predictions[f"test_{h}s"].append(predict(model, fixed_tensors[h]))
            seed_results.append({"seed": seed, "epochs_run": len(history), "history": history,
                                 "validation": metrics(windows["val"].metadata, val_probability, threshold),
                                 "test_rolling": metrics(windows["test"].metadata, test_probability, threshold)})
        mean_predictions = {k: np.mean(v, axis=0) for k, v in predictions.items()}
        threshold = choose_threshold(tensors["val"][2].numpy(), mean_predictions["validation"])
        ensemble = {}
        selections = {"validation": windows["val"], "test_rolling": windows["test"],
                      **{f"test_{h}s": w["test"] for h, w in fixed.items()}}
        for name, selection in selections.items():
            probability = mean_predictions[name]
            scores = metrics(selection.metadata, probability, threshold)
            ensemble[name] = scores
            exported = selection.metadata.copy()
            exported["p_cross"] = probability
            exported["predicted_label"] = (probability >= threshold).astype(int)
            exported.to_csv(out / f"predictions_{variant}_{name}.csv", index=False)
            summary.append({"model": variant, "evaluation": name, **scores})
        results["variants"][variant] = {"groups": groups, "seeds": seed_results, "ensemble": ensemble}
        print(f"Finished {variant}: test window AUC={ensemble['test_rolling']['window_auc']}", flush=True)
        # Save only completed variants; the run_finished flag is added at the end.
        write_json(out / "results.json", results)
    results["run_finished"] = True
    write_json(out / "results.json", results)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    lines = ["Fusion training results", "",
             f"Input records: {sum(len(d.table) for d in data.values())}",
             "Original train/validation/test splits retained.",
             "Only labeled, complete windows strictly before a known decision point enter early evaluation.",
             f"Group encoders and a two-layer Transformer; seeds {args.seeds}.",
             "Normalization uses training-window frames; early stopping and thresholds use validation only.", ""]
    for variant, item in results["variants"].items():
        score = item["ensemble"]["test_rolling"]
        lines.append(f"{variant}: window AUC={score['window_auc']:.4f}; pedestrian AUC={score['track_auc']:.4f}")
    lines += ["", "These are preliminary results on limited data, not a paper reproduction or a common teammate benchmark.",
              f"Eligible Stay tracks: test={audit['splits']['test']['rolling_early']['stay_tracks']}, validation={audit['splits']['val']['rolling_early']['stay_tracks']}.",
              "Fixed lead-time evaluation selects one window at 1/2/3 seconds; AUC is undefined for a single class.",
              "Missing modalities: " + (", ".join(audit["missing_groups"]) or "none"),
              f"This run uses {args.dataset}. Feature provenance is recorded in data_audit.json.",
              "The scene provenance identifies visual predictions versus manual annotations; no teammate reproduction is implied.",
              "Use a fresh output directory for every subsequent experiment."]
    (out / "RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed. Results: {out}", flush=True)


if __name__ == "__main__":
    main()
