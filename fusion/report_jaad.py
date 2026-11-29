"""Summarize the completed JAAD ablation, preserving small-sample uncertainty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


VARIANTS = ["box_only", "box_body", "box_head", "box_scene", "full_fusion"]
NAMES = {"box_only": "Box", "box_body": "Box + body", "box_head": "Box + head",
         "box_scene": "Box + spatial", "full_fusion": "Full fusion"}


def plot_comparison(summary, output, stay, cross):
    """Distinguish fusion controls from teammate feature extraction contributions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    fig, ax = plt.subplots(figsize=(10, 6.3))
    x = np.arange(len(summary))
    ax.bar(x, summary.track_auc, color=["#a6adb7", "#b6c6d5", "#b6c6d5", "#b6c6d5", "#8266b5"], width=.65)
    for i, row in summary.iterrows():
        ax.vlines(i, row.track_auc_ci_low, row.track_auc_ci_high, color="#202938", linewidth=1.4)
        ax.hlines([row.track_auc_ci_low, row.track_auc_ci_high], i - .07, i + .07, color="#202938", linewidth=1.4)
        ax.text(i + .22, min(.975, row.track_auc + .025), f"{row.track_auc:.3f}", ha="center", fontsize=10)
    ax.set_xticks(x, ["Box only", "Box + body", "Box + head", "Box + spatial", "Full fusion"])
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color("#6945a0")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Pedestrian-level AUC")
    ax.set_title("JAAD fusion evaluation: controlled input comparisons", loc="left", pad=34, fontsize=14)
    ax.text(0, 1.035, f"All bars retrained for this fusion study on the same test set: {stay} Stay / {cross} Cross.",
            transform=ax.transAxes, fontsize=9.5, color="#4c5664")
    ax.text(.36, -.16, "Reference / partial-input controls", transform=ax.transAxes, ha="center", fontsize=9, color="#5d6875")
    ax.text(.88, -.16, "Main fusion model", transform=ax.transAxes, ha="center", fontsize=9, color="#6945a0", fontweight="bold")
    ax.axhline(.5, color="#adb3bb", linestyle="--", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis="y", alpha=.15)
    fig.text(.1, .09, "Feature sources: Sumin - box/body; Enzo - head; spatial - independent fallback extractor.", fontsize=9)
    fig.text(.1, .05, "These are controlled reruns, not teammate-reported scores. 95% video-cluster intervals; very few Stay samples.", fontsize=8.7)
    fig.subplots_adjust(left=.1, right=.97, bottom=.27, top=.79)
    fig.savefig(output / "JAAD_ablation.png", dpi=200)
    fig.savefig(output / "JAAD_ablation.svg")
    plt.close(fig)


def make_report(run, scene, heads, output, bootstrap=3000):
    run, scene, heads, output = map(Path, [run, scene, heads, output])
    result = json.loads((run / "results.json").read_text())
    if not result.get("run_finished") or not set(VARIANTS).issubset(result["variants"]):
        raise ValueError("The five-model JAAD experiment must finish before reporting")
    spatial = json.loads((scene / "result_summary.json").read_text())
    head_report = json.loads(heads.read_text())
    output.mkdir(parents=True, exist_ok=True)
    tables, original_windows = {}, None
    for variant in VARIANTS:
        path = run / f"predictions_{variant}_test_rolling.csv"
        frame = pd.read_csv(path, dtype={"video_id": str, "ped_id": str})
        identities = frame[["video_id", "ped_id", "start_frame", "end_frame", "label"]]
        if original_windows is None:
            original_windows = identities
        else:
            pd.testing.assert_frame_equal(identities, original_windows)
        if not frame.p_cross.between(0, 1).all():
            raise ValueError("Invalid saved probability")
        tables[variant] = frame.groupby(["video_id", "ped_id"], sort=True).agg(label=("label", "first"),
                                                                                   p_cross=("p_cross", "mean"))
        recomputed = roc_auc_score(tables[variant].label, tables[variant].p_cross)
        if abs(recomputed - result["variants"][variant]["ensemble"]["test_rolling"]["track_auc"]) > 1e-10:
            raise ValueError("Reported AUC differs from saved predictions")
    reference = tables["box_only"]
    videos = reference.index.get_level_values("video_id").to_numpy()
    unique_videos = np.unique(videos)
    indices_by_video = {v: np.flatnonzero(videos == v) for v in unique_videos}
    labels = reference.label.to_numpy()
    scores = {k: v.p_cross.to_numpy() for k, v in tables.items()}
    draws = {k: [] for k in VARIANTS}
    rng = np.random.default_rng(18794)
    for _ in range(bootstrap):
        ids = np.concatenate([indices_by_video[v] for v in rng.choice(unique_videos, len(unique_videos), replace=True)])
        if len(np.unique(labels[ids])) != 2:
            continue
        for variant in VARIANTS:
            draws[variant].append(float(roc_auc_score(labels[ids], scores[variant][ids])))
    rows = []
    for variant in VARIANTS:
        info = result["variants"][variant]
        ensemble = info["ensemble"]["test_rolling"]
        sample = np.asarray(draws[variant])
        baseline = np.asarray(draws["box_only"])
        per_seed = np.asarray([r["test_rolling"]["track_auc"] for r in info["seeds"]])
        rows.append({"variant": variant, "name": NAMES[variant], "window_auc": ensemble["window_auc"],
                     "track_auc": ensemble["track_auc"], "balanced_accuracy": ensemble["balanced_accuracy"],
                     "seed_track_auc_mean": float(per_seed.mean()), "seed_track_auc_std": float(per_seed.std(ddof=1)),
                     "track_auc_ci_low": float(np.quantile(sample, .025)), "track_auc_ci_high": float(np.quantile(sample, .975)),
                     "paired_auc_delta_vs_box": ensemble["track_auc"] - result["variants"]["box_only"]["ensemble"]["test_rolling"]["track_auc"],
                     "paired_delta_ci_low": float(np.quantile(sample - baseline, .025)),
                     "paired_delta_ci_high": float(np.quantile(sample - baseline, .975)),
                     "stay_tracks": int((labels == 0).sum()), "cross_tracks": int((labels == 1).sum()),
                     "test_windows": len(original_windows), "bootstrap_valid_draws": len(sample),
                     "bootstrap_requested_draws": bootstrap})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "JAAD_ablation.csv", index=False)
    plot_comparison(summary, output, int((labels == 0).sum()), int((labels == 1).sum()))
    config = json.loads((run / "run_config.json").read_text())
    audit = result["audit"]
    report = {"dataset": "JAAD", "run_finished": True,
              "evaluation_status": "independent_prototype_not_yet_aligned_to_team_protocol",
              "team_protocol_aligned": False,
              "scene_rows": spatial["rows"],
              "scene_videos": spatial["videos"], "scene_frames": spatial["unique_frames"],
              "head_coverage": head_report["splits"], "test_tracks": len(labels),
              "test_stay_tracks": int((labels == 0).sum()), "test_cross_tracks": int((labels == 1).sum()),
              "test_windows": len(original_windows), "test_videos": len(unique_videos),
              "same_test_windows_for_every_variant": True,
              "primary_model": "full_fusion",
              "feature_sources": {"box_body": "Sumin supplied features", "head": "Enzo supplied features",
                                  "spatial": "independent fallback visual extractor"},
              "figure_interpretation": "All bars are controlled reruns for fusion, not teammate-reported scores.",
              "bootstrap": {"unit": "video cluster, paired across variants", "seed": 18794,
                            "draws": bootstrap, "valid_draws": len(draws["box_only"]),
                            "single_class_draws_omitted": bootstrap - len(draws["box_only"])},
              "results": rows, "full_fusion_chosen_before_test": True,
              "important": ["No conclusion of reliable improvement from three Stay tracks.",
                            "Uses the original supplied held-out split, not teammate CV or the Dong benchmark.",
                            "Frozen visual scene encoders provide estimated relative depth, not metres."]}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    full_score = result["variants"]["full_fusion"]["ensemble"]["test_rolling"]["track_auc"]
    lines = ["JAAD independent fusion prototype", "",
             "Runnable prototype and demos complete; final team protocol alignment remains pending.",
             f"Full-fusion pedestrian AUC: {full_score:.4f} on a small independent evaluation.",
             "All five rows are newly trained internal controls, not the teammates' original results.",
             "Upstream box/body: Sumin; head: Enzo; spatial: an independent extractor.",
             "No reproduction of Toiyob's unreleased implementation is claimed.", "",
             f"Spatial coverage: {spatial['videos']} videos, {spatial['unique_frames']:,} frames, {spatial['rows']:,} records.",
             "Frozen SegFormer-B0 and Depth Anything V2 Small provide visual spatial estimates.",
             "Depth is relative and dimensionless, not metres.",
             "Small group encoders and the two-layer Transformer are trained from random initialization.",
             "All variants use the same original splits and strictly pre-decision ten-sample windows.",
             "Normalization uses training-window frames; checkpoint and threshold selection use validation only.",
             f"Seeds: {config['seeds']}; maximum epochs: {config['epochs']}.",
             "Enzo stage two used the original training look labels; new crossing splits require upstream isolation.", "",
             f"Evaluation: {len(original_windows)} windows, {len(labels)} pedestrians; Stay={int((labels == 0).sum())}, Cross={int((labels == 1).sum())}.",
             "Average three model probabilities, then average eligible window scores per pedestrian for pedestrian AUC."]
    for row in rows:
        lines.append(f"{row['name']}: pedestrian AUC={row['track_auc']:.4f}; window AUC={row['window_auc']:.4f}; pedestrian AUC 95% interval [{row['track_auc_ci_low']:.3f}, {row['track_auc_ci_high']:.3f}].")
    lines += ["", "Very few Stay tracks make estimates uncertain; reliable improvement is not established.",
              "Bootstrap resamples videos jointly across variants; single-class draws are excluded and counted.",
              "Different teammate populations and protocols prevent direct leaderboard comparisons.",
              "P(looking at car) is a head input; P(cross) is the fusion output.",
              "Tracking geometry is interpolated only for offline display; sampled classifier inputs remain unchanged.",
              "Prepared demos have exact-frame segmentation/depth maps for all 689 displayed frames.",
              "0237 has no complete pre-decision window; later scores are not early success evidence.",
              "0008 retains actual early false positives; examples were not trimmed to hide errors.",
              "This is JAAD evaluation. Completed PIE pose extraction is not completed PIE Fusion."]
    (output / "RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary[["name", "track_auc", "window_auc", "paired_auc_delta_vs_box"]].to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=3000)
    args = parser.parse_args()
    make_report(args.run, args.scene, args.heads, args.output, args.bootstrap)


if __name__ == "__main__":
    main()
