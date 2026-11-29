"""Run fresh Transformer inference on held-out tracked JAAD features and display/render it.

Visual encoders and tracking features are cached offline. Each displayed crossing
probability is computed by the saved fusion models from past/current samples only.
Annotations are for comparison/display and are never sent to the model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import pandas as pd
import torch

from .data import KEYS, read_archive
from .model import FusionTransformer
from .head_visual import draw_head_cue
from .display_track import DisplayTrack
from .scene_replay import SceneReplay
from .pie_pose import SKELETON, read_selected_frames


class DemoModel:
    def __init__(self, run, variant="full_fusion", split="test"):
        self.run, self.variant, self.split = Path(run), variant, split
        results = json.loads((self.run / "results.json").read_text())
        if not results.get("run_finished"):
            raise ValueError("Demo requires a completed training run")
        info = results["variants"][variant]
        self.threshold = info["ensemble"]["validation"]["threshold_selected_on_validation"]
        with np.load(self.run / f"frames_{split}.npz", allow_pickle=False) as data:
            self.arrays = {k: data[k] for k in data.files}
        self.table = pd.read_csv(self.run / "frame_index.csv", dtype={"video_id": str, "ped_id": str})
        self.table = self.table.loc[self.table.split == split].reset_index(drop=True)
        for key in KEYS:
            np.testing.assert_array_equal(self.table[key].to_numpy(), self.arrays[key])
        self.schema = json.loads((self.run / "feature_schema.json").read_text())
        self.models, self.normalized = [], {}
        for i, seed in enumerate(info["seeds"]):
            state = torch.load(self.run / f"{variant}_seed{seed['seed']}.pt", map_location="cpu", weights_only=True)
            model = FusionTransformer(state["dimensions"], state["length"]).eval()
            model.load_state_dict(state["state_dict"], strict=True)
            self.models.append(model)
            if i == 0:
                self.length = state["length"]
                for group in state["dimensions"]:
                    mean = state["scalers"][group]["mean"].numpy()
                    std = state["scalers"][group]["std"].numpy()
                    values = (self.arrays[group] - mean) / std
                    values[~self.arrays[f"{group}_present"]] = 0
                    self.normalized[group] = values.astype(np.float32)
        config = json.loads((self.run / "run_config.json").read_text())
        self.stride = config["stride"]
        self.lookup = {(v, p, int(f)): i for i, (v, p, f) in enumerate(self.table[KEYS].itertuples(index=False, name=None))}

    @torch.inference_mode()
    def predict(self, video, person, frame):
        wanted = list(range(frame - (self.length - 1) * self.stride, frame + 1, self.stride))
        keys = [(video, person, f) for f in wanted]
        if not all(k in self.lookup for k in keys):
            return None
        indices = [self.lookup[k] for k in keys]
        features = {g: torch.from_numpy(a[indices][None]) for g, a in self.normalized.items()}
        present = {g: torch.from_numpy(self.arrays[f"{g}_present"][indices][None]) for g in features}
        scores = [float(torch.sigmoid(model(features, present))[0]) for model in self.models]
        return float(np.mean(scores))

    def current_features(self, video, person, frame):
        index = self.lookup.get((video, person, frame))
        if index is None:
            return {}
        result = {}
        for group in self.normalized:
            if not self.arrays[f"{group}_present"][index]:
                continue
            result[group] = dict(zip(self.schema[group], self.arrays[group][index].tolist()))
        return result


def draw(image, row, cues, probability, threshold, frame, dp, fps, person, history, maps=None, input_frame=None, dataset='JAAD'):
    canvas = np.full((940, 1280, 3), (24, 22, 20), np.uint8)
    cv2.putText(canvas, f"{dataset} Fusion Transformer: body + head + spatial context", (15, 28), 0, .72, (255, 255, 255), 1, cv2.LINE_AA)
    picture = cv2.resize(image, (960, 540))
    if row is not None:
        factor = np.array([960 / 640, 540 / 640])
        box = np.asarray([row.x1, row.y1, row.x2, row.y2]).reshape(2, 2) * factor
        cv2.rectangle(picture, tuple(np.rint(box[0]).astype(int)), tuple(np.rint(box[1]).astype(int)), (90, 230, 210), 2)
        points = np.column_stack([row.kx, row.ky]) * factor
        visible = np.asarray(row.kc) >= .3
        for a, b in SKELETON:
            if visible[a] and visible[b]:
                cv2.line(picture, tuple(np.rint(points[a]).astype(int)), tuple(np.rint(points[b]).astype(int)), (70, 240, 130), 2)
        for point, ok in zip(points, visible):
            if ok:
                cv2.circle(picture, tuple(np.rint(point).astype(int)), 3, (0, 210, 255), -1)
    draw_head_cue(picture, image, row, cues.get("head"))
    canvas[45:585, :960] = picture
    x, y = 980, 70

    def text(value, colour=(225, 225, 225), scale=.57, gap=31):
        nonlocal y
        cv2.putText(canvas, value, (x, y), 0, scale, colour, 1, cv2.LINE_AA)
        y += gap

    text("HELD-OUT TEST SAMPLE", scale=.58)
    text(person, scale=.58)
    text(f"Frame {frame} | {frame / fps:.2f}s")
    y += 10
    text("Predicted P(cross)", scale=.66)
    if probability is None:
        text("Waiting for 10 samples", (100, 190, 255), .55)
        text("or a gap in detections", (100, 190, 255), .55)
    else:
        colour = (90, 110, 255) if probability >= threshold else (110, 230, 110)
        text(f"{probability:.3f}", colour, 1.35, 48)
        text("CROSS" if probability >= threshold else "STAY", colour, .9, 42)
        text(f"Validation threshold: {threshold:.3f}", scale=.47)
    y += 10
    text(f"Fusion inputs at frame {frame if input_frame is None else input_frame}", scale=.55)
    text("Body: " + ("yes" if "body" in cues else "missing"))
    head = cues.get("head")
    if head:
        text(f"P(looking at car): {head['h_look']:.2f}", scale=.52)
        text(f"Head yaw: {head['h_yaw_n'] * 90:+.1f} deg")
    else:
        text("Head: unavailable", scale=.52)
    scene = cues.get("scene")
    if scene:
        text(f"Road below feet: {scene['road_fraction']:.0%}")
        text(f"Sidewalk: {scene['sidewalk_fraction']:.0%}")
        if scene['road_visible']:
            text(f"Road distance: {scene['signed_road_distance_h']:+.2f} h")
        else:
            text("Road edge: unavailable")
        text(f"Relative nearness: {scene['relative_nearness']:.2f}")
    else:
        text("Spatial cue: missing")
    y += 10
    text("ANNOTATION (not an input)", (170, 170, 170), .5)
    if dp >= 0:
        text("Before decision point" if frame < dp else "At/after decision point", (170, 170, 170), .52)
        text(f"Time to event: {(dp - frame) / fps:+.2f}s", (170, 170, 170), .52)
    if row is not None:
        text("Observed label: " + ("CROSS" if row.label == 1 else "STAY"), (170, 170, 170), .52)
    if maps is not None:
        labels, depth = maps
        base = cv2.resize(image, (labels.shape[1], labels.shape[0]))
        colour = np.zeros_like(base)
        for value, bgr in [(0, (120, 60, 120)), (1, (220, 30, 220)), (11, (20, 20, 230))]:
            colour[labels == value] = bgr
        overlay = cv2.addWeighted(base, .65, colour, .35, 0)
        lo, hi = np.percentile(depth, [2, 98])
        normalized = np.clip((depth - lo) / max(float(hi - lo), 1e-6), 0, 1)
        heat = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        canvas[625:895, :480] = cv2.resize(overlay, (480, 270))
        canvas[625:895, 480:960] = cv2.resize(heat, (480, 270))
    else:
        cv2.putText(canvas, "No spatial map for this frame", (125, 760), 0, .65, (180, 180, 180), 1)
        cv2.putText(canvas, "No spatial map for this frame", (605, 760), 0, .65, (180, 180, 180), 1)
    cv2.putText(canvas, f"Road / sidewalk | frame {frame}", (12, 612), 0, .6, (225, 225, 225), 1)
    cv2.putText(canvas, f"Relative depth | frame {frame} (brighter = nearer)", (490, 612), 0, .51, (225, 225, 225), 1)
    cv2.putText(canvas, "Offline replay: tracking interpolated; spatial panels use this frame. Fusion uses original sampled inputs.", (12, 926), 0, .53, (180, 180, 180), 1)
    if history:
        x0, y0, width, height = 985, 785, 275, 105
        cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (100, 100, 100), 1)
        start, end = history[0][0], max(frame, history[0][0] + 1)
        previous = None
        for f, p in history:
            if p is None:
                previous = None
                continue
            point = (x0 + round((f - start) / (end - start) * width), y0 + height - round(p * height))
            if previous is not None:
                cv2.line(canvas, previous, point, (90, 220, 230), 2)
            previous = point
        cv2.putText(canvas, "P(cross) observed so far", (x0, y0 - 10), 0, .47, (220, 220, 220), 1)
    return canvas


def render(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    engine = DemoModel(args.run, args.variant)
    if args.list:
        windows = pd.read_csv(Path(args.run) / "windows_test_rolling.csv", dtype={"video_id": str, "ped_id": str})
        print(windows.groupby(KEYS[:2]).agg(label=("label", "first"), windows=("frame" if "frame" in windows else "end_frame", "count")).to_string())
        return
    if not args.video or not args.person:
        raise ValueError("Select --video and --person (or use --list)")
    config = json.loads((Path(args.run) / "run_config.json").read_text())
    tables = read_archive(args.pose or Path(config["input"]))
    track = tables["test"].loc[(tables["test"].video_id == args.video) & (tables["test"].ped_id == args.person)]
    if not len(track):
        raise ValueError("Select a pedestrian in the original held-out test split")
    rows = {int(row.frame): row for row in track.itertuples()}
    display_track = DisplayTrack(track)
    video = Path(args.videos) / (f"{args.video}.mp4" if args.dataset == 'PIE' else f"video_{args.video}.mp4")
    capture = cv2.VideoCapture(str(video));fps = capture.get(cv2.CAP_PROP_FPS);capture.release()
    if not fps:
        raise ValueError("Source video cannot be opened")
    first, last, dp = int(track.frame.min()), int(track.frame.max()), int(track.dp.iloc[0])
    sample_origin = first
    if args.start_frame is not None:first = max(first, args.start_frame)
    if args.end_frame is not None:last = min(last, args.end_frame)
    if first > last:raise ValueError('The requested replay range does not overlap this track')
    cached = None
    if args.maps:
        path = Path(args.maps) / f"{args.video}.npz"
        if path.exists():
            cached = SceneReplay.load(path)
    output = Path(args.output or f"output/jaad-fusion/demos/{args.video}_{args.person}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer, process = None, None
    if not args.no_save:
        import imageio_ffmpeg
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", "1280x940", "-r", str(fps / args.slowdown), "-i", "-", "-an",
                   "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        writer = process.stdin
    score_rows, history, current_cues, probability, row = [], [], {}, None, None
    prediction_preview_saved = False
    head_preview_saved = False
    spatial_map_frames, spatial_missing_frames = [], []
    try:
        for frame, image in read_selected_frames(video, list(range(first, last + 1))):
            frame_started = time.perf_counter()
            if (frame - sample_origin) % engine.stride == 0:
                row = rows.get(frame)
                probability = engine.predict(args.video, args.person, frame) if row is not None else None
                current_cues = engine.current_features(args.video, args.person, frame)
                head = current_cues.get("head")
                history.append((frame, probability))
                score_rows.append({"video_id": args.video, "ped_id": args.person, "frame": frame,
                                   "p_cross": probability, "threshold": engine.threshold,
                                   "head_available": head is not None,
                                   "p_looking": head["h_look"] if head else None,
                                   "head_yaw_degrees": head["h_yaw_n"] * 90 if head else None,
                                   "head_pitch_degrees": head["h_pitch_n"] * 90 if head else None,
                                   "strictly_before_dp": frame < dp, "has_complete_window": probability is not None})
            maps = cached.at(frame) if cached is not None else None
            (spatial_map_frames if maps is not None else spatial_missing_frames).append(frame)
            display_row = display_track.at(frame)
            input_frame = frame - (frame - sample_origin) % engine.stride
            canvas = draw(image, display_row, current_cues, probability, engine.threshold, frame, dp, fps, args.person, history, maps, input_frame=input_frame, dataset=args.dataset)
            if writer:
                writer.write(canvas.tobytes())
            if frame == first:
                cv2.imwrite(str(output.with_suffix(".jpg")), canvas)
            if probability is not None and not prediction_preview_saved:
                cv2.imwrite(str(output.with_name(output.stem + "_prediction.jpg")), canvas)
                prediction_preview_saved = True
            if "head" in current_cues and not head_preview_saved:
                cv2.imwrite(str(output.with_name(output.stem + "_head.jpg")), canvas)
                head_preview_saved = True
            if args.show:
                cv2.imshow("JAAD fusion | Space: pause/resume | Q: quit", canvas)
                delay = max(1, round(1000 * (args.slowdown / fps - (time.perf_counter() - frame_started))))
                key = cv2.waitKey(delay) & 255
                if key == ord(" "):
                    key = cv2.waitKey(0) & 255
                if key in [ord("q"), 27]:
                    break
    finally:
        if writer:
            writer.close()
            if process.wait() != 0:
                raise RuntimeError("Demo video encoding failed")
        if args.show:
            cv2.destroyAllWindows()
    pd.DataFrame(score_rows).to_csv(output.with_suffix(".csv"), index=False)
    render_info = {"video": str(output.resolve()) if writer else None, "scores": len(score_rows),
                      "windows_with_predictions": sum(x["has_complete_window"] for x in score_rows),
                      "strict_early_predictions": sum(x["has_complete_window"] and x["strictly_before_dp"] for x in score_rows),
                      "source_fps": fps, "playback_slowdown": args.slowdown,
                      "display_geometry": "per-frame offline interpolation, matching Enzo replay convention",
                      "uses_future_geometry_for_display_only": True,
                      "uses_future_model_inputs": False, "predictions_computed_from_checkpoints": True,
                      "spatial_maps_require_exact_source_frame": True,
                      "spatial_display_cache": str(args.maps) if args.maps else None,
                      "spatial_map_frames": spatial_map_frames,
                      "spatial_missing_frames": spatial_missing_frames}
    output.with_name(output.stem + "_render.json").write_text(json.dumps(render_info, indent=2) + "\n")
    print(json.dumps({k: v for k, v in render_info.items() if k not in ['spatial_map_frames', 'spatial_missing_frames']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--pose", type=Path)
    parser.add_argument("--variant", default="full_fusion")
    parser.add_argument("--video")
    parser.add_argument("--person")
    parser.add_argument('--dataset', choices=['JAAD','PIE'], default='JAAD')
    parser.add_argument('--start-frame', type=int)
    parser.add_argument('--end-frame', type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slowdown", type=float, default=1.)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.slowdown <= 0:
        parser.error("slowdown must be positive")
    render(args)


if __name__ == "__main__":
    main()
