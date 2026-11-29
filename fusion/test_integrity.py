"""Checks for temporal leakage, incorrect joins, and missing-detection handling."""
import io
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import (KEYS, PoseUnpickler, build_features, fit_scalers, join_external,
                   make_windows, normalize)
from .run import choose_threshold, metrics
from .model import FusionTransformer


def track(frames=(0, 5, 10, 15, 20), dp=15):
    return pd.DataFrame([
        {"video_id": "0008", "ped_id": "person", "frame": f,
         "x1": float(f), "y1": 10., "x2": float(f + 20), "y2": 50.,
         "kx": [float(f + 10)] * 17, "ky": [30.] * 17, "kc": [0.9] * 17,
         "label": 1, "dp": dp} for f in frames
    ])


class IntegrityTests(unittest.TestCase):
    def test_no_current_or_future_decision_frame_in_early_windows(self):
        table = track()
        windows = make_windows(table, length=3)
        self.assertEqual(windows.indices.tolist(), [[0, 1, 2]])
        self.assertTrue((table.frame.to_numpy()[windows.indices] < 15).all())

    def test_missing_sample_is_not_compressed_into_contiguous_window(self):
        table = track((0, 5, 15, 20), dp=30)
        self.assertEqual(len(make_windows(table, length=3).indices), 0)

    def test_scaler_does_not_see_post_decision_frames(self):
        table = track()
        table.loc[table.frame >= 15, ["x1", "x2"]] += 100000
        data = build_features(table)
        windows = make_windows(table, length=3)
        scalers = fit_scalers(data, windows)
        self.assertAlmostEqual(float(scalers["box"]["mean"][0]), 15.)
        self.assertTrue(np.isfinite(normalize(data, scalers)["box"]).all())

    def test_unknown_label_and_unknown_anchor_are_not_training_examples(self):
        table = track(dp=-1)
        self.assertEqual(len(make_windows(table, length=3).indices), 0)
        table.dp = 100
        table.label = -1
        self.assertEqual(len(make_windows(table, length=3).indices), 0)

    def test_fixed_horizon_cannot_silently_select_a_distant_frame(self):
        table = track((0, 5, 10), dp=100)
        self.assertEqual(len(make_windows(table, length=3, fps=30, horizon=1).indices), 0)
        table = track(tuple(range(0, 101, 5)), dp=100)
        window = make_windows(table, length=3, fps=30, horizon=1)
        self.assertEqual(window.metadata.end_frame.tolist(), [70])
        self.assertAlmostEqual(window.metadata.seconds_before_dp.iloc[0], 1.)

    def test_external_join_keeps_rows_and_leading_zero_ids(self):
        table = track()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.csv"
            pd.DataFrame([{"video_id": "0008", "ped_id": "person", "frame": 5, "yaw": 12.}]).to_csv(path, index=False)
            values, present = join_external(table, path, ["yaw"])
            self.assertEqual(values.shape, (len(table), 1))
            self.assertEqual(present.tolist(), [False, True, False, False, False])
            self.assertEqual(values[1, 0], 12.)
            self.assertTrue((values[~present] == 0).all())

    def test_fixed_horizons_use_source_video_frame_rate(self):
        table = track(tuple(range(0, 151, 5)), dp=150)
        windows = make_windows(table, length=3, horizon=1, fps_by_video={"0008": 60.})
        self.assertEqual(windows.metadata.end_frame.tolist(), [90])
        self.assertEqual(windows.metadata.seconds_before_dp.tolist(), [1.])

    def test_duplicate_external_rows_fail_instead_of_multiplying_samples(self):
        table = track()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.csv"
            row = {"video_id": "0008", "ped_id": "person", "frame": 5, "yaw": 12.}
            pd.DataFrame([row, row]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate external keys"):
                join_external(table, path, ["yaw"])

    def test_missing_pose_does_not_create_fake_motion_on_reappearance(self):
        table = track()
        table.at[0, "kc"] = [0.] * 17
        data = build_features(table)
        self.assertFalse(data.present["body"][0])
        self.assertTrue((data.features["body"][1].reshape(17, 5)[:, 3:] == 0).all())

    def test_pickle_cannot_resolve_arbitrary_callables(self):
        with self.assertRaises(pickle.UnpicklingError):
            PoseUnpickler(io.BytesIO(pickle.dumps(eval))).load()

    def test_single_class_metrics_do_not_invent_auc(self):
        metadata = make_windows(track(), length=3).metadata
        score = metrics(metadata, np.array([0.8]), threshold=0.5)
        self.assertIsNone(score["window_auc"])
        self.assertIsNone(score["track_auc"])
        self.assertIsNone(score["balanced_accuracy"])
        with self.assertRaises(ValueError):
            choose_threshold(np.array([1]), np.array([0.8]))

    def test_unavailable_modalities_do_not_influence_four_group_predictions(self):
        torch.manual_seed(0)
        model = FusionTransformer({"box": 6, "body": 85, "head": 2, "scene": 5}).eval()
        values = {g: torch.randn(2, 10, d) for g, d in {"box": 6, "body": 85, "head": 2, "scene": 5}.items()}
        present = {g: torch.ones(2, 10, dtype=torch.bool) for g in values}
        present["head"].zero_()
        present["scene"].zero_()
        with torch.no_grad():
            expected = model(values, present)
            values["head"] *= 1000
            values["scene"] *= 1000
            actual = model(values, present)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
