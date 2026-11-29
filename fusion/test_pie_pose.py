"""PIE checks: dataset identity, original frame indexing and crop-coordinate restoration."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from .pie_dataset import BASE_COLUMNS, export_compatible, parse_video
from .data import PoseUnpickler
from .pie_pose import iou, make_crop, read_selected_frames, restore_keypoints, zero_pose


class PIEPoseTests(unittest.TestCase):
    def test_padded_crop_restores_original_coordinates_in_640_space(self):
        image = np.zeros((100, 200, 3), np.uint8)
        crop, meta = make_crop(image, [100, 20, 140, 80])
        points = np.zeros((17, 3), np.float32)
        points[0] = [(120 - meta["left"]) * meta["sx"], (50 - meta["top"]) * meta["sy"], .9]
        x, y, c = restore_keypoints(points, meta)
        self.assertAlmostEqual(x[0], 384., places=3)
        self.assertAlmostEqual(y[0], 320., places=3)
        self.assertTrue((x[1:] == 0).all())
        self.assertTrue((y[1:] == 0).all())
        self.assertTrue((c[1:] == 0).all())

    def test_pose_target_matching_does_not_pick_another_person(self):
        values = iou([[200, 100, 230, 200], [10, 20, 50, 100]], [10, 20, 50, 100])
        self.assertEqual(int(values.argmax()), 1)
        self.assertAlmostEqual(values[1], 1.)
        self.assertEqual(values[0], 0.)

    def test_original_frame_seeking_preserves_index(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frames.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30., (32, 32))
            self.assertTrue(writer.isOpened())
            for number in range(180):
                writer.write(np.full((32, 32, 3), number, np.uint8))
            writer.release()
            decoded = list(read_selected_frames(path, [0, 5, 120, 125, 179]))
            self.assertEqual([i for i, _ in decoded], [0, 5, 120, 125, 179])
            for number, frame in decoded:
                self.assertLess(abs(float(frame.mean()) - number), 3.)

    def test_annotation_adapter_preserves_set_id_and_both_event_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for sid, pid in [("set01", "1_1_1"), ("set02", "2_1_1")]:
                directory = root / sid
                directory.mkdir()
                annotation = directory / "video_0001_annt.xml"
                attribute = directory / "video_0001_attributes.xml"
                annotation.write_text(f'''<annotations><meta><task><size>100</size><original_size><width>1920</width><height>1080</height></original_size></task></meta>
                    <track label="pedestrian"><box frame="5" outside="0" xtl="1" ytl="2" xbr="31" ybr="82"><attribute name="id">{pid}</attribute></box>
                    <box frame="6" outside="0" xtl="1" ytl="2" xbr="31" ybr="82"><attribute name="id">{pid}</attribute></box>
                    <box frame="10" outside="1" xtl="1" ytl="2" xbr="31" ybr="82"><attribute name="id">{pid}</attribute></box></track></annotations>''', encoding="utf-8")
                attribute.write_text(f'<ped_attributes><pedestrian id="{pid}" crossing="-1" crossing_point="80" critical_point="60" exp_start_point="10" intention_prob="0.1" /></ped_attributes>', encoding="utf-8")
                rows, people, info = parse_video(annotation, attribute)
                self.assertEqual(rows.video_id.tolist(), [f"{sid}/video_0001"])
                self.assertEqual(rows.frame.tolist(), [5])
                self.assertEqual(rows.label.tolist(), [-1])
                self.assertEqual(rows.crossing_point.iloc[0], 80)
                self.assertEqual(rows.critical_point.iloc[0], 60)
                self.assertNotIn("dp", rows.columns)

    def test_failed_detection_keeps_the_example(self):
        row = {"video_id": "set01/video_0001", "ped_id": "1_1_1", "frame": 5, "label": 0}
        result = zero_pose(row, "no_pose_detection")
        self.assertEqual(result["ped_id"], row["ped_id"])
        self.assertEqual(len(result["kx"]), 17)
        self.assertTrue(np.all(np.asarray(result["kc"]) == 0))

    def test_legacy_exports_keep_anchor_choices_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            per_video, manifest_dir, output = root / "per_video", root / "manifest", root / "output"
            for p in [per_video, manifest_dir, output]:
                p.mkdir()
            vid = "set01/video_0001"
            record = {"video_id": vid, "ped_id": "1_1_1", "frame": 5, "split": "train", "label": 1,
                      "critical_point": 60, "crossing_point": 80, "exp_start_point": 10,
                      "x1": 10., "y1": 20., "x2": 30., "y2": 80.,
                      "kx": [20.] * 17, "ky": [50.] * 17, "kc": [.9] * 17}
            pd.DataFrame([record]).to_pickle(per_video / "set01__video_0001.pkl")
            (manifest_dir / "manifest.json").write_text(json.dumps({"videos": [{"video_id": vid, "sampled_person_rows": 1}]}))
            all_rows = export_compatible(per_video, manifest_dir, output)
            crossing = pd.read_pickle(output / "pose_crossing_point/pose_train.pkl")
            critical = pd.read_pickle(output / "pose_critical_point/pose_train.pkl")
            self.assertEqual(crossing.columns.tolist(), BASE_COLUMNS)
            self.assertEqual(crossing.video_id.dtype, object)
            self.assertEqual(crossing.ped_id.dtype, object)
            self.assertEqual(crossing.columns.dtype, object)
            with (output / "pose_crossing_point/pose_train.pkl").open("rb") as stream:
                restricted = PoseUnpickler(stream).load()
            pd.testing.assert_frame_equal(restricted, crossing)
            self.assertEqual(crossing.dp.iloc[0], 80)
            self.assertEqual(critical.dp.iloc[0], 60)
            self.assertEqual(len(all_rows), 1)


if __name__ == "__main__":
    unittest.main()
