"""Check missing-head masks and motion boundaries for Enzo feature integration."""
import unittest

import numpy as np
import pandas as pd

from .jaad_inputs import HEAD_COLUMNS, head_features


def heads():
    return pd.DataFrame([
        {"video_id": "0008", "ped_id": ped, "frame": frame, "h_pitch": 0.,
         "h_yaw": yaw, "h_roll": 0., "h_look": .7, "h_ok": valid, "h_px": 20.}
        for ped, frame, yaw, valid in [
            ("a", 0, 10, 1), ("a", 5, 20, 1), ("a", 10, 0, 0),
            ("a", 15, 40, 1), ("a", 25, 50, 1), ("b", 0, 60, 1)]
    ])


class HeadInputTests(unittest.TestCase):
    def test_motion_stops_at_missing_head_gap_and_track_boundary(self):
        result = head_features(heads().sample(frac=1, random_state=3))
        np.testing.assert_allclose(result.loc[[0, 1, 3, 4, 5], "h_dyaw"], [0., 10 / 90, 0., 0., 0.])
        self.assertTrue(result.loc[2, HEAD_COLUMNS].isna().all())
        self.assertEqual(result.video_id.iloc[0], "0008")

    def test_duplicate_or_invalid_probability_is_rejected(self):
        table = heads()
        with self.assertRaisesRegex(ValueError, "Duplicate head keys"):
            head_features(pd.concat([table, table.iloc[:1]]))
        table.loc[0, "h_look"] = 2.
        with self.assertRaisesRegex(ValueError, "looking probability"):
            head_features(table)


if __name__ == "__main__":
    unittest.main()
