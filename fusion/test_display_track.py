"""Ensure replay interpolation cannot silently alter original sampled geometry."""
import unittest

import pandas as pd
import numpy as np

from .display_track import DisplayTrack
from .head_visual import head_geometry


class DisplayTrackTests(unittest.TestCase):
    def track(self):
        return pd.DataFrame([
            {"frame": f, "x1": x, "y1": 10., "x2": x + 20, "y2": 90.,
             "kx": [x + 10.] * 17, "ky": [20.] * 17, "kc": [confidence] * 17}
            for f, x, confidence in [(0, 0., .9), (5, 10., 0.)]
        ])

    def test_geometry_moves_each_frame_but_exact_samples_are_preserved(self):
        display = DisplayTrack(self.track())
        self.assertEqual([display.at(i).x1 for i in range(6)], [0., 2., 4., 6., 8., 10.])
        self.assertEqual(display.at(0).kc[0], .9)
        self.assertEqual(display.at(5).x2, 30.)

    def test_no_extrapolation_or_fabricated_visible_joints(self):
        display = DisplayTrack(self.track())
        self.assertIsNone(display.at(-1))
        self.assertIsNone(display.at(6))
        self.assertTrue(all(c == 0 for c in display.at(2).kc))

    def test_head_region_stays_continuous_when_joint_visibility_changes(self):
        display = DisplayTrack(self.track())
        a = head_geometry((1080, 1920, 3), display.at(0))
        b = head_geometry((1080, 1920, 3), display.at(5))
        for frame in range(6):
            current = head_geometry((1080, 1920, 3), display.at(frame))
            weight = frame / 5
            np.testing.assert_allclose(current['centre'], (1 - weight) * a['centre'] + weight * b['centre'])
            self.assertAlmostEqual(current['size'], (1 - weight) * a['size'] + weight * b['size'])


if __name__ == "__main__":
    unittest.main()
