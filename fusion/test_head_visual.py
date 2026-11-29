"""Guard the head cue's geometry/convention and honest missing-data display."""
from types import SimpleNamespace
import unittest

import numpy as np

from .head_visual import arrow_endpoint, draw_head_cue, head_region


class HeadVisualTests(unittest.TestCase):
    def example(self):
        row = SimpleNamespace(x1=200, y1=100, x2=400, y2=500,
                              kx=[300., 290., 310.] + [0.] * 14,
                              ky=[125., 120., 120.] + [0.] * 14,
                              kc=[.9] * 3 + [0.] * 14)
        return np.zeros((720, 1280, 3), np.uint8), row

    def test_crop_uses_native_aspect_and_face_keypoints(self):
        image, row = self.example()
        region = head_region(image, row)
        self.assertEqual(region["source"], "face_keypoints")
        self.assertAlmostEqual(region["centre"][0], 600.)
        self.assertLess(abs(region["crop"].shape[0] - region["crop"].shape[1]), 2)

    def test_arrow_matches_enzos_yaw_and_pitch_convention(self):
        np.testing.assert_allclose(arrow_endpoint([100, 100], 0, 90, 40), [140, 100])
        np.testing.assert_allclose(arrow_endpoint([100, 100], 0, -90, 40), [60, 100])
        self.assertLess(arrow_endpoint([100, 100], 30, 0, 40)[1], 100)

    def test_missing_head_never_gets_a_fabricated_direction(self):
        image, row = self.example()
        state = draw_head_cue(np.zeros((540, 960, 3), np.uint8), image, row, None)
        self.assertFalse(state["arrow_drawn"])
        self.assertFalse(state["valid_head_cue"])
        # Zero looking probability is a valid observation, not a missing cue.
        state = draw_head_cue(np.zeros((540, 960, 3), np.uint8), image, row,
                              {"h_pitch_n": .1, "h_yaw_n": .3, "h_look": 0.})
        self.assertTrue(state["arrow_drawn"])


if __name__ == "__main__":
    unittest.main()
