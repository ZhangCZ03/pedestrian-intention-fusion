"""Regression checks for overlays lagging behind the displayed video frame."""
import unittest

import numpy as np

from .scene_replay import SceneReplay


class SceneReplayTests(unittest.TestCase):
    def cache(self, frames=(5, 10)):
        labels = np.stack([np.full((3, 4), i, np.uint8) for i in range(len(frames))])
        depth = labels.astype(np.float16) + 1
        return SceneReplay(np.asarray(frames), labels, depth)

    def test_missing_frame_never_reuses_an_older_or_future_map(self):
        cache = self.cache()
        for frame in [0, 4, 6, 7, 8, 9, 11]:
            self.assertIsNone(cache.at(frame))
        np.testing.assert_array_equal(cache.at(5)[0], np.zeros((3, 4)))
        np.testing.assert_array_equal(cache.at(10)[0], np.ones((3, 4)))

    def test_duplicate_frames_are_rejected(self):
        with self.assertRaises(ValueError):
            self.cache((5, 5))

    def test_misaligned_or_invalid_maps_are_rejected(self):
        with self.assertRaises(ValueError):
            SceneReplay(np.array([5]), np.zeros((1, 3, 4), np.uint8), np.ones((1, 4, 3)))
        with self.assertRaises(ValueError):
            SceneReplay(np.array([5]), np.zeros((1, 3, 4), np.uint8), np.full((1, 3, 4), np.nan))


if __name__ == '__main__':
    unittest.main()
