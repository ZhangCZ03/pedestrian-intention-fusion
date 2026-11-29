"""Validate geometry, missing-road handling, and relative depth feature units."""
import unittest

import numpy as np

from .scene_extract import SCENE_COLUMNS, spatial_features


class SceneFeatureTests(unittest.TestCase):
    def test_foot_location_and_signed_distance_on_both_sides_of_road(self):
        labels = np.ones((100, 100), np.uint8)
        labels[50:] = 0
        depth = np.ones_like(labels, np.float32)
        on_road = spatial_features(labels, depth, [240, 128, 400, 384])
        on_sidewalk = spatial_features(labels, depth, [240, 64, 400, 256])
        self.assertEqual(on_road["road_fraction"], 1.)
        self.assertLess(on_road["signed_road_distance_h"], 0)
        self.assertEqual(on_sidewalk["sidewalk_fraction"], 1.)
        self.assertGreater(on_sidewalk["signed_road_distance_h"], 0)
        self.assertEqual(on_road["road_visible"], 1.)

    def test_relative_depth_is_invariant_to_scale_not_a_metric_distance(self):
        labels = np.zeros((100, 200), np.uint8)
        depth = np.ones_like(labels, np.float32)
        depth[20:60, 75:125] = 4.
        a = spatial_features(labels, depth, [240, 128, 400, 384])
        b = spatial_features(labels, depth * 10, [240, 128, 400, 384])
        self.assertAlmostEqual(a["relative_nearness"], 4.)
        for column in SCENE_COLUMNS:
            self.assertAlmostEqual(a[column], b[column])

    def test_no_road_is_explicit_and_invalid_depth_is_not_fabricated(self):
        labels = np.ones((100, 100), np.uint8)
        feature = spatial_features(labels, np.ones_like(labels, np.float32), [200, 100, 400, 500])
        self.assertEqual(feature["road_visible"], 0.)
        self.assertEqual(feature["signed_road_distance_h"], 0.)
        unavailable = spatial_features(labels, np.zeros_like(labels, np.float32), [200, 100, 400, 500])
        self.assertTrue(np.isnan(list(unavailable.values())).all())
        with self.assertRaisesRegex(ValueError, "align"):
            spatial_features(labels, np.ones((20, 20)), [200, 100, 400, 500])


if __name__ == "__main__":
    unittest.main()
