"""Check eligibility, weighted AUC, paired clusters, and fair endpoint matching."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import make_windows
from .evaluation_expansion import (all_frame_windows, cluster_draws,
                                   common_endpoint_tables, weighted_auc_draws)


class ExpansionTests(unittest.TestCase):
    def track(self, video, label, dp, frames=range(0, 50, 5)):
        return [{'video_id': video, 'ped_id': 'person', 'label': label,
                 'dp': dp, 'frame': frame} for frame in frames]

    def test_all_frames_allows_unknown_anchor_but_requires_known_label(self):
        table = pd.DataFrame(self.track('a', 1, -1) + self.track('b', 0, 50) + self.track('c', -1, 50))
        expanded = all_frame_windows(table)
        self.assertEqual(expanded.metadata.video_id.tolist(), ['a', 'b'])
        self.assertEqual(expanded.metadata.phase.tolist(), ['unanchored', 'pre_decision'])
        self.assertEqual(make_windows(table).metadata.video_id.tolist(), ['b'])

    def test_all_frames_never_interpolates_a_missing_observation(self):
        frames = [frame for frame in range(0, 55, 5) if frame != 20]
        expanded = all_frame_windows(pd.DataFrame(self.track('a', 1, 100, frames)))
        self.assertEqual(expanded.indices.shape, (0, 10))

    def test_weighted_auc_matches_sklearn_including_ties_and_zero_weights(self):
        labels = np.array([0, 1, 0, 1])
        probabilities = np.array([.4, .4, .2, .8])
        weights = np.array([[1, 1, 1, 1], [3, 0, 2, 1], [0, 1, 0, 0]])
        actual, valid = weighted_auc_draws(labels, probabilities, weights)
        np.testing.assert_array_equal(valid, [True, True, False])
        expected = [roc_auc_score(labels, probabilities, sample_weight=w) for w in weights[:2]]
        np.testing.assert_allclose(actual, expected)

    def test_cluster_draws_are_paired_and_retain_all_people_in_a_video(self):
        meta = pd.DataFrame({'video_id': ['a', 'a', 'b', 'b'], 'ped_id': ['p0', 'p1', 'p2', 'p3'], 'label': [0, 1, 0, 1]})
        labels = meta.label.to_numpy()
        draws, info = cluster_draws(meta, {'perfect': labels, 'same': labels, 'reverse': 1-labels}, draws=200)
        self.assertEqual(info['valid_draws'], 200)
        np.testing.assert_allclose(draws['perfect'], 1)
        np.testing.assert_allclose(draws['reverse'], 0)
        np.testing.assert_array_equal(draws['perfect'], draws['same'])

    def predictions(self):
        return pd.DataFrame([{'video_id': 'a', 'ped_id': 'p', 'end_frame': 50,
                              'start_frame': 5, 'label': 1, 'p_cross': .8}])

    def test_matched_comparison_preserves_endpoints_and_exposes_shorter_history(self):
        original, shorter = self.predictions(), self.predictions()
        shorter['start_frame'], shorter['p_cross'] = 30, .7
        tables, joined = common_endpoint_tables(original, shorter)
        self.assertEqual(tables['short_5'].p_cross.iloc[0], .7)
        self.assertEqual(joined.short_start_frame.iloc[0], 30)
        self.assertEqual(joined.start_frame.iloc[0], 5)
        self.assertEqual(joined.end_frame.iloc[0], 50)

    def test_missing_or_duplicate_matched_endpoints_are_rejected(self):
        original = self.predictions()
        with self.assertRaises(ValueError):
            common_endpoint_tables(original, original.iloc[:0])
        with self.assertRaises(ValueError):
            common_endpoint_tables(original, pd.concat([original, original]))


if __name__ == '__main__':
    unittest.main()
