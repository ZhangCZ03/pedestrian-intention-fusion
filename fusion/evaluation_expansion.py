"""Evaluate broader held-out coverage without pooling upstream-exposed splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import (FrameData, KEYS, Windows, make_windows, normalize, read_archive)
from .model import FusionTransformer, predict, tensors_for_windows
from .run import metrics, write_json

VARIANTS = ['box_only', 'box_body', 'box_head', 'box_scene', 'full_fusion']
NAMES = {'box_only': 'Box only', 'box_body': 'Box + body', 'box_head': 'Box + head',
         'box_scene': 'Box + spatial', 'full_fusion': 'Full fusion'}
ENDPOINTS = ['video_id', 'ped_id', 'end_frame']


def all_frame_windows(table, length=10, stride=5, fps_by_video=None):
    """Diagnostic windows: labels required, decision points optional, no gap filling."""
    if length <= 0 or stride <= 0:
        raise ValueError('Window length and stride must be positive')
    indices, records = [], []
    for (video, person), track in table.groupby(KEYS[:2], sort=False):
        label, dp = int(track.label.iloc[0]), int(track.dp.iloc[0])
        if label not in [0, 1]:
            continue
        lookup = dict(zip(track.frame.astype(int), track.index.astype(int)))
        fps = float(fps_by_video[video]) if fps_by_video else 30.
        for end in sorted(lookup):
            wanted = list(range(end - (length - 1) * stride, end + 1, stride))
            if not all(frame in lookup for frame in wanted):
                continue
            indices.append([lookup[frame] for frame in wanted])
            phase = 'unanchored' if dp < 0 else ('pre_decision' if end < dp else 'at_or_after_decision')
            records.append({'video_id': video, 'ped_id': person, 'start_frame': wanted[0],
                            'end_frame': end, 'dp': dp, 'label': label,
                            'seconds_before_dp': (dp - end) / fps if dp >= 0 else np.nan,
                            'phase': phase})
    columns = ['video_id', 'ped_id', 'start_frame', 'end_frame', 'dp', 'label', 'seconds_before_dp', 'phase']
    return Windows(np.asarray(indices, np.int64).reshape(-1, length), pd.DataFrame(records, columns=columns))


def weighted_auc_draws(labels, probabilities, weights):
    """Vectorized weighted Mann-Whitney AUC, with half credit for ties."""
    labels = np.asarray(labels)
    probabilities, weights = np.asarray(probabilities), np.asarray(weights)
    positive, negative = labels == 1, labels == 0
    wp, wn = weights[:, positive], weights[:, negative]
    denominator = wp.sum(axis=1) * wn.sum(axis=1)
    valid = denominator > 0
    a, b = probabilities[positive, None], probabilities[None, negative]
    concordance = (a > b).astype(float) + .5 * (a == b)
    numerator = np.einsum('bi,ij,bj->b', wp[valid], concordance, wn[valid], optimize=True)
    return numerator / denominator[valid], valid


def cluster_draws(track_metadata, scores, draws=3000, seed=20261129):
    if track_metadata.duplicated(KEYS[:2]).any():
        raise ValueError('Bootstrap needs one row per pedestrian')
    if set(track_metadata.label) != {0, 1}:
        raise ValueError('AUC bootstrap requires both classes')
    videos, codes = np.unique(track_metadata.video_id.astype(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    # Sampling video counts is equivalent to resampling videos with replacement.
    counts = rng.multinomial(len(videos), np.full(len(videos), 1 / len(videos)), size=draws)
    weights = counts[:, codes]
    result, valid = {}, None
    for name, values in scores.items():
        result[name], current = weighted_auc_draws(track_metadata.label, values, weights)
        if valid is None:
            valid = current
        else:
            np.testing.assert_array_equal(valid, current)
    return result, {'unit': 'video cluster', 'requested_draws': draws,
                    'valid_draws': int(valid.sum()), 'single_class_draws_omitted': int((~valid).sum()),
                    'seed': seed, 'paired_across_series': True}


def summarize(tables, thresholds, baseline, draws=3000):
    first = next(iter(tables.values()))
    identity = first[['video_id', 'ped_id', 'end_frame', 'label']].reset_index(drop=True)
    reference = first.groupby(KEYS[:2], sort=True).agg(label=('label', 'first'))
    scores = {}
    for name, table in tables.items():
        pd.testing.assert_frame_equal(table[identity.columns].reset_index(drop=True), identity)
        track = table.groupby(KEYS[:2], sort=True).p_cross.mean().reindex(reference.index)
        scores[name] = track.to_numpy()
    samples, bootstrap = cluster_draws(reference.reset_index(), scores, draws)
    rows = []
    for name, table in tables.items():
        score = metrics(table, table.p_cross.to_numpy(), thresholds[name])
        sample = samples[name]
        delta = sample - samples[baseline]
        base_auc = metrics(tables[baseline], tables[baseline].p_cross.to_numpy(), thresholds[baseline])['track_auc']
        rows.append({'variant': name, **score,
                     'track_auc_ci_low': float(np.quantile(sample, .025)),
                     'track_auc_ci_high': float(np.quantile(sample, .975)),
                     'paired_track_auc_delta_vs_reference': score['track_auc'] - base_auc,
                     'paired_delta_ci_low': float(np.quantile(delta, .025)),
                     'paired_delta_ci_high': float(np.quantile(delta, .975))})
    return pd.DataFrame(rows), bootstrap


def checkpoint_predictions(run, variant, table, windows, device='cpu'):
    run = Path(run)
    result = json.loads((run / 'results.json').read_text())['variants'][variant]
    schema = json.loads((run / 'feature_schema.json').read_text())
    with np.load(run / 'frames_test.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for key in KEYS:
        np.testing.assert_array_equal(table[key].to_numpy(), arrays[key])
    probabilities = []
    for seed in result['seeds']:
        state = torch.load(run / f"{variant}_seed{seed['seed']}.pt", map_location='cpu', weights_only=True)
        if windows.indices.shape[1] != state['length']:
            raise ValueError('Checkpoint and window length differ')
        groups = list(state['dimensions'])
        data = FrameData(table, {g: arrays[g] for g in groups},
                         {g: arrays[g + '_present'] for g in groups}, {g: schema[g] for g in groups})
        scalers = {g: {key: value.numpy() for key, value in state['scalers'][g].items()} for g in groups}
        tensors = tensors_for_windows(data, normalize(data, scalers), windows, groups)
        model = FusionTransformer(state['dimensions'], state['length']).eval().to(device)
        model.load_state_dict(state['state_dict'], strict=True)
        probabilities.append(predict(model, tensors))
    return np.mean(probabilities, axis=0), result['ensemble']['validation']['threshold_selected_on_validation']


def common_endpoint_tables(reference, shorter):
    if reference.duplicated(ENDPOINTS).any() or shorter.duplicated(ENDPOINTS).any():
        raise ValueError('Duplicate prediction endpoints')
    other = shorter[ENDPOINTS + ['label', 'start_frame', 'p_cross']].rename(
        columns={'label': 'short_label', 'start_frame': 'short_start_frame', 'p_cross': 'short_p_cross'})
    joined = reference.merge(other, how='left', on=ENDPOINTS, validate='one_to_one', indicator=True, sort=False)
    if not (joined['_merge'] == 'both').all():
        raise ValueError('The shorter model does not cover every original endpoint')
    np.testing.assert_array_equal(joined.label, joined.short_label)
    short_table = reference.copy()
    short_table['p_cross'] = joined.short_p_cross.to_numpy()
    joined = joined.drop(columns='_merge').rename(columns={'p_cross': 'original_p_cross'})
    return {'original_10': reference.copy(), 'short_5': short_table}, joined


def read_predictions(run, variant):
    return pd.read_csv(Path(run) / f'predictions_{variant}_test_rolling.csv', dtype={'video_id': str, 'ped_id': str})


def protected_sources(plan, reference_run, pose, head, scene):
    paths = list(Path(reference_run).glob('*.pt')) + [Path(reference_run) / 'results.json', Path(pose), Path(head), Path(scene)]
    lookup = {p.name: p for p in paths}
    for key, expected in plan['protected_original_sha256'].items():
        name = key.replace('\\', '/').split('/')[-1]
        if name not in lookup or hashlib.sha256(lookup[name].read_bytes()).hexdigest() != expected:
            raise ValueError(f'Original source changed: {name}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--short-run', type=Path, required=True)
    parser.add_argument('--pose', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--scene', type=Path, required=True, help='Original scene feature CSV')
    parser.add_argument('--video-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = json.loads((args.output / 'evaluation_plan.json').read_text())
    protected_sources(plan, args.reference_run, args.pose, args.head, args.scene)
    config = json.loads((args.short_run / 'run_config.json').read_text())
    if config['length'] != 5 or config['stride'] != 5 or config['seeds'] != [0, 1, 2]:
        raise ValueError('Short-window training differs from the saved evaluation plan')
    table = read_archive(args.pose)['test']
    fps = {video: value['fps'] for video, value in json.loads(args.video_index.read_text()).items()}
    all_windows = all_frame_windows(table, 10, 5, fps)
    early_windows = make_windows(table, 10, 5, fps_by_video=fps)
    directory = args.output / 'analysis'
    directory.mkdir(exist_ok=True)
    all_tables, all_thresholds, short_tables, short_thresholds = {}, {}, {}, {}
    short_result = json.loads((args.short_run / 'results.json').read_text())
    if not short_result.get('run_finished') or not set(VARIANTS).issubset(short_result['variants']):
        raise ValueError('Complete all five short-window comparisons before analysis')
    for variant in VARIANTS:
        # First reproduce the old early scores with the same batch inference path.
        original_scores, threshold = checkpoint_predictions(args.reference_run, variant, table, early_windows)
        original = read_predictions(args.reference_run, variant)
        np.testing.assert_array_equal(early_windows.metadata[ENDPOINTS], original[ENDPOINTS])
        np.testing.assert_allclose(original_scores, original.p_cross, rtol=2e-6, atol=2e-6)
        probabilities, unchanged_threshold = checkpoint_predictions(args.reference_run, variant, table, all_windows)
        assert threshold == unchanged_threshold
        all_table = all_windows.metadata.copy()
        all_table['p_cross'] = probabilities
        all_table['predicted_label'] = (probabilities >= threshold).astype(int)
        early_again = all_table.loc[all_table.phase == 'pre_decision']
        matched = early_again.merge(original, on=ENDPOINTS, validate='one_to_one', suffixes=('_all', '_original'))
        if len(matched) != len(original) or len(early_again) != len(original):
            raise ValueError('All-frame pre-decision subset differs from the original evaluation')
        np.testing.assert_allclose(matched.p_cross_all, matched.p_cross_original, rtol=2e-6, atol=2e-6)
        all_table.to_csv(directory / f'all_frames_{variant}.csv', index=False)
        all_tables[variant], all_thresholds[variant] = all_table, threshold
        short_tables[variant] = read_predictions(args.short_run, variant)
        short_thresholds[variant] = short_result['variants'][variant]['ensemble']['validation']['threshold_selected_on_validation']
        print('Verified original scores and evaluated all-frame diagnostic:', variant, flush=True)
    summaries, bootstraps = {}, {}
    for name, tables, thresholds in [('short_window', short_tables, short_thresholds),
                                      ('all_frame_diagnostic', all_tables, all_thresholds)]:
        summaries[name], bootstraps[name] = summarize(tables, thresholds, 'box_only')
        summaries[name].to_csv(directory / f'{name}_summary.csv', index=False)
    common, joined = common_endpoint_tables(read_predictions(args.reference_run, 'full_fusion'), short_tables['full_fusion'])
    summaries['matched_endpoints'], bootstraps['matched_endpoints'] = summarize(
        common, {'original_10': all_thresholds['full_fusion'], 'short_5': short_thresholds['full_fusion']}, 'original_10')
    summaries['matched_endpoints'].to_csv(directory / 'matched_endpoints_summary.csv', index=False)
    joined.to_csv(directory / 'matched_endpoints_predictions.csv', index=False)
    reference_people = set(map(tuple, common['original_10'][KEYS[:2]].drop_duplicates().to_numpy()))
    short_all = short_tables['full_fusion']
    covered_before = np.asarray([(video, person) in reference_people for video, person in short_all[KEYS[:2]].itertuples(index=False, name=None)])
    coverage_rows = []
    for name, mask in [('original_people_all_short_windows', covered_before), ('newly_covered_people', ~covered_before)]:
        selected = short_all.loc[mask]
        coverage_rows.append({'subset': name, 'analysis': 'descriptive coverage breakdown; not used for tuning',
                              **metrics(selected, selected.p_cross.to_numpy(), short_thresholds['full_fusion'])})
    pd.DataFrame(coverage_rows).to_csv(directory / 'short_window_coverage_breakdown.csv', index=False)
    phase_rows = []
    for phase in ['pre_decision', 'at_or_after_decision', 'unanchored']:
        selected = all_tables['full_fusion'].loc[all_tables['full_fusion'].phase == phase]
        phase_rows.append({'phase': phase, **metrics(selected, selected.p_cross.to_numpy(), all_thresholds['full_fusion'])})
    pd.DataFrame(phase_rows).to_csv(directory / 'all_frame_phases.csv', index=False)
    protected_sources(plan, args.reference_run, args.pose, args.head, args.scene)
    result = {'completed': True, 'dataset': 'JAAD', 'original_split_retained': True,
              'original_sources_unchanged': True, 'original_early_scores_reproduced_all_variants': True,
              'all_frame_predecision_subset_reproduces_original_scores': True,
              'all_frame_is_frozen_checkpoint_diagnostic_not_an_early_benchmark': True,
              'all_frame_thresholds_kept_from_original_validation': True,
              'primary_short_window_length': 5, 'all_frame_window_length': 10,
              'results': {name: summary.to_dict(orient='records') for name, summary in summaries.items()},
              'bootstrap': bootstraps, 'diagnostic_phases': phase_rows,
              'descriptive_short_window_coverage_breakdown': coverage_rows,
              'fixed_horizon_short_results': short_result['variants']['full_fusion']['ensemble'],
              'team_protocol_aligned': False,
              'limitations': ['Observation length and coverage both change; use matched endpoints for the controlled comparison.',
                              'All-frame scores include post-decision and unanchored data; do not present them as early-prediction gains.',
                              'Held-out data were not pooled with original head-training data for cross-validation.',
                              'Nine Stay tracks in the shorter-window test still leave substantial uncertainty.']}
    write_json(args.output / 'expansion_summary.json', result)
    print(json.dumps({'completed': True, 'summaries': {k: v[['variant', 'tracks', 'stay_tracks', 'cross_tracks', 'window_auc', 'track_auc', 'balanced_accuracy']].to_dict(orient='records') for k, v in summaries.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
