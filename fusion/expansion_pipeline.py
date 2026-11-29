"""Reproduce the fixed five-sample expansion without changing the base archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .data import make_windows, read_archive, window_counts
from .evaluation_expansion import protected_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if output == base or output.is_relative_to(base):
        raise ValueError('Use an output directory outside the original artifact directory')
    pose, head, scene = base / 'inputs/pose_pickles.zip', base / 'inputs/head_features.csv', base / 'scene/scene_features.csv'
    reference, short = base / 'training', output / 'short_window_training'
    config = json.loads((reference / 'run_config.json').read_text())
    if config['length'] != 10 or config['stride'] != 5:
        raise ValueError('This protocol expects the archived ten-sample reference')
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'evaluation_plan.json'
    if not plan_path.exists():
        tables = read_archive(pose)
        paths = list(reference.glob('*.pt')) + [reference / 'results.json', pose, head, scene]
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        plan = {'dataset': 'JAAD', 'protocol_version': '2026-11-29',
                'selected_before_new_model_training': True,
                'window_length_selected_for_coverage_not_test_scores': True,
                'original_split_retained': True, 'seed_values': [0, 1, 2],
                'max_epochs': 40, 'patience': 6, 'stride_source_frames': 5,
                'primary_expansion': {'length': 5, 'strictly_before_decision': True,
                    'test': window_counts(make_windows(tables['test'], length=5))},
                'original_reference': {'length': 10, 'test': window_counts(make_windows(tables['test'], length=10))},
                'secondary_expansion': {'name': 'frozen_checkpoint_all_frame_diagnostic', 'retrained': False},
                'bootstrap': {'unit': 'video cluster', 'draws': 3000, 'seed': 20261129},
                'protected_original_sha256': hashes,
                'fair_comparison': 'Use the exact original prediction endpoints as a separate comparison.'}
        plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    else:
        plan = json.loads(plan_path.read_text())
    protected_sources(plan, reference, pose, head, scene)
    print(json.dumps(plan['primary_expansion'], indent=2), flush=True)
    if args.prepare_only:
        return

    def run(module, options):
        subprocess.run([sys.executable, '-u', '-m', module, *map(str, options)],
                       cwd=Path(__file__).resolve().parent.parent, check=True)

    existing = short / 'results.json'
    if existing.exists() and not json.loads(existing.read_text()).get('run_finished'):
        raise ValueError('Partial training exists; use a fresh output directory')
    if not existing.exists():
        run('fusion.run', ['--input', pose, '--head', head,
            '--head-features', 'h_yaw_n,h_pitch_n,h_roll_n,h_look,h_dyaw,h_ok',
            '--head-provenance', 'Enzo original stage-2; original splits retained',
            '--scene', scene, '--scene-features', 'road_fraction,sidewalk_fraction,signed_road_distance_h,road_visible,relative_nearness,relative_depth_spread',
            '--scene-provenance', 'Independent frozen visual context; relative depth',
            '--video-index', base / 'metadata/video_index.json', '--output', short,
            '--length', '5', '--stride', '5', '--epochs', '40', '--patience', '6', '--seeds', '0', '1', '2'])
    run('fusion.evaluation_expansion', ['--reference-run', reference, '--short-run', short,
        '--pose', pose, '--head', head, '--scene', scene, '--video-index', base / 'metadata/video_index.json', '--output', output])
    run('fusion.verify_jaad', ['--pose', pose, '--head', head, '--scene', base / 'scene',
        '--video-index', base / 'metadata/video_index.json', '--run', short, '--output', output / 'short_window_verification.json'])
    run('fusion.expansion_report', ['--root', output])
    protected_sources(plan, reference, pose, head, scene)


if __name__ == '__main__':
    main()
