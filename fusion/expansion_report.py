"""Write the expanded evaluation report without selecting or retuning models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation_expansion import NAMES


def plots(root, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = root / 'report'
    short = pd.DataFrame(summary['results']['short_window'])
    all_frames = pd.DataFrame(summary['results']['all_frame_diagnostic'])
    common = pd.DataFrame(summary['results']['matched_endpoints'])
    full = short.loc[short.variant == 'full_fusion'].iloc[0]
    diagnostic = all_frames.loc[all_frames.variant == 'full_fusion'].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3))
    stays = [3, int(full.stay_tracks), int(diagnostic.stay_tracks)]
    crosses = [25, int(full.cross_tracks), int(diagnostic.cross_tracks)]
    axes[0].bar(range(3), stays, color='#547da4', label='Stay')
    axes[0].bar(range(3), crosses, bottom=stays, color='#dab56c', label='Cross')
    axes[0].set_xticks(range(3), ['10 samples\nEarly reference', '5 samples\nEarly expansion', '10 samples\nAll-frame diagnostic'])
    axes[0].set_ylabel('Distinct held-out pedestrians')
    axes[0].set_ylim(0, 105)
    axes[0].set_title('Coverage on the unchanged held-out split', loc='left')
    for i, (a, b) in enumerate(zip(stays, crosses)):
        axes[0].text(i, a + b + 2, f'{a+b} people\n{a} Stay / {b} Cross', ha='center', fontsize=9)
    axes[0].legend(loc='upper left')
    values = common.track_auc.to_numpy()
    lower = values - common.track_auc_ci_low.to_numpy()
    upper = common.track_auc_ci_high.to_numpy() - values
    axes[1].bar(range(2), values, color=['#a3adba', '#8364ab'], width=.6,
                yerr=np.maximum(0, np.stack([lower, upper])), capsize=5)
    axes[1].set_xticks(range(2), ['Original 10-sample model', 'New 5-sample model'])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel('Pedestrian AUC, with 95% video-cluster interval')
    axes[1].set_title('Same 206 prediction endpoints / 28 people', loc='left')
    for i, value in enumerate(values):
        axes[1].text(i, value + .025, f'{value:.3f}', ha='center')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.15)
        axis.set_axisbelow(True)
    fig.text(.065, .035, 'Observation length and coverage change together. All-frame results are a frozen-model diagnostic, not early prediction.', fontsize=9)
    fig.subplots_adjust(left=.065, right=.98, bottom=.21, top=.86, wspace=.34)
    for extension in ['png', 'svg']:
        fig.savefig(output / f'coverage_and_matched_comparison.{extension}', dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10.4, 5.8))
    x, width = np.arange(len(short)), .35
    axis.bar(x-width/2, short.track_auc, width, color='#7a67a3', label='Pedestrian AUC')
    axis.bar(x+width/2, short.window_auc, width, color='#6e9ca3', label='Window AUC')
    for offset, column in [(-width/2, 'track_auc'), (width/2, 'window_auc')]:
        for i, value in enumerate(short[column]):
            axis.text(i+offset, value+.015, f'{value:.3f}', ha='center', fontsize=8.5)
    axis.set_xticks(x, [NAMES[name] for name in short.variant])
    axis.set_ylim(0, 1.03)
    axis.set_ylabel('AUC')
    axis.set_title('Five-sample early prediction: retrained internal input controls', loc='left', pad=32)
    axis.text(0, 1.035, 'Same 392 held-out windows; 41 pedestrians, including 9 Stay and 32 Cross; three-seed ensembles.', transform=axis.transAxes, fontsize=9)
    axis.legend(loc='upper right', frameon=False)
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis='y', alpha=.15);axis.set_axisbelow(True)
    fig.text(.09, .045, 'These are controlled reruns, not teammate-reported scores. Pedestrian bootstrap intervals and paired differences are in the CSV.', fontsize=8.5)
    fig.subplots_adjust(left=.09, right=.98, bottom=.16, top=.80)
    for extension in ['png', 'svg']:
        fig.savefig(output / f'short_window_controls.{extension}', dpi=180)
    plt.close(fig)


def write_report(root):
    root = Path(root)
    summary = json.loads((root / 'expansion_summary.json').read_text())
    if not summary.get('completed'):
        raise ValueError('Complete analysis before writing a report')
    output = root / 'report';output.mkdir(exist_ok=True)
    short = pd.DataFrame(summary['results']['short_window']).set_index('variant')
    common = pd.DataFrame(summary['results']['matched_endpoints']).set_index('variant')
    diagnostic = pd.DataFrame(summary['results']['all_frame_diagnostic']).set_index('variant')
    full, box, all_full = short.loc['full_fusion'], short.loc['box_only'], diagnostic.loc['full_fusion']
    lines = [
        '# Expanded JAAD evaluation', '',
        '## What changed', '',
        'The original train/validation/test split is retained. The second-stage head model was trained on original training look labels, so the splits were not pooled for nominally larger cross-validation.', '',
        'Before computing new-model test scores, the observation length was fixed at five sampled points instead of ten. All samples remain real, five source frames apart, and strictly before a known decision point. All five input controls were retrained with seeds 0, 1, 2 and validation-only checkpoint/threshold selection.', '',
        '| Protocol | Observed samples | Test people | Stay / Cross | Test windows |',
        '|---|---:|---:|---:|---:|',
        '| Original early reference | 10 | 28 | 3 / 25 | 206 |',
        f'| Short-window early expansion | 5 | {int(full.tracks)} | {int(full.stay_tracks)} / {int(full.cross_tracks)} | {int(full.windows)} |',
        f'| Frozen original model, all-frame diagnostic | 10 | {int(all_full.tracks)} | {int(all_full.stay_tracks)} / {int(all_full.cross_tracks)} | {int(all_full.windows)} |', '',
        'At 30 FPS, five samples span about 0.67 seconds between their first and last sample, compared with 1.5 seconds for ten samples. Shortening observation history changes the protocol; the expanded score is not the unchanged ten-sample model tested on 41 people.', '',
        'The extraction cadence stays at one sample per five raw video frames. Five samples correspond to t-20, t-15, t-10, t-5, and t. This changes the number of observations, not the original frame-sampling interval.', '',
        'Eligible short-window training/validation populations are 189/43 pedestrians, including 40/6 Stay tracks, with 1,985/300 windows.', '',
        '## Main short-window results', '',
        '| Inputs | Pedestrian AUC | Window AUC | Window balanced accuracy |',
        '|---|---:|---:|---:|']
    for variant, row in short.iterrows():
        lines.append(f'| {NAMES[variant]} | {row.track_auc:.4f} | {row.window_auc:.4f} | {100*row.balanced_accuracy:.2f}% |')
    lines += ['',
        f'Full fusion pedestrian AUC is {full.track_auc:.4f}, with a 95% video-cluster interval of {full.track_auc_ci_low:.3f}-{full.track_auc_ci_high:.3f}. Box only is {box.track_auc:.4f}. The paired full-minus-box AUC difference is approximately zero, with interval {full.paired_delta_ci_low:.3f} to {full.paired_delta_ci_high:.3f}. The broader short-window experiment does not establish a pedestrian-AUC advantage for full fusion.', '',
        'Spatial context has the largest AUC point estimate among these controls, but its paired interval also includes zero. Body/head additions do not consistently improve the metrics. Nine Stay test tracks still leave substantial uncertainty.', '',
        '## Controlled comparison at the same old endpoints', '',
        'To separate altered prediction times from model behavior, the two full-fusion models were also evaluated at the exact same 206 original endpoints, from the same 28 pedestrians:', '',
        '| Full-fusion model | Pedestrian AUC | Window AUC | Window balanced accuracy |',
        '|---|---:|---:|---:|']
    for variant, name in [('original_10', 'Original, 10 samples'), ('short_5', 'New, 5 samples')]:
        row = common.loc[variant]
        lines.append(f'| {name} | {row.track_auc:.4f} | {row.window_auc:.4f} | {100*row.balanced_accuracy:.2f}% |')
    lines += ['',
        'The 0.92 score belongs only to the matched 28-person subset, not the expanded 41-person evaluation. It is not substituted for the broader result. Changing observation history also adds earlier endpoints and newly eligible people; changes in the pooled score cannot be attributed solely to increasing sample count.', '',
        'A separate descriptive coverage breakdown is saved in `short_window_coverage_breakdown.csv`; it is not used to select models or thresholds.', '',
        '## Frozen all-frame diagnostic', '',
        f'The original ten-sample checkpoints were applied to all eligible labeled test windows, retaining their original validation thresholds and normalization. Full-fusion pedestrian AUC is {all_full.track_auc:.4f}, window AUC is {all_full.window_auc:.4f}, and balanced accuracy is {100*all_full.balanced_accuracy:.2f}%.', '',
        'This weak result does not support applying the early-trained model as a general all-phase classifier. The diagnostic includes post-decision and unanchored tracks; it is not a retrained all-frame benchmark and cannot be ranked against an all-frame-trained model.', '',
        'The pre-decision subset of this diagnostic exactly reproduces the original 206 endpoints and their scores for every input variant. A frame-index or inference mismatch does not explain the all-frame difference.', '',
        '| Diagnostic phase | Windows | People | Stay / Cross | Pedestrian AUC |',
        '|---|---:|---:|---:|---:|']
    for row in summary['diagnostic_phases']:
        value = row.get('track_auc')
        auc = 'undefined (one class)' if value is None else f'{value:.4f}'
        lines.append(f"| {row['phase']} | {row['windows']} | {row['tracks']} | {row['stay_tracks']} / {row['cross_tracks']} | {auc} |")
    lines += ['',
        'Pedestrians can appear in both known-anchor time phases, so phase-specific person counts do not sum to the pooled count. The unanchored group has 40 Cross tracks and no Stay tracks, making its AUC undefined. A changed phase/population distribution is a possible contributor, not a causally established explanation.', '',
        '## Interpretation', '',
        '- The original 0.88 result remains an archived small-sample reference, not a robust general claim.',
        '- The new early protocol covers 13 more people and triples the number of Stay cases, but also uses a shorter observation history.',
        '- Full fusion has no demonstrated pedestrian-AUC improvement over box only in the expanded protocol.',
        '- All-frame diagnostics reveal a temporal/population generalization limitation and are not relabeled as early-prediction results.',
        '- The original split, upstream training boundary, checkpoints, input files, and old demos are preserved. No test result was used to retune this expansion.',
        '- A genuinely larger ten-sample early benchmark still requires additional complete observations or independent data with suitable upstream model isolation.', '',
        '## Saved files and verification', '',
        '`evaluation_plan.json` records the plan before new training. `short_window_training/` contains 15 checkpoints, normalization parameters, features, predictions, and training histories. `analysis/` contains all-frame predictions, matched-endpoint scores, summaries, and phase counts.', '',
        '`short_window_verification.json` checks 392 new early windows by recomputing checkpoint predictions, with maximum error below 1e-7. Six additional regression checks cover eligibility, gaps, weighted AUC against scikit-learn, paired video sampling, and endpoint matching.', '',
        'All confidence intervals here use 3,000 paired video-cluster resamples with seed 20261129. Bootstrap randomness can produce small interval differences from the original archived report.', '',
        'The four existing demo videos still show the original ten-sample model; they were not silently replaced with the new short-window checkpoints.', '']
    text = '\n'.join(lines)
    (output / 'EXPANDED_EVALUATION.md').write_text(text, encoding='utf-8')
    (output / 'RESULTS.txt').write_text(text, encoding='utf-8')
    plots(root, summary)
    return output / 'EXPANDED_EVALUATION.md'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    print(write_report(parser.parse_args().root))
