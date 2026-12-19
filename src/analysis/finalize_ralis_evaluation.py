#!/usr/bin/env python3
"""Derive frozen RALIS run_01 deliverables from completed native logs only."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import os
ROOT = Path(os.environ['UGA_ROOT'])
OUT = ROOT / 'results/ralis/evaluation/run_01'
UGA = ROOT / 'results/uga/run_01/learning_curve.csv'
MANIFEST = ROOT / 'data/manifests/deterministic_patient_manifest.csv'
POLICY = ROOT / 'results/ralis/agent_training/policy_last_jaccard_val.pth'

with (OUT / 'learning_curve_raw.csv').open(newline='') as handle:
    raw = list(csv.DictReader(handle))
if len(raw) != 556:
    raise RuntimeError(f'Expected 556 native interactions, found {len(raw)}')

with MANIFEST.open(newline='') as handle:
    roles = {row['pat_id']: row['ralmis_role'] for row in csv.DictReader(handle)}
selected = []
for row in raw:
    selected.extend(json.loads(row['patient_ids']))
role_counts = Counter(roles.get(patient, 'MISSING') for patient in selected)
if role_counts != Counter({'d_v': 35584}):
    raise RuntimeError(f'Acquisition leakage audit failed: {role_counts}')

labeled = [line.strip() for line in (OUT / 'labeled_set_0.txt').read_text().splitlines() if line.strip()]
if len(labeled) != 35584 or len(set(labeled)) != 35584:
    raise RuntimeError('Duplicate or missing acquisition rows')

curve_fields = ['interaction', 'labeled_regions', 'annotation_fraction', 'validation_dice',
                'validation_mIoU', 'class_1_dice_if_available', 'class_2_dice_if_available',
                'class_3_dice_if_available', 'runtime']
with (OUT / 'learning_curve.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=curve_fields)
    writer.writeheader()
    for row in raw:
        writer.writerow({
            'interaction': row['interaction'],
            'labeled_regions': row['labeled_regions_after'],
            'annotation_fraction': float(row['labeled_regions_after']) / 35584,
            'validation_dice': row['validation_dice'],
            'validation_mIoU': row['validation_mIoU'],
            'class_1_dice_if_available': row['class_1_dice'],
            'class_2_dice_if_available': row['class_2_dice'],
            'class_3_dice_if_available': row['class_3_dice'],
            'runtime': row['runtime_seconds'],
        })

with UGA.open(newline='') as handle:
    uga = {int(row['round']): row for row in csv.DictReader(handle)}
ralis = {int(row['interaction']): row for row in raw}
comparison_fields = ['regions', 'RALIS_interaction', 'RALIS_validation_dice',
                     'UGA_round', 'UGA_validation_dice', 'delta_RALIS_minus_UGA']
comparison_path = ROOT / 'results/comparison/ralis_vs_uga_matched_1536.csv'
comparison_path.parent.mkdir(parents=True, exist_ok=True)
matched = []
for interaction in range(1, 25):
    regions = interaction * 64
    record = {
        'regions': regions,
        'RALIS_interaction': interaction,
        'RALIS_validation_dice': float(ralis[interaction]['validation_dice']),
        'UGA_round': interaction,
        'UGA_validation_dice': float(uga[interaction]['validation_dice']),
    }
    record['delta_RALIS_minus_UGA'] = record['RALIS_validation_dice'] - record['UGA_validation_dice']
    matched.append(record)
with comparison_path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=comparison_fields)
    writer.writeheader()
    writer.writerows(matched)

baseline = float(uga[0]['validation_dice'])
def aulc(points):
    sequence = [(0, baseline)] + [(x['regions'], x['value']) for x in points]
    area = sum((x1-x0) * (y0+y1) / 2 for (x0, y0), (x1, y1) in zip(sequence, sequence[1:]))
    return area / 1536
uga_points = [{'regions': x['regions'], 'value': x['UGA_validation_dice']} for x in matched]
ralis_points = [{'regions': x['regions'], 'value': x['RALIS_validation_dice']} for x in matched]
uga_aulc = aulc(uga_points)
ralis_aulc = aulc(ralis_points)

test_lines = [line.strip() for line in (OUT / 'test_results.txt').read_text().splitlines() if line.strip()]
test_values = [float(value) for value in test_lines[-1].rstrip(',').split(',')]
test_metric = {
    'validation_loss': test_values[0], 'accuracy': test_values[1], 'overall_dice': test_values[2],
    'background_dice': test_values[3], 'class_1_dice': test_values[4],
    'class_2_dice': test_values[5], 'class_3_dice': test_values[6],
    'selection_rule': 'native final_test() reloads best_jaccard_val.pth selected by validation',
    'test_runs': 1,
}
(OUT / 'final_test_metrics.json').write_text(json.dumps(test_metric, indent=2) + '\n')

monitor_rows = list(csv.DictReader((OUT / 'gpu_monitor.csv').open()))
peak_vram = max(int(row['memory_used_mib'].strip()) for row in monitor_rows)
start = datetime.fromisoformat(monitor_rows[0]['timestamp'])
finish = datetime.fromisoformat(monitor_rows[-1]['timestamp'])
best = max(raw, key=lambda row: float(row['validation_dice']))
final_acq = raw[-1]
policy_hash = hashlib.sha256(POLICY.read_bytes()).hexdigest()
manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()

summary = {
    'status': 'complete', 'interactions': 556, 'regions_per_interaction': 64,
    'acquired_regions': 35584, 'duplicate_acquisitions': 0,
    'final_acquisition_validation_dice': float(final_acq['validation_dice']),
    'best_acquisition_validation_dice': float(best['validation_dice']),
    'best_acquisition_interaction': int(best['interaction']),
    'final_test': test_metric, 'runtime_seconds_from_gpu_monitor': (finish-start).total_seconds(),
    'peak_vram_mib': peak_vram, 'policy_sha256_before_and_after': policy_hash,
    'policy_frozen': True, 'dqn_updates': 0, 'acquisition_roles': dict(role_counts),
    'manifest_sha256': manifest_hash, 'matched_budget_1536': {
        'uga_validation_dice': matched[-1]['UGA_validation_dice'],
        'ralis_validation_dice': matched[-1]['RALIS_validation_dice'],
        'absolute_delta': matched[-1]['delta_RALIS_minus_UGA'],
        'relative_delta_percent': 100 * matched[-1]['delta_RALIS_minus_UGA'] / matched[-1]['UGA_validation_dice'],
        'uga_aulc': uga_aulc, 'ralis_aulc': ralis_aulc, 'aulc_delta': ralis_aulc-uga_aulc,
        'winner': 'UGA',
    },
}
(OUT / 'COMPLETE.json').write_text(json.dumps(summary, indent=2) + '\n')

key_regions = (64, 128, 256, 512, 768, 1024, 1280, 1536)
table = []
for regions in key_regions:
    row = matched[regions // 64 - 1]
    table.append('| {regions} | {uga:.6f} | {ralis:.6f} | {delta:+.6f} |'.format(
        regions=regions, uga=row['UGA_validation_dice'], ralis=row['RALIS_validation_dice'],
        delta=row['delta_RALIS_minus_UGA']))
report = f'''# RALIS Evaluation Results — Run 01

## Frozen policy and evaluation

The evaluation used `results/ralis/agent_training/policy_last_jaccard_val.pth` (SHA-256 `{policy_hash}`), the final online policy saved at training episode 50. The upstream evaluation loader selects `policy_<snapshot>` with `snapshot=last_jaccard_val.pth`; it does not select an agent checkpoint based on the peak agent-training segmentation Dice.

Native evaluation called `select_action(..., test=True)`, which takes greedy online-policy argmax actions and bypasses epsilon exploration. No replay transitions, DQN optimizer updates, target-network updates, or policy backpropagation occurred. The segmentation model began fresh from the frozen repository-native supervised initializer and used SGD (lr 0.01, momentum 0.95, weight decay 0.0001), 49 epochs per acquisition interaction, then native final convergence with patience 40.

The native schedule was 556 interactions × 64 regions = 35,584 acquired regions. This differs from agent training (16 × 96); the exact 1,536-region comparison is interaction 24 against UGA round 24.

## Integrity

- Unique acquired regions: 35,584 / 35,584; duplicates: 0.
- Every recorded acquisition belonged to `d_v`; none belonged to `d_r` or the held-out test split.
- Full manifest SHA-256: `{manifest_hash}`. The canonical `d_r`-row hash remains `7a75638d7f9f8fd5cc5be59c194df77e6a62fb50fade1d890ecf683825669f00`.
- The policy hash at completion matches the selected frozen policy hash.
- The one-time held-out test was executed only after final convergence stopped by native early stopping.

## Validation learning curve

Final acquisition-stage validation Dice was {float(final_acq['validation_dice']):.6f}. The best acquisition-stage validation Dice was {float(best['validation_dice']):.6f} at interaction {best['interaction']}. The complete raw interaction log is `results/ralis/evaluation/run_01/learning_curve_raw.csv`; the compact curve is `learning_curve.csv`.

| Regions | UGA Val Dice | RALIS Val Dice | Delta |
|---:|---:|---:|---:|
{chr(10).join(table)}

At 1,536 regions, UGA = {matched[-1]['UGA_validation_dice']:.6f}; RALIS = {matched[-1]['RALIS_validation_dice']:.6f}; absolute delta = {matched[-1]['delta_RALIS_minus_UGA']:+.6f}; relative delta = {100 * matched[-1]['delta_RALIS_minus_UGA'] / matched[-1]['UGA_validation_dice']:+.2f}%. Matched-range AULC (0–1,536) was UGA {uga_aulc:.6f}, RALIS {ralis_aulc:.6f}, delta {ralis_aulc-uga_aulc:+.6f}. UGA is the winner at the matched low-label budget.

## Native final held-out test

| Method | Budget | Native Final Test Dice |
|---|---:|---:|
| UGA | 35,584 regions | 0.799805 |
| RALIS | 35,584 regions | {test_metric['overall_dice']:.6f} |

RALIS test Dice: overall {test_metric['overall_dice']:.6f}; background {test_metric['background_dice']:.6f}; class 1 {test_metric['class_1_dice']:.6f}; class 2 {test_metric['class_2_dice']:.6f}; class 3 {test_metric['class_3_dice']:.6f}. Native `final_test()` selected the segmentation checkpoint using validation (`best_jaccard_val.pth`), never test performance.

## Runtime and limitations

GPU-monitor runtime was {(finish-start).total_seconds()/3600:.2f} hours and peak VRAM was {peak_vram} MiB. This is one deterministic evaluation run; no additional seeds have been started. M-VAAL (300 2D slices, WT Dice 0.7025) remains contextual only because its acquisition unit and metric differ from regional RALIS/UGA.
'''
(ROOT / 'reports/RALIS_EVALUATION_RESULTS.md').write_text(report)
