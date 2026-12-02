#!/usr/bin/env python3
"""Re-aggregate every surviving cost record into one table (Phase 1-4).

The full ledger (results/costs.jsonl) was lost with the RunPod volume.
What survives is:

- per-milestone stage tables transcribed in docs/M3_RESULTS.md,
  docs/M4_RESULTS.md and docs/M5_RESULTS.md (measured values, quoted
  verbatim below with their source), per-seed totals in
  docs/M6_RESULTS.md, and
- the Colab regeneration ledger results/regen_frozen/costs.jsonl,
  which this script reads directly.

No value is estimated, interpolated, or converted across GPUs. Where
only a per-seed total survives (M6 seeds 1-2), the row is marked
stage='total_only': the stage breakdown lived only in the lost ledger
and cannot be reconstructed. GPU model is a column of the table
because GPU-hours from different GPUs are not directly comparable.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'cost_reaggregated.csv'
REGEN_LEDGER = ROOT / 'results' / 'regen_frozen' / 'costs.jsonl'

FIELDS = ['run_group', 'condition', 'seed', 'gpu', 'stage', 'detail',
          'wall_seconds', 'gpu_hours', 'status', 'source', 'notes']

# Historical stage values, transcribed verbatim from the milestone docs.
# (run_group, condition, seed, gpu, stage, detail, wall_seconds, gpu_hours,
#  status, source, notes)
HISTORICAL = [
    # M3 — RTX 4090, seed 0 (docs/M3_RESULTS.md, cost table).
    ('M3', 'siglip2', 0, 'RTX 4090', 'extract', 'union 36,366 images',
     592, 0.165, 'measured', 'docs/M3_RESULTS.md', ''),
    ('M3', 'siglip2', 0, 'RTX 4090', 'train', 'common head, 20,000 pairs',
     1.2, '', 'measured', 'docs/M3_RESULTS.md', 'GPU-h not recorded in doc; seconds only'),
    ('M3', 'siglip2', 0, 'RTX 4090', 'eval', '3,000 questions, cached features',
     0.8, '', 'measured', 'docs/M3_RESULTS.md', 'GPU-h not recorded in doc; seconds only'),
    ('M3', 'embeddinggemma2', 0, 'RTX 4090', 'extract', 'union 36,366 images',
     1820, 0.506, 'measured', 'docs/M3_RESULTS.md', ''),
    ('M3', 'embeddinggemma2', 0, 'RTX 4090', 'train', 'common head, 20,000 pairs',
     1.1, '', 'measured', 'docs/M3_RESULTS.md', 'GPU-h not recorded in doc; seconds only'),
    ('M3', 'embeddinggemma2', 0, 'RTX 4090', 'eval', '3,000 questions, cached features',
     0.7, '', 'measured', 'docs/M3_RESULTS.md', 'GPU-h not recorded in doc; seconds only'),
    # M4 — RTX 4090 (docs/M4_RESULTS.md, cost tables). Qwen seed is 13,
    # which is the seed-0 cell of the M6 protocol (13 + 0).
    ('M4', 'qwen3vl8b_zs', 0, 'RTX 4090', 'eval', 'zero-shot inference, 3 tasks',
     633.6, 0.176, 'measured', 'docs/M4_RESULTS.md',
     'per-task: 175.1s/0.0486 + 145.3s/0.0404 + 313.2s/0.0870 (v2 run)'),
    ('M4', 'qwen3vl8b_zs', 0, 'RTX 4090', 'eval', 'zero-shot inference, task 1 only',
     24.2, 0.0067, 'failed_attempt', 'docs/M4_RESULTS.md', 'failed v1 attempt'),
    ('M4', 'qwen3vl8b_ft', 0, 'RTX 4090', 'train', 'QLoRA fine-tune, 20,000 pairs',
     10979.2, 3.0498, 'measured', 'docs/M4_RESULTS.md', ''),
    ('M4', 'qwen3vl8b_ft', 0, 'RTX 4090', 'eval', 'inference, 3 tasks',
     621.2, 0.1725, 'measured', 'docs/M4_RESULTS.md',
     'per-task: 176.2s/0.0489 + 143.6s/0.0399 + 301.4s/0.0837; doc total incl. train = 3.2223 GPU-h'),
    # M5 — RTX PRO 4000 Blackwell, seed 0 (docs/M5_RESULTS.md, cost table).
    ('M5', 'embeddinggemma2_partial', 0, 'RTX PRO 4000 Blackwell', 'train',
     'encoder partial update, 20,000 pairs, 625 steps',
     4779, 1.328, 'measured', 'docs/M5_RESULTS.md',
     'stage values as printed in the doc (rounded); doc/M6 total from unrounded ledger = 2.198 GPU-h'),
    ('M5', 'embeddinggemma2_partial', 0, 'RTX PRO 4000 Blackwell', 'extract',
     're-extraction of 36,366 images with updated encoder',
     3130, 0.870, 'measured', 'docs/M5_RESULTS.md', ''),
    ('M5', 'embeddinggemma2_partial', 0, 'RTX PRO 4000 Blackwell', 'train',
     'fresh common head, 20,000 pairs',
     2.5, 0.001, 'measured', 'docs/M5_RESULTS.md', ''),
    ('M5', 'embeddinggemma2_partial', 0, 'RTX PRO 4000 Blackwell', 'eval',
     '3,000 questions, cached features',
     1.7, 0.0005, 'measured', 'docs/M5_RESULTS.md', ''),
    # M6 — RTX PRO 4500 Blackwell, seeds 1-2 (docs/M6_RESULTS.md).
    # Only per-seed totals survive; the stage breakdown was in the lost
    # ledger. Seed-0 cells are the M3/M4/M5 rows above (reused by M6).
    ('M6', 'siglip2', 1, 'RTX PRO 4500 Blackwell', 'total_only',
     'extract+train+eval total', '', 0.449, 'total_only', 'docs/M6_RESULTS.md',
     'shared union extraction charged in full to each seed (M6 convention); stage breakdown lost with the ledger'),
    ('M6', 'siglip2', 2, 'RTX PRO 4500 Blackwell', 'total_only',
     'extract+train+eval total', '', 0.449, 'total_only', 'docs/M6_RESULTS.md',
     'shared union extraction charged in full to each seed (M6 convention); stage breakdown lost with the ledger'),
    ('M6', 'embeddinggemma2', 1, 'RTX PRO 4500 Blackwell', 'total_only',
     'extract+train+eval total', '', 1.429, 'total_only', 'docs/M6_RESULTS.md',
     'shared union extraction charged in full to each seed (M6 convention); stage breakdown lost with the ledger'),
    ('M6', 'embeddinggemma2', 2, 'RTX PRO 4500 Blackwell', 'total_only',
     'extract+train+eval total', '', 1.429, 'total_only', 'docs/M6_RESULTS.md',
     'shared union extraction charged in full to each seed (M6 convention); stage breakdown lost with the ledger'),
    ('M6', 'embeddinggemma2_partial', 1, 'RTX PRO 4500 Blackwell', 'total_only',
     'train+extract+train(head)+eval total', '', 1.610, 'total_only', 'docs/M6_RESULTS.md',
     'stage breakdown lost with the ledger'),
    ('M6', 'embeddinggemma2_partial', 2, 'RTX PRO 4500 Blackwell', 'total_only',
     'train+extract+train(head)+eval total', '', 1.641, 'total_only', 'docs/M6_RESULTS.md',
     'stage breakdown lost with the ledger'),
    ('M6', 'qwen3vl8b_ft', 1, 'RTX PRO 4500 Blackwell', 'total_only',
     'train+eval total', '', 5.016, 'total_only', 'docs/M6_RESULTS.md',
     'stage breakdown lost with the ledger'),
    ('M6', 'qwen3vl8b_ft', 2, 'RTX PRO 4500 Blackwell', 'total_only',
     'train+eval total', '', 4.908, 'total_only', 'docs/M6_RESULTS.md',
     'stage breakdown lost with the ledger'),
]

STAGE_DETAIL = {
    'extract': 'union 36,366 images',
    'train': 'common head, 20,000 pairs',
    'infer': '3,000 questions, cached features',
}


def regen_rows():
    """Parse the Colab regeneration ledger (the only surviving raw ledger)."""
    rows = []
    for line in REGEN_LEDGER.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if 'siglip2' in r['model_id']:
            condition = 'siglip2'
        elif 'embeddinggemma' in r['model_id']:
            condition = 'embeddinggemma2'
        else:
            condition = r['model_id']
        # The three short EG2 extract records with no resolved-revision
        # note and zero peak VRAM are the failed sentence-transformers
        # attempts (see docs/COLAB_REGEN_PLAN.md section 8); the long
        # extract carrying a resolved_revision note is the successful run.
        failed = (r['kind'] == 'extract' and not r['notes'])
        stage = {'extract': 'extract', 'train': 'train', 'infer': 'eval'}[r['kind']]
        rows.append(dict(
            run_group='regen_frozen', condition=condition, seed=0,
            gpu=r['gpu_name'], stage=stage,
            detail=STAGE_DETAIL[r['kind']],
            wall_seconds=round(r['wall_seconds'], 3),
            gpu_hours=round(r['gpu_hours'], 6),
            status='failed_attempt' if failed else 'measured',
            source='results/regen_frozen/costs.jsonl',
            notes=('failed attempt (sentence-transformers version mismatch); '
                   'no features produced' if failed else ''),
        ))
    return rows


def main():
    rows = [dict(zip(FIELDS, values)) for values in HISTORICAL]
    rows += regen_rows()
    with OUT.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} rows -> {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
