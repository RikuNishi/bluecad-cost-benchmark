#!/usr/bin/env python3
"""Phase 4-3 analysis: SigLIP 2 partial update vs frozen SigLIP 2,
vs EG2 partial update (BCE), and vs EG2 partial update (InfoNCE)
(CPU only).

Written 2026-12-07, after the Colab run of the SigLIP 2 partial update
(seed 0, L4; last 2 vision encoder blocks + post-layernorm + attention
pooling head trainable, 21,264,384 parameters, peak training VRAM
2.14 GB per the cost ledger) restored item-level predictions under
results/phase4_siglip2/.

Paired per-item McNemar comparisons on all three tasks (seed 0):
- siglip2_partial vs siglip2 (frozen, results/regen_frozen/siglip2/)
- siglip2_partial vs embeddinggemma2_partial (BCE, results/regen_partial/)
- siglip2_partial vs embeddinggemma2_partial_infonce
  (results/phase4_infonce/)

Discordant counts (fixed = siglip2 partial only correct, broken =
other only correct), exact two-sided McNemar p (binomial test on the
discordant pairs), and a 95% Wald CI for the paired accuracy
difference (siglip2 partial minus other). Helpers are reused from
scripts/analyze_deconfounded.py and
scripts/analyze_partial_deconfounded.py so the numbers are directly
comparable with results/regen_partial/mcnemar_partial_vs_frozen.csv
and results/phase4_infonce/mcnemar_infonce.csv.

Verification built in (fails loudly instead of writing results):
- prediction ID coverage equals the official item IDs (1,000 per task)
  for all four conditions;
- per-cell accuracy recomputed from the predictions equals the saved
  metrics.json accuracy_all for all 12 cells.
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bluecad_cost.m7 import TASKS, correct, read_items, read_predictions


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / 'scripts' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ad = _load('analyze_deconfounded')
apd = _load('analyze_partial_deconfounded')

METHOD = ('exact two-sided McNemar (binomial on discordant pairs); '
          'CI = Wald for paired difference')


def load_condition(root, label, items):
    """Predictions per task, verified against items and metrics.json."""
    preds = {}
    for task in TASKS:
        rows = read_predictions(root / f'{task}_predictions.jsonl')
        ids = [r['id'] for r in rows]
        item_ids = [it['id'] for it in items[task]]
        if len(ids) != 1000 or set(ids) != set(item_ids):
            raise ValueError(f'{label} {task}: prediction ID coverage mismatch')
        preds[task] = {r['id']: r for r in rows}
        metrics = json.loads((root / f'{task}_metrics.json').read_text(encoding='utf8'))
        n_corr = sum(correct(it, preds[task][it['id']], task) for it in items[task])
        if abs(n_corr / 1000 - metrics['accuracy_all']) > 1e-9:
            raise ValueError(f'{label} {task}: recomputed {n_corr / 1000} '
                             f'!= metrics {metrics["accuracy_all"]}')
        print(f'VERIFY {label} {task}: accuracy {n_corr / 1000:.3f} == metrics.json')
    return preds


def mcnemar_row(task, items, preds_main, preds_other, other_label, other_dir):
    """One McNemar row: SigLIP 2 partial minus the other condition."""
    both_c, both_w, m_only, o_only = apd.paired_counts(
        items, preds_main, preds_other, task)
    n = len(items)
    diff, lo, hi = ad.paired_diff_ci(m_only, o_only, n)
    return {'task': task, 'seed': 0,
            'comparison': f'siglip2_partial vs {other_label}',
            'n_items': n, 'both_correct': both_c, 'both_wrong': both_w,
            'siglip2_partial_only_correct': m_only,
            'other_only_correct': o_only,
            'accuracy_siglip2_partial': ad.rate(both_c + m_only, n),
            'accuracy_other': ad.rate(both_c + o_only, n),
            'accuracy_difference_siglip2_partial_minus_other': round(diff, 6),
            'ci95_low': round(lo, 6), 'ci95_high': round(hi, 6),
            'mcnemar_exact_p': apd.fmt_p(ad.mcnemar_exact_p(m_only, o_only)),
            'method': METHOD}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--siglip2', type=Path, default=Path('results/phase4_siglip2'))
    p.add_argument('--frozen', type=Path,
                   default=Path('results/regen_frozen/siglip2'))
    p.add_argument('--bce', type=Path, default=Path('results/regen_partial'))
    p.add_argument('--infonce', type=Path, default=Path('results/phase4_infonce'))
    p.add_argument('--items-dir', type=Path, default=Path('data/official_items'))
    a = p.parse_args()

    items = {t: read_items(a.items_dir / f'{t}_items.json') for t in TASKS}

    preds = {
        'siglip2': load_condition(a.siglip2, 'siglip2_partial', items),
        'frozen': load_condition(a.frozen, 'frozen_siglip2', items),
        'bce': load_condition(a.bce, 'eg2_partial_bce', items),
        'infonce': load_condition(a.infonce, 'eg2_partial_infonce', items),
    }

    rows = []
    for other_key, other_label in (
            ('frozen', 'siglip2'),
            ('bce', 'embeddinggemma2_partial'),
            ('infonce', 'embeddinggemma2_partial_infonce')):
        for task in TASKS:
            row = mcnemar_row(task, items[task], preds['siglip2'][task],
                              preds[other_key][task], other_label, None)
            rows.append(row)
            print(f'MCNEMAR {task} vs {other_label}: '
                  f'siglip2_only={row["siglip2_partial_only_correct"]} '
                  f'other_only={row["other_only_correct"]} '
                  f'diff={row["accuracy_difference_siglip2_partial_minus_other"]:+.3f} '
                  f'CI[{row["ci95_low"]:+.3f},{row["ci95_high"]:+.3f}] '
                  f'p={row["mcnemar_exact_p"]}')

    fields = list(rows[0])
    out = a.siglip2 / 'mcnemar_siglip2.csv'
    with out.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f'WROTE {out} ({len(rows)} rows)')
    print('DONE')


if __name__ == '__main__':
    main()
