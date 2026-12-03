#!/usr/bin/env python3
"""Phase 1-2 / 1-3 follow-up on the regenerated partial-update predictions.

Written 2026-12-03, after the Colab regeneration of the EG2 partial update
(seed 0, L4) restored item-level predictions. Companion to
scripts/analyze_deconfounded.py (frozen conditions, 2026-12-02); the strata
reconstruction, McNemar helpers and verification are reused from it
unchanged, so the two analyses are directly comparable.

A) Deconfounded overlap re-analysis (Phase 1-2) for the partial condition.
   Same strata definition (train_overlap / val_overlap / clean by shared
   referenced `sample_\\d+` parts with the seed-0 train / validation
   manifests) and the same negatives-only / balanced-accuracy reporting.
   For Task 1 / Task 1-dim the train_overlap stratum (121 items) is all
   negatives, so its balanced accuracy is undefined (as for the frozen
   conditions).

B) McNemar test (Phase 1-3): partial update vs frozen EG2, paired per
   item on all three tasks (seed 0): discordant counts, exact two-sided
   McNemar p (binomial test on the discordant pairs), and a 95% Wald CI
   for the paired accuracy difference (partial minus frozen).

Verification built in (fails loudly instead of writing results):
- prediction ID coverage equals the official item IDs (1,000 per task);
- per-cell accuracy recomputed from the predictions equals the saved
  metrics.json accuracy_all for all 6 cells (3 partial + 3 frozen EG2);
- reconstructed stratum sizes equal the seed-0 stratum sizes in
  results/review_followup/overlap_strata.csv.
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

_spec = importlib.util.spec_from_file_location(
    'analyze_deconfounded', ROOT / 'scripts' / 'analyze_deconfounded.py')
ad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad)

CONDITION = 'embeddinggemma2_partial'
FROZEN = 'embeddinggemma2'
STRATA = ('train_overlap', 'val_overlap', 'clean', 'all')


def paired_counts(items, preds_a, preds_b, task):
    """(both_correct, both_wrong, a_only_correct, b_only_correct)."""
    both_c = both_w = a_only = b_only = 0
    for it in items:
        ca = correct(it, preds_a[it['id']], task)
        cb = correct(it, preds_b[it['id']], task)
        if ca and cb:
            both_c += 1
        elif ca:
            a_only += 1
        elif cb:
            b_only += 1
        else:
            both_w += 1
    return both_c, both_w, a_only, b_only


def deconfounded_rows(task, items, preds, item_stratum, condition=CONDITION):
    """Deconfounded rows for one condition/task, same schema as
    results/regen_frozen/deconfounded.csv."""
    binary = task in ('task1', 'task1_dim')
    rows = []
    for stratum in STRATA:
        sel = [it for it in items
               if stratum == 'all' or item_stratum[task, it['id']] == stratum]
        ok = {it['id']: correct(it, preds[it['id']], task) for it in sel}
        row = {'task': task, 'condition': condition, 'seed': 0, 'stratum': stratum,
               'subset': 'all', 'n': len(sel), 'correct': sum(ok.values()),
               'accuracy': ad.rate(sum(ok.values()), len(sel)),
               'n_pos': '', 'correct_pos': '', 'sensitivity': '',
               'n_neg': '', 'correct_neg': '', 'specificity': '',
               'balanced_accuracy': '', 'note': ''}
        if binary:
            pos = [it for it in sel if it['answer'] == 'yes']
            neg = [it for it in sel if it['answer'] == 'no']
            cp, cn = sum(ok[it['id']] for it in pos), sum(ok[it['id']] for it in neg)
            sens = cp / len(pos) if pos else None
            spec = cn / len(neg) if neg else None
            row.update({'n_pos': len(pos), 'correct_pos': cp, 'sensitivity': ad.rate(cp, len(pos)),
                        'n_neg': len(neg), 'correct_neg': cn, 'specificity': ad.rate(cn, len(neg)),
                        'balanced_accuracy': round((sens + spec) / 2, 6)
                        if sens is not None and spec is not None else ''})
            if not pos:
                row['note'] = ('stratum contains no positive items; sensitivity and '
                               'balanced accuracy undefined, negatives-only comparison only')
            rows.append(row)
            for subset, group in (('negatives_only', neg),
                                  ('easy_neg', [it for it in neg if it['meta']['tier'] == 'easy_neg']),
                                  ('hard_neg', [it for it in neg if it['meta']['tier'] == 'hard_neg'])):
                c = sum(ok[it['id']] for it in group)
                rows.append({'task': task, 'condition': condition, 'seed': 0,
                             'stratum': stratum, 'subset': subset,
                             'n': len(group), 'correct': c, 'accuracy': ad.rate(c, len(group)),
                             'n_pos': '', 'correct_pos': '', 'sensitivity': '',
                             'n_neg': '', 'correct_neg': '', 'specificity': '',
                             'balanced_accuracy': '', 'note': ''})
        else:
            row['note'] = 'task2 has no positive/negative labels; accuracy only'
            rows.append(row)
    return rows


def fmt_p(p):
    """Round p to 6 decimals, but keep the full float for tiny p values
    (rounding those to 0.0 would be misleading)."""
    return round(p, 6) if p >= 1e-6 else p


def mcnemar_row(task, items, preds_partial, preds_frozen):
    """One McNemar row: partial update vs frozen EG2 (partial minus frozen)."""
    both_c, both_w, p_only, f_only = paired_counts(
        items, preds_partial, preds_frozen, task)
    n = len(items)
    diff, lo, hi = ad.paired_diff_ci(p_only, f_only, n)
    return {'task': task, 'seed': 0,
            'comparison': 'embeddinggemma2_partial vs embeddinggemma2',
            'n_items': n, 'both_correct': both_c, 'both_wrong': both_w,
            'partial_only_correct': p_only, 'frozen_only_correct': f_only,
            'accuracy_partial': ad.rate(both_c + p_only, n),
            'accuracy_frozen_eg2': ad.rate(both_c + f_only, n),
            'accuracy_difference_partial_minus_frozen': round(diff, 6),
            'ci95_low': round(lo, 6), 'ci95_high': round(hi, 6),
            'mcnemar_exact_p': fmt_p(ad.mcnemar_exact_p(p_only, f_only)),
            'method': 'exact two-sided McNemar (binomial on discordant pairs); '
                      'CI = Wald for paired difference'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial', type=Path, default=Path('results/regen_partial'))
    p.add_argument('--frozen', type=Path,
                   default=Path('results/regen_frozen/embeddinggemma2'))
    p.add_argument('--items-dir', type=Path, default=Path('data/official_items'))
    p.add_argument('--manifests', type=Path, default=Path('manifests'))
    p.add_argument('--strata-ref', type=Path,
                   default=Path('results/review_followup/overlap_strata.csv'))
    a = p.parse_args()

    items = {t: read_items(a.items_dir / f'{t}_items.json') for t in TASKS}
    train_models = ad.manifest_models(a.manifests / 'train_pairs_20000.jsonl')
    val_models = ad.manifest_models(a.manifests / 'val_pairs_2000.jsonl')
    print(f'MANIFESTS: train models={len(train_models)} val models={len(val_models)}')

    strata_ref = ad.load_strata_reference(a.strata_ref)

    # Per-item stratum, shared across conditions (item-side property).
    item_stratum = {}
    for task in TASKS:
        counts = {}
        for it in items[task]:
            s = ad.stratum_of(ad.item_refs(it), train_models, val_models)
            item_stratum[task, it['id']] = s
            counts[s] = counts.get(s, 0) + 1
        for s in ('train_overlap', 'val_overlap', 'clean'):
            ref_n = strata_ref.get((task, s))
            if ref_n is not None and counts.get(s, 0) != ref_n:
                raise ValueError(f'{task} stratum {s}: reconstructed n={counts.get(s, 0)} '
                                 f'!= 2026-11-11 diagnostic n={ref_n}')
        print(f'STRATA {task}: ' + ' '.join(f'{s}={counts.get(s, 0)}' for s in
                                            ('train_overlap', 'val_overlap', 'clean')) + ' (matches 2026-11-11)')

    # Load predictions, verify coverage and metrics reproduction.
    preds = {}
    for label, root in (('partial', a.partial), ('frozen', a.frozen)):
        for task in TASKS:
            rows = read_predictions(root / f'{task}_predictions.jsonl')
            ids = [r['id'] for r in rows]
            item_ids = [it['id'] for it in items[task]]
            if len(ids) != 1000 or set(ids) != set(item_ids):
                raise ValueError(f'{label} {task}: prediction ID coverage mismatch')
            preds[label, task] = {r['id']: r for r in rows}
            metrics = json.loads((root / f'{task}_metrics.json').read_text(encoding='utf8'))
            n_corr = sum(correct(it, preds[label, task][it['id']], task) for it in items[task])
            if abs(n_corr / 1000 - metrics['accuracy_all']) > 1e-9:
                raise ValueError(f'{label} {task}: recomputed {n_corr / 1000} != metrics {metrics["accuracy_all"]}')
            print(f'VERIFY {label} {task}: accuracy {n_corr / 1000:.3f} == metrics.json')

    # ---- A) deconfounded strata (partial condition)
    decon_rows = []
    for task in TASKS:
        decon_rows.extend(deconfounded_rows(task, items[task], preds['partial', task], item_stratum))
    decon_fields = ['task', 'condition', 'seed', 'stratum', 'subset', 'n', 'correct', 'accuracy',
                    'n_pos', 'correct_pos', 'sensitivity', 'n_neg', 'correct_neg', 'specificity',
                    'balanced_accuracy', 'note']
    with (a.partial / 'deconfounded.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=decon_fields)
        w.writeheader(); w.writerows(decon_rows)
    print(f'WROTE {a.partial / "deconfounded.csv"} ({len(decon_rows)} rows)')

    # ---- B) McNemar, partial vs frozen EG2
    mc_rows = []
    for task in TASKS:
        row = mcnemar_row(task, items[task], preds['partial', task], preds['frozen', task])
        mc_rows.append(row)
        print(f'MCNEMAR {task}: partial_only={row["partial_only_correct"]} '
              f'frozen_only={row["frozen_only_correct"]} '
              f'diff={row["accuracy_difference_partial_minus_frozen"]:+.3f} '
              f'CI[{row["ci95_low"]:+.3f},{row["ci95_high"]:+.3f}] p={row["mcnemar_exact_p"]}')
    mc_fields = list(mc_rows[0])
    with (a.partial / 'mcnemar_partial_vs_frozen.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=mc_fields)
        w.writeheader(); w.writerows(mc_rows)
    print(f'WROTE {a.partial / "mcnemar_partial_vs_frozen.csv"} ({len(mc_rows)} rows)')
    print('DONE')


if __name__ == '__main__':
    main()
