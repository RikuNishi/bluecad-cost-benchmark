#!/usr/bin/env python3
"""Phase 1-2 / 1-3 follow-up on the regenerated frozen predictions (CPU only).

Written 2026-12-02, after the Colab regeneration restored item-level
predictions for the two frozen conditions (seed 0). Two analyses that
docs/REVIEW_PHASE1.md had to record as not_computable from aggregate CSVs:

A) Deconfounded overlap re-analysis (Phase 1-2). The overlap strata are
   reconstructed per item exactly as in scripts/analyze_review_followup.py:
   an item's referenced parts are the `sample_\\d+` ids in its image paths;
   a manifest's referenced parts are its drawing_model / render_model
   values. Stratum = train_overlap if the item shares a part with the
   seed-0 training manifest, else val_overlap if it shares one with the
   validation manifest, else clean. (The overlap is shared referenced
   parts between this study's training pairs and the official evaluation
   items -- not a train/val split leak.) For Task 1 / Task 1-dim the
   label split (answer yes/no, and the official meta.tier easy_neg /
   hard_neg / positive groups) is now available per item, so this script
   reports negatives-only accuracy, easy_neg / hard_neg accuracy, and
   50:50 balanced accuracy ((sensitivity + specificity) / 2) per stratum.
   Task 2 has no positive/negative labels, so only accuracy is reported.

B) McNemar test (Phase 1-3, frozen pair). Item-level paired comparison of
   SigLIP 2 vs EmbeddingGemma 2 on all three tasks: discordant counts,
   exact two-sided McNemar p (binomial test on the discordant pairs), and
   a 95% Wald CI for the paired accuracy difference,
   diff +/- 1.959964 * sqrt(b + c - (b - c)^2 / n) / n.
   The partial-update vs frozen comparison stays pending until the
   partial update is regenerated; it is NOT estimated here.

Verification built in (fails loudly instead of writing results):
- prediction ID coverage equals the official item IDs (1,000 per task);
- per-cell accuracy recomputed from the predictions equals the saved
  metrics.json accuracy_all for all 6 cells;
- reconstructed stratum sizes equal the seed-0 stratum sizes in
  results/review_followup/overlap_strata.csv.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost.m7 import TASKS, correct, read_items, read_predictions

CONDITIONS = ('siglip2', 'embeddinggemma2')
STRATA = ('train_overlap', 'val_overlap', 'clean', 'all')
Z95 = 1.959964


def manifest_models(path):
    models = set()
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                models.add(d['drawing_model'])
                models.add(d['render_model'])
    return models


def item_refs(item):
    return set(re.findall(r'sample_\d+', ' '.join(item['images'])))


def stratum_of(refs, train_models, val_models):
    if refs & train_models:
        return 'train_overlap'
    if refs & val_models:
        return 'val_overlap'
    return 'clean'


def rate(c, n):
    return round(c / n, 6) if n else ''


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p-value: binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_diff_ci(b, c, n):
    diff = (b - c) / n
    var_num = (b + c) - (b - c) ** 2 / n
    se = math.sqrt(max(var_num, 0.0)) / n
    return diff, diff - Z95 * se, diff + Z95 * se


def load_strata_reference(path):
    """{(task, stratum_old): n} for seed 0 from the 2026-11-11 diagnostic."""
    ref = {}
    rename = {'train': 'train_overlap', 'val': 'val_overlap', 'clean': 'clean'}
    with path.open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['seed'] == '0' and row['stratum'] in rename:
                ref[(row['task'], rename[row['stratum']])] = int(row['n'])
    return ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regen', type=Path, default=Path('results/regen_frozen'))
    p.add_argument('--items-dir', type=Path, default=Path('data/official_items'))
    p.add_argument('--manifests', type=Path, default=Path('manifests'))
    p.add_argument('--strata-ref', type=Path,
                   default=Path('results/review_followup/overlap_strata.csv'))
    a = p.parse_args()

    items = {t: read_items(a.items_dir / f'{t}_items.json') for t in TASKS}
    train_models = manifest_models(a.manifests / 'train_pairs_20000.jsonl')
    val_models = manifest_models(a.manifests / 'val_pairs_2000.jsonl')
    print(f'MANIFESTS: train models={len(train_models)} val models={len(val_models)}')

    strata_ref = load_strata_reference(a.strata_ref)

    # Per-item stratum, shared across conditions (item-side property).
    item_stratum = {}
    for task in TASKS:
        counts = {}
        for it in items[task]:
            s = stratum_of(item_refs(it), train_models, val_models)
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
    for cond in CONDITIONS:
        for task in TASKS:
            rows = read_predictions(a.regen / cond / f'{task}_predictions.jsonl')
            ids = [r['id'] for r in rows]
            item_ids = [it['id'] for it in items[task]]
            if len(ids) != 1000 or set(ids) != set(item_ids):
                raise ValueError(f'{cond} {task}: prediction ID coverage mismatch')
            preds[cond, task] = {r['id']: r for r in rows}
            metrics = json.loads((a.regen / cond / f'{task}_metrics.json').read_text(encoding='utf8'))
            n_corr = sum(correct(it, preds[cond, task][it['id']], task) for it in items[task])
            if abs(n_corr / 1000 - metrics['accuracy_all']) > 1e-9:
                raise ValueError(f'{cond} {task}: recomputed {n_corr / 1000} != metrics {metrics["accuracy_all"]}')
            print(f'VERIFY {cond} {task}: accuracy {n_corr / 1000:.3f} == metrics.json')

    # ---- A) deconfounded strata
    decon_rows = []
    for task in TASKS:
        binary = task in ('task1', 'task1_dim')
        for cond in CONDITIONS:
            for stratum in STRATA:
                sel = [it for it in items[task]
                       if stratum == 'all' or item_stratum[task, it['id']] == stratum]
                ok = {it['id']: correct(it, preds[cond, task][it['id']], task) for it in sel}
                row = {'task': task, 'condition': cond, 'seed': 0, 'stratum': stratum,
                       'subset': 'all', 'n': len(sel), 'correct': sum(ok.values()),
                       'accuracy': rate(sum(ok.values()), len(sel)),
                       'n_pos': '', 'correct_pos': '', 'sensitivity': '',
                       'n_neg': '', 'correct_neg': '', 'specificity': '',
                       'balanced_accuracy': '', 'note': ''}
                if binary:
                    pos = [it for it in sel if it['answer'] == 'yes']
                    neg = [it for it in sel if it['answer'] == 'no']
                    cp, cn = sum(ok[it['id']] for it in pos), sum(ok[it['id']] for it in neg)
                    sens = cp / len(pos) if pos else None
                    spec = cn / len(neg) if neg else None
                    row.update({'n_pos': len(pos), 'correct_pos': cp, 'sensitivity': rate(cp, len(pos)),
                                'n_neg': len(neg), 'correct_neg': cn, 'specificity': rate(cn, len(neg)),
                                'balanced_accuracy': round((sens + spec) / 2, 6)
                                if sens is not None and spec is not None else ''})
                    if not pos:
                        row['note'] = ('stratum contains no positive items; sensitivity and '
                                       'balanced accuracy undefined, negatives-only comparison only')
                    decon_rows.append(row)
                    for subset, group in (('negatives_only', neg),
                                          ('easy_neg', [it for it in neg if it['meta']['tier'] == 'easy_neg']),
                                          ('hard_neg', [it for it in neg if it['meta']['tier'] == 'hard_neg'])):
                        c = sum(ok[it['id']] for it in group)
                        decon_rows.append({'task': task, 'condition': cond, 'seed': 0,
                                            'stratum': stratum, 'subset': subset,
                                            'n': len(group), 'correct': c, 'accuracy': rate(c, len(group)),
                                            'n_pos': '', 'correct_pos': '', 'sensitivity': '',
                                            'n_neg': '', 'correct_neg': '', 'specificity': '',
                                            'balanced_accuracy': '', 'note': ''})
                else:
                    row['note'] = 'task2 has no positive/negative labels; accuracy only'
                    decon_rows.append(row)
    decon_fields = ['task', 'condition', 'seed', 'stratum', 'subset', 'n', 'correct', 'accuracy',
                    'n_pos', 'correct_pos', 'sensitivity', 'n_neg', 'correct_neg', 'specificity',
                    'balanced_accuracy', 'note']
    with (a.regen / 'deconfounded.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=decon_fields)
        w.writeheader(); w.writerows(decon_rows)
    print(f'WROTE {a.regen / "deconfounded.csv"} ({len(decon_rows)} rows)')

    # ---- B) McNemar, SigLIP 2 vs EG2
    mc_rows = []
    for task in TASKS:
        both_c = both_w = s_only = e_only = 0
        for it in items[task]:
            cs = correct(it, preds['siglip2', task][it['id']], task)
            ce = correct(it, preds['embeddinggemma2', task][it['id']], task)
            if cs and ce:
                both_c += 1
            elif cs:
                s_only += 1
            elif ce:
                e_only += 1
            else:
                both_w += 1
        n = len(items[task])
        diff, lo, hi = paired_diff_ci(s_only, e_only, n)
        mc_rows.append({'task': task, 'seed': 0,
                        'comparison': 'siglip2 vs embeddinggemma2',
                        'n_items': n, 'both_correct': both_c, 'both_wrong': both_w,
                        'siglip2_only_correct': s_only, 'embeddinggemma2_only_correct': e_only,
                        'accuracy_siglip2': rate(both_c + s_only, n),
                        'accuracy_embeddinggemma2': rate(both_c + e_only, n),
                        'accuracy_difference_siglip2_minus_embeddinggemma2': round(diff, 6),
                        'ci95_low': round(lo, 6), 'ci95_high': round(hi, 6),
                        'mcnemar_exact_p': round(mcnemar_exact_p(s_only, e_only), 6),
                        'method': 'exact two-sided McNemar (binomial on discordant pairs); '
                                  'CI = Wald for paired difference'})
        print(f'MCNEMAR {task}: siglip_only={s_only} eg2_only={e_only} '
              f'diff={diff:+.3f} CI[{lo:+.3f},{hi:+.3f}] p={mc_rows[-1]["mcnemar_exact_p"]}')
    mc_fields = list(mc_rows[0])
    with (a.regen / 'mcnemar_frozen.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=mc_fields)
        w.writeheader(); w.writerows(mc_rows)
    print(f'WROTE {a.regen / "mcnemar_frozen.csv"} ({len(mc_rows)} rows)')
    print('DONE')


if __name__ == '__main__':
    main()
