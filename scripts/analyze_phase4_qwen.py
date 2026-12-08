#!/usr/bin/env python3
"""Phase 4-2 analysis: retrained Qwen FT letter generation vs P(Yes) controls
(CPU only).

Written 2026-12-08, after the Colab run of the Qwen FT retrain (seed 0,
LoRA seed 13, L4; same QLoRA conditions as M4) and the control ablations
restored item-level predictions under results/phase4_qwen/.

Checks (fails loudly instead of writing results):
- letter generation: per-task accuracy recomputed from the predictions
  equals the saved metrics.json (accuracy_all, accuracy_answered,
  answer_rate, n_answered, n_unparseable) for all three tasks;
- controls: for each condition (FT / ZS), task (task1 / task1_dim) and
  prompt variant (eval / train), accuracy at 0.5 and at the tuned
  threshold, and both confusion tables, recomputed from the P(Yes)
  predictions, equal the saved *_metrics.json; the tuned threshold
  itself is recomputed from the validation P(Yes) scores and must equal
  the saved threshold_val_tuned (and its validation accuracy);
- Task 2 pairwise: argmax accuracy recomputed from the P(Yes) lists
  equals the saved task2_pairwise_metrics.json accuracy_all, and the
  letter_shift_vs_argmax table is recomputed from the letter-generation
  predictions and the argmax predictions.

Outputs:
- results/phase4_qwen/shift_task2.csv: letter-shift table for the
  retrained FT Task 2 letter generation, with the M7 rows
  (results/review_followup/shift_task2.csv) copied as reference.

Note on the ZS letter_shift_vs_argmax: the control script compares the
letter-generation predictions file (the retrained FT predictions, the
only letter predictions produced in this run) against each condition's
own argmax predictions. The ZS row is therefore FT letters vs ZS
argmax, not a ZS letter-shift diagnostic; there are no ZS letter
predictions in this run.
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bluecad_cost.m7 import read_items, read_predictions
from bluecad_cost.scoring import score


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FOLLOWUP = _load_module('analyze_review_followup', ROOT / 'scripts' / 'analyze_review_followup.py')
CONTROLS = _load_module('eval_qwen_controls', ROOT / 'scripts' / 'eval_qwen_controls.py')

TASKS = ('task1', 'task1_dim', 'task2')
LETTER_KEYS = ('n_items', 'n_answered', 'answer_rate', 'accuracy_all',
               'accuracy_answered', 'macro_f1_answered', 'evaluated_ids', 'answered_ids')


def _read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_letter_gen(base, items):
    """Recompute letter-generation metrics from predictions; compare."""
    for task in TASKS:
        preds = read_predictions(base / 'qwen3vl8b_ft' / f'{task}_predictions.jsonl')
        saved = _read_json(base / 'qwen3vl8b_ft' / f'{task}_metrics.json')
        actual = score(items[task], preds, '2' if task == 'task2' else '1')
        for key in LETTER_KEYS:
            if actual[key] != saved[key]:
                raise ValueError(f'{task}: saved {key} mismatch: '
                                 f'recomputed={actual[key]} saved={saved[key]}')
        print(f"LETTER {task}: accuracy_all={actual['accuracy_all']:.3f} "
              f"answered={actual['accuracy_answered']:.3f} "
              f"answer_rate={actual['answer_rate']:.3f} "
              f"n_unparseable={saved['n_unparseable']} (verified)")


def verify_controls(base, items):
    """Recompute control accuracies, confusions and tuned thresholds."""
    for cond_dir in ('qwen3vl8b_ft_controls', 'qwen3vl8b_zs_controls'):
        cond = base / cond_dir
        for task in ('task1', 'task1_dim'):
            answers = {it['id']: 1 if it['answer'] == 'yes' else 0 for it in items[task]}
            for variant in ('eval', 'train'):
                saved = _read_json(cond / f'{task}_{variant}_metrics.json')
                rows = read_predictions(cond / f'{task}_{variant}_predictions.jsonl')
                scores = [r['p_yes'] for r in rows]
                labels = [answers[r['id']] for r in rows]
                for thr_key, acc_key, conf_key in (('pred_05', 'accuracy_all_p05', 'confusion_p05'),
                                                   ('pred_tuned', 'accuracy_all_tuned', 'confusion_tuned')):
                    acc = sum((r[thr_key] == 'yes') == bool(answers[r['id']]) for r in rows) / len(rows)
                    if abs(acc - saved[acc_key]) > 1e-9:
                        raise ValueError(f'{cond_dir} {task} {variant} {acc_key}: '
                                         f'recomputed={acc} saved={saved[acc_key]}')
                    conf = CONTROLS.confusion_from(scores, labels, 0.5 if thr_key == 'pred_05'
                                                   else saved['threshold_val_tuned'])
                    if conf != saved[conf_key]:
                        raise ValueError(f'{cond_dir} {task} {variant} {conf_key}: '
                                         f'recomputed={conf} saved={saved[conf_key]}')
                val_rows = read_predictions(cond / f'val_{variant}_p_yes.jsonl')
                thr, vacc = CONTROLS.tune_threshold([r['p_yes'] for r in val_rows],
                                                    [r['label'] for r in val_rows])
                if abs(thr - saved['threshold_val_tuned']) > 1e-9:
                    raise ValueError(f'{cond_dir} {task} {variant} threshold: '
                                     f'recomputed={thr} saved={saved["threshold_val_tuned"]}')
                if abs(vacc - saved['val_threshold_accuracy']) > 1e-9:
                    raise ValueError(f'{cond_dir} {task} {variant} val acc: '
                                     f'recomputed={vacc} saved={saved["val_threshold_accuracy"]}')
                print(f"CONTROL {cond_dir} {task} {variant}: p05={saved['accuracy_all_p05']:.3f} "
                      f"tuned={saved['accuracy_all_tuned']:.3f} thr={thr:.4f} (verified)")
        # Task 2 pairwise argmax + letter-shift table
        letter = {r['id']: r for r in read_predictions(base / 'qwen3vl8b_ft' / 'task2_predictions.jsonl')}
        saved = _read_json(cond / 'task2_pairwise_metrics.json')
        rows = read_predictions(cond / 'task2_pairwise_predictions.jsonl')
        answers = {it['id']: it['answer'] for it in items['task2']}
        correct = sum(CONTROLS.argmax_candidate(r['p_yes']) ==
                      'ABCD'.index(answers[r['id']]) for r in rows)
        acc = correct / len(rows)
        if abs(acc - saved['accuracy_all']) > 1e-9:
            raise ValueError(f'{cond_dir} task2 pairwise: recomputed={acc} saved={saved["accuracy_all"]}')
        table = CONTROLS.letter_shift_table(
            [letter[r['id']].get('pred') for r in rows],
            [r['pred'] for r in rows],
            [answers[r['id']] for r in rows])
        if table != saved['letter_shift_vs_argmax']:
            raise ValueError(f'{cond_dir} task2 letter_shift_vs_argmax: '
                             f'recomputed={table} saved={saved["letter_shift_vs_argmax"]}')
        print(f"CONTROL {cond_dir} task2 pairwise argmax={acc:.3f} "
              f"letter_shift={table} (verified)")


def cost_summary(base):
    """Sum the cost ledger by kind and overall."""
    totals = {}
    n_rows = 0
    for line in (base / 'costs.jsonl').read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        totals[row['kind']] = totals.get(row['kind'], 0.0) + row['gpu_hours']
        n_rows += 1
    total = sum(totals.values())
    for kind in sorted(totals):
        print(f"COST {kind}: {totals[kind]:.4f} GPU-h")
    print(f"COST total: {total:.4f} GPU-h over {n_rows} rows")
    return totals, total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT / 'results' / 'phase4_qwen')
    p.add_argument('--items-dir', type=Path, default=ROOT / 'data' / 'official_items')
    p.add_argument('--m7-shift', type=Path,
                   default=ROOT / 'results' / 'review_followup' / 'shift_task2.csv')
    a = p.parse_args()
    items = {t: read_items(a.items_dir / f'{t}_items.json') for t in TASKS}
    verify_letter_gen(a.base, items)
    verify_controls(a.base, items)
    totals, total = cost_summary(a.base)

    # Letter-shift table for the retrained FT Task 2 letter generation,
    # with the M7 rows as reference.
    preds = {r['id']: r for r in read_predictions(a.base / 'qwen3vl8b_ft' / 'task2_predictions.jsonl')}
    summary, _conf = FOLLOWUP.shift_analysis(items['task2'], preds)
    print(f"SHIFT retrained FT s0: exact={summary['accuracy_all']:.3f} "
          f"one_past={summary['one_past']} ({summary['one_past_share_all']:.3f}) "
          f"shifted_back={summary['shifted_back_accuracy_all']:.3f}")
    with a.m7_shift.open(encoding='utf8') as f:
        ref_rows = list(csv.DictReader(f))
    fieldnames = ['run', 'condition', 'seed'] + list(summary.keys())
    rows = [{'run': 'phase4_qwen_retrain', 'condition': 'qwen3vl8b_ft', 'seed': 0, **summary}]
    for r in ref_rows:
        rows.append({'run': 'm7', **{k: r[k] for k in fieldnames if k in r}})
    with (a.base / 'shift_task2.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"WROTE {a.base / 'shift_task2.csv'} ({len(rows)} rows)")


if __name__ == '__main__':
    main()
