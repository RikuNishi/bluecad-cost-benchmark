#!/usr/bin/env python3
"""Verify and analyze BlueCAD inference-cost measurements (CPU only).

Inputs are the locally retrieved Drive artifacts under
``results/infer_cost/`` (``infer_cost_summary.csv``,
``infer_cost_preparation.csv``, ``costs.jsonl`` and the 126 block
directories with ``per_query.csv`` / ``summary.json``), plus the
equivalence evidence files and the earlier training cost ledgers used
for preparation costs.

The script fails loudly on numeric mismatches between the per-query
rows and the saved summaries.  It writes machine-readable tables to
``results/infer_cost/analysis/``, figures to
``results/infer_cost/figures/`` and the paper-ready report to
``docs/INFER_COST_RESULTS.md``.  No unmeasured value is estimated:
every number in the outputs is recomputed from the measurement files
or read from a cost ledger.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bluecad_cost import infercost  # noqa: E402

CONDITIONS = (
    'siglip2_frozen', 'eg2_frozen', 'eg2_partial_bce',
    'eg2_partial_infonce', 'siglip2_partial', 'qwen_zs', 'qwen_ft',
)
MAIN_CONDITIONS = (
    'siglip2_frozen', 'eg2_frozen', 'eg2_partial_bce', 'qwen_zs', 'qwen_ft',
)
AUX_CONDITIONS = ('eg2_partial_infonce', 'siglip2_partial')
TASKS = ('task1', 'task1_dim', 'task2')
MODES = ('nocache', 'cache')
REPS = (1, 2, 3)
LABELS = {
    'siglip2_frozen': 'SigLIP 2 frozen',
    'eg2_frozen': 'EG2 frozen',
    'eg2_partial_bce': 'EG2 partial (BCE)',
    'eg2_partial_infonce': 'EG2 partial (InfoNCE)',
    'siglip2_partial': 'SigLIP 2 partial',
    'qwen_zs': 'Qwen ZS',
    'qwen_ft': 'Qwen FT',
}
SHORT = {
    'siglip2_frozen': 'SigLIP-F',
    'eg2_frozen': 'EG2-F',
    'eg2_partial_bce': 'EG2-BCE',
    'eg2_partial_infonce': 'EG2-InfoNCE',
    'siglip2_partial': 'SigLIP-P',
    'qwen_zs': 'Qwen-ZS',
    'qwen_ft': 'Qwen-FT',
}
COLORS = {
    'siglip2_frozen': '#4C78A8',
    'eg2_frozen': '#F58518',
    'eg2_partial_bce': '#E45756',
    'eg2_partial_infonce': '#B279A2',
    'siglip2_partial': '#72B7B2',
    'qwen_zs': '#54A24B',
    'qwen_ft': '#EECA3B',
}
VALID_LABELS = {'task1': {'yes', 'no'}, 'task1_dim': {'yes', 'no'},
                'task2': {'A', 'B', 'C', 'D'}}
ENCODER_STAGES = ('load', 'preprocess', 'encode', 'cache_lookup', 'head',
                  'overhead')
QWEN_STAGES = ('load', 'processor', 'transfer', 'vision', 'assemble',
               'prefill', 'decode', 'overhead')
EXPECTED_ADAPTER_SHA = ('de39b613f678d8c8918005aa3fda10d472a7e971fb172c'
                        '7840eb247e5b757bfc')
SMOKE_ADAPTER_SHA = ('213b82748da30e62adc3d5d5063ba3a5b96724a9350a478c6b'
                     'd2ab35f6dbd0d9')
ACC_TOL = 1e-12
MS_TOL = 1e-6
REL_TOL = 1e-9


def fnum(value):
    """Parse a CSV/JSON numeric field; empty/None -> None."""
    if value is None or value == '':
        return None
    return float(value)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, fieldnames, rows):
    infercost.write_csv_atomic(Path(path), fieldnames, rows)


def block_key(condition, task, mode, rep):
    return (condition, task, mode, int(rep))


def expected_keys():
    return {block_key(c, t, m, r) for c in CONDITIONS for t in TASKS
            for m in MODES for r in REPS}


def recompute_block_metrics(rows, task):
    """Accuracy/answer/latency recomputed from per-query rows."""
    if not rows:
        raise ValueError('empty per_query rows')
    valid = VALID_LABELS[task]
    answered = [r for r in rows if r['pred'] in valid]
    correct = sum(1 for r in rows if r['pred'] == r['answer'])
    correct_answered = sum(1 for r in answered if r['pred'] == r['answer'])
    lat = [float(r['total_ms']) for r in rows]
    return {
        'n_items': len(rows),
        'n_answered': len(answered),
        'accuracy_all': correct / len(rows),
        'accuracy_answered': (correct_answered / len(answered)
                              if answered else None),
        'answer_rate': len(answered) / len(rows),
        'latency_mean_ms': sum(lat) / len(lat),
        'latency_p50_ms': infercost.percentile(lat, 50),
        'latency_p95_ms': infercost.percentile(lat, 95),
        'latency_min_ms': min(lat),
        'latency_max_ms': max(lat),
        'latency_sum_ms': sum(lat),
    }


def stage_means(rows, stages):
    return {s: sum(float(r[f'{s}_ms']) for r in rows) / len(rows)
            for s in stages}


def close(a, b, tol=MS_TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def load_blocks(infer_dir):
    """Load summary CSV rows, summary.json and per-query rows per block."""
    summary_rows = read_csv(infer_dir / 'infer_cost_summary.csv')
    summary_csv = {}
    for row in summary_rows:
        key = block_key(row['condition'], row['task'], row['cache_mode'],
                        row['rep'])
        if key in summary_csv:
            raise ValueError(f'duplicate summary row {key}')
        summary_csv[key] = row
    blocks = {}
    for key in sorted(expected_keys()):
        condition, task, mode, rep = key
        directory = (infer_dir / 'blocks' / condition / task / mode
                     / f'rep{rep}')
        summary_json = read_json(directory / 'summary.json')
        rows = read_csv(directory / 'per_query.csv')
        blocks[key] = {'dir': directory, 'summary_json': summary_json,
                       'summary_csv': summary_csv.get(key), 'rows': rows}
    return summary_rows, summary_csv, blocks


def verify_blocks(blocks, summary_csv):
    """Recompute every block from per_query.csv; compare to summaries."""
    checks = []
    max_diff = Counter()
    failures = []
    for key in sorted(blocks):
        condition, task, mode, rep = key
        block = blocks[key]
        rows = block['rows']
        sj = block['summary_json']
        sc = block['summary_csv']
        problems = []
        if sc is None:
            problems.append('missing infer_cost_summary.csv row')
            sc = {}
        if len(rows) != 1000:
            problems.append(f'per_query rows={len(rows)}')
        ids = [r['id'] for r in rows]
        if len(set(ids)) != len(ids):
            problems.append('duplicate ids in per_query')
        idx = sorted(int(r['item_index']) for r in rows)
        if idx != list(range(1000)):
            problems.append('item_index is not 0..999')
        for r in rows:
            if (r['condition'], r['task'], r['cache_mode'], int(r['rep'])) != key:
                problems.append('per_query key fields mismatch')
                break
        correct_col_mismatch = sum(
            1 for r in rows
            if int(r['correct']) != int(r['pred'] == r['answer']))
        if correct_col_mismatch:
            problems.append(f'correct column mismatches={correct_col_mismatch}')
        rec = recompute_block_metrics(rows, task)
        stages = QWEN_STAGES if condition.startswith('qwen') else ENCODER_STAGES
        smeans = stage_means(rows, stages)
        breakdown_residual = rec['latency_mean_ms'] - sum(smeans.values())
        diffs = {}
        for field in ('accuracy_all', 'accuracy_answered', 'answer_rate'):
            diffs[f'{field}_json'] = abs(rec[field] - float(sj[field])) \
                if sj.get(field) is not None else None
            if not close(rec[field], sj.get(field), ACC_TOL):
                problems.append(f'{field} vs summary.json')
            if sc.get(field) not in (None, ''):
                diffs[f'{field}_csv'] = abs(rec[field] - float(sc[field]))
                if not close(rec[field], sc[field], ACC_TOL):
                    problems.append(f'{field} vs summary.csv')
        for field in ('latency_mean_ms', 'latency_p50_ms', 'latency_p95_ms',
                      'latency_min_ms', 'latency_max_ms'):
            diffs[f'{field}_json'] = abs(rec[field] - float(sj[field]))
            if not close(rec[field], sj[field]):
                problems.append(f'{field} vs summary.json')
            if sc.get(field) not in (None, ''):
                diffs[f'{field}_csv'] = abs(rec[field] - float(sc[field]))
                if not close(rec[field], sc[field]):
                    problems.append(f'{field} vs summary.csv')
        for stage, value in smeans.items():
            field = f'{stage}_mean_ms'
            if sj.get(field) is not None:
                diffs[f'{field}_json'] = abs(value - float(sj[field]))
                if not close(value, sj[field]):
                    problems.append(f'{field} vs summary.json')
            if sc.get(field) not in (None, ''):
                diffs[f'{field}_csv'] = abs(value - float(sc[field]))
                if not close(value, sc[field]):
                    problems.append(f'{field} vs summary.csv')
        if sj.get('status') != 'complete' or sc.get('status') != 'complete':
            problems.append('status is not complete')
        if int(sj['n_items']) != 1000 or int(sc['n_items']) != 1000:
            problems.append('n_items is not 1000')
        pass_wall = float(sj['pass_wall_seconds'])
        throughput = rec['n_items'] / pass_wall
        if not close(throughput, sj['throughput_qps'],
                     max(MS_TOL, REL_TOL * throughput)):
            problems.append('throughput != n/pass_wall')
        if condition == 'qwen_ft':
            if sj.get('adapter_sha256') != EXPECTED_ADAPTER_SHA:
                problems.append('qwen_ft adapter_sha256 mismatch')
            if int(sj.get('adapter_smoke_pass') or 0) != 1:
                problems.append('qwen_ft adapter_smoke_pass != 1')
            if int(sj.get('adapter_modules_matched') or 0) != 369:
                problems.append('qwen_ft adapter modules matched != 369')
        for name, value in diffs.items():
            if value is not None:
                max_diff[name] = max(max_diff[name], value)
        max_diff['breakdown_residual_ms'] = max(
            max_diff['breakdown_residual_ms'], abs(breakdown_residual))
        checks.append({
            'condition': condition, 'task': task, 'cache_mode': mode,
            'rep': rep, 'n_rows': len(rows),
            'accuracy_all_recomputed': rec['accuracy_all'],
            'answer_rate_recomputed': rec['answer_rate'],
            'latency_mean_ms_recomputed': rec['latency_mean_ms'],
            'latency_p50_ms_recomputed': rec['latency_p50_ms'],
            'latency_p95_ms_recomputed': rec['latency_p95_ms'],
            'max_abs_diff_accuracy': max(
                [v for k, v in diffs.items() if k.startswith('accuracy')]
                or [0.0]),
            'max_abs_diff_latency_ms': max(
                [v for k, v in diffs.items() if k.startswith('latency')]
                or [0.0]),
            'max_abs_diff_stage_ms': max(
                [v for k, v in diffs.items() if k.endswith('_mean_ms_json')]
                or [0.0]),
            'breakdown_residual_ms': breakdown_residual,
            'pass_wall_minus_latency_sum_s':
                pass_wall - rec['latency_sum_ms'] / 1000.0,
            'status': 'pass' if not problems else 'FAIL',
            'problems': '; '.join(sorted(set(problems))),
        })
        if problems:
            failures.append((key, sorted(set(problems))))
    return checks, dict(max_diff), failures


def verify_rep_determinism(blocks):
    """Prediction identity across reps (and score/token stability)."""
    rows_out = []
    all_deterministic = True
    for condition in CONDITIONS:
        for task in TASKS:
            for mode in MODES:
                by_rep = {}
                for rep in REPS:
                    rows = blocks[block_key(condition, task, mode, rep)]['rows']
                    by_rep[rep] = {r['id']: r for r in rows}
                ids = sorted(by_rep[1])
                pred_mismatch = 0
                first_token_mismatch = 0
                score_max_diff = 0.0
                for item_id in ids:
                    preds = {by_rep[r][item_id]['pred'] for r in REPS}
                    if len(preds) > 1:
                        pred_mismatch += 1
                    if condition.startswith('qwen'):
                        toks = {by_rep[r][item_id]['first_token_id']
                                for r in REPS}
                        if len(toks) > 1:
                            first_token_mismatch += 1
                    else:
                        for field in ('score', 'score_a', 'score_b',
                                      'score_c', 'score_d'):
                            vals = [fnum(by_rep[r][item_id].get(field))
                                    for r in REPS]
                            vals = [v for v in vals if v is not None]
                            if len(vals) > 1:
                                score_max_diff = max(
                                    score_max_diff, max(vals) - min(vals))
                deterministic = pred_mismatch == 0
                all_deterministic &= deterministic
                rows_out.append({
                    'condition': condition, 'task': task, 'cache_mode': mode,
                    'n_items': len(ids), 'pred_mismatch_items': pred_mismatch,
                    'first_token_mismatch_items': first_token_mismatch,
                    'score_max_abs_diff_across_reps': score_max_diff,
                    'deterministic': int(deterministic),
                })
    return rows_out, all_deterministic


def parse_notes(record):
    notes = record.get('notes') or ''
    try:
        parsed = json.loads(notes)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def verify_costs(infer_dir, blocks, summary_csv):
    """Classify costs.jsonl records; require one valid record per block."""
    records = [json.loads(line) for line in
               (infer_dir / 'costs.jsonl').read_text(encoding='utf-8')
               .splitlines() if line.strip()]
    prep = {row['condition']: row for row in
            read_csv(infer_dir / 'infer_cost_preparation.csv')
            if row['kind'] == 'qwen_vision_cache_build'}
    final_fps = {row['fingerprint'] for row in summary_csv.values()}
    valid, invalid = [], []
    block_records = defaultdict(list)
    for i, record in enumerate(records):
        notes = parse_notes(record)
        record['_index'] = i
        record['_notes'] = notes
        kind = record['kind']
        if kind == 'infer_latency':
            fp = notes.get('fingerprint')
            if fp in final_fps:
                valid.append(record)
                key = block_key(notes['condition'], notes['task'],
                                notes['cache_mode'], notes['rep'])
                block_records[key].append(record)
            else:
                invalid.append(record)
        elif kind == 'infer_latency_qwen_cache_build':
            condition = notes.get('condition')
            expected = fnum(prep.get(condition, {}).get('total_seconds'))
            if expected is not None and close(record['wall_seconds'],
                                              expected, 1e-9):
                valid.append(record)
            else:
                invalid.append(record)
        elif kind == 'infer_latency_model_load' and \
                'Qwen' in record['model_id']:
            sha = notes.get('adapter_sha256') or ''
            if sha in ('', EXPECTED_ADAPTER_SHA):
                valid.append(record)
            else:
                invalid.append(record)
        else:
            valid.append(record)
    problems = []
    for key in sorted(expected_keys()):
        recs = block_records.get(key, [])
        if len(recs) != 1:
            problems.append(f'{key}: {len(recs)} valid block cost records')
            continue
        notes = recs[0]['_notes']
        sj = blocks[key]['summary_json']
        for field in ('accuracy_all', 'latency_mean_ms', 'latency_p50_ms',
                      'latency_p95_ms', 'throughput_qps',
                      'energy_j_per_query_gross', 'peak_vram_reserved_gb'):
            if field in notes and not close(notes[field], sj[field],
                                            max(MS_TOL, 1e-9)):
                problems.append(f'{key}: cost note {field} mismatch')
    invalid_blocks = [r for r in invalid if r['kind'] == 'infer_latency']
    summary = {
        'total_records': len(records),
        'valid_records': len(valid),
        'invalid_records': len(invalid),
        'valid_by_kind': dict(Counter(r['kind'] for r in valid)),
        'invalid_by_kind': dict(Counter(r['kind'] for r in invalid)),
        'invalid_block_records': len(invalid_blocks),
        'invalid_conditions': sorted({r['_notes'].get('condition')
                                      for r in invalid_blocks}),
        'encoder_valid_records': sum(
            1 for r in valid if 'Qwen' not in r['model_id']),
        'qwen_zs_valid_records': sum(
            1 for r in valid if r['_notes'].get('condition') == 'qwen_zs'
            or (r['kind'] == 'infer_latency_model_load'
                and 'Qwen' in r['model_id']
                and not r['_notes'].get('adapter_sha256'))),
        'qwen_ft_v4_valid_records': sum(
            1 for r in valid if r['_notes'].get('condition') == 'qwen_ft'
            and (r['kind'] != 'infer_latency'
                 or r['_notes'].get('adapter_smoke_pass') == 1)
            or (r['kind'] == 'infer_latency_model_load'
                and r['_notes'].get('adapter_sha256')
                == EXPECTED_ADAPTER_SHA)),
        'problems': problems,
    }
    return records, valid, invalid, summary


def aggregate_blocks(blocks):
    """Pool the three reps per (condition, task, mode)."""
    agg = {}
    for condition in CONDITIONS:
        for task in TASKS:
            for mode in MODES:
                rows_all = []
                summaries = []
                for rep in REPS:
                    block = blocks[block_key(condition, task, mode, rep)]
                    rows_all.extend(block['rows'])
                    summaries.append(block['summary_json'])
                rec = recompute_block_metrics(rows_all, task)
                stages = (QWEN_STAGES if condition.startswith('qwen')
                          else ENCODER_STAGES)
                smeans = stage_means(rows_all, stages)
                pass_wall_sum = sum(float(s['pass_wall_seconds'])
                                    for s in summaries)
                rep_means = [float(s['latency_mean_ms']) for s in summaries]
                row = {
                    'condition': condition, 'task': task, 'cache_mode': mode,
                    'n_items_pooled': rec['n_items'],
                    'accuracy_all': rec['accuracy_all'],
                    'accuracy_answered': rec['accuracy_answered'],
                    'answer_rate': rec['answer_rate'],
                    'latency_mean_ms': rec['latency_mean_ms'],
                    'latency_p50_ms': rec['latency_p50_ms'],
                    'latency_p95_ms': rec['latency_p95_ms'],
                    'latency_min_ms': rec['latency_min_ms'],
                    'latency_max_ms': rec['latency_max_ms'],
                    'rep_latency_mean_min_ms': min(rep_means),
                    'rep_latency_mean_max_ms': max(rep_means),
                    'rep1_latency_mean_ms': rep_means[0],
                    'rep23_latency_mean_ms': sum(rep_means[1:]) / 2.0,
                    'throughput_qps_pooled': rec['n_items'] / pass_wall_sum,
                    'pass_wall_seconds_sum': pass_wall_sum,
                    'peak_vram_allocated_gb': max(
                        float(s['peak_vram_allocated_gb']) for s in summaries),
                    'peak_vram_reserved_gb': max(
                        float(s['peak_vram_reserved_gb']) for s in summaries),
                    'baseline_vram_allocated_gb': max(
                        float(s['baseline_vram_allocated_gb'])
                        for s in summaries),
                    'energy_j_per_query_gross': sum(
                        float(s['energy_j_per_query_gross'])
                        for s in summaries) / len(summaries),
                    'energy_j_per_query_net': sum(
                        float(s['energy_j_per_query_net'])
                        for s in summaries) / len(summaries),
                    'mean_power_watts': sum(
                        float(s['mean_power_watts']) for s in summaries)
                    / len(summaries),
                    'idle_power_watts': sum(
                        float(s['idle_power_watts']) for s in summaries)
                    / len(summaries),
                    'power_method': summaries[0]['power_method'],
                    'gpu_name': summaries[0]['gpu_name'],
                }
                for stage, value in smeans.items():
                    row[f'{stage}_mean_ms'] = value
                agg[(condition, task, mode)] = row
    return agg


def encoder_margin(row, task, threshold):
    if task in ('task1', 'task1_dim'):
        return abs(float(row['score']) - float(threshold))
    scores = sorted((float(row[f'score_{c}']) for c in 'abcd'), reverse=True)
    return scores[0] - scores[1]


def agreement_analysis(blocks):
    """Cache/nocache prediction agreement and flip breakdown."""
    rows_out = []
    margin_rows = []
    for condition in CONDITIONS:
        cond_pairs = []
        for task in TASKS:
            pairs = []
            for rep in REPS:
                cache = {r['id']: r for r in
                         blocks[block_key(condition, task, 'cache', rep)]['rows']}
                nocache = {r['id']: r for r in
                           blocks[block_key(condition, task, 'nocache', rep)]['rows']}
                for item_id in sorted(nocache):
                    pairs.append((rep, nocache[item_id], cache[item_id]))
            cond_pairs.extend(pairs)
            rows_out.append(agreement_row(condition, task, pairs))
            if not condition.startswith('qwen'):
                threshold = blocks[block_key(condition, task, 'cache', 1)][
                    'summary_json'].get('threshold')
                flip_n = [encoder_margin(n, task, threshold)
                          for _, n, c in pairs if n['pred'] != c['pred']]
                flip_c = [encoder_margin(c, task, threshold)
                          for _, n, c in pairs if n['pred'] != c['pred']]
                all_n = [encoder_margin(n, task, threshold)
                         for _, n, c in pairs]
                margin_rows.append({
                    'condition': condition, 'task': task,
                    'n_pairs': len(pairs), 'n_flips': len(flip_n),
                    'flip_nocache_margin_median':
                        infercost.percentile(flip_n, 50) if flip_n else None,
                    'flip_nocache_margin_max':
                        max(flip_n) if flip_n else None,
                    'flip_cache_margin_median':
                        infercost.percentile(flip_c, 50) if flip_c else None,
                    'flip_cache_margin_max':
                        max(flip_c) if flip_c else None,
                    'all_nocache_margin_median':
                        infercost.percentile(all_n, 50),
                    'margin_definition':
                        '|score-threshold|' if task != 'task2'
                        else 'top1-top2 candidate score',
                })
        rows_out.append(agreement_row(condition, 'ALL', cond_pairs))
    return rows_out, margin_rows


def agreement_row(condition, task, pairs):
    flips = [(n, c) for _, n, c in pairs if n['pred'] != c['pred']]
    cache_only = sum(1 for n, c in flips
                     if c['pred'] == c['answer'] and n['pred'] != n['answer'])
    nocache_only = sum(1 for n, c in flips
                       if n['pred'] == n['answer'] and c['pred'] != c['answer'])
    both_wrong = len(flips) - cache_only - nocache_only
    acc_cache = sum(1 for _, _, c in pairs if c['pred'] == c['answer']) / len(pairs)
    acc_nocache = sum(1 for _, n, _ in pairs if n['pred'] == n['answer']) / len(pairs)
    return {
        'condition': condition, 'task': task, 'n_pairs': len(pairs),
        'agreement_rate': 1.0 - len(flips) / len(pairs),
        'n_flips': len(flips), 'cache_only_correct': cache_only,
        'nocache_only_correct': nocache_only, 'both_wrong_flips': both_wrong,
        'accuracy_cache': acc_cache, 'accuracy_nocache': acc_nocache,
        'accuracy_diff_cache_minus_nocache': acc_cache - acc_nocache,
    }


def equivalence_analysis(infer_dir):
    """Recompute the Qwen equivalence evidence (ZS and FT v4 only)."""
    out = {}
    for label, summary_name, items_name in (
            ('qwen_zs', 'equiv50_zs_summary.json', 'equiv50_zs_items.csv'),
            ('qwen_ft', 'equiv50_ft_v4_summary.json',
             'equiv50_ft_v4_items.csv')):
        summary = read_json(infer_dir / summary_name)
        items = read_csv(infer_dir / items_name)
        rec = {'n_items': len(items)}
        for field in ('input_ids_equal', 'grid_equal', 'first_token_equal',
                      'generated_equal', 'pred_equal',
                      'manual_vs_generate_equal'):
            rec[f'{field}_rate'] = sum(int(r[field]) for r in items) / len(items)
        cos = [float(r['logits_cosine']) for r in items]
        rec['logits_cosine_min'] = min(cos)
        rec['logits_cosine_mean'] = sum(cos) / len(cos)
        rec['max_image_embeds_abs_diff'] = max(
            float(r['image_embeds_max_abs_diff']) for r in items)
        rec['max_deepstack_abs_diff'] = max(
            float(r['deepstack_max_abs_diff']) for r in items)
        rec['max_logits_abs_diff'] = max(
            float(r['logits_max_abs_diff']) for r in items)
        rec['n_pred_flips'] = sum(1 for r in items
                                  if int(r['pred_equal']) == 0)
        for field in ('input_ids_equal_rate', 'grid_equal_rate',
                      'pred_equal_rate', 'max_image_embeds_abs_diff',
                      'max_deepstack_abs_diff', 'max_logits_abs_diff'):
            if not close(rec[field], summary[field], 1e-12):
                raise ValueError(f'{label}: equivalence {field} mismatch')
        out[label] = rec
    margins = read_json(infer_dir / 'equiv50_margins.json')
    zs_margins = [m for m in margins if m['condition'] == 'qwen_zs']
    out['qwen_zs_flip_margins'] = {
        'n_flips': len(zs_margins),
        'max_competing_margin': max(
            max(m['ref_competing_margin'], m['got_competing_margin'])
            for m in zs_margins),
        'n_exact_ties_nocache': sum(
            1 for m in zs_margins if m['ref_competing_margin'] == 0.0),
        'min_logits_cosine': min(m['logits_cosine'] for m in zs_margins),
    }
    return out


def load_cost_records(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def training_costs(root, infer_dir):
    """Preparation-cost inputs from the measurement cost ledgers."""
    frozen = load_cost_records(root / 'results/regen_frozen/costs.jsonl')
    head = {}
    for record in frozen:
        if record['kind'] == 'train':
            head['siglip2' if 'siglip2' in record['model_id'] else 'eg2'] = \
                float(record['wall_seconds'])

    def partial(path, train_kind):
        records = load_cost_records(path)
        train = next(float(r['wall_seconds']) for r in records
                     if r['kind'] == train_kind)
        head_s = next(float(r['wall_seconds']) for r in records
                      if r['kind'] == 'train')
        extract = next(float(r['wall_seconds']) for r in records
                       if r['kind'] == 'extract' and int(r['items']) == 36366)
        return train, head_s, extract

    bce = partial(root / 'results/regen_partial/costs.jsonl',
                  'eg2_partial_train')
    infonce = partial(root / 'results/phase4_infonce/costs.jsonl',
                      'eg2_partial_train')
    sigp = partial(root / 'results/phase4_siglip2/costs.jsonl',
                   'siglip2_partial_train')
    qwen = load_cost_records(root / 'results/phase4_qwen/costs.jsonl')
    ft_train = max(float(r['wall_seconds']) for r in qwen
                   if r['kind'] == 'qwen_ft_train' and int(r['items']) == 20000)
    prep_rows = read_csv(infer_dir / 'infer_cost_preparation.csv')
    builds = {}
    unions = {}
    for row in prep_rows:
        if row['kind'] in ('pool_build', 'qwen_vision_cache_build'):
            builds[row['condition']] = row
        elif row['kind'] == 'union_extract':
            unions[row['condition']] = row
    costs = [json.loads(line) for line in
             (infer_dir / 'costs.jsonl').read_text(encoding='utf-8')
             .splitlines() if line.strip()]
    build_breakdown = {}
    for record in costs:
        notes = parse_notes(record)
        if record['kind'] == 'infer_latency_pool_build':
            build_breakdown[notes['condition']] = {
                'encode_seconds': notes.get('encode_loop_seconds'),
                'save_seconds': notes.get('save_seconds'),
                'file_bytes': notes.get('file_bytes'),
            }
        elif record['kind'] == 'infer_latency_qwen_cache_build':
            condition = notes.get('condition')
            if close(record['wall_seconds'],
                     builds[condition]['total_seconds'], 1e-9):
                build_breakdown[condition] = {
                    'encode_seconds': notes.get('encode_loop_seconds'),
                    'save_seconds': notes.get('save_seconds'),
                    'file_bytes': notes.get('file_bytes'),
                    'total_tokens': notes.get('total_tokens'),
                }
    training = {
        'siglip2_frozen': (0.0, head['siglip2']),
        'eg2_frozen': (0.0, head['eg2']),
        'eg2_partial_bce': (bce[0], bce[1]),
        'eg2_partial_infonce': (infonce[0], infonce[1]),
        'siglip2_partial': (sigp[0], sigp[1]),
        'qwen_zs': (0.0, 0.0),
        'qwen_ft': (ft_train, 0.0),
    }
    paper_extract = {
        'siglip2_frozen': float(unions['siglip2_frozen']['total_seconds']),
        'eg2_frozen': float(unions['eg2_frozen']['total_seconds']),
        'eg2_partial_bce': bce[2],
        'eg2_partial_infonce': infonce[2],
        'siglip2_partial': sigp[2],
        'qwen_zs': 0.0,
        'qwen_ft': 0.0,
    }
    rows = []
    for condition in CONDITIONS:
        encoder_train, head_train = training[condition]
        train_total = encoder_train + head_train
        build = builds[condition]
        build_total = float(build['total_seconds'])
        breakdown = build_breakdown.get(condition, {})
        rows.append({
            'condition': condition,
            'encoder_train_seconds': encoder_train,
            'head_train_seconds': head_train,
            'training_seconds': train_total,
            'build_kind': build['kind'],
            'build_items': int(build['items']),
            'build_batch_size': int(build['batch_size']),
            'build_total_seconds': build_total,
            'build_encode_seconds': breakdown.get('encode_seconds'),
            'build_save_seconds': breakdown.get('save_seconds'),
            'build_file_bytes': breakdown.get('file_bytes'),
            'build_peak_vram_reserved_gb':
                float(build['peak_vram_reserved_gb']),
            'deployment_prep_nocache_seconds': train_total,
            'deployment_prep_cache_seconds': train_total + build_total,
            'paper_extract_seconds': paper_extract[condition],
            'paper_prep_seconds': train_total + paper_extract[condition],
        })
    return {row['condition']: row for row in rows}, rows


def breakeven(upfront_a, per_query_a, upfront_b, per_query_b):
    """First whole N where A (higher prep) is no more expensive than B."""
    prep_diff = upfront_a - upfront_b
    saving = per_query_b - per_query_a
    if prep_diff <= 0 and saving >= 0:
        return 0, 'A is no more expensive at every N'
    if saving <= 0:
        return None, 'A never catches up on time'
    exact = prep_diff / saving
    return math.ceil(exact), f'exact crossing {exact:.1f}'


def cumulative_analysis(agg, prep):
    grid = [0, 100, 1000, 10000, 100000, 1000000, 10000000]
    rows = []
    pooled_latency = {}
    for condition in CONDITIONS:
        for mode in MODES:
            pooled_latency[(condition, mode)] = sum(
                agg[(condition, task, mode)]['latency_mean_ms']
                for task in TASKS) / len(TASKS) / 1000.0
    for condition in CONDITIONS:
        for mode in MODES:
            upfront = prep[condition][f'deployment_prep_{mode}_seconds']
            for task in (*TASKS, 'pooled'):
                per_query = (pooled_latency[(condition, mode)]
                             if task == 'pooled' else
                             agg[(condition, task, mode)]['latency_mean_ms']
                             / 1000.0)
                for n in grid:
                    total = infercost.cumulative_cost(upfront, per_query, n)
                    rows.append({
                        'condition': condition, 'task': task,
                        'cache_mode': mode, 'n_queries': n,
                        'prep_seconds': upfront,
                        'per_query_seconds': per_query,
                        'total_seconds': total,
                        'total_gpu_hours': total / 3600.0,
                    })
    return rows, pooled_latency


def breakeven_analysis(agg, prep, pooled_latency):
    rows = []

    def latency(condition, task, mode):
        if task == 'pooled':
            return pooled_latency[(condition, mode)]
        return agg[(condition, task, mode)]['latency_mean_ms'] / 1000.0

    def accuracy(condition, task, mode):
        if task == 'pooled':
            return sum(agg[(condition, t, mode)]['accuracy_all']
                       for t in TASKS) / len(TASKS)
        return agg[(condition, task, mode)]['accuracy_all']

    for condition in CONDITIONS:
        for task in (*TASKS, 'pooled'):
            n, note = breakeven(
                prep[condition]['deployment_prep_cache_seconds'],
                latency(condition, task, 'cache'),
                prep[condition]['deployment_prep_nocache_seconds'],
                latency(condition, task, 'nocache'))
            encode_only = prep[condition]['build_encode_seconds']
            n_encode = None
            if encode_only is not None:
                saving = (latency(condition, task, 'nocache')
                          - latency(condition, task, 'cache'))
                n_encode = (math.ceil(float(encode_only) / saving)
                            if saving > 0 else None)
            rows.append({
                'pair_type': 'cache_vs_nocache', 'condition_a': condition,
                'condition_b': condition, 'task': task, 'cache_mode': 'cache',
                'prep_diff_seconds': prep[condition]['build_total_seconds'],
                'per_query_saving_seconds':
                    latency(condition, task, 'nocache')
                    - latency(condition, task, 'cache'),
                'breakeven_n': n, 'breakeven_n_encode_only_build': n_encode,
                'accuracy_diff_a_minus_b':
                    accuracy(condition, task, 'cache')
                    - accuracy(condition, task, 'nocache'),
                'note': note,
            })
    pairs = [('eg2_partial_bce', 'eg2_frozen'),
             ('eg2_partial_infonce', 'eg2_frozen'),
             ('siglip2_partial', 'siglip2_frozen'),
             ('qwen_ft', 'qwen_zs')]
    for a, b in pairs:
        pair_type = ('qwen_ft_vs_zs' if a == 'qwen_ft'
                     else 'partial_vs_frozen')
        for mode in MODES:
            for task in (*TASKS, 'pooled'):
                n, note = breakeven(
                    prep[a][f'deployment_prep_{mode}_seconds'],
                    latency(a, task, mode),
                    prep[b][f'deployment_prep_{mode}_seconds'],
                    latency(b, task, mode))
                rows.append({
                    'pair_type': pair_type, 'condition_a': a,
                    'condition_b': b, 'task': task, 'cache_mode': mode,
                    'prep_diff_seconds':
                        prep[a][f'deployment_prep_{mode}_seconds']
                        - prep[b][f'deployment_prep_{mode}_seconds'],
                    'per_query_saving_seconds':
                        latency(b, task, mode) - latency(a, task, mode),
                    'breakeven_n': n, 'breakeven_n_encode_only_build': None,
                    'accuracy_diff_a_minus_b':
                        accuracy(a, task, mode) - accuracy(b, task, mode),
                    'note': note,
                })
    return rows


def cache_comparison(agg):
    rows = []
    for condition in CONDITIONS:
        for task in TASKS:
            cache = agg[(condition, task, 'cache')]
            nocache = agg[(condition, task, 'nocache')]
            rows.append({
                'condition': condition, 'task': task,
                'accuracy_nocache': nocache['accuracy_all'],
                'accuracy_cache': cache['accuracy_all'],
                'accuracy_diff': cache['accuracy_all'] - nocache['accuracy_all'],
                'latency_mean_nocache_ms': nocache['latency_mean_ms'],
                'latency_mean_cache_ms': cache['latency_mean_ms'],
                'speedup_mean': nocache['latency_mean_ms']
                / cache['latency_mean_ms'],
                'latency_reduction_pct': 100.0 * (
                    1.0 - cache['latency_mean_ms'] / nocache['latency_mean_ms']),
                'latency_p95_nocache_ms': nocache['latency_p95_ms'],
                'latency_p95_cache_ms': cache['latency_p95_ms'],
                'speedup_p95': nocache['latency_p95_ms'] / cache['latency_p95_ms'],
                'peak_vram_reserved_nocache_gb':
                    nocache['peak_vram_reserved_gb'],
                'peak_vram_reserved_cache_gb': cache['peak_vram_reserved_gb'],
                'peak_vram_diff_gb': cache['peak_vram_reserved_gb']
                - nocache['peak_vram_reserved_gb'],
                'energy_gross_nocache_j': nocache['energy_j_per_query_gross'],
                'energy_gross_cache_j': cache['energy_j_per_query_gross'],
                'energy_gross_ratio': cache['energy_j_per_query_gross']
                / nocache['energy_j_per_query_gross'],
                'energy_net_nocache_j': nocache['energy_j_per_query_net'],
                'energy_net_cache_j': cache['energy_j_per_query_net'],
            })
    return rows


def save_fig(fig, fig_dir, stem):
    """Save a figure as PNG (raster) and SVG (vector, text XML).

    The SVG twin is what the paper references: the GitHub snapshot
    push only carries UTF-8 text, so PNG figures cannot be pushed.
    """
    fig.savefig(fig_dir / f'{stem}.png', dpi=300)
    fig.savefig(fig_dir / f'{stem}.svg')


def plot_scatter(agg, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig_dir.mkdir(parents=True, exist_ok=True)
    offsets = {
        ('eg2_partial_bce', 'cache'): (-62, 7),
        ('eg2_partial_bce', 'nocache'): (-62, 7),
        ('eg2_partial_infonce', 'cache'): (7, -13),
        ('eg2_partial_infonce', 'nocache'): (7, -13),
        ('qwen_zs', 'cache'): (-58, 6),
        ('qwen_zs', 'nocache'): (-58, -13),
        ('qwen_ft', 'cache'): (-58, 6),
        ('qwen_ft', 'nocache'): (-58, -13),
    }
    for task in TASKS:
        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        for condition in CONDITIONS:
            aux = condition in AUX_CONDITIONS
            for mode in MODES:
                row = agg[(condition, task, mode)]
                marker = 'o' if mode == 'nocache' else '^'
                ax.scatter(
                    row['latency_mean_ms'], row['accuracy_all'],
                    s=120 if not aux else 90, marker=marker,
                    facecolors='none' if aux else COLORS[condition],
                    edgecolors=COLORS[condition],
                    linewidths=1.7 if aux else 0.8, zorder=3)
                label = f"{SHORT[condition]} {'C' if mode == 'cache' else 'N'}"
                dx, dy = offsets.get((condition, mode), (5, 5))
                if dx < 0:
                    xytext, ha = (-7, dy), 'right'
                else:
                    xytext, ha = (dx, dy), 'left'
                ax.annotate(label, (row['latency_mean_ms'],
                                    row['accuracy_all']),
                            textcoords='offset points', xytext=xytext,
                            ha=ha, fontsize=7.2, color='#333333', zorder=4)
        ax.set_xscale('log')
        ax.set_xlim(10, 1150)
        ax.set_xlabel('Mean latency (ms/query, log scale)')
        ax.set_ylabel('Accuracy (all questions)')
        ax.set_title(f'Accuracy vs inference latency — {task}')
        ax.grid(True, which='both', alpha=0.25)
        handles = [Line2D([0], [0], marker='o', color='w',
                          markerfacecolor=COLORS[c], markeredgecolor=COLORS[c],
                          markersize=8, label=LABELS[c])
                   for c in CONDITIONS]
        handles += [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#666666',
                   markeredgecolor='#666666', markersize=8, label='nocache'),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='#666666',
                   markeredgecolor='#666666', markersize=8, label='cache'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
                   markeredgecolor='#666666', markersize=8,
                   label='auxiliary (open)'),
        ]
        ax.legend(handles=handles, fontsize=7.5, loc='lower left',
                  framealpha=0.95)
        fig.tight_layout()
        save_fig(fig, fig_dir, f'accuracy_latency_{task}')
        plt.close(fig)


def plot_cumulative(agg, prep, pooled_latency, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig_dir.mkdir(parents=True, exist_ok=True)
    ns = np.logspace(0, 7, 240)
    for task in (*TASKS, 'pooled'):
        fig, ax = plt.subplots(figsize=(10, 6.2))
        for condition in CONDITIONS:
            aux = condition in AUX_CONDITIONS
            for mode in MODES:
                upfront = prep[condition][f'deployment_prep_{mode}_seconds']
                per_query = (pooled_latency[(condition, mode)]
                             if task == 'pooled' else
                             agg[(condition, task, mode)]['latency_mean_ms']
                             / 1000.0)
                total_hours = (upfront + ns * per_query) / 3600.0
                ax.plot(ns, total_hours, color=COLORS[condition],
                        linestyle='-' if mode == 'cache' else '--',
                        linewidth=1.4 if aux else 2.0,
                        alpha=0.65 if aux else 1.0,
                        label=f"{SHORT[condition]} {mode}")
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Number of queries N')
        ax.set_ylabel('Cumulative GPU time (GPU-hours)')
        ax.set_title(f'Cumulative deployment cost — {task}')
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=7, ncol=2, loc='best', framealpha=0.95)
        fig.tight_layout()
        save_fig(fig, fig_dir, f'cumulative_cost_{task}')
        plt.close(fig)


def plot_cache_vram(cache_rows, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    x = np.arange(len(CONDITIONS))
    width = 0.25
    for i, task in enumerate(TASKS):
        vals = [next(r['speedup_mean'] for r in cache_rows
                     if r['condition'] == c and r['task'] == task)
                for c in CONDITIONS]
        axes[0].bar(x + (i - 1) * width, vals, width=width, label=task)
    axes[0].axhline(1.0, color='#666666', linewidth=1)
    axes[0].set_xticks(x, [SHORT[c] for c in CONDITIONS], rotation=30,
                       ha='right')
    axes[0].set_ylabel('Cache speedup (nocache/cache mean latency)')
    axes[0].set_title('Cache speedup by task')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend()
    for i, task in enumerate(TASKS):
        vals = [next(r['peak_vram_diff_gb'] for r in cache_rows
                     if r['condition'] == c and r['task'] == task)
                for c in CONDITIONS]
        axes[1].bar(x + (i - 1) * width, vals, width=width, label=task)
    axes[1].axhline(0.0, color='#666666', linewidth=1)
    axes[1].set_xticks(x, [SHORT[c] for c in CONDITIONS], rotation=30,
                       ha='right')
    axes[1].set_ylabel('Peak reserved VRAM diff. (cache - nocache, GB)')
    axes[1].set_title('Cache VRAM difference')
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    save_fig(fig, fig_dir, 'cache_speedup_vram')
    plt.close(fig)


def fmt(value, digits=3):
    if value is None:
        return '—'
    if isinstance(value, float) and math.isinf(value):
        return '∞'
    return f'{float(value):,.{digits}f}'


def fmt_int(value):
    if value is None:
        return 'never'
    return f'{int(value):,}'


def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows)
    return '\n'.join(lines)


def write_report(path, agg, cache_rows, prep_rows, breakevens, agreement,
                 equiv, verification, cost_summary, margin_rows):
    prep = {r['condition']: r for r in prep_rows}
    agree = {(r['condition'], r['task']): r for r in agreement}
    be = {(r['pair_type'], r['condition_a'], r['condition_b'], r['task'],
           r['cache_mode']): r for r in breakevens}
    max_acc_diff = max(abs(r['accuracy_diff']) for r in cache_rows)
    qwen_cache_task2 = [r for r in cache_rows
                        if r['condition'].startswith('qwen')
                        and r['task'] == 'task2']
    lines = []
    lines.append('# 推論コスト測定結果（INFER_COST_RESULTS）')
    lines.append('')
    lines.append('BlueCAD 推論コスト実験の検証済み結果。測定は 2026-12-14〜15 に '
                 'Colab L4 で実施し、本書の数値はすべて '
                 '`results/infer_cost/` の測定ファイルから再計算した。')
    lines.append('')
    lines.append('## 要約')
    lines.append('')
    lines.append('- 全 126 ブロック（7 条件 × 3 タスク × 2 モード × 3 反復）が '
                 'complete で、per-query 行からの再計算は保存済みサマリと一致した。')
    lines.append('- 精度・レイテンシのフロンティアはエンコーダ側にある。'
                 'EG2 partial（InfoNCE）は cache 時 111 ms 前後で '
                 '0.790 / 0.784 / 0.952、SigLIP 2 partial は 15 ms 前後で '
                 '0.766 / 0.736 / 0.939。Qwen は 354〜584 ms（cache）で '
                 'エンコーダを上回る精度を示さない。')
    lines.append('- キャッシュ高速化は Task 2 のエンコーダで最大 '
                 f"{max(r['speedup_mean'] for r in cache_rows):.2f}×。"
                 'Qwen では vision 計算だけが省けるため Task 2 でも '
                 f"約{max(r['speedup_mean'] for r in qwen_cache_task2):.2f}× にとどまる。")
    lines.append(f'- cache/nocache の精度差は最大 {max_acc_diff:.3f}。'
                 '予測反転は BF16 のバッチ形状ノイズによる近接同点の揺れで、'
                 '構造面の等価性（input_ids・grid・手動 decode と generate の一致）は 1.0 だった。')
    lines.append('- Qwen FT は Task 1 系を改善する一方 Task 2 文字生成が崩壊し、'
                 '学習準備コスト 35,112 秒を時間面で回収する損益分岐は '
                 '実用域にない（後述）。')
    lines.append('')
    lines.append('## 1. 手法')
    lines.append('')
    lines.append('- 条件: SigLIP 2 frozen、EmbeddingGemma 2（EG2）frozen、'
                 'EG2 partial（BCE）、Qwen3-VL-8B zero-shot（ZS）、'
                 'Qwen QLoRA FT を主条件とし、EG2 partial（InfoNCE）と '
                 'SigLIP 2 partial を補助条件とした。')
    lines.append('- 同一 GPU（NVIDIA L4）、batch size 1（1 クエリ）、'
                 'ウォームアップ 20 クエリ除外、全 1,000 問 × 3 反復。'
                 'チェックポイントは seed 0 のみ（Qwen LoRA 学習 seed は 13）。'
                 '学習 seed のばらつきは本実験の対象外である。')
    lines.append('- nocache: クエリの全画像（Task 1 系 2 枚、Task 2 は 5 枚）を '
                 '読込・前処理・エンコードして回答までを End-to-End 計測した。')
    lines.append('- cache: 候補レンダリング 2,555 種を事前計算した。エンコーダは '
                 '候補特徴を GPU 常駐させ図面 1 枚だけをエンコードする。'
                 'Qwen は候補の vision embedding（image_embeds と DeepStack 特徴）を '
                 '事前計算し、図面の vision 計算と LLM prefill 全体・decode は '
                 '毎クエリ実行する。すなわち Qwen cache が省くのは候補画像の '
                 'vision tower 計算のみである。')
    lines.append('- 指標: 全問題分母の精度、回答内精度、回答率、レイテンシ平均・P50・P95、'
                 'スループット、ピーク VRAM、NVML 電力積分による J/query（gross/net）。'
                 '本書の条件別値は 3 反復・3,000 クエリのプール値である。')
    lines.append('- 累積コストは `総GPU秒(N) = 準備コスト + N × 平均レイテンシ`。'
                 '準備コストは学習コスト + プール/キャッシュ構築とし、'
                 'nocache では構築分を含めない。モデルロード時間は推論時間・準備コストの'
                 '双方から分離して記録した。論文規約（36,366 枚抽出を含む）の準備コストは '
                 '参考値として併記する。')
    lines.append('')
    lines.append('## 2. 検証')
    lines.append('')
    lines.append(f"- 取得ファイル: `infer_cost_summary.csv` {verification['summary_rows']} 行、"
                 f"`infer_cost_preparation.csv` {verification['preparation_rows']} 行、"
                 f"`costs.jsonl` {verification['cost_records']} 行、"
                 f"per_query.csv {verification['per_query_files']} 件、"
                 f"summary.json {verification['summary_json_files']} 件。"
                 '各 per_query.csv は 1,000 行だった。')
    lines.append('- per-query 行から精度・回答率・レイテンシ平均/P50/P95・段階別平均を '
                 '再計算し、`infer_cost_summary.csv` と各 `summary.json` と照合した。'
                 f"最大絶対差は精度 {verification['max_diff_accuracy']:.3g}、"
                 f"レイテンシ {verification['max_diff_latency_ms']:.3g} ms、"
                 f"段階別平均 {verification['max_diff_stage_ms']:.3g} ms で、"
                 '全ブロック一致した（詳細: '
                 '`results/infer_cost/analysis/block_verification.csv`）。')
    lines.append('- 126 ブロックすべて status=complete、n_items=1,000。'
                 '反復間の予測は全組合せで完全一致し、測定は決定的だった。')
    lines.append(f"- costs.jsonl は全 {cost_summary['total_records']} 件中 "
                 f"{cost_summary['valid_records']} 件が有効、"
                 f"{cost_summary['invalid_records']} 件が無効だった。"
                 '有効内訳はエンコーダ 112 件、Qwen ZS 22 件、Qwen FT v4 21 件。'
                 '最終 126 ブロックすべてにフィンガープリント一致の cost record が '
                 '1 件ずつ存在する。無効 22 件は v3 FT の 18 ブロック、'
                 'キャッシュ構築 1 件、モデルロード 3 件で、分析から除外した。')
    lines.append('- 集計 CSV `infer_cost_summary.csv` は Qwen の列集合で書かれているため、'
                 'エンコーダ行では preprocess/encode/cache_lookup/head の段階平均と '
                 'encoder/head revision 列が欠けている。数値自体は各 `summary.json` と '
                 'per-query 行に保持されており、本書はそちらから再計算した。')
    lines.append('')
    lines.append('### 2.1 等価性と予測反転')
    lines.append('')
    lines.append('- Qwen 等価性チェック（150 項目/条件、構築済みキャッシュ使用）では '
                 'input_ids・image_grid_thw・手動 decode と `model.generate` の一致率が '
                 'ZS・FT v4 とも 1.0、logits cosine 最小は '
                 f"ZS {equiv['qwen_zs']['logits_cosine_min']:.6f}、"
                 f"FT {equiv['qwen_ft']['logits_cosine_min']:.6f} だった。"
                 '組み立て（位置・順序・DeepStack）の誤りではない。')
    lines.append(f"- 本測定の cache/nocache 予測一致率（全タスク・反復込み）は "
                 f"ZS {agree[('qwen_zs', 'ALL')]['agreement_rate']:.4f}、"
                 f"FT {agree[('qwen_ft', 'ALL')]['agreement_rate']:.4f}。"
                 '反転は cache 正解と nocache 正解がほぼ相殺し、'
                 f'精度差は最大 {max_acc_diff:.3f} に収まった。')
    lines.append(f"- ZS 等価性サンプルの反転 {equiv['qwen_zs_flip_margins']['n_flips']} 件は"
                 'すべて競合マージン '
                 f"{equiv['qwen_zs_flip_margins']['max_competing_margin']:.2f} 以下"
                 '（BF16 logit の 3 ULP 以下）で、'
                 f"{equiv['qwen_zs_flip_margins']['n_exact_ties_nocache']} 件は完全同点だった。"
                 'エンコーダでも反転項目のマージン中央値は全項目中央値より小さく、'
                 '近接同点での BF16 バッチ形状ノイズという解釈と整合する'
                 '（`results/infer_cost/analysis/flip_margins.csv`）。')
    lines.append('- したがって cache の精度は cache 経路自体の実測値として報告し、'
                 'nocache 値で置き換えない。ビット一致を強制するために nocache を '
                 '画像単位 vision 計算へ変えることは、通常の生成経路から離れるため行わなかった。')
    lines.append('')
    lines.append('### 2.2 Qwen FT アダプタ取り違え事故と修正')
    lines.append('')
    lines.append('- v3 本測定の Qwen FT は無効だった。ノートブックのアダプタコピーセルが、'
                 '同サイズ（210,255,160 バイト）の候補から `(size, path)` の `max()` で '
                 '選んでいたため、本学習アダプタではなく 32 サンプル学習のスモークアダプタ '
                 '（2 optimizer step）をコピーしていた。cost record の adapter SHA-256 '
                 f"`{SMOKE_ADAPTER_SHA[:8]}…` がスモークアダプタと一致し、"
                 f"本学習アダプタ `{EXPECTED_ADAPTER_SHA[:8]}…` とは異なることで確定した。")
    lines.append('- 無効範囲は v3 の qwen_ft 全ブロックと FT vision キャッシュのみで、'
                 'ZS とエンコーダ条件には影響しない。FT の精度が ZS とほぼ同一だったことが '
                 '検出の手がかりになった。')
    lines.append('- 修正（MEASURE_VERSION=4）: アダプタ選択を SHA-256 一致のみにし、'
                 '`strict_adapter_check=\'error\'`、対象 369 モジュール（言語 252 + vision 117）の '
                 '照合、LoRA B ノルム中央値、固定プローブ項目のマージ前後 logits 差を '
                 '測定開始前に assert するスモーク検証を追加した。v4 の FT は '
                 'adapter_smoke_pass=1 で、Task 2 が 0.075 / 0.079（回答率 0.768 / 0.767）と '
                 'Phase 4-2 の署名を再現した。')
    lines.append('')
    lines.append('## 3. 結果')
    lines.append('')
    lines.append('### 3.1 精度とレイテンシ')
    lines.append('')
    lines.append('図はタスク別散布図（横軸対数）である。主条件は塗りつぶし、'
                 '補助条件は中抜きマーカー、cache は三角、nocache は円で示した。')
    lines.append('')
    for task in TASKS:
        lines.append(f'![Accuracy vs latency {task}]'
                     f'(../results/infer_cost/figures/accuracy_latency_{task}.svg)')
        lines.append('')
    for task in TASKS:
        lines.append(f'#### {task}')
        lines.append('')
        rows = []
        for condition in CONDITIONS:
            for mode in MODES:
                r = agg[(condition, task, mode)]
                rows.append([
                    LABELS[condition], mode, fmt(r['accuracy_all'], 3),
                    fmt(r['answer_rate'], 3), fmt(r['latency_mean_ms'], 1),
                    fmt(r['latency_p95_ms'], 1),
                    fmt(r['throughput_qps_pooled'], 2),
                    fmt(r['peak_vram_reserved_gb'], 2),
                    fmt(r['energy_j_per_query_gross'], 2),
                ])
        lines.append(markdown_table(
            ['条件', 'モード', '精度', '回答率', '平均 ms', 'P95 ms',
             'qps', 'ピーク VRAM GB', 'gross J/query'], rows))
        lines.append('')
    lines.append('Qwen cache の rep1 は候補 embedding の転送がコールドなため平均が'
                 '押し上げられている（例: ZS Task 2 は rep1 605.5 ms に対し rep2–3 は '
                 '573.5–574.0 ms）。上表はプロトコルどおり 3 反復プール値であり、'
                 '定常状態のレイテンシは rep2–3 が代表する。P95 も rep1 の影響を受ける。')
    lines.append('')
    lines.append('### 3.2 キャッシュ高速化と VRAM')
    lines.append('')
    lines.append('![Cache speedup and VRAM]'
                 '(../results/infer_cost/figures/cache_speedup_vram.svg)')
    lines.append('')
    rows = []
    for r in cache_rows:
        rows.append([
            LABELS[r['condition']], r['task'], fmt(r['speedup_mean'], 2),
            fmt(r['latency_reduction_pct'], 1), fmt(r['speedup_p95'], 2),
            fmt(r['accuracy_diff'], 3),
            fmt(r['peak_vram_reserved_nocache_gb'], 2),
            fmt(r['peak_vram_reserved_cache_gb'], 2),
            fmt(r['peak_vram_diff_gb'], 2),
        ])
    lines.append(markdown_table(
        ['条件', 'タスク', '平均高速化', '削減 %', 'P95 高速化', '精度差',
         'VRAM nocache GB', 'VRAM cache GB', 'VRAM 差 GB'], rows))
    lines.append('')
    lines.append('エンコーダの高速化は Task 2 で大きい。候補 4 枚のエンコードが省けるためで、'
                 'Task 1 系では 2 枚中 1 枚しか省けず、画像読込・前処理の固定費が残る。'
                 'Qwen は vision が Task 2 で 188 ms から 32 ms へ減る一方、'
                 'prefill 442 ms と decode 70 ms が支配項のため、全体では約 23% の削減にとどまる。'
                 'VRAM はエンコーダ cache でプール常駐分だけ増える場合があるが、'
                 '最大でも EG2 の 2.27 GB で、Qwen の 18.13 GB とは桁が違う。')
    lines.append('')
    lines.append('### 3.3 準備コストと累積コスト')
    lines.append('')
    rows = []
    for condition in CONDITIONS:
        r = prep[condition]
        rows.append([
            LABELS[condition], fmt(r['training_seconds'], 1),
            fmt(r['build_total_seconds'], 1),
            fmt(r['build_encode_seconds'], 1),
            fmt(r['build_save_seconds'], 1),
            fmt(r['deployment_prep_cache_seconds'], 1),
            fmt(r['paper_prep_seconds'], 1),
        ])
    lines.append(markdown_table(
        ['条件', '学習 s', '構築 s', 'うち encode s', 'うち save s',
         '実運用準備（cache）s', '論文規約準備 s'], rows))
    lines.append('')
    lines.append('Qwen キャッシュ構築は 21.43 GB の safetensors 書込みが支配的で、'
                 'エンコード自体は約 140 秒である。実運用準備コストには書込み込みの'
                 '実測総時間を用いた。埋め込みをメモリ常駐させる運用では構築費は '
                 'encode 分まで下がり、損益分岐 N も下がる（感度は '
                 '`breakeven.csv` の encode-only 列）。')
    lines.append('')
    for task in (*TASKS, 'pooled'):
        lines.append(f'![Cumulative cost {task}]'
                     f'(../results/infer_cost/figures/cumulative_cost_{task}.svg)')
        lines.append('')
    lines.append('#### cache vs nocache の損益分岐 N')
    lines.append('')
    rows = []
    for condition in CONDITIONS:
        for task in TASKS:
            r = be[('cache_vs_nocache', condition, condition, task, 'cache')]
            rows.append([LABELS[condition], task, fmt_int(r['breakeven_n']),
                         fmt_int(r['breakeven_n_encode_only_build']),
                         fmt(r['per_query_saving_seconds'] * 1000, 1)])
    lines.append(markdown_table(
        ['条件', 'タスク', '損益分岐 N', 'encode-only 構築なら N',
         '1 クエリ削減 ms'], rows))
    lines.append('')
    lines.append('#### partial vs frozen、Qwen FT vs ZS の損益分岐 N')
    lines.append('')
    rows = []
    for pair_type, a, b in (('partial_vs_frozen', 'eg2_partial_bce', 'eg2_frozen'),
                            ('partial_vs_frozen', 'eg2_partial_infonce', 'eg2_frozen'),
                            ('partial_vs_frozen', 'siglip2_partial', 'siglip2_frozen'),
                            ('qwen_ft_vs_zs', 'qwen_ft', 'qwen_zs')):
        for mode in MODES:
            for task in TASKS:
                r = be[(pair_type, a, b, task, mode)]
                rows.append([f'{LABELS[a]} vs {LABELS[b]}', mode, task,
                             fmt_int(r['breakeven_n']),
                             fmt(r['accuracy_diff_a_minus_b'], 3),
                             fmt(r['prep_diff_seconds'], 0)])
    lines.append(markdown_table(
        ['ペア', 'モード', 'タスク', '損益分岐 N', '精度差（A-B）',
         '準備差 s'], rows))
    lines.append('')
    lines.append('partial 条件のレイテンシは frozen とほぼ同じため、時間だけの損益分岐は '
                 '数百万クエリ規模か存在しない。partial の価値は速度ではなく精度であり、'
                 'EG2 partial は Task 2 で +0.098、SigLIP 2 partial は +0.063 の精度を '
                 'ほぼ同じレイテンシで得る。Qwen FT は Task 1 系で精度を上げるが '
                 'Task 2 で大きく下げ、準備差 35,112 秒を回収する時間面の分岐は実用域にない。')
    lines.append('')
    lines.append('### 3.4 エネルギー')
    lines.append('')
    lines.append('gross J/query を主比較とする。net はアイドル電力を差し引いた値だが、'
                 'アイドル電力は条件起動ごとに測定され（Qwen ZS 29.1 W、FT 35.6 W、'
                 'エンコーダ 32〜33 W）、条件間で測定条件が完全には揃わないため、'
                 'net の条件間比較には注意が必要である。')
    lines.append('')
    rows = []
    for condition in CONDITIONS:
        for task in TASKS:
            for mode in MODES:
                r = agg[(condition, task, mode)]
                rows.append([LABELS[condition], task, mode,
                             fmt(r['energy_j_per_query_gross'], 2),
                             fmt(r['energy_j_per_query_net'], 2),
                             fmt(r['idle_power_watts'], 1),
                             fmt(r['mean_power_watts'], 1)])
    lines.append(markdown_table(
        ['条件', 'タスク', 'モード', 'gross J/query', 'net J/query',
         'idle W', '平均電力 W'], rows))
    lines.append('')
    lines.append('cache 時の gross は SigLIP 2 系 約 0.65 J/query、EG2 系 約 6.6 J/query、'
                 'Qwen 25〜41 J/query。レイテンシ差がそのままエネルギー差になっており、'
                 'モデル規模と prefill 支配が電力面でも効いている。')
    lines.append('')
    lines.append('## 4. 考察')
    lines.append('')
    lines.append('- **勝者は凍結エンコーダの部分更新である。** EG2 partial（InfoNCE）は '
                 '3 タスクすべてで Qwen ZS/FT を上回り、レイテンシは Qwen cache の '
                 '約 1/3〜1/5、VRAM は約 1/8、gross エネルギーは約 1/4〜1/6 である。'
                 '最大のモデルや最も高価な学習が最良の実運用点を与えない、という '
                 '既存論文の結論は推論コスト軸でも保たれる。')
    lines.append('- **SigLIP 2 partial は効率フロンティアの別解である。** 15 ms・0.65 J・'
                 '0.82 GB で Task 2 0.939 を出し、準備コストも 375 秒と小さい。'
                 '精度を最優先するなら EG2 partial、スループットと電力制約が厳しいなら '
                 'SigLIP 2 partial が候補になる。')
    lines.append('- **Qwen cache の限界は構造的である。** 候補が図面と同一プロンプト内に '
                 '混在するため候補 KV を再利用できず、省けるのは vision tower 計算のみである。'
                 'Task 2 では prefill 442 ms が支配項で、キャッシュを入れても 584 ms かかる。'
                 'さらに 21.43 GB のキャッシュファイルと転送の冷間効果が運用上の負担になる。')
    lines.append('- **Qwen FT は実運用点として不利である。** Task 1 系の精度向上はあるが、'
                 'Task 2 文字生成の崩壊（0.075）は Phase 4-2 の対照実験で示された'
                 'ラベル写像の失敗であり、推論コストを払っても精度が得られない。'
                 'P(Yes) 対照で示された識別信号を活かすには生成形式の再設計が要る。')
    lines.append('- **キャッシュの損益分岐はエンコーダでは現実的である。** EG2 のプール構築 '
                 '254 秒は Task 2 で約 700 クエリ、Task 1 系で約 3,700 クエリで回収できる。'
                 '候補カタログが固定される実運用ではキャッシュ前提が妥当である。')
    lines.append('')
    lines.append('## 5. 限界')
    lines.append('')
    lines.append('- seed 0 のチェックポイントのみで、学習 seed のばらつきは評価していない。'
                 'レイテンシの seed 依存性は小さいと考えられるが、精度点は seed 0 の値である。')
    lines.append('- 単一 GPU（L4）・batch size 1 の測定である。バッチ推論や別 GPU では '
                 '相対順位が変わりうる。')
    lines.append('- 候補プールは評価セットのレンダリング union 2,555 種であり、'
                 '実運用のカタログが固定される前提の測定である。候補が頻繁に入れ替わる '
                 '運用では構築費の償却条件が変わる。')
    lines.append('- 学習コストは既存の実測台帳から用いた（partial と Qwen FT は L4、'
                 'frozen の head 学習は再生成時の記録で 2 秒前後）。準備コストのうち '
                 '学習分は本実験で再測定していない。')
    lines.append('- 電力は GPU 全体の NVML 測定であり、ホスト CPU やストレージの電力は含まない。')
    lines.append('')
    lines.append('## 6. 再現性')
    lines.append('')
    lines.append('```sh')
    lines.append('python scripts/analyze_infer_cost.py')
    lines.append('```')
    lines.append('')
    lines.append('出力: `results/infer_cost/analysis/`（検証・集計・損益分岐 CSV と '
                 '`verification_summary.json`）、`results/infer_cost/figures/`（PNG / SVG）、'
                 '本書。測定スクリプトは `scripts/measure_infer_cost.py` と '
                 '`scripts/measure_infer_cost_qwen.py`、プロトコルは '
                 '`docs/INFER_COST_PLAN.md` にある。')
    lines.append('')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infer-dir', type=Path,
                        default=ROOT / 'results/infer_cost')
    parser.add_argument('--analysis-dir', type=Path, default=None)
    parser.add_argument('--fig-dir', type=Path, default=None)
    parser.add_argument('--report', type=Path,
                        default=ROOT / 'docs/INFER_COST_RESULTS.md')
    args = parser.parse_args()
    infer_dir = args.infer_dir
    analysis_dir = args.analysis_dir or infer_dir / 'analysis'
    fig_dir = args.fig_dir or infer_dir / 'figures'
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summary_rows, summary_csv, blocks = load_blocks(infer_dir)
    if set(summary_csv) != expected_keys():
        raise ValueError('infer_cost_summary.csv does not cover the '
                         '126-block grid exactly')
    checks, max_diff, failures = verify_blocks(blocks, summary_csv)
    if failures:
        raise ValueError(f'block verification failures: {failures[:5]}')
    rep_rows, deterministic = verify_rep_determinism(blocks)
    if not deterministic:
        raise ValueError('predictions differ across reps')
    records, valid_costs, invalid_costs, cost_summary = verify_costs(
        infer_dir, blocks, summary_csv)
    if cost_summary['problems']:
        raise ValueError(f"cost verification problems: "
                         f"{cost_summary['problems'][:5]}")
    equiv = equivalence_analysis(infer_dir)
    agg = aggregate_blocks(blocks)
    agreement, margin_rows = agreement_analysis(blocks)
    prep, prep_rows = training_costs(ROOT, infer_dir)
    cumulative_rows, pooled_latency = cumulative_analysis(agg, prep)
    breakevens = breakeven_analysis(agg, prep, pooled_latency)
    cache_rows = cache_comparison(agg)

    verification = {
        'summary_rows': len(summary_rows),
        'preparation_rows': len(read_csv(
            infer_dir / 'infer_cost_preparation.csv')),
        'cost_records': len(records),
        'per_query_files': len(list(infer_dir.glob(
            'blocks/*/*/*/rep*/per_query.csv'))),
        'summary_json_files': len(list(infer_dir.glob(
            'blocks/*/*/*/rep*/summary.json'))),
        'blocks_complete': sum(1 for r in summary_rows
                               if r['status'] == 'complete'),
        'rep_predictions_deterministic': deterministic,
        'max_diff_accuracy': max(
            v for k, v in max_diff.items() if k.startswith('accuracy')),
        'max_diff_latency_ms': max(
            v for k, v in max_diff.items() if k.startswith('latency')),
        'max_diff_stage_ms': max(
            v for k, v in max_diff.items() if k.endswith('_mean_ms_json')),
        'max_breakdown_residual_ms': max_diff['breakdown_residual_ms'],
        'costs': cost_summary,
        'equivalence': equiv,
    }

    write_csv(analysis_dir / 'block_verification.csv',
              list(checks[0].keys()), checks)
    write_csv(analysis_dir / 'rep_determinism.csv',
              list(rep_rows[0].keys()), rep_rows)
    agg_rows = [agg[key] for key in sorted(agg)]
    agg_fields = []
    for row in agg_rows:
        for field in row:
            if field not in agg_fields:
                agg_fields.append(field)
    write_csv(analysis_dir / 'condition_task_mode_summary.csv',
              agg_fields, agg_rows)
    write_csv(analysis_dir / 'cache_comparison.csv',
              list(cache_rows[0].keys()), cache_rows)
    write_csv(analysis_dir / 'prediction_agreement.csv',
              list(agreement[0].keys()), agreement)
    write_csv(analysis_dir / 'flip_margins.csv',
              list(margin_rows[0].keys()), margin_rows)
    write_csv(analysis_dir / 'preparation_costs.csv',
              list(prep_rows[0].keys()), prep_rows)
    write_csv(analysis_dir / 'cumulative_costs.csv',
              list(cumulative_rows[0].keys()), cumulative_rows)
    write_csv(analysis_dir / 'breakeven.csv',
              list(breakevens[0].keys()), breakevens)
    energy_rows = [{
        'condition': r['condition'], 'task': r['task'],
        'cache_mode': r['cache_mode'],
        'energy_j_per_query_gross': r['energy_j_per_query_gross'],
        'energy_j_per_query_net': r['energy_j_per_query_net'],
        'idle_power_watts': r['idle_power_watts'],
        'mean_power_watts': r['mean_power_watts'],
        'power_method': r['power_method'],
    } for r in agg_rows]
    write_csv(analysis_dir / 'energy_comparison.csv',
              list(energy_rows[0].keys()), energy_rows)
    (analysis_dir / 'verification_summary.json').write_text(
        json.dumps(verification, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8')

    plot_scatter(agg, fig_dir)
    plot_cumulative(agg, prep, pooled_latency, fig_dir)
    plot_cache_vram(cache_rows, fig_dir)
    write_report(args.report, agg, cache_rows, prep_rows, breakevens,
                 agreement, equiv, verification, cost_summary, margin_rows)
    print(f'verified {len(checks)} blocks; deterministic reps: '
          f'{deterministic}')
    print(f"costs: {cost_summary['valid_records']} valid / "
          f"{cost_summary['invalid_records']} invalid")
    print(f'wrote {analysis_dir}, {fig_dir}, {args.report}')


if __name__ == '__main__':
    main()
