#!/usr/bin/env python3
"""Qwen FT control ablations: P(Yes) scoring with train-matched prompts.

Phase 4-2 controls for the fine-tuned Qwen adapter (and, with --adapter
omitted, the base model). They separate the model's ranking signal from
its generation behaviour, which is what the M4 Task 2 collapse (letter
generation fell to 0.195 with answer rate 0.78, while the letter-shift
diagnostic showed answers one letter past the truth) leaves open.

Controls (all seed 13, BF16, batch 1):
  A. eval prompt -- the run_qwen_eval.py PROMPTS (no system prompt) with
     the stored image order (render first, drawing second), scored by
     P(Yes) at the first generated token.
  B. train-matched prompt -- SYSTEM_PROMPT + QUESTION from
     train_qwen_lora.py, images in training order (drawing first,
     render second), scored the same way.
  C. validation-tuned threshold -- P(Yes) on the 2,000 validation pairs
     (manifests/val_pairs_2000.jsonl) tunes the decision threshold per
     variant; the tuned threshold is then applied to the test items.
  D. Task 2 pairwise P(Yes) argmax -- for each of the 4 candidates, score
     P(Yes) for (drawing, candidate render) with the train-matched
     prompt (variant B) and take the argmax, bypassing letter generation
     entirely. Compared against the letter-generation predictions from
     run_qwen_eval.py when that file exists.

Accuracy denominator is ALL questions (plan rule). Every stage appends
a cost record. P(Yes) is the softmax over the Yes/No first-token logits
only, so it is a pairwise score, not a generation.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost.itemmap import load_items, map_path
from bluecad_cost.runwrap import record_run
from bluecad_cost.scoring import score

MODEL_ID = 'Qwen/Qwen3-VL-8B-Instruct'
PINNED_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
SYSTEM_PROMPT = ('You are an expert mechanical engineer performing quality inspection '
                 'of 3D-printed upper-limb prosthetic components.')
QUESTION = ('You are shown two images of a mechanical part. The first image is a 2D '
            'engineering drawing. The second image is a shaded render of a 3D CAD model. '
            'The two images may show the part from different viewpoints. '
            'Do they depict the same part? Answer with exactly one word: Yes or No.')
EVAL_PROMPT = ('You are shown a rendered view of a CAD model and a 2D engineering drawing. '
               'The two images may show the part from different viewpoints. Do they depict the same part? '
               'Answer with exactly one word: Yes or No.')
LABELS = ('A', 'B', 'C', 'D')


def resolve_yes_no_ids(tokenizer):
    """Return (yes_id, no_id, how) for the first-token Yes/No decision.

    Prefer the no-space single-token encodings ("Yes"/"No"), which is what
    the model emits first after the assistant header; fall back to the
    leading-space variants. Raises if neither form is a single token.
    """

    def single(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    yes, how_yes = single('Yes'), 'plain'
    if yes is None:
        yes, how_yes = single(' Yes'), 'leading-space'
    no, how_no = single('No'), 'plain'
    if no is None:
        no, how_no = single(' No'), 'leading-space'
    if yes is None or no is None:
        raise ValueError('Could not resolve single-token Yes/No ids')
    return yes, no, f'{how_yes}/{how_no}'


def tune_threshold(scores, labels):
    """Best accuracy threshold on P(Yes) scores with 0/1 labels.

    Candidates are 0.0, 1.0 and the midpoints of consecutive sorted
    unique scores. Ties break toward the threshold closest to 0.5.
    Returns (threshold, accuracy).
    """
    pairs = sorted(zip(scores, labels))
    if not pairs:
        return 0.5, 0.0
    uniq = sorted(set(scores))
    candidates = [0.0, 1.0] + [(a + b) / 2 for a, b in zip(uniq, uniq[1:])]
    best_t, best_acc = 0.5, -1.0
    for t in candidates:
        correct = sum((s >= t) == bool(y) for s, y in pairs)
        acc = correct / len(pairs) if pairs else 0.0
        if acc > best_acc or (acc == best_acc and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_acc = t, acc
    return best_t, best_acc


def confusion_from(scores, labels, threshold):
    """Confusion counts for P(Yes) >= threshold as 'yes'."""
    tp = sum(s >= threshold and y == 1 for s, y in zip(scores, labels))
    tn = sum(s < threshold and y == 0 for s, y in zip(scores, labels))
    fp = sum(s >= threshold and y == 0 for s, y in zip(scores, labels))
    fn = sum(s < threshold and y == 1 for s, y in zip(scores, labels))
    return {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}


def argmax_candidate(p_yes_list):
    """Index of the largest P(Yes); ties go to the earliest candidate."""
    return max(range(len(p_yes_list)), key=lambda i: (p_yes_list[i], -i))


def letter_shift_table(letter_preds, argmax_preds, answers):
    """Compare letter-generation predictions with P(Yes)-argmax predictions.

    Returns counts: agree, letter one past argmax, letter one before
    argmax, other disagreement, and the same restricted to items where
    the argmax prediction is correct.
    """
    out = {'n': 0, 'agree': 0, 'letter_one_past_argmax': 0,
           'letter_one_before_argmax': 0, 'other': 0,
           'argmax_correct': 0, 'letter_one_past_when_argmax_correct': 0}
    for letter, arg, ans in zip(letter_preds, argmax_preds, answers):
        if letter is None or arg is None:
            continue
        out['n'] += 1
        li, ai = LABELS.index(letter), LABELS.index(arg)
        if li == ai:
            out['agree'] += 1
        elif li == ai + 1:
            out['letter_one_past_argmax'] += 1
        elif li == ai - 1:
            out['letter_one_before_argmax'] += 1
        else:
            out['other'] += 1
        if arg == ans:
            out['argmax_correct'] += 1
            if li == ai + 1:
                out['letter_one_past_when_argmax_correct'] += 1
    return out


def messages_for(task, item, variant, drawing, render):
    """Chat messages for one Task 1/1-dim pair under a prompt variant."""
    if variant == 'train':
        return [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]},
                {'role': 'user', 'content': [{'type': 'image', 'image': drawing},
                 {'type': 'image', 'image': render}, {'type': 'text', 'text': QUESTION}]}]
    # variant 'eval': no system prompt, stored order (render first).
    return [{'role': 'user', 'content': [{'type': 'image', 'image': render},
             {'type': 'image', 'image': drawing}, {'type': 'text', 'text': EVAL_PROMPT}]}]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter', type=Path, help='LoRA adapter dir; omit for the base model')
    p.add_argument('--tasks', default='task1,task1_dim,task2')
    p.add_argument('--items-dir', type=Path, default=Path('data/official_items'))
    p.add_argument('--val-manifest', type=Path, default=Path('manifests/val_pairs_2000.jsonl'))
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--letter-preds', type=Path,
                   default=Path('results/qwen3vl8b_ft/task2_predictions.jsonl'),
                   help='letter-generation Task 2 predictions for the shift table')
    p.add_argument('--revision', default=PINNED_REVISION)
    p.add_argument('--limit', type=int)
    p.add_argument('--cost-log', type=Path, default=Path('results/costs.jsonl'))
    args = p.parse_args()
    tasks = args.tasks.split(',')
    if not tasks or len(set(tasks)) != len(tasks) or any(t not in ('task1', 'task1_dim', 'task2') for t in tasks):
        p.error('invalid or duplicate tasks')
    out = args.out_dir or Path('results/qwen3vl8b_ft_controls' if args.adapter else 'results/qwen3vl8b_zs_controls')
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA GPU is required')
    torch.manual_seed(13)

    config = dict(model_id=MODEL_ID, revision=args.revision,
                  adapter=str(args.adapter) if args.adapter else None,
                  batch_size=1, precision='bf16', seed=13, limit=args.limit,
                  prompt_variants=['eval', 'train'],
                  yes_no='first-token P(Yes) over Yes/No logits')
    (out / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')

    source = args.adapter if args.adapter and (args.adapter / 'preprocessor_config.json').exists() else MODEL_ID
    processor = AutoProcessor.from_pretrained(source, **({} if source == args.adapter else {'revision': args.revision}))
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=args.revision,
                                                        torch_dtype=torch.bfloat16, device_map='auto')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.eval()
    yes_id, no_id, how = resolve_yes_no_ids(processor.tokenizer)
    config['yes_token_id'] = yes_id
    config['no_token_id'] = no_id
    config['yes_no_token_form'] = how
    (out / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'[controls] Yes/No token ids: {yes_id}/{no_id} ({how})')

    def p_yes(messages, images):
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=images, return_tensors='pt').to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        pair = torch.stack([logits[yes_id], logits[no_id]])
        return float(torch.softmax(pair, dim=0)[0])

    def load_rgb(path):
        with Image.open(path) as image:
            return image.convert('RGB')

    # --- validation pairs: P(Yes) per variant, for threshold tuning ---
    val_rows = [json.loads(line) for line in args.val_manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        val_rows = val_rows[:args.limit]
    val = {}
    for variant in ('eval', 'train'):
        scores = []
        with record_run(args.cost_log, kind=f'qwen_controls_val_{variant}', model_id=MODEL_ID,
                        items=len(val_rows), batch_size=1, precision='bf16', seed=13,
                        notes=json.dumps(config)):
            for row in val_rows:
                d, r = load_rgb(row['drawing_path']), load_rgb(row['render_path'])
                try:
                    if variant == 'train':
                        msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]},
                                {'role': 'user', 'content': [{'type': 'image', 'image': d},
                                 {'type': 'image', 'image': r}, {'type': 'text', 'text': QUESTION}]}]
                    else:
                        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': r},
                                 {'type': 'image', 'image': d}, {'type': 'text', 'text': EVAL_PROMPT}]}]
                    scores.append(p_yes(msgs, [d, r] if variant == 'train' else [r, d]))
                finally:
                    d.close()
                    r.close()
        labels = [row['label'] for row in val_rows]
        threshold, val_acc = tune_threshold(scores, labels)
        val[variant] = {'scores': scores, 'labels': labels, 'threshold': threshold, 'accuracy': val_acc}
        (out / f'val_{variant}_p_yes.jsonl').write_text(
            ''.join(json.dumps({'pair_id': row['pair_id'], 'p_yes': s, 'label': row['label']})
                    + '\n' for row, s in zip(val_rows, scores)))
        print(f'[controls] val {variant}: threshold={threshold:.4f} acc={val_acc:.4f}')

    # --- Task 1 / Task 1-dim: P(Yes) per variant ---
    for task in ('task1', 'task1_dim'):
        if task not in tasks:
            continue
        items = load_items(args.items_dir / f'{task}_items.json', '1')
        if args.limit:
            items = items[:args.limit]
        for variant in ('eval', 'train'):
            rows = []
            with record_run(args.cost_log, kind=f'qwen_controls_{task}_{variant}', model_id=MODEL_ID,
                            items=len(items), batch_size=1, precision='bf16', seed=13,
                            notes=json.dumps(config)):
                for item in items:
                    d, r = load_rgb(item['drawing_path']), load_rgb(item['render_path'])
                    try:
                        msgs = messages_for(task, item, variant, d, r)
                        images = [d, r] if variant == 'train' else [r, d]
                        rows.append({'id': item['id'], 'p_yes': p_yes(msgs, images)})
                    finally:
                        d.close()
                        r.close()
            scores = [row['p_yes'] for row in rows]
            labels = [1 if item['answer'] == 'yes' else 0 for item in items]
            threshold = val[variant]['threshold']
            for row in rows:
                row['pred_05'] = 'yes' if row['p_yes'] >= 0.5 else 'no'
                row['pred_tuned'] = 'yes' if row['p_yes'] >= threshold else 'no'
            (out / f'{task}_{variant}_predictions.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in rows))
            metrics = {
                'variant': variant,
                'threshold_val_tuned': threshold,
                'val_threshold_accuracy': val[variant]['accuracy'],
                'accuracy_all_p05': sum((s >= 0.5) == bool(y) for s, y in zip(scores, labels)) / len(labels),
                'accuracy_all_tuned': sum((s >= threshold) == bool(y) for s, y in zip(scores, labels)) / len(labels),
                'confusion_p05': confusion_from(scores, labels, 0.5),
                'confusion_tuned': confusion_from(scores, labels, threshold),
                'answer_rate': 1.0,
                'n_items': len(items),
            }
            metrics['metadata'] = config
            (out / f'{task}_{variant}_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
            print(f"[controls] {task} {variant}: acc@0.5={metrics['accuracy_all_p05']:.4f} "
                  f"acc@tuned={metrics['accuracy_all_tuned']:.4f} (t={threshold:.4f})")

    # --- Task 2: pairwise P(Yes) argmax (train-matched prompt only) ---
    if 'task2' in tasks:
        items = load_items(args.items_dir / 'task2_items.json', '2')
        if args.limit:
            items = items[:args.limit]
        rows = []
        with record_run(args.cost_log, kind='qwen_controls_task2_pairwise', model_id=MODEL_ID,
                        items=len(items), batch_size=1, precision='bf16', seed=13,
                        notes=json.dumps(config)):
            for item in items:
                d = load_rgb(item['drawing_path'])
                try:
                    p_list = []
                    for render_path in item['render_paths']:
                        r = load_rgb(render_path)
                        try:
                            msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]},
                                    {'role': 'user', 'content': [{'type': 'image', 'image': d},
                                     {'type': 'image', 'image': r}, {'type': 'text', 'text': QUESTION}]}]
                            p_list.append(p_yes(msgs, [d, r]))
                        finally:
                            r.close()
                    rows.append({'id': item['id'], 'p_yes': p_list,
                                 'pred': LABELS[argmax_candidate(p_list)]})
                finally:
                    d.close()
        (out / 'task2_pairwise_predictions.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in rows))
        metrics = score(items, rows, '2')
        metrics['variant'] = 'train-pairwise-p_yes-argmax'
        metrics['metadata'] = config
        if args.letter_preds.exists():
            letter = {json.loads(l)['id']: json.loads(l).get('pred')
                      for l in args.letter_preds.read_text().splitlines() if l.strip()}
            metrics['letter_shift_vs_argmax'] = letter_shift_table(
                [letter.get(row['id']) for row in rows],
                [row['pred'] for row in rows],
                [item['answer'] for item in items])
        (out / 'task2_pairwise_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        print(f"[controls] task2 pairwise argmax: accuracy_all={metrics['accuracy_all']:.4f}")


if __name__ == '__main__':
    main()
