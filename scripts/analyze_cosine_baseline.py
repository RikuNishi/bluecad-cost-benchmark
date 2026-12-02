#!/usr/bin/env python3
"""Phase 1-1: head-free cosine-similarity baseline on regenerated frozen features.

No trained head is used. The pair score is the raw cosine similarity
cos(d, r) between the L2-normalised frozen features of a drawing and a render.

- Task 2: prediction is argmax over the four candidates of cos(d, r_k).
- Task 1 / Task 1-dim: prediction is "yes" iff cos(d, r) >= threshold, where
  the threshold is tuned on the 2,000 validation pairs with the same policy
  as the shared head (bluecad_cost.head.best_threshold: maximise validation
  accuracy). ROC-AUC of the scalar cosine score on the test items is also
  reported.

This is an analysis over cached features (CPU only, numpy); it is not a
training or extraction run. Outputs a CSV that also carries the "0 training
pairs" point for the learning-curve figure, plus reference rows for the
trained head (20,000 pairs, regenerated run) and Qwen3-VL zero-shot (M4).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bluecad_cost.head import best_threshold
from bluecad_cost.itemmap import load_items

ENCODERS = ('siglip2', 'embeddinggemma2')
# This study's measured values (M4), kept as a separate reference row.
QWEN_ZS = {'task1': 0.653, 'task1_dim': 0.632, 'task2': 0.334}


def roc_auc(scores, labels):
    """Rank-based ROC-AUC (Mann-Whitney U with average ranks for ties)."""
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_features(path):
    import numpy as np
    data = np.load(path, allow_pickle=False)
    features = data['features'].astype(np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    index = {str(k): i for i, k in enumerate(data['image_ids'])}
    return features / norms, index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features-dir', type=Path, default=Path('results/regen_frozen'))
    p.add_argument('--items-dir', type=Path, default=Path('data/official_items'))
    p.add_argument('--val', type=Path, default=Path('manifests/val_pairs_2000.jsonl'))
    p.add_argument('--out', type=Path, default=Path('results/regen_frozen/cosine_baseline.csv'))
    args = p.parse_args()
    import numpy as np

    val_rows = [json.loads(x) for x in args.val.read_text().splitlines() if x.strip()]
    task_sets = [(name, task) for name, task in
                 (('task1_items.json', '1'), ('task1_dim_items.json', '1'), ('task2_items.json', '2'))]
    items_by_task = {}
    for name, task in task_sets:
        stem = name.removesuffix('_items.json')
        items_by_task[stem] = (task, load_items(args.items_dir / name, task))

    rows = []
    for encoder in ENCODERS:
        feats, index = load_features(args.features_dir / encoder / 'features.npz')

        def cos(d_path, r_path):
            return float(feats[index[d_path]] @ feats[index[r_path]])

        # Threshold tuned once on the shared validation pairs (normal drawings),
        # exactly the pairs and policy used for the trained head.
        val_scores = [cos(r['drawing_path'], r['render_path']) for r in val_rows]
        val_labels = [int(r['label']) for r in val_rows]
        threshold = best_threshold(val_scores, val_labels)
        val_acc = sum((s >= threshold) == bool(y) for s, y in zip(val_scores, val_labels)) / len(val_labels)

        for stem, (task, items) in items_by_task.items():
            if task == '1':
                scores = [cos(it['drawing_path'], it['render_path']) for it in items]
                labels = [1 if it['answer'] == 'yes' else 0 for it in items]
                acc = sum((s >= threshold) == bool(y) for s, y in zip(scores, labels)) / len(labels)
                rows.append({'encoder': encoder, 'task': stem, 'method': 'cosine_no_head',
                             'train_pairs': 0, 'threshold': f'{threshold:.6f}',
                             'val_accuracy': f'{val_acc:.4f}', 'accuracy_all': f'{acc:.4f}',
                             'roc_auc': f'{roc_auc(scores, labels):.4f}', 'n_test': len(items),
                             'source': 'measured_regen_features'})
            else:
                correct = 0
                for it in items:
                    cand = [cos(it['drawing_path'], rp) for rp in it['render_paths']]
                    pred = 'ABCD'[max(range(4), key=lambda i: cand[i])]
                    correct += pred == it['answer']
                rows.append({'encoder': encoder, 'task': stem, 'method': 'cosine_no_head',
                             'train_pairs': 0, 'threshold': '', 'val_accuracy': '',
                             'accuracy_all': f'{correct / len(items):.4f}', 'roc_auc': '',
                             'n_test': len(items), 'source': 'measured_regen_features'})
        # Reference rows: trained head from the same regenerated features, and Qwen ZS.
        for stem in items_by_task:
            metrics = json.loads((args.features_dir / encoder / f'{stem}_metrics.json').read_text())
            rows.append({'encoder': encoder, 'task': stem, 'method': 'trained_head',
                         'train_pairs': 20000, 'threshold': f"{metrics['metadata']['threshold']:.6f}",
                         'val_accuracy': '', 'accuracy_all': f"{metrics['accuracy_all']:.4f}",
                         'roc_auc': '', 'n_test': len(items_by_task[stem][1]),
                         'source': 'measured_regen_head'})
    for stem in items_by_task:
        rows.append({'encoder': 'qwen3vl8b', 'task': stem, 'method': 'zero_shot',
                     'train_pairs': 0, 'threshold': '', 'val_accuracy': '',
                     'accuracy_all': f'{QWEN_ZS[stem]:.4f}', 'roc_auc': '',
                     'n_test': len(items_by_task[stem][1]), 'source': 'measured_m4'})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row['method'] == 'cosine_no_head':
            extra = f" thr={row['threshold']} auc={row['roc_auc']}" if row['threshold'] else ''
            print(f"{row['encoder']} {row['task']}: cosine accuracy_all={row['accuracy_all']}{extra}")
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
