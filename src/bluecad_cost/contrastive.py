"""CPU-safe reference implementation of the InfoNCE pair loss (Phase 4-1).

The GPU training script computes the same quantity with torch ops:
embeddings are L2-normalized, logits are ``(d @ r.T) / temperature``, and
the loss is the mean over the positive anchors (label == 1) of the
cross-entropy of the anchor's own render among all renders in the
micro-batch. Negative pairs contribute their renders as in-batch
candidates but are not anchors. If a micro-batch has no positive pair,
the loss is 0.0 (the torch path returns a graph-connected zero instead).
"""
import numpy as np


def _normalized(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f'{name} must be a 2D array of embeddings')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError(f'{name} contains a zero-norm embedding')
    return x / norms


def infonce_logits(d, r, temperature=0.07):
    """Cosine-similarity logits between paired drawing/render embeddings."""
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    d = _normalized(d, 'd')
    r = _normalized(r, 'r')
    if d.shape != r.shape:
        raise ValueError('d and r must have the same shape (paired batch)')
    return d @ r.T / temperature


def infonce_loss(d, r, labels, temperature=0.07):
    """Mean InfoNCE loss over the positive anchors of a paired batch."""
    labels = [int(y) for y in labels]
    if any(y not in (0, 1) for y in labels):
        raise ValueError('Pair labels must be binary')
    logits = infonce_logits(d, r, temperature)
    if logits.shape[0] != len(labels):
        raise ValueError('labels must match the batch size')
    anchors = [i for i, y in enumerate(labels) if y == 1]
    if not anchors:
        return 0.0
    losses = []
    for i in anchors:
        row = logits[i]
        peak = row.max()
        log_sum_exp = peak + np.log(np.exp(row - peak).sum())
        losses.append(log_sum_exp - row[i])
    return float(np.mean(losses))
