import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_threshold(y, score):
    """Score cut-off with the highest F1. Only for scores the model did not train on."""
    precision, recall, cuts = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cuts[np.argmax(f1[:-1])])


def evaluate(y, score, threshold):
    """pr_auc and roc_auc rank pixels; the rest use a cut-off fixed before seeing these data.

    figura_merito = hits / (hits + misses + false alarms), the usual score for land change maps.
    acierto_k = share of real growth among the k highest scores, with k = pixels that really grew.
    Pixels tied at the k-th score count by their average, so row order does not matter.
    """
    y = np.asarray(y, bool)
    predicted = score >= threshold
    hits = int((predicted & y).sum())
    false_alarms, misses = int((predicted & ~y).sum()), int((~predicted & y).sum())
    k = int(y.sum())
    cut = np.partition(score, -k)[-k]
    above, tied = score > cut, score == cut
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "acierto_k": float((y[above].sum() + (k - above.sum()) * y[tied].mean()) / k),
        "precision": hits / max(hits + false_alarms, 1),
        "recall": hits / k,
        "f1": 2 * hits / max(2 * hits + false_alarms + misses, 1),
        "figura_merito": hits / max(hits + false_alarms + misses, 1),
        "exactitud": float((predicted == y).mean()),
        "umbral": float(threshold),
        "crecen_reales": k,
        "crecen_predichos": int(predicted.sum()),
    }


def bootstrap_pr_auc(y, scores, blocks, rounds=200, seed=0):
    """PR-AUC of each score over resampled blocks, so neighbouring pixels do not fake precision.

    Pixels with the same score enter together, as in average_precision_score: distance has many ties.
    """
    y = np.asarray(y, bool)
    _, block = np.unique(blocks, return_inverse=True)
    n, rng = block.max() + 1, np.random.default_rng(seed)
    order = {name: np.argsort(-s, kind="stable") for name, s in scores.items()}
    last = {name: np.flatnonzero(np.append(np.diff(scores[name][idx]) != 0, True)) for name, idx in order.items()}
    out = {name: np.empty(rounds) for name in scores}
    for r in range(rounds):
        weight = np.bincount(rng.integers(0, n, n), minlength=n)[block].astype("float64")
        for name, idx in order.items():
            w, hit = weight[idx], y[idx]
            tp, total = np.cumsum(w * hit)[last[name]], np.cumsum(w)[last[name]]
            out[name][r] = np.sum(np.diff(tp, prepend=0) * tp / np.maximum(total, 1e-12)) / tp[-1]
    return out
