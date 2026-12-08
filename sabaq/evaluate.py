"""Metrics: boundary precision/recall/F1 with a time tolerance, and retrieval hit@k."""

from __future__ import annotations


def match_boundaries(pred: list[float], gold: list[float], tol: float = 1.0) -> dict:
    """Greedy one-to-one matching of predicted to gold boundaries within `tol` seconds."""
    pairs = sorted(((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)
                    if abs(p - g) <= tol))
    used_p, used_g, errors = set(), set(), []
    for d, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            errors.append(d)
    tp = len(used_p)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": len(pred) - tp, "fn": len(gold) - tp,
        "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
        "mean_abs_error_s": round(sum(errors) / len(errors), 2) if errors else None,
        "missed": [g for j, g in enumerate(gold) if j not in used_g],
        "extra": [p for i, p in enumerate(pred) if i not in used_p],
    }


def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def hit_at_k(results: list[dict], gold: list[list[float]], k: int) -> bool:
    """True if the midpoint of any top-k result lies inside any gold interval.

    A plain overlap test would count a chunk that only touches the gold
    interval for a fraction of a second, which inflates the score."""
    return any(g[0] <= (r["start"] + r["end"]) / 2 < g[1] for r in results[:k] for g in gold)
