"""Compare paid rows at one budget. Never exchange an existing 4+ hit for a 5+ hit."""
import numpy as np


def prefer_simple(game):
    """Joker keeps both ticket types on equal terms."""
    return game in ("6/49", "5/40")


def hit_order(score):
    """Original objective, used to reconstruct the pre-upgrade winner."""
    return tuple(score[f"ticket_{k}plus"] for k in (4, 5, 6, 3))


def dual_winner(scores, baseline, *, other_floor=0, preferred=()):
    """Require the old best 4+ count, then maximize 5+ and finally 4+.

    The other ticket type can impose a higher floor. When that is unreachable,
    retain the local winner for reporting. It cannot win the overall contest.
    A stable reference breaks ties ahead of the unrelated 3+ count.
    """
    if not scores:
        raise ValueError("Lipsește comparația pe variante plătite.")
    reference = max(baseline, key=lambda k: hit_order(scores[k]), default=None)
    if reference is None:
        raise ValueError("Lipsește rezultatul de referință pentru 4+.")
    floor = scores[reference]["ticket_4plus"]
    if max(s["ticket_4plus"] for s in scores.values()) >= other_floor:
        floor = max(floor, other_floor)

    return best_at_floor(scores, floor, preferred), reference


def best_at_floor(scores, floor, preferred=()):
    """Choose over a common floor even when the original plan has been replaced."""
    def key(k):
        four, five, six, three = hit_order(scores[k])
        return five, four, six, k in preferred, three

    return max((k for k in scores if scores[k]["ticket_4plus"] >= floor), key=key)


def day_split(days):
    """Split only at a change of calendar day. Return zero without two distinct days."""
    unique = tuple(dict.fromkeys(days))
    return list(days).index(unique[len(unique) // 2]) if unique else 0


def hit_counts(values):
    a = np.asarray(values, dtype=np.int16)
    return {f"ticket_{k}plus": int(np.count_nonzero(a >= k)) for k in (3, 4, 5, 6)}


def promotion_check(series, cut):
    """Historical rollout filter. The later block is used for the veto, not as a test of it.

    Each value is (earlier candidate, stable tie-break, ordered best paid row hits).
    -1 denotes a missing prediction, which cannot enter the calibration contest.
    """
    lengths = {len(values) for _, _, values in series.values()}
    if len(lengths) != 1 or cut < 1 or cut >= next(iter(lengths)):
        return dict(accepted=False, reason="insufficient_history")
    scores, baseline, preferred = {}, [], set()
    for key, (original, stable, values) in series.items():
        left = np.asarray(values[:cut], dtype=np.int16)
        if np.any(left < 0):
            continue
        scores[key] = hit_counts(left)
        if original:
            baseline.append(key)
        if stable:
            preferred.add(key)
    if not baseline:
        return dict(accepted=False, reason="missing_baseline")
    challenger, previous = dual_winner(scores, baseline, preferred=preferred)
    old, new = (series[k][2][cut:] for k in (previous, challenger))
    before, after = hit_counts(old), hit_counts(new)
    accepted = min(new) >= 0 and all(y >= x for x, y in zip(hit_order(before)[:2], hit_order(after)[:2]))
    return dict(accepted=bool(accepted), selection_n=cut, control_n=len(old), previous=previous,
                candidate=challenger, before=before, after=after)
