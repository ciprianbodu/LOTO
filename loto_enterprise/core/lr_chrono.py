"""Delayed feedback on paid tickets, independent of the historical optimizer."""

import numpy as np

from loto_enterprise.core.ranking import rank_by_score
from loto_enterprise.core.lr_dual_hits import day_split, prefer_simple
from loto_enterprise.core.lr_hybrid import HYBRID_NAMES
from loto_enterprise.core.lr_joint_selection import JointSelection, covered, validation_result


CHRONO_NAMES = {
    "paid_share": "Ponderi zilnice după rezultatele pe bilet",
    "paid_bayes": "Estimare bayesiană pe variantele plătite",
}
ARMS = ("conditional_set_lr", "pairs_100", "pairs_55", "frequency_100", "multiscale",
        "pairs_55_patterns", "decay_104", "transitions", "consensus", "recent_pairs", *HYBRID_NAMES)


def daily_orders(rankings, series, days):
    """Two budget-specific rules. Predict before scoring a whole calendar day.

    One expert vote is one ranking, evaluated on the best paid row. Discount
    older results and average multiple draws on a date before updating. For
    the Bayesian rule a common beta prior shrinks rare hit rates toward the
    running mean across experts. The resulting votes are not calibrated odds.
    """
    dates = np.asarray(days)
    n = len(dates)
    data = np.asarray([rankings[k] for k in ARMS])
    hits = np.asarray([series[k] for k in ARMS])
    if (dates.ndim != 1 or np.any(dates[1:] < dates[:-1]) or data.ndim != 3
            or data.shape[1] != n+1 or hits.shape != (len(ARMS), n)
            or hits.dtype.kind not in "iu" or np.any((hits < 0) | (hits > 6))
            or data.dtype.kind not in "iu"
            or not np.all(np.sort(data, axis=2) == np.arange(1, data.shape[2]+1))):
        raise ValueError("Clasamentele și seriile zilnice trebuie să fie complete.")
    starts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1])+1, n] if n else [0]
    out = {k: [] for k in CHRONO_NAMES}
    count = len(ARMS)
    weights = np.full(count, 1/count)
    successes = np.zeros((count, 3))
    thresholds = np.array([3, 4, 5])
    age = 0.
    discount = 0.5**(1/52)
    for idx, left in enumerate(starts):
        end = starts[idx+1] if left < n else left+1
        if not np.all(data[:, left:end] == data[:, left:left+1]):
            raise ValueError("O zi cu extrageri multiple cere același clasament.")
        positions = np.argsort(data[:, left], axis=1)+1
        prior = (successes.mean(axis=0)+0.5)/(age+1.)
        rates = (successes+24*prior)/(age+24)
        support = (rates/prior) @ np.array([.1, .3, .6])
        support /= support.sum()
        # A Borda vote and a reciprocal-rank vote react differently to outliers.
        costs = (weights @ positions, -(support @ (1./(positions+5))))
        for name, cost in zip(CHRONO_NAMES, costs, strict=True):
            rank = rank_by_score(dict(enumerate((-cost).round(12).tolist(), 1)), data.shape[2])
            out[name].extend(rank.copy() for _ in range(end-left))
        if left == n:
            break
        observed = (hits[:, left:end, None] >= thresholds).mean(axis=1)
        reward = observed @ np.array([.05, .25, .70])
        weights *= np.exp(2*(reward-reward.max()))
        weights = .96 * weights / weights.sum() + .04/count
        successes = successes*discount + observed
        age = age*discount+1
    return out


def _counts(values):
    return [int(np.count_nonzero(values >= k)) for k in (4, 5)]


def _nominate(candidates, stop, *, tie_break=None):
    """Filter on prefix 4+, then rank by 5+ and 4+ before any tie-break."""
    stats = {k: (*_counts(v[:stop]), int((v[:stop] >= 3).sum())) for k, v in candidates.items()}
    floor = np.median([s[0] for s in stats.values()])
    order = {k: (five, four) for k, (four, five, _) in stats.items() if four >= floor}
    best = max(order.values())
    tied = {k: stats[k][2] for k, pair in order.items() if pair == best}
    if tie_break is not None and len(tied) > 1:
        return tie_break(tied, stop)
    return max(tied, key=tied.get)


def _auto_tie(game, tied, stop, rows_at, simple_keys):
    """Use the first unscored day's paid geometry, never its drawn numbers."""
    counts = {k: covered(game, rows_at(k, stop), 5) for k in tied}
    priority = prefer_simple(game)
    winner = max(tied, key=lambda k: (counts[k], priority and k in simple_keys, tied[k]))
    return winner, counts


def rolling_scores(candidates, references, days, *, tie_break=None):
    """Three non-overlapping checks after a warm-up, without post-test vetoes."""
    half = day_split(days)
    cuts = (day_split(days[:half]), half, half+day_split(days[half:]), len(days))
    records = []
    for left, right in zip(cuts, cuts[1:]):
        if not 0 < left < right:
            continue
        old = _nominate(references, left)
        new = _nominate(candidates, left, tie_break=tie_break)
        a, b = references[old][left:right], candidates[new][left:right]
        records.append(dict(start=left, stop=right, reference=old, selected=new,
                            before=_counts(a), after=_counts(b),
                            previous_series=a.tolist(), selected_series=b.tolist()))
    return records


def chronological_selection(game, proof, candidates, references, days, rows_at, *, reduced_keys=None):
    """Test one frozen rule. The holdout may veto it but cannot select another."""
    previous = proof.get("validation") or {}
    calibration = previous.get("calibration")
    if not calibration or not candidates or not references:
        return proof
    start, stop = proof["control_start"], proof["recent_start"]
    if not 0 < start < stop < len(days) or days[stop-1] == days[stop]:
        return proof
    trials = {k: np.asarray(v) for k, v in candidates.items()}
    direct = {k: np.asarray(v) for k, v in references.items()}
    for series in (*trials.values(), *direct.values()):
        if (series.shape != (len(days),) or series.dtype.kind not in "iu"
                or np.any((series < 0) | (series > 6))):
            raise ValueError("Lipsește o extragere în comparația cronologică.")
    # None means a manual comparison. A joint Auto run can contain only simple
    # candidates when the closest reduced scheme exceeds the price ceiling.
    auto = reduced_keys is not None
    simple_keys = trials.keys() - reduced_keys if auto else None
    decisions = {}

    def resolve(tied, at):
        # The last rolling block is also the final test. Reuse its prefix decision.
        if at not in decisions:
            key, counts = _auto_tie(game, tied, at, rows_at, simple_keys)
            decisions[at] = dict(selected=key, covered_5=counts, hits_3=tied)
        return decisions[at]["selected"]

    tie_break = resolve if auto else None
    nominee = _nominate(trials, stop, tie_break=tie_break)
    proposed = trials[nominee]
    first = rows_at(nominee, stop)
    counts = [covered(game, first, k) for k in (4, 5)]
    evidence = dict(selected=nominee, reference=calibration["selected"], evaluated=stop,
                    previous_hits=calibration["selected_hits"], previous_counts=calibration["selected_counts"],
                    selected_hits=_counts(proposed[:stop]), selected_counts=counts)
    before, after = previous["selected_series"], proposed[stop:]
    check = validation_result(evidence, before, after)
    check.update(previous_series=list(before), selected_series=after.tolist())
    gain = check["accepted"] and check["after"][1] > check["before"][1]
    race = JointSelection(game, proof["selected"], proof["selected_series"],
                          tuple(proof["selected_counts"]), start, stop, reduced_keys=reduced_keys)
    if gain:
        race.choose([(nominee, proposed)], lambda k: rows_at(k, -1))
    promoted = gain and race.selected == nominee
    selected = proposed.tolist() if promoted else proof["selected_series"]
    result = race.evidence()
    result.update(validation=check, previous_validation=previous, reference_series=proof["selected_series"],
                  selected_series=selected, proposed=nominee, chronological=dict(
                      version=1, promoted=promoted, gained_five=gain, candidate=nominee,
                      scores={k: _counts(v) for k, v in trials.items()},
                      rolling=rolling_scores(trials, direct, days, tie_break=tie_break)))
    if auto:
        policy = dict(prefer_simple=prefer_simple(game), ties={str(k): v for k, v in decisions.items()})
        result["chronological"].update(version=2, auto_policy=policy)
    for field in ("hybrid", "discovery"):
        if field in proof:
            result[field] = proof[field]
    return result
