"""Delayed feedback on paid tickets, independent of the historical optimizer."""

import numpy as np

from loto_enterprise.core.ranking import rank_by_score
from loto_enterprise.core.dynamic_winner import MIN_DAYS, WINDOW_DAYS, best_paid_method
from loto_enterprise.core.lr_dual_hits import day_split, prefer_simple
from loto_enterprise.core.lr_hybrid import HYBRID_NAMES
from loto_enterprise.core.lr_joint_selection import JointSelection, covered, validation_result


_VOTES = {
    "paid_share": "Ponderi zilnice după rezultatele pe bilet",
    "paid_bayes": "Estimare bayesiană pe variantele plătite",
}
DYNAMIC_NAMES = {
    "paid_floor": "Selector dinamic 5+ cu prag la 4+",
    "paid_consensus": "Consens dinamic 5+ cu prag la 4+",
}
CHRONO_NAMES = {**_VOTES, **DYNAMIC_NAMES}
ARMS = ("conditional_set_lr", "pairs_100", "pairs_55", "frequency_100", "multiscale",
        "pairs_55_patterns", "decay_104", "transitions", "consensus", "recent_pairs", *HYBRID_NAMES)


def daily_orders(rankings, series, days):
    """Budget-specific rules. Predict before scoring a whole calendar day.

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
    # Prefix i ends before draw i. The two selectors use whole days, counting
    # every paid draw, and the same ranking for all draws on a given date.
    totals = np.zeros((count, n+1, 3), dtype=np.int64)
    np.cumsum(hits[:, :, None] >= (4, 5, 6), axis=1, out=totals[:, 1:])
    ref = ARMS.index("frequency_100")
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
        for name, cost in zip(_VOTES, costs, strict=True):
            rank = rank_by_score(dict(enumerate((-cost).round(12).tolist(), 1)), data.shape[2])
            out[name].extend(rank.copy() for _ in range(end-left))
        if idx < MIN_DAYS:
            best, consensus = ref, out["paid_share"][-1]
        else:
            history = totals[:, left] - totals[:, starts[max(0, idx-WINDOW_DAYS)]]
            floor = max(int(history[ref, 0]), int(np.median(history[:, 0])))
            best = best_paid_method(history, (4, 5, 6), floor)
            # Only experts reaching the 4+ floor vote. A single rare 5+
            # cannot give one expert all the weight in a sparse window.
            eligible = history[:, 0] >= floor
            votes = (1. + history[:, 1]) * (1. + history[:, 0] - floor)
            score = votes[eligible] @ (1. / (positions[eligible] + 5.))
            consensus = rank_by_score(dict(enumerate(score.round(12).tolist(), 1)), data.shape[2])
        out["paid_floor"].extend(data[best, left].tolist() for _ in range(end-left))
        out["paid_consensus"].extend(consensus.copy() for _ in range(end-left))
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


def prefix_choice(calibration):
    """Choose from prefix data and first-day geometry alone, including ties."""
    def compare(field):
        old, new = (tuple(calibration[p + field]) for p in ("previous_", "selected_"))
        if len(old) != 2 or len(new) != 2 or min(*old, *new) < 0:
            raise ValueError("Sunt necesare ambele praguri la alegerea cronologică.")
        if any(b < a for a, b in zip(old, new)):
            return -1
        return int(old != new)

    geometry = compare("counts")
    if geometry > 0:
        return True, "coverage"
    if geometry < 0:
        return False, "coverage_loss"
    if compare("hits") > 0:
        return True, "training"
    return False, "retain"


def prefix_test(calibration, before, proposal):
    """Measure a single frozen decision independently of all promotion vetoes."""
    chosen, reason = prefix_choice(calibration)
    if len(before) != len(proposal) or not len(before):
        raise ValueError("Intervale incompatibile în controlul cronologic.")
    after = proposal if chosen else before
    if min(before) < 0 or min(proposal) < 0:
        raise ValueError("Lipsește o extragere în controlul cronologic.")
    return dict(version=1, start=calibration["evaluated"], reason=reason,
                reference=calibration["reference"], candidate=calibration["selected"],
                selected=calibration["selected" if chosen else "reference"],
                before=_counts(np.asarray(before)), after=_counts(np.asarray(after)),
                rows=len(before), previous_series=list(map(int, before)), selected_series=list(map(int, after)))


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


def chronological_selection(game, proof, candidates, references, days, rows_at, *,
                            reduced_keys=None, dynamic_keys=()):
    """Recreate the deployed choice first. Only the prefix can nominate a challenger."""
    earlier = {k: v for k, v in candidates.items() if k not in dynamic_keys}
    old = _frozen_test(game, proof, earlier, references, days, rows_at, reduced_keys=reduced_keys)
    if not dynamic_keys or "chronological" not in old:
        return old
    extra = {k: v for k, v in candidates.items() if k in dynamic_keys}
    # The benchmark of the incumbent on the last quarter must use its *prefix*
    # choice, not a winner selected after seeing those draws.
    base = dict(old, validation=proof["validation"])
    result = _frozen_test(game, base, extra, references, days, rows_at,
                          reduced_keys=reduced_keys, dynamic=True)
    result["chronological"]["incumbent"] = old["chronological"]
    return result


def _frozen_test(game, proof, candidates, references, days, rows_at, *, reduced_keys=None,
                 dynamic=False):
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
    if dynamic:
        # A strict 5+ gain in the whole replay or the predeclared test suffices.
        # Existing 4+/5+ floors on all windows and both coverage counts still apply.
        gain = check["accepted"] and (gain or _counts(proposed)[1] > race.floor[1])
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
    if dynamic:
        result["chronological"].update(version=3, gained_five=check["after"][1] > check["before"][1])
        result["prefix_test"] = prefix_test(evidence, before, after)
    for field in ("hybrid", "discovery"):
        if field in proof:
            result[field] = proof[field]
    return result
