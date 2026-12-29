"""Long Joker replay on real single-scheme positions, with two prior-day decisions."""
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from numbers import Integral

import numpy as np

from covering.lr_pool_ranking import select_ranked_lr_pool
from loto_enterprise.core.lr_chrono import ARMS, daily_orders
from loto_enterprise.core.lr_integral_floor import joker_routes
from loto_enterprise.core.lr_played_portfolio import expand_plan


EXTENDED = "joker_extended_26"
LABEL = "Consens sau vot zilnic pe istoricul extins"
# These are warm-up lengths, never offsets counted backwards from the last draw.
RANK_WARMUP = 150
SCORE_WARMUP = 100
WINDOW = 26


def has_warmup(bounds, start):
    """Make sure both warm-ups fit before the UI replay, using whole dates."""
    first = next((i for i in range(RANK_WARMUP, start) if bounds[i] == i), start)
    return start - first >= SCORE_WARMUP


def consensus_routes(days, incumbent, consensus):
    """Use consensus after a lead of one full day at 3+ over the last 26 dates."""
    dates = list(days)
    if (len(incumbent) != len(dates) or len(consensus) != len(dates)
            or any(a > b for a, b in zip(dates, dates[1:]))
            or any(not isinstance(x, Integral) or isinstance(x, bool) or not 0 <= x <= 5
                   for seq in (incumbent, consensus) for x in seq)):
        raise ValueError("Rezultate Joker incomplete sau zile în ordine greșită.")
    cumulative = [Fraction(0)]
    decisions = []
    for _, group in groupby(range(len(dates)), key=dates.__getitem__):
        use_consensus = cumulative[-1] - cumulative[max(0, len(cumulative)-1-WINDOW)] >= 1
        delta = count = 0
        for i in group:
            decisions.append(use_consensus)
            delta += int(consensus[i] >= 3) - int(incumbent[i] >= 3)
            count += 1
        cumulative.append(cumulative[-1]+Fraction(delta, count))
    return decisions + [cumulative[-1]-cumulative[max(0, len(cumulative)-1-WINDOW)] >= 1]


def _hits(seq):
    return [int(np.count_nonzero(seq >= k)) for k in (4, 5)]


@lru_cache(maxsize=2)
def _history(data, cuts):
    from loto_enterprise.core import lr_pattern_auto as pattern

    matrix = np.frombuffer(data, dtype=np.int64).reshape(-1, 5)
    bounds = np.frombuffer(cuts, dtype=np.int64)
    first = next(i for i in range(RANK_WARMUP, len(bounds)) if bounds[i] == i)
    ranks = pattern._daily_rankings(matrix, 45, bounds, first)
    ranks.update(pattern.hybrid_rankings(matrix, 45, bounds, first, ranks))
    return first, matrix[first:], bounds[first:], ranks


@lru_cache(maxsize=12)
def _replay(data, cuts, width, positions):
    """The cache key includes every main draw, day boundary and paid position."""
    first, draws, days, ranks = _history(data, cuts)
    start = next(i for i in range(SCORE_WARMUP, len(days)) if days[i] == first+i)
    index = np.array(positions)-1
    drawn = np.zeros((len(draws), 46), dtype=bool)
    draw_index = np.arange(len(draws))[:, None]
    drawn[draw_index, draws] = True

    def paid(orders):
        pools = np.array([sorted(select_ranked_lr_pool(order, width)) for order in orders[:-1]])
        present = drawn[draw_index, pools]
        return present[:, index].sum(axis=2).max(axis=1)

    direct = {arm: paid(ranks[arm]) for arm in ARMS}
    daily = daily_orders(ranks, direct, days)
    prefix = direct["frequency_100"]
    votes = paid(daily["paid_share"])
    routes = joker_routes(days, prefix, votes)
    existing = np.where(routes[:-1], votes, prefix)
    consensus = paid(daily["paid_consensus"])
    use = consensus_routes(days, existing, consensus)
    selected = np.where(use[:-1], consensus, existing)
    orders = tuple(tuple(daily["paid_consensus"][i] if use[i] else
                         daily["paid_share"][i] if routes[i] else ranks["frequency_100"][i])
                   for i in range(len(draws)+1))
    # A baseline is comparable only if its exact method can be replayed.
    comparators = {**direct, "paid_share": votes, "paid_consensus": consensus,
                   "joker_share_26": existing}
    stats = {k: _hits(seq[start:]) for k, seq in comparators.items()}
    return first, start, orders, selected, existing, stats, use[-1]


def extended_orders(recipe, matrix, bounds, start):
    """Keep feedback from earlier dates when the UI requests only the WFV suffix."""
    x = np.asarray(matrix)
    dates = np.asarray(bounds)
    if (x.ndim != 2 or x.shape[1] != 5 or dates.shape != (len(x),)
            or x.dtype.kind not in "iu" or dates.dtype.kind not in "iu"
            or not RANK_WARMUP+SCORE_WARMUP <= start < len(x) or dates[start] != start
            or np.any((x < 1) | (x > 45)) or np.any(np.diff(np.sort(x, axis=1), axis=1) == 0)):
        raise ValueError("Istoric Joker extins nevalid.")
    starts = np.r_[np.flatnonzero(dates == np.arange(len(dates))), len(x)]
    if not np.array_equal(dates, np.repeat(starts[:-1], np.diff(starts))):
        raise ValueError("Limitele zilelor Joker sunt nevalide.")
    plan = recipe.place(range(1, recipe.width+1), tuple(range(1, recipe.slots+1)))
    positions = tuple(tuple(row) for row, _, _ in expand_plan(plan).variants)
    first, cut, orders, scores, previous, stats, next_use = _replay(
        x.astype(np.int64, copy=False).tobytes(), dates.astype(np.int64, copy=False).tobytes(),
        recipe.width, positions)
    if start < first + cut:
        raise ValueError("Istoricul Joker nu acoperă încălzirea selectorului.")
    ev = dict(version=1, start=first+cut, evaluated=len(scores)-cut,
              after=_hits(scores[cut:]), vote26=_hits(previous[cut:]),
              comparisons={k:list(v) for k,v in stats.items()},
              next_source="paid_consensus" if next_use else "joker_share_26",
              suffix=scores[start-first:].tolist())
    return [list(row) for row in orders[start-first:]], ev


def compare_extended(proof, key, values, evidence, incumbent, counts):
    """Compare like-for-like history, the current replay and exact next-ticket coverage."""
    before = evidence["comparisons"].get(incumbent)
    if evidence["suffix"] != list(values) or len(values) != proof["evaluated"]:
        raise ValueError("Seria Joker extinsă diferă de variantele efectiv jucate.")
    windows = [[_hits(np.asarray(seq[i:])) for seq in (proof["selected_series"], values)]
               for i in (0, proof["control_start"], proof["recent_start"])]
    after = evidence["after"]
    result = dict(start=evidence["start"], evaluated=evidence["evaluated"], before=before,
                  after=after, vote26=evidence["vote26"], windows=windows,
                  next_source=evidence["next_source"], promoted=False, candidate=key)
    out = dict(proof, joker_extended=result)
    if before is None:
        result["status"] = "unmatched"
    elif after[1] <= before[1] or after[0] < before[0]:
        result["status"] = "extended"
    elif any(x < y for old,new in windows for x,y in zip(new,old)):
        result["status"] = "history"
    elif any(x < y for x,y in zip(counts,proof["selected_counts"])):
        result["status"] = "coverage"
    else:
        result.update(status="activated", promoted=True)
        out.update(reference=proof["selected"], reference_series=proof["selected_series"],
                   previous_hits=proof["selected_hits"], previous_counts=proof["selected_counts"],
                   selected=key, selected_series=list(map(int,values)), proposed=key,
                   selected_hits=windows[0][1], selected_counts=list(counts))
    return out
