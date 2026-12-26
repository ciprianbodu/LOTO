"""Main-urn LR candidates. Build all rankings once per history and reuse across layouts."""

from operator import index

import numpy as np

from loto_enterprise.benchmark.methods_common import indicator
from loto_enterprise.benchmark.methods_compact import _daily_rates, _multiscale_scores
from loto_enterprise.core.ranking import rank_by_score


def _rank(values):
    return rank_by_score(dict(enumerate(values.tolist(), 1)), len(values))


def _pair_rank(counts):
    # The diagonal counts individual balls. Off-diagonal entries count the
    # number of draws containing a pair, as in PairRank649, including doubles.
    pairs = counts.copy()
    np.fill_diagonal(pairs, 0)
    return _rank(pairs.max(axis=1))


def _blend(pairs, patterns):
    # Equal weight on rank, not on incompatible raw scores. Higher labels
    # break ties exactly as in rank_by_score for each component.
    if len(patterns) != len(pairs) or set(patterns) != set(pairs):
        raise ValueError("Invalid pattern ranking")
    scores = {ball: -position for position, ball in enumerate(pairs)}
    for position, ball in enumerate(patterns):
        scores[ball] -= position
    return rank_by_score(scores, len(pairs))


def additional_rankings(matrix, maximum, bounds, start, base):
    """Rank the next complete day. Each day contributes unit weight, even on double draws."""
    data = np.asarray(matrix)
    rates, fair = _daily_rates(data, maximum, np.asarray(bounds), all_days=True)
    days = np.append(np.flatnonzero(np.asarray(bounds) == np.arange(len(data))), len(data))
    if start not in days or not 0 < start <= len(data):
        raise ValueError("Prima extragere trebuie să înceapă o zi nouă.")
    results = {m: [] for m in ("decay_104", "transitions", "consensus", "recent_pairs")}
    # A year at two draws/week. The transition counts are smoothed toward
    # the marginal frequencies with a prior of one quarter (26 draw days).
    decay = .5 ** (1 / 104)
    recent = np.zeros(maximum)
    pairs = np.zeros((maximum, maximum))
    transitions = np.zeros_like(pairs)
    totals = np.zeros(maximum)
    one_hot = indicator(data, maximum).astype(float)
    for day, stop in enumerate(days[1:], 1):
        last = rates[day - 1]
        recent = recent * decay + last
        totals += last
        block = one_hot[days[day - 1]:stop]
        pairs *= decay
        pairs += block.T @ block / len(block)
        if day > 1:
            transitions += np.outer(rates[day - 2], last)
        if stop < start:
            continue
        marginal = (totals + 26 * fair) / (day + 26)
        conditional = (transitions + 26 * marginal) / (totals - last + 26)[:, None]
        votes = np.zeros(maximum)
        for key in ("conditional_set_lr", "pairs_55", "frequency_100", "multiscale"):
            order = base[key][stop - start]
            votes[np.asarray(order) - 1] += np.arange(maximum, 0, -1)
        daily = dict(decay_104=_rank(recent), transitions=_rank(last @ conditional),
                     consensus=_rank(votes), recent_pairs=_pair_rank(pairs))
        repeat = int(days[day + 1] - stop) if stop < len(data) else 1
        for key, ranking in daily.items():
            results[key].extend(ranking.copy() for _ in range(repeat))
    return results


def candidate_rankings(matrix, maximum, bounds, start, *, pattern_rankings=None) -> dict[str, list[list[int]]]:
    """Return one full ranking per draw from start, then the next ranking.

    bounds[i] is the first row of the calendar day containing i. Every draw
    on a day uses the same strict prefix. A 55% window is measured in draws,
    rounded back to the start of the first included date. frequency_100 is
    unweighted per-draw frequency. Multiscale uses the project's daily rates.

    Optionally supply the matching strict-prefix output of lr_pattern_auto._series
    to add a rank-sum blend, avoiding another run of the probability model.
    """
    data, cutoffs = np.asarray(matrix), np.asarray(bounds)
    if (data.ndim != 2 or data.dtype.kind not in "iu" or not 2 <= data.shape[1] < maximum
            or isinstance(start, (bool, np.bool_))):
        raise ValueError("Invalid main-urn history")
    start = index(start)
    # This validates all draws and date boundaries. Each rate is local to
    # one day, so only rates[:day] can be read when forecasting that day.
    rates, fair = _daily_rates(data, maximum, cutoffs, all_days=True)
    n = len(data)
    if not 0 < start <= n or (start < n and cutoffs[start] != start):
        raise ValueError("Expected a complete day with prior history")
    if pattern_rankings is not None and len(pattern_rankings) != n - start + 1:
        raise ValueError("Misaligned pattern rankings")

    starts = np.append(np.flatnonzero(cutoffs == np.arange(n)), n)
    hits = indicator(data, maximum).astype(np.int64)
    all_counts = np.zeros((maximum, maximum), dtype=np.int64)
    recent = np.zeros_like(all_counts)
    previous = left = 0
    results = {key: [] for key in ("pairs_100", "pairs_55", "frequency_100", "multiscale")}
    if pattern_rankings is not None:
        results["pairs_55_patterns"] = []

    for day in range(int(np.searchsorted(starts, start)), len(starts)):
        stop = int(starts[day])
        added = hits[previous:stop]
        counts = added.T @ added
        all_counts += counts
        recent += counts
        new_left = int(cutoffs[stop - max(1, int(stop * 0.55))])
        if new_left > left:
            expired = hits[left:new_left]
            recent -= expired.T @ expired
            left = new_left
        previous = stop

        daily = {
            "pairs_100": _pair_rank(all_counts),
            "pairs_55": _pair_rank(recent),
            "frequency_100": _rank(all_counts.diagonal()),
            "multiscale": rank_by_score(_multiscale_scores(rates[:day], fair), maximum),
        }
        if pattern_rankings is not None:
            daily["pairs_55_patterns"] = _blend(daily["pairs_55"], pattern_rankings[stop - start])
        repeat = int(starts[day + 1]) - stop if stop < n else 1
        for key, ranking in daily.items():
            results[key].extend(ranking.copy() for _ in range(repeat))
    return results
