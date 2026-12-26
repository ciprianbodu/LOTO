"""Exact unions on the next paid ticket, constrained by a paired historical replay."""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np

from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_dual_hits import prefer_simple


@lru_cache(maxsize=3)
def _pair_index(maximum):
    """One bit per unordered pair, and all incident pair bits for each ball."""
    incident = {1 << n: 0 for n in range(maximum)}
    pairs = {}
    for i, (a, b) in enumerate(combinations(incident, 2)):
        bit = 1 << i
        pairs[a | b] = bit
        incident[a] |= bit
        incident[b] |= bit
    return pairs, incident


def _count_extensions(seeds, maximum, width):
    """Assign each draw to the first qualifying subset it contains.

    Each bit represents one possible extension (a ball or an unordered pair).
    Index prior subsets by the balls they have in common with the current
    subset. If a prior subset needs just one more ball, block all extensions
    containing that ball. If it needs two, block only that pair. More than
    two cannot fit. OR counts collisions with multiple subsets only once.
    """
    if width not in (1, 2):
        raise ValueError("Se pot adăuga doar una sau două bile.")
    pairs, incident = _pair_index(maximum) if width == 2 else ({}, {})
    one_missing = {}
    two_missing = {}
    total = 0
    possibilities = comb(maximum, width)
    for seed in seeds:
        mask = sum(seed)
        blocked = 0
        for ball in seed:
            core = mask ^ ball
            previous = one_missing.get(core, 0)
            # Extensions must also be disjoint from this subset.
            forbidden = previous | (incident[ball] if width == 2 else ball)
            blocked |= forbidden
            one_missing[core] = forbidden
        if width == 2:
            for a, b in combinations(seed, 2):
                pair = a | b
                core = mask ^ pair
                previous = two_missing.get(core, 0)
                blocked |= previous
                two_missing[core] = previous | pairs[pair]
        total += possibilities - blocked.bit_count()
    return total


def covered(game, rows, threshold):
    """Count all draws containing a qualifying subset, counting each draw once.

    For 5/40 extend a five-number line by any sixth ball. At Joker only
    the five primary balls enter these two thresholds.
    """
    lot = require_lottery(game, "RO")
    if threshold not in (4, 5) or not rows:
        raise ValueError("Sunt necesare variante jucate și pragul 4 sau 5.")
    seeds = set()
    for row in rows:
        if len(row) != lot.pick_n or len(set(row)) != lot.pick_n or min(row) < 1 or max(row) > lot.max_n:
            raise ValueError("Variantă nevalidă pentru calculul acoperirii.")
        bits = sorted(1 << (int(n) - 1) for n in row)
        seeds.update(combinations(bits, threshold))
    if threshold == lot.draw_n:
        return len(seeds)
    return _count_extensions(seeds, lot.max_n, lot.draw_n - threshold)


def main_rows(plan):
    from loto_enterprise.core.lr_played_portfolio import expand_plan
    return [numbers for numbers, _, _ in expand_plan(plan).variants]


def coverage(plan):
    rows = main_rows(plan)
    return covered(plan["game"], rows, 4), covered(plan["game"], rows, 5)


def _hits(values):
    return tuple(int(np.count_nonzero(values >= k)) for k in (4, 5))


class JointSelection:
    """Compare only complete, equally long replays at an unchanged price ceiling."""

    def __init__(self, game, name, values, counts, split, recent=None, *, reduced_keys=None):
        lot = require_lottery(game, "RO")
        self.game = game
        self.reduced_keys = reduced_keys if prefer_simple(game) else None
        self.denominator = comb(lot.max_n, lot.draw_n)
        self.split = split
        previous = np.asarray(values, dtype=np.int16)
        if previous.ndim != 1 or not previous.size or np.any((previous < 0) | (previous > lot.pick_n)):
            raise ValueError("Istoricul de referință este incomplet.")
        self.n = len(previous)
        self.floor = _hits(previous)
        self.recent = split if recent is None else recent
        if not 0 <= split <= self.recent < self.n:
            raise ValueError("Intervalele de control nu respectă ordinea extragerilor.")
        self.control = _hits(previous[split:])
        self.tail = _hits(previous[self.recent:])
        self.counts = counts
        self.validation = None
        self.selected = self.reference = name
        self.score = (*reversed(self.floor), *reversed(counts))
        self.attempted = self.eligible = self.checked = 0

    def choose(self, candidates, rows_for):
        """Rank on 5+, then 4+, with both exact coverage counts as tie breaks.

        In mixed 6/49 and 5/40 comparisons a simple ticket wins an exact
        cross-type tie. Otherwise keep the incumbent. Never lose at 4+ or
        5+ over the full period, its second half, its last quarter or on the next ticket.
        """
        pool = {}
        for name, series in candidates:
            self.attempted += 1
            if name == self.reference:
                continue
            values = np.asarray(series)
            if values.shape != (self.n,) or np.any(values < 0):
                continue
            four, five = _hits(values)
            if four < self.floor[0] or five < self.floor[1]:
                continue
            control = _hits(values[self.split:])
            if control[0] < self.control[0] or control[1] < self.control[1]:
                continue
            tail = _hits(values[self.recent:])
            if tail[0] < self.tail[0] or tail[1] < self.tail[1]:
                continue
            pool[name] = (five, four)
        self.eligible += len(pool)
        for name in sorted(pool, key=pool.get, reverse=True):
            pair = pool[name]
            if pair < self.score[:2]:
                break
            rows = rows_for(name)
            self.checked += 1
            five = covered(self.game, rows, 5)
            if five < self.counts[1] or (*pair, five) < self.score[:3]:
                continue
            four = covered(self.game, rows, 4)
            score = (*pair, five, four)
            simple_tie = (score == self.score and self.reduced_keys is not None
                          and self.selected in self.reduced_keys and name not in self.reduced_keys)
            if four >= self.counts[0] and (score > self.score or simple_tie):
                self.selected, self.score = name, score
        return self.selected

    def activate(self, validation):
        self.validation = validation
        if not validation["accepted"]:
            self.selected = self.reference
            self.score = (*reversed(self.floor), *reversed(self.counts))
        return self.selected

    def evidence(self):
        return dict(reference=self.reference, selected=self.selected, evaluated=self.n, validation=self.validation,
                    control_start=self.split, recent_start=self.recent, denominator=self.denominator,
                    candidates=self.attempted,
                    eligible=self.eligible, checked=self.checked, previous_hits=list(self.floor),
                    selected_hits=list(reversed(self.score[:2])), previous_counts=list(self.counts),
                    selected_counts=list(reversed(self.score[2:])))


def validation_result(calibration, before, after):
    """The last block can block promotion, never elect a runner-up."""
    baseline, proposal = np.asarray(before), np.asarray(after)
    if baseline.shape != proposal.shape or baseline.ndim != 1 or not baseline.size:
        raise ValueError("Intervalele de verificare diferă.")
    old, new = _hits(baseline), _hits(proposal)
    accepted = bool(np.all(baseline >= 0) and np.all(proposal >= 0)
                    and all(y >= x for x, y in zip(old, new)))
    return dict(accepted=accepted, calibration=calibration, rows=len(before),
                before=list(old), after=list(new))
