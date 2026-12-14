"""Incremental, experimental co-occurrence ranking for Romanian 6/49."""

from collections import Counter
from collections.abc import Iterable
from heapq import nlargest
from itertools import combinations
from numbers import Integral

from covering.lr_pool_ranking import rank_lr_pool
from loto_enterprise.core.ranking import rank_by_score
from loto_enterprise.core.score_validation import has_usable_score_variance


def _day_key(draws: Iterable[Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    """Validate a whole day and ignore ball and within-day draw ordering."""
    try:
        rows = [tuple(row) for row in draws]
    except TypeError as exc:
        raise ValueError("Ziua trebuie să conțină extrageri 6/49.") from exc
    if not rows:
        raise ValueError("Lipsește extragerea zilei.")
    seen = set()
    for row in rows:
        if (
            len(row) != 6
            or any(
                isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 49
                for n in row
            )
            or len(set(row)) != 6
        ):
            raise ValueError("O extragere 6/49 necesită șase întregi distincți între 1 și 49.")
        values = tuple(sorted(map(int, row)))
        if values in seen:
            raise ValueError("Extragere 6/49 duplicată în aceeași zi.")
        seen.add(values)
    return tuple(sorted(seen))


class PairRank649:
    """Rank before a draw day, then ingest all its draws together.

    Walking pairs in descending frequency first encounters each ball at
    its strongest pair. Maintaining that maximum avoids sorting 1,176
    pairs at every cutoff. Equal counts have equal strength, leaving all
    ball tie-breaking to the shared ranking functions.
    """

    def __init__(self):
        self._days: Counter[tuple[tuple[int, ...], ...]] = Counter()
        self._counts: Counter[tuple[int, int]] = Counter()
        self._strongest = dict.fromkeys(range(1, 50), 0)

    def add_day(self, draws: Iterable[Iterable[int]]) -> None:
        """Count each pair once per draw, including supplementary draws."""
        day = _day_key(draws)
        self._days[day] += 1
        for values in day:
            for pair in combinations(values, 2):
                self._counts[pair] += 1
                count = self._counts[pair]
                for n in pair:
                    self._strongest[n] = max(self._strongest[n], count)

    def remove_day(self, draws: Iterable[Iterable[int]]) -> None:
        """Expire a complete day, recomputing only potentially reduced maxima."""
        day = _day_key(draws)
        if day not in self._days:
            raise ValueError("Ziua nu se regăsește integral în istoricul de perechi.")
        self._days[day] -= 1
        if not self._days[day]:
            del self._days[day]
        affected = set()
        for values in day:
            for pair in combinations(values, 2):
                count = self._counts[pair]
                affected.update(n for n in pair if self._strongest[n] == count)
                self._counts[pair] -= 1
                if not self._counts[pair]:
                    del self._counts[pair]
        for n in affected:
            self._strongest[n] = max(
                self._counts.get((n, m) if n < m else (m, n), 0)
                for m in self._strongest if m != n
            )

    def _scores(self) -> dict[int, int]:
        if not has_usable_score_variance(self._strongest):
            raise ValueError("Istoricul nu diferențiază numerele după frecvența perechilor.")
        return self._strongest

    def ranking(self) -> list[int]:
        """Rank all 49 balls, including unseen balls with score zero."""
        return rank_by_score(self._scores(), 49)

    def pool(self) -> list[int]:
        """Return the nine numbers for LR code 48 in ticket order."""
        return sorted(rank_lr_pool(self._scores(), 9))

    def leaders(self) -> list[tuple[int, int, int]]:
        """Return five observed pairs for display, ordered by count then labels."""
        if not self._counts:
            raise ValueError("Lipsesc perechile din istoric.")
        best = nlargest(5, self._counts, key=lambda pair: (self._counts[pair], pair))
        return [(a, b, self._counts[a, b]) for a, b in best]
