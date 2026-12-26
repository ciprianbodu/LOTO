"""Causal likelihood detector for overlap patterns in unordered lottery draws.

Each component predicts the count of balls in a known set. Conditional on that
count it assigns equal mass to every compatible draw. Hypergeometric shrinkage
makes the initial distribution exactly uniform over all possible draws.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import comb, log
from operator import index

import numpy as np


PATTERN_NAMES = ("previous_day", "two_days_back", "four_days_back", "neighbors", "hot_16")
_WINDOW = 16
_PRIOR_MASS = 64.0


@dataclass(frozen=True, slots=True)
class PatternStep:
    """Natural log likelihood ratios against uniform, for one whole date."""

    log_ratio: float
    expert_log_ratios: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Forecast:
    reference: frozenset[int]
    ratios: np.ndarray
    excess_matches: float


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("expected an integer, received a boolean")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError("expected an integer") from exc


class OverlapPatternDetector:
    """One instance per urn. Pass all draws on a date in a single observe call.

    Number identifiers are 1-based. Predictions are unconditional inclusion
    probabilities, indexed by number minus one. The model begins updating the
    overlap experts after 16 full dates are available.
    """

    def __init__(self, universe: int, draw_size: int):
        self.universe = _integer(universe)
        self.draw_size = _integer(draw_size)
        if not 1 <= self.draw_size <= self.universe:
            raise ValueError("draw_size must be between 1 and universe")
        total = comb(self.universe, self.draw_size)
        self._null = np.zeros((self.universe + 1, self.draw_size + 1))
        for size, row in enumerate(self._null):
            for h in range(max(0, self.draw_size + size - self.universe),
                           min(self.draw_size, size) + 1):
                row[h] = comb(size, h) * comb(self.universe - size, self.draw_size - h) / total

        self._counts = np.zeros((len(PATTERN_NAMES), *self._null.shape))
        self._log_weights = np.full(len(PATTERN_NAMES), -log(len(PATTERN_NAMES)))
        self._history = deque(maxlen=_WINDOW)
        self._last_day = None
        self._forecast = None
        self.reset_evidence()

    def reset_evidence(self) -> None:
        """Start measuring a new period with the current predictive model."""
        self.log_evidence = 0.0
        self._expert_log_evidence = np.zeros(len(PATTERN_NAMES))

    @property
    def expert_log_evidence(self) -> tuple[float, ...]:
        return tuple(map(float, self._expert_log_evidence))

    @property
    def expert_weights(self) -> tuple[float, ...]:
        return tuple(map(float, np.exp(self._log_weights)))

    def _reference_sets(self):
        previous, two_back, four_back = (self._history[-lag][0] for lag in (1, 2, 4))
        neighbors = frozenset(
            adjacent for number in previous for adjacent in (number - 1, number + 1)
            if 1 <= adjacent <= self.universe and adjacent not in previous
        )
        # Each date contributes a total of draw_size to the frequency counts,
        # including when several draws share the same date.
        recent = np.sum([frequencies for _, frequencies in self._history], axis=0)
        ranked = np.argsort(-recent, kind="stable")
        hottest = frozenset(int(i) + 1 for i in ranked[:max(1, self.universe // 3)]
                            if recent[i] > 0)
        return previous, two_back, four_back, neighbors, hottest

    def _forecasts(self):
        if len(self._history) < _WINDOW:
            return ()
        if self._forecast is None:
            forecasts = []
            for expert, reference in enumerate(self._reference_sets()):
                size = len(reference)
                null = self._null[size]
                counts = self._counts[expert, size]
                n = counts.sum()
                ratios = np.ones_like(null)
                excess = 0.0
                if n and 0 < size < self.universe:
                    supported = null > 0
                    ratios[supported] = (_PRIOR_MASS + counts[supported] / null[supported]) / (_PRIOR_MASS + n)
                    # Prior contributes no excess over the uniform count mean.
                    uniform_mean = self.draw_size * size / self.universe
                    observed_sum = np.arange(self.draw_size + 1) @ counts
                    excess = float((observed_sum - n * uniform_mean) / (_PRIOR_MASS + n))
                forecasts.append(_Forecast(reference, ratios, excess))
            self._forecast = tuple(forecasts)
        return self._forecast

    def effects(self) -> tuple[float, ...]:
        """Expected excess matches versus uniform, per expert, for the next date."""
        forecasts = self._forecasts()
        if not forecasts:
            return (0.0,) * len(PATTERN_NAMES)
        return tuple(item.excess_matches for item in forecasts)

    def predict(self) -> np.ndarray:
        """Return a fresh array of per-number inclusion probabilities."""
        scores = np.full(self.universe, self.draw_size / self.universe)
        for weight, item in zip(self.expert_weights, self._forecasts()):
            if not item.excess_matches:
                continue
            # Spread the shift uniformly among reference members and its
            # opposite among nonmembers, preserving the fixed draw size.
            size = len(item.reference)
            inside = weight * item.excess_matches / size
            outside = -weight * item.excess_matches / (self.universe - size)
            scores += outside
            positions = [number - 1 for number in item.reference]
            scores[positions] += inside - outside
        return scores

    def _draw_set(self, row):
        numbers = tuple(map(_integer, row))
        draw = frozenset(numbers)
        if (len(numbers) != self.draw_size or len(draw) != self.draw_size or
                min(draw) < 1 or max(draw) > self.universe):
            raise ValueError("each draw must contain draw_size distinct numbers in range")
        return draw

    def observe(self, day, draws) -> PatternStep | None:
        """Score first, then learn. Dates must be strictly increasing.

        Within a date the evidence uses the arithmetic mean of its draw
        likelihood ratios. This has conditional null expectation one even
        if draws on that date are dependent, provided each is marginally
        uniform given earlier dates and the day's scheduled draw count.
        """
        if day is None or day != day or (self._last_day is not None and not day > self._last_day):
            raise ValueError("expected a nonmissing date later than the preceding date")
        rows = tuple(self._draw_set(row) for row in draws)
        if not rows:
            raise ValueError("expected at least one draw on the date")

        forecasts = self._forecasts()
        step = None
        if forecasts:
            ratios = []
            for expert, item in enumerate(forecasts):
                matches = [len(row & item.reference) for row in rows]
                fractions = np.bincount(matches, minlength=self.draw_size + 1) / len(rows)
                ratios.append(float(fractions @ item.ratios))
                self._counts[expert, len(item.reference)] += fractions
            expert_logs = np.log(ratios)
            posterior = self._log_weights + expert_logs
            log_ratio = float(np.logaddexp.reduce(posterior))
            self._log_weights = posterior - log_ratio
            self.log_evidence += log_ratio
            self._expert_log_evidence += expert_logs
            step = PatternStep(log_ratio, tuple(map(float, expert_logs)))

        union = frozenset().union(*rows)
        frequencies = np.zeros(self.universe)
        for row in rows:
            frequencies[[number - 1 for number in row]] += 1
        self._history.append((union, frequencies / len(rows)))
        self._last_day = day
        self._forecast = None
        return step
