"""Prequential lottery diagnostics with exact fixed-size draw probabilities.

All updates wait for a complete date. The ensemble predicts an unordered
set of distinct numbers. Its likelihood is evaluated BEFORE updating the
models. The separate LR Auto selector compares paid tickets using these ranks.
"""

from math import comb, log

import numpy as np


MODEL_NAMES = ("uniform", "long", "recent", "transition", "repeat")
VERSION = "conditional-set-v1"
SHARE = 0.02
# Give each stream one primary test (the mixture). Individual components
# and ticket counts are exploratory, never separate chances to pass.
ALPHA = 0.05


def _elementary(weights, size):
    """Prefix elementary symmetric polynomials for each row of weights."""
    rows, width = weights.shape
    table = np.zeros((size + 1, rows, width + 1))
    table[0] = 1.0
    for degree in range(1, size + 1):
        table[degree, :, 1:] = np.cumsum(weights * table[degree - 1, :, :-1], axis=1)
    return table


def set_distribution(weights, size):
    """For P(S) proportional to product(w[i] for i in S), return marginals and Z."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or not 1 <= size <= w.shape[1] or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Invalid draw size or weights")
    left = _elementary(w, size)
    right = _elementary(w[:, ::-1], size - 1)
    z = left[size, :, -1]
    # The other size-1 balls are split between the positions before and after i.
    without = (left[:size, :, :-1] * right[::-1, :, -2::-1]).sum(axis=0)
    return w * without / z[:, None], z


class _Patterns:
    def __init__(self, maximum, size):
        self.maximum, self.size = maximum, size
        self.fair = size / maximum
        self.days = 0
        self.sum = np.zeros(maximum)
        self.recent = np.zeros(maximum)
        self.mass = 0.0
        self.transition = np.zeros((maximum, maximum))
        self.exposure = np.zeros(maximum)
        self.previous = np.zeros(maximum, dtype=bool)
        self.repeat_hits = np.zeros(2)
        self.repeat_trials = np.zeros(2)
        self.weights = np.full(len(MODEL_NAMES), 1.0 / len(MODEL_NAMES))

    def predict(self):
        # Fixed priors, centred on the fair inclusion probability. The short
        # component discounts by calendar of draw days, not by CSV row count.
        p = self.fair
        uniform = np.full(self.maximum, p)
        long = (self.sum + 200 * p) / (self.days + 200)
        recent = (self.recent + 64 * p) / (self.mass + 64)
        transition = uniform
        repeat = uniform
        if self.days:
            active = self.previous
            conditional = (self.transition[active] + 80 * p) / (self.exposure[active, None] + 80)
            transition = conditional.mean(axis=0)
            rates = (self.repeat_hits + 128 * p) / (self.repeat_trials + 128)
            repeat = np.where(active, rates[1], rates[0])
        base = np.stack((uniform, long, recent, transition, repeat))
        # Conditional Bernoulli odds, divided by fair odds for numerical scale.
        odds = base * (1 - p) / (p * (1 - base))
        marginals, z = set_distribution(odds, self.size)
        return self.weights @ marginals, odds, z

    def observe(self, indices, odds, z):
        hits = np.zeros((len(indices), self.maximum))
        hits[np.arange(len(indices))[:, None], indices] = 1
        day = hits.mean(axis=0)
        if self.days:
            self.exposure[self.previous] += 1
            self.transition[self.previous] += day
            for i, group in enumerate((~self.previous, self.previous)):
                self.repeat_trials[i] += group.sum()
                self.repeat_hits[i] += day[group].sum()
        self.previous = day > 0
        self.sum += day
        decay = 0.5 ** (1 / 32)
        self.recent = decay * self.recent + day
        self.mass = decay * self.mass + 1
        self.days += 1
        # Both the component parameters and mixing weights remain frozen
        # across simultaneous draws. Update only after grading the last one.
        ratios = odds[:, indices].prod(axis=2) * (comb(self.maximum, self.size) / z)[:, None]
        blend = self.weights @ ratios
        log_ratios = np.log(ratios)
        logits = np.log(self.weights) + log_ratios.sum(axis=1)
        posterior = np.exp(logits - logits.max())
        self.weights = (1 - SHARE) * posterior / posterior.sum() + SHARE / len(posterior)
        return hits, np.log(blend), log_ratios


def evaluate_patterns(matrix, cutoffs, maximum, test_start, *, streams):
    """Evaluate the mixture against a uniform draw, retaining each strict-prefix prediction.

    Under the conditional uniform null, the product of the mixture-to-null
    likelihood ratios has expectation one. The single fixed-window threshold
    is adjusted across the number of registered streams, without assuming
    independence between different lotteries. Other scores are diagnostics.
    """
    data = np.asarray(matrix)
    bounds = np.asarray(cutoffs)
    if (data.ndim != 2 or data.dtype.kind not in "iu" or not 1 <= data.shape[1] < maximum
            or not np.all((data >= 1) & (data <= maximum))
            or np.any(np.diff(np.sort(data, axis=1), axis=1) == 0)):
        raise ValueError("Invalid draw matrix")
    n, size = data.shape
    starts = np.arange(n)
    if (bounds.shape != (n,) or bounds.dtype.kind not in "iu" or not 0 < test_start < n
            or bounds[0] != 0 or bounds[test_start] != test_start or streams < 1
            or not np.array_equal(bounds, np.maximum.accumulate(np.where(bounds == starts, starts, -1)))):
        raise ValueError("Invalid date boundaries or analysis window")
    history = np.empty((n - test_start, maximum))
    losses = np.zeros(2)
    log_ratio = 0.0
    components = np.zeros(len(MODEL_NAMES))
    model = _Patterns(maximum, size)
    days = np.flatnonzero(bounds == starts)
    for begin, end in zip(days, np.append(days[1:], n), strict=True):
        forecast, odds, normalizer = model.predict()
        hits, evidence, scores = model.observe(data[begin:end] - 1, odds, normalizer)
        if begin >= test_start:
            history[begin - test_start:end - test_start] = forecast
            log_ratio += float(evidence.sum())
            components += scores.sum(axis=1)
            losses[0] += np.square(hits - forecast).sum()
            losses[1] += np.square(hits - model.fair).sum()
    future, _, _ = model.predict()
    threshold = log(streams / ALPHA)
    return {
        "version": VERSION, "n": n - test_start, "training_rows": test_start,
        "sample_space": comb(maximum, size), "fair": model.fair,
        "brier": float(losses[0] / history.size), "uniform_brier": float(losses[1] / history.size),
        "log_ratio": log_ratio, "log_threshold": threshold, "streams": streams,
        "signal": log_ratio >= threshold,
        "component_log_ratios": dict(zip(MODEL_NAMES, components.tolist(), strict=True)),
        "model_weights": dict(zip(MODEL_NAMES, model.weights.tolist(), strict=True)),
        "probabilities": future.tolist(),
    }, history


def pattern_study(key, *, keep_history=False):
    from loto_enterprise.core.lotteries import GAMES, lottery_by_bench_key
    from scripts.analysis.nested_wfv_2026_11_18 import read_draws

    lot = lottery_by_bench_key(key)
    if lot is None:
        raise ValueError(f"Unknown stream {key}")
    data, dates, bounds, _, maximum, digest = read_draws(lot, key == lot.bench_key_urna2)
    start = int(bounds[len(data) - max(1, len(data) // 10)])
    report, forecasts = evaluate_patterns(
        data, bounds, maximum, start, streams=sum(len(g.bench_keys) for g in GAMES)
    )
    report.update(key=key, start=str(dates[start]), end=str(dates[-1]), sha256=digest)
    if keep_history:
        return report, forecasts, data[start:], dates[start:]
    return report
