"""Two deterministic, CPU-only main-urn ranking experiments.

Both learn once per completed calendar date. Each draw on a date uses the
same forecast, and training on that date averages its observations. Model
scores are used only to order balls, never as the reported odds of a ticket.
"""

from operator import index

import numpy as np

from loto_enterprise.benchmark.methods_common import indicator
from loto_enterprise.benchmark.methods_compact import _daily_rates
from loto_enterprise.benchmark.pattern_probabilities import set_distribution
from loto_enterprise.core.ranking import rank_by_score


class _PairMaxEnt:
    """Fixed-cardinality exponential family with unary and pair statistics.

    On k-subsets, log P(S) = const + sum(h_i) + sum(J_ij, i < j).
    Fit by online L2-regularized conditional likelihood: hide each of the
    k balls and predict it among all replacements given the other k-1.
    This avoids the joint partition function over millions of subsets.
    """

    def __init__(self, maximum, size):
        self.size = size
        self.field = np.zeros(maximum)
        self.coupling = np.zeros((maximum, maximum))
        self.slots = np.arange(size)

    def _residual(self, draw):
        """One row per hidden ball, with the other k-1 choices masked out."""
        edges = self.coupling[draw]
        logits = self.field + edges.sum(axis=0) - edges
        observed = logits[self.slots, draw]
        logits[:, draw] = -np.inf
        logits[self.slots, draw] = observed
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        residual = -prob / prob.sum(axis=1, keepdims=True)
        residual[self.slots, draw] += 1
        return residual

    def observe(self, block):
        """Take one ascent step, keeping the coefficients fixed across a day."""
        unary = np.zeros_like(self.field)
        pair = np.zeros_like(self.coupling)
        for draw in block:
            residual = self._residual(draw)
            total = residual.sum(axis=0)
            unary += total
            # A context ball occurs in every conditional except its own.
            pair[draw] += total - residual
        scale = 1.0 / block.size
        self.field *= 0.998
        self.field += (0.20 * scale) * unary
        self.coupling *= 0.996
        self.coupling += (0.11 * scale) * (pair + pair.T)

    def scores(self):
        """Three mean-field iterations, preserving exactly k units of mass.

        The unary approximation has exact k-subset marginals. Conditioned
        on including i, distribute the k-1 other slots proportionally to
        the other marginals. The resulting pairwise marginals are approximate.
        """
        logits = self.field
        for _ in range(3):
            marginals, _ = set_distribution(np.exp(logits[None, :]), self.size)
            p = marginals[0]
            others = (self.size - 1) / (self.size - p)
            logits = self.field + (self.coupling @ p) * others
        # The k-subset unary distribution is ordered by its log weights.
        return logits


class _DrawGraph:
    """One graph convolution and a sigmoid head trained on the next day.

    Nodes are balls. Signed edges measure excess co-occurrence over the
    fair without-replacement rate with a 104-day half-life. The convolution
    learns separate weights for own features and neighbor messages. Both
    layers receive exact backpropagation of the daily mean binary cross
    entropy with weight decay. This head estimates node scores only.
    """

    def __init__(self, maximum, size):
        self.fair = size / maximum
        self.pair_rate = self.fair * (size - 1) / (maximum - 1)
        self.offset = np.log(self.fair / (1 - self.fair))
        self.decay = 0.5 ** (1 / 104)
        self.adjacency = np.zeros((maximum, maximum))
        self.features = np.zeros((maximum, 3))
        # Fixed, local initialization avoids any shared RNG state across jobs.
        rng = np.random.Generator(np.random.PCG64(48107))
        self.kernel = rng.normal(0, 0.35, (7, 8))
        self.readout = rng.normal(0, 0.20, 8)

    def forward(self):
        # Absolute row normalization supports both positive and negative edges.
        messages = self.adjacency @ self.features
        messages /= 1.0 + np.abs(self.adjacency).sum(axis=1, keepdims=True)
        x = np.column_stack((self.features, messages, np.ones(len(messages))))
        hidden = np.tanh(x @ self.kernel)
        return x, hidden, self.offset + hidden @ self.readout

    def observe(self, block, target):
        # Forward pass uses the graph and features frozen at yesterday's close.
        x, hidden, logits = self.forward()
        delta = (target - 1.0 / (1.0 + np.exp(-logits))) / len(target)
        grad_out = hidden.T @ delta
        grad_hidden = (delta[:, None] * self.readout) * (1.0 - hidden**2)
        self.kernel *= 0.9998
        self.kernel += 0.30 * (x.T @ grad_hidden)
        self.readout *= 0.9998
        self.readout += 0.30 * grad_out

        self.adjacency *= self.decay
        self.adjacency += (block.T @ block) / len(block) - self.pair_rate
        np.fill_diagonal(self.adjacency, 0)
        # Standardized last result and exponentially smoothed innovations.
        residual = (target - self.fair) / np.sqrt(self.fair * (1 - self.fair))
        self.features[:, 0] = residual
        for col, rate in ((1, 0.20), (2, 0.025)):
            self.features[:, col] *= 1 - rate
            self.features[:, col] += np.sqrt(rate * (2 - rate)) * residual


def graph_rankings(matrix, maximum, bounds, start):
    """Return one full ordering per draw from start and one for the next day."""
    data, cutoffs = np.asarray(matrix), np.asarray(bounds)
    if isinstance(start, (bool, np.bool_)):
        raise ValueError("Invalid daily start")
    start = index(start)
    rates, _ = _daily_rates(data, maximum, cutoffs, all_days=True)
    if (data.dtype.kind not in "iu" or not 2 <= data.shape[1] < maximum
            or not 0 < start <= len(data) or (start < len(data) and cutoffs[start] != start)):
        raise ValueError("Expected complete prior days and a valid main urn")
    days = np.append(np.flatnonzero(cutoffs == np.arange(len(data))), len(data))
    y = indicator(data, maximum)
    draws = np.sort(data.astype(np.intp), axis=1) - 1
    pair = _PairMaxEnt(maximum, data.shape[1])
    graph = _DrawGraph(maximum, data.shape[1])
    result = {"pair_maxent": [], "graph_neural": []}
    for day, stop in enumerate(days[1:]):
        left = days[day]
        pair.observe(draws[left:stop])
        graph.observe(y[left:stop], rates[day])
        if stop < start:
            continue
        repeats = int(days[day + 2] - stop) if stop < len(data) else 1
        for key, scores in (("pair_maxent", pair.scores()), ("graph_neural", graph.forward()[2])):
            # Treat sub-picounit numerical noise in symmetric states as ties.
            ordered = rank_by_score(dict(enumerate(scores.round(12).tolist(), 1)), maximum)
            result[key].extend(ordered.copy() for _ in range(repeats))
    return result
