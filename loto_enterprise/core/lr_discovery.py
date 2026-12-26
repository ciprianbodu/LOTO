"""Strict-prefix candidates shared between official LR codes and simple tickets.

Only ball scores are common to budgets. Adaptation is learned again from the
paid rows of the requested layout. The extra Joker ball has its own selector.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from covering.lr_pool_ranking import select_ranked_lr_pool
from loto_enterprise.core.lr_graph_models import graph_rankings
from loto_enterprise.core.lr_symbolic import symbolic_rankings

VERSION = "paid-discovery-1"
LEARNED = {
    "symbolic_regression": "Regresie simbolică",
    "genetic_programming": "Programare genetică",
    "pair_maxent": "Entropie maximă cu perechi",
    "graph_neural": "Rețea neuronală pe grafuri",
}
ADAPTIVE = "adaptive_paid"
OPTIMAL_POOL = "positional_dp"
DISCOVERY = {**LEARNED, ADAPTIVE: "Selecție adaptivă pe variante plătite",
             OPTIMAL_POOL: "Optimizarea pozițiilor în schema LR"}


@lru_cache(maxsize=6)
def _trained(data, width, maximum, bounds, start):
    matrix = np.frombuffer(data, dtype=np.int64).reshape(-1, width)
    models = {**symbolic_rankings(matrix, maximum, bounds, start),
              **graph_rankings(matrix, maximum, bounds, start)}
    if set(models) != LEARNED.keys() or any(len(v) != len(matrix) - start + 1 for v in models.values()):
        raise ValueError("Seriile modelelor noi sunt incomplete.")
    return {name: tuple(map(tuple, values)) for name, values in models.items()}


def learned_rankings(matrix, maximum, bounds, start):
    """Reuse only byte-identical histories and complete date partitions."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.dtype.kind not in "iu":
        raise ValueError("Istoric nevalid pentru clasamente.")
    return _trained(matrix.astype(np.int64, copy=False).tobytes(), matrix.shape[1], maximum,
                    tuple(map(int, bounds)), int(start)).copy()


def adaptive_rankings(rankings, series, dates):
    """Select a daily expert using discounted rewards on previous days only.

    Use the line with the most matches in each actual package. A rare 5+
    receives a larger reward than 4+. Give a smaller signal to a near miss
    and a half life of 52 draw days. Double draws share one frozen decision.
    """
    experts = tuple(series)
    hits = np.asarray([series[key] for key in experts])
    if not experts or hits.shape != (len(experts), len(dates)) or np.any((hits < 0) | (hits > 6)):
        raise ValueError("Rezultatele metodelor adaptive sunt incomplete.")
    counts = np.zeros(len(experts))
    rewards = np.array([0., 0., 0., .05, 1., 6., 6.])[hits.astype(int)]
    output = []
    left = 0
    for end in range(1, len(dates) + 1):
        if end < len(dates) and dates[end] == dates[left]:
            continue
        lead = experts[int(counts.argmax())]
        output.extend([rankings[lead][left]] * (end - left))
        counts = counts * (0.5 ** (1 / 52)) + rewards[:, left:end].mean(axis=1)
        left = end
    output.append(rankings[experts[int(counts.argmax())]][-1])
    return output


def position_weights(positions, width):
    """Weight a position by distinct payable 5- and 4-subsets containing it."""
    weights = np.zeros(width, dtype=np.int64)
    for k, factor in ((5, 5), (4, 1)):
        groups = {subset for row in positions for subset in combinations(row, k)}
        for subset in groups:
            for index in subset:
                weights[index] += factor
    return weights + 1


def positional_orders(orders, weights):
    """Exact DP on a rank-weighted placement objective, never on future draws.

    LR pools are submitted in numerical order. For each prefix, choose a
    strictly increasing sequence of labels, forbidding three consecutive
    labels. The state records the number placed and the current run length.
    Geometry is unchanged. The objective is a proxy for matching the pool,
    not a change to the mathematical odds of the official design.
    """
    batch, maximum = len(orders), len(orders[0])
    width = len(weights)
    ranks = np.asarray(orders, dtype=np.int64)
    scores = np.empty_like(ranks)
    np.put_along_axis(scores, ranks - 1, np.arange(maximum, 0, -1)[None, :], axis=1)
    dp = np.full((batch, width + 1, 3), -10**12, dtype=np.int64)
    dp[:, 0, 0] = 0
    path = np.empty((maximum, batch, width + 1), dtype=np.uint8)
    for number in range(maximum):
        path[number] = dp.argmax(axis=2)
        take = dp[:, :-1, :2] + (scores[:, number, None] * weights)[:, :, None]
        dp[:, :, 0] = dp.max(axis=2)
        dp[:, 1:, 1:] = take
    if np.any(dp[:, width].max(axis=1) < 0):
        raise ValueError("Nu există o alocare fără trei numere consecutive.")
    run = dp[:, width].argmax(axis=1)
    remaining = np.full(batch, width)
    selected = np.zeros((batch, maximum), dtype=bool)
    for number in reversed(range(maximum)):
        take = run > 0
        selected[:, number] = take
        run = np.where(take, run - 1, path[number, np.arange(batch), remaining])
        remaining -= take
    first = np.take_along_axis(selected, ranks - 1, axis=1)
    return np.take_along_axis(ranks, np.argsort(~first, axis=1, kind="stable"), axis=1).tolist()


def reduced_rankings(recipe, matrix, maximum, bounds, start, base):
    """Calibrate on each code's physical rows, never on hits anywhere in the pool."""
    from loto_enterprise.core.lr_joint_selection import main_rows

    learned = learned_rankings(matrix, maximum, bounds, start)
    # Positional plans use labels 1..width independently of the actual balls.
    shape = recipe.place(range(1, recipe.width + 1), tuple(range(1, recipe.slots + 1)))
    positions = np.asarray(main_rows(shape), dtype=np.intp) - 1
    draws = np.asarray(matrix)[start:]
    present = np.zeros((len(draws), maximum + 1), dtype=np.uint8)
    np.put_along_axis(present, draws, 1, axis=1)
    arms = {key: base[key] for key in ("conditional_set_lr", "pairs_55", "frequency_100", "multiscale")}
    arms.update(learned)
    series = {}
    for key, orders in arms.items():
        pools = np.array([sorted(select_ranked_lr_pool(row, recipe.width)) for row in orders[:-1]])
        marked = np.take_along_axis(present, pools, axis=1)
        series[key] = marked[:, positions].sum(axis=2).max(axis=1)
    learned[ADAPTIVE] = adaptive_rankings(arms, series, bounds[start:])
    learned[OPTIMAL_POOL] = positional_orders(learned[ADAPTIVE], position_weights(positions, recipe.width))
    return learned
