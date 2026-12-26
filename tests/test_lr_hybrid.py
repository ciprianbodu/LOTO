"""Synthetic histories for daily fusion and isolation of the cache."""

import numpy as np
import pytest

from loto_enterprise.benchmark.lr_prequential_models import predictive_rankings
from loto_enterprise.core.lr_hybrid import HYBRID_NAMES, _adaptive, hybrid_rankings
from loto_enterprise.core.lr_pattern_auto import _daily_rankings


def _sample(maximum=40, pick=6):
    rng = np.random.default_rng(349)
    matrix = rng.random((76, maximum)).argsort(axis=1)[:, :pick] + 1
    bounds = np.arange(len(matrix))
    bounds[21] = 20
    bounds[45] = 44
    bounds[59:61] = 58
    return matrix, bounds


def _run(matrix, bounds, start=30, maximum=40):
    base = _daily_rankings(matrix, maximum, bounds, start)
    return hybrid_rankings(matrix, maximum, bounds, start, base)


@pytest.mark.parametrize("maximum,pick", [(40, 6), (49, 6), (45, 5)])
def test_complete_permutations_and_exact_manual_online(maximum, pick):
    matrix, bounds = _sample(maximum, pick)
    ranks = _run(matrix, bounds, maximum=maximum)
    assert list(ranks) == list(HYBRID_NAMES) and len(ranks) == 7
    assert ranks["online"] == predictive_rankings(matrix, maximum, bounds, 30)["online"]
    for rows in ranks.values():
        assert len(rows) == len(matrix) - 30 + 1
        assert rows[14] == rows[15] and rows[14] is not rows[15]
        assert rows[28] == rows[29] == rows[30]
        for row in rows:
            assert sorted(row) == list(range(1, maximum + 1))
            assert all(type(ball) is int for ball in row)


def test_same_prefix_when_cut_reordered_or_forecast_start_changes():
    matrix, bounds = _sample()
    full = _run(matrix, bounds)
    before = _run(matrix[:44], bounds[:44])
    later = _run(matrix, bounds, start=44)
    base = _daily_rankings(matrix, 40, bounds, 30)
    last = hybrid_rankings(matrix, 40, bounds, len(matrix), {k: v[-1:] for k, v in base.items()})
    changed = matrix.copy()
    changed[44:] = changed[44:] % 40 + 1
    future = _run(changed, bounds)
    swapped = matrix[:, ::-1].copy()
    swapped[[20, 21, 44, 45]] = swapped[[21, 20, 45, 44]]
    assert full == _run(swapped, bounds)
    for name, rows in full.items():
        assert before[name] == rows[:15]
        assert later[name] == rows[14:]
        assert last[name] == rows[-1:]
        assert future[name][:16] == rows[:16]
        assert future[name][16:] != rows[16:]


def test_adaptive_top_ten_credits_use_completed_dates_only():
    # Opposite expert votes and constant frequency tie on the first date.
    left = tuple(range(1, 21))
    right = left[::-1]
    online = [left] * 3
    bayesian = [right] * 3
    bounds = np.array([0, 0])
    first = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    second = 21 - first
    a = _adaptive(first, bounds, 20, online, bayesian)
    b = _adaptive(second, bounds, 20, online, bayesian)
    assert a[0] == a[1] == b[0] == b[1]
    assert set(a[-1][:10]) == set(left[:10])
    assert set(b[-1][:10]) == set(right[:10])


def test_cache_isolation_against_output_edits_and_input_changes():
    matrix, bounds = _sample()
    base = _daily_rankings(matrix, 40, bounds, 30)
    def run():
        return hybrid_rankings(matrix, 40, bounds, 30, base)
    expected = run()
    edited = run()
    edited["online"][0].reverse()
    edited["online_adaptive"].clear()
    edited.clear()
    assert run() == expected
    base["unrelated"] = []
    assert run() == expected
    base["multiscale"][-1] = base["multiscale"][-1][::-1]
    altered = run()
    assert altered["online_multiscale"][-1] != expected["online_multiscale"][-1]
    assert altered["online_multiscale"][:-1] == expected["online_multiscale"][:-1]
    assert altered["online"] == expected["online"]
    bounds[21] = 21
    changed = run()
    assert changed["online"] == predictive_rankings(matrix, 40, bounds, 30)["online"]
    assert changed["online"] != expected["online"]


@pytest.mark.parametrize("bad", ["draw", "bounds", "start", "duplicate", "double", "length", "missing"])
def test_invalid_history_or_alignment_rejected_even_with_warm_cache(bad):
    matrix, bounds = _sample()
    base = _daily_rankings(matrix, 40, bounds, 30)
    hybrid_rankings(matrix, 40, bounds, 30, base)
    start = 30
    if bad == "draw":
        matrix[1, 0] = matrix[1, 1]
    elif bad == "bounds":
        bounds[4] = 2
    elif bad == "start":
        start = 45
    elif bad == "duplicate":
        base["pairs_55"][-1][0] = base["pairs_55"][-1][1]
    elif bad == "double":
        base["consensus"][15].reverse()
    elif bad == "length":
        base["consensus"].pop()
    else:
        del base["conditional_set_lr"]
    with pytest.raises(ValueError):
        hybrid_rankings(matrix, 40, bounds, start, base)
