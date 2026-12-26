"""Causal replays and physical ticket checks for the second-stage selector."""
from itertools import combinations

import numpy as np
import pytest

from covering.lr_five_pack import optimize_rows
from covering.lr_pool_ranking import select_ranked_lr_pool
from covering.lr_simple_rows import simple_rows
from loto_enterprise.core.lr_discovery import (
    LEARNED, adaptive_rankings, learned_rankings, position_weights, positional_orders,
)
from loto_enterprise.core.lr_simple_auto import simple_label, tickets_for
from loto_enterprise.core.lr_simple_mix import SlipReplays, decode_block, splice_rows
from loto_enterprise.core.lr_joint_selection import JointSelection


def test_adaptation_sees_only_previous_complete_days():
    ranks = {"a": [(1, 2)] * 5, "b": [(2, 1)] * 5}
    grades = {"a": [0, 0, 5, 0], "b": [4, 5, 1, 0]}
    ordered = adaptive_rankings(ranks, grades, [0, 0, 2, 3])
    assert ordered == [(1, 2), (1, 2), (2, 1), (1, 2), (1, 2)]
    grades["b"][1] = 0
    assert adaptive_rankings(ranks, grades, [0, 0, 2, 3])[:2] == ordered[:2]
    with pytest.raises(ValueError):
        adaptive_rankings(ranks, grades, [0, 1])


@pytest.mark.parametrize("seed", [1, 5, 17])
def test_positional_solution_is_optimal_against_enumeration(seed):
    rng = np.random.default_rng(seed)
    ranks = [list(rng.permutation(np.arange(1, 11))) for _ in range(7)]
    weights = position_weights([(0, 1, 2, 3, 4), (0, 1, 2, 3, 5)], 6)
    assert weights[0] > weights[-1] == weights[-2]
    for order, result in zip(ranks, positional_orders(ranks, weights), strict=True):
        assert sorted(result) == list(range(1, 11))
        allowed = [r for r in combinations(range(1, 11), 6) if all(b - a > 2 for a, b in zip(r, r[2:]))]
        pool = tuple(sorted(select_ranked_lr_pool(result, 6)))
        def value(row):
            return sum((10 - order.index(x)) * w for x, w in zip(row, weights, strict=True))
        assert pool in allowed and value(pool) == max(map(value, allowed))


def test_history_cache_frozen_and_forecasts_survive_truncation():
    rng = np.random.default_rng(216)
    draws = np.array([rng.choice(40, 6, replace=False) + 1 for _ in range(84)])
    bounds = list(range(len(draws)))
    bounds[73] = 72
    full = learned_rankings(draws, 40, bounds, 61)
    short = learned_rankings(draws[:72], 40, bounds[:72], 61)
    assert full.keys() == short.keys() == LEARNED.keys()
    for key in LEARNED:
        assert full[key][:12] == short[key]
        assert full[key][11] == full[key][12]
    full.clear()
    assert learned_rankings(draws, 40, bounds, 61).keys() == LEARNED.keys()


@pytest.mark.parametrize("game,maximum", [("6/49", 49), ("5/40", 40), ("joker", 45)])
def test_combinatorial_slips_rebuild_paid_rows(game, maximum):
    ranks = list(range(1, maximum + 1))
    order = [4, 8]
    layout = {"refine": "pack", "placement": "balanced"}
    rows = simple_rows(game, ranks, 47, layout="balanced")
    expected = optimize_rows(game, rows, ranks)
    slips = tickets_for(game, ranks, order, 47, layout)
    assert tuple(tuple(zone["numbers"]) for slip in slips for zone in slip) == expected
    assert "combinatorică" in simple_label("pack:balanced/adaptive_paid")
    with pytest.raises(ValueError):
        tickets_for(game, ranks, order, 47, dict(layout, placement="focused"))


def test_pair_filter_equals_exhaustive_replay_at_each_cut():
    book = SlipReplays(2)
    rng = np.random.default_rng(6)
    labels = ["balanced/a", "focused/b", "transversal/c", "balanced/d"]
    total = rng.integers(0, 6, (23, 100), dtype=np.uint8)
    for k in labels:
        ids = np.stack([rng.choice(100, 11, replace=False) for _ in total])
        hits = np.take_along_axis(total, ids, axis=1)
        book.add(k, ids, hits, hits >= 3, np.zeros_like(ids, dtype=bool))
    for stop in (17, None):
        actual = dict(book.paid_pairs(11, (16, 15), stop))
        expected = set(labels)
        for a in labels:
            for b in labels:
                if a == b:
                    continue
                for cut in range(2, 11, 2):
                    name = f"{a}+{b}@{cut}"
                    hits = book.replay(11, name)[:stop]
                    if (hits >= 4).sum() >= 16 and (hits >= 5).sum() >= 15:
                        expected.add(name)
                        np.testing.assert_array_equal(actual[name], hits)
        assert set(actual) == expected

def test_a_higher_raw_score_cannot_spend_coverage(monkeypatch):
    from loto_enterprise.core import lr_joint_selection as joint
    monkeypatch.setattr(joint, "covered", lambda game, rows, k: rows[k - 4])
    race = JointSelection("5/40", "old", [2] * 6 + [4] + [2] * 6, (48160, 560), 6, 9)
    stronger = [3, 2, 4, 3, 3, 2, 2, 2, 2, 2, 3, 2, 4]
    assert race.choose([("raw", stronger)], lambda _: (47819, 560)) == "old"
    assert race.choose([("eligible", stronger)], lambda _: (48160, 560)) == "eligible"


def test_single_slips_match_literal_replacement_with_partial_tail_and_conflict():
    book = SlipReplays(2)
    a = np.tile(np.arange(7), (6, 1))
    b = a + 8
    b[0, 0] = 5
    b[1, 0] = 0
    grades = np.zeros((6, 16), dtype=np.uint8)
    grades[:, 9] = 5
    grades[4, 11] = 5
    grades[5, 6] = 5
    grades[3, 14] = 5
    sources = {"balanced/a": a, "focused/b": b}
    for key, ids in sources.items():
        hits = np.take_along_axis(grades, ids, axis=1)
        book.add(key, ids, hits, hits >= 3, hits == -1)
    first = np.take_along_axis(grades, a, axis=1)
    anchor = "2-4|balanced/a|balanced/a"
    candidates = dict(book.single_slips(7, anchor, first.max(axis=1), lambda: (a, first)))
    assert len(candidates) == 2
    for label, result in candidates.items():
        left, right, alt, base = decode_block(label)
        assert base == anchor and alt == "focused/b"
        expected = [max(grades[i, splice_rows(a[i].tolist(), b[i].tolist(), left, right)])
                    for i in range(len(first))]
        np.testing.assert_array_equal(result, expected)


def test_nested_slips_reconstruct_the_played_order():
    n = 48
    a = list(range(1, 41))
    b = a[7:] + a[:7]
    c = a[15:] + a[:15]
    layout = dict(block=[8, 12], alternate="transversal", ranking=c,
                  placement=dict(block=[0, 12], alternate="focused", ranking=b, placement="balanced"))
    original = simple_rows("5/40", a, n, layout="balanced")
    inner = splice_rows(original, simple_rows("5/40", b, n, layout="focused"), 0, 12)
    expected = splice_rows(inner, simple_rows("5/40", c, n, layout="transversal"), 8, 12)
    slips = tickets_for("5/40", a, [], n, layout)
    assert [tuple(z["numbers"]) for slip in slips for z in slip] == list(expected)
