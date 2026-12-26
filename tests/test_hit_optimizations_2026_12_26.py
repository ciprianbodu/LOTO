"""Regression tests for 2026-12-26 ticket and historical walk-forward hit optimizations."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

import budget_cover
import covering.anneal_hits as ah
import covering.budget_climb as bc
import covering.dispatch as disp
import covering.guarantee_portfolio as gp
import covering.large_pool as lp
import covering.lr_schemes as lrs
from covering.dispatch import generate_wheel
from covering.lr_selection import resolve_lr_scheme
from covering.probability import wheel_hit_probabilities, wheel_hit_profile
from loto_enterprise.core import dynamic_winner as dw
from loto_enterprise.core import lr_range_analysis as lra
from loto_enterprise.core import walk_forward_adapter as wfa


def _numerators(pool, wheel, draw_n: int, max_num: int) -> dict[int, int]:
    denom = comb(max_num, draw_n)
    probs = wheel_hit_probabilities(pool, wheel, draw_n, max_num)["ticket"]
    return {t: round(probs[t] * denom) for t in range(3, min(len(wheel[0]), draw_n) + 1)}


def _lp_numerator(prof, v: int, draw_n: int, max_num: int, th: int) -> int:
    return sum(
        prof[sz][th] * comb(max_num - v, draw_n - sz)
        for sz in range(th, min(v, draw_n) + 1)
        if 0 <= draw_n - sz <= max_num - v
    )


@pytest.mark.parametrize(
    ("v", "g", "cap", "expected_min_4plus"),
    [
        (17, 4, 25, 74000),
        (17, 4, 64, 172000),
        (17, 4, 120, 280000),
        (18, 4, 50, 142000),
        (18, 4, 120, 290000),
        (19, 4, 25, 74000),
        (19, 4, 64, 178000),
        (19, 4, 120, 300000),
        (19, 5, 50, 144000),
    ],
)
def test_540_pools_17_to_19_gain_exact_budget_wheel_optimization(
    v: int, g: int, cap: int, expected_min_4plus: int
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    raw_greedy, _ = disp._greedy_fallback(pool, 5, g, cap, scores)
    raw_greedy = disp.ensure_pool_numbers_on_tickets(raw_greedy, pool, 5)
    after, cov = generate_wheel("hitcover", pool, 5, g, cap, scores, None, 6, 40)

    assert len(after) == cap == len({tuple(t) for t in after})
    assert {n for t in after for n in t} == set(pool)
    assert cov > 0.0
    n_raw = _numerators(pool, raw_greedy, 6, 40)
    n_opt = _numerators(pool, after, 6, 40)
    for t in n_raw:
        assert n_opt[t] >= n_raw[t]
    assert n_opt[4] >= expected_min_4plus > n_raw[4]
    assert "|ep19" in wfa._wheel_sig(v, "5/40", g, None, cap)
    assert "|ep19" not in wfa._wheel_sig(16, "5/40", 4, None, 50)


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "min_4plus", "min_5plus"),
    [
        ("6/49", 6, 6, 49, 16, 5, 160, 1112056, 39052),
        ("6/49", 6, 6, 49, 16, 5, 200, 1113112, 47044),
        ("5/40", 5, 6, 40, 17, 4, 510, 737612, 17484),
    ],
)
def test_multi_threshold_padded_lr_lifts_649_cod59_and_540_cod45(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, min_4plus, min_5plus
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    sig = lrs.padded_lr_signature(v, pick, cap)
    assert sig and f"|plr{sig}" in wfa._wheel_sig(v, game, g, None, cap)

    monkeypatch.setattr(lrs, "padded_lr_candidates", lambda *a, **k: [])
    before, _ = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)
    monkeypatch.undo()
    after, _ = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    assert len(after) == len(before) == cap == len({tuple(t) for t in after})
    assert wheel_hit_profile(pool, after)[g][g] >= wheel_hit_profile(pool, before)[g][g]
    n0 = _numerators(pool, before, draw_n, max_num)
    n1 = _numerators(pool, after, draw_n, max_num)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[4] >= min_4plus and n1[5] >= min_5plus
    assert (n1[4], n1[5]) > (n0[4], n0[5])


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "min_stage2_gain"),
    [
        ("6/49", 6, 6, 49, 20, 4, 0, 5, 200),
        ("5/40", 5, 6, 40, 22, 3, 0, 4, 1500),
        ("5/40", 5, 6, 40, 25, 3, 0, 4, 3000),
        ("joker", 5, 5, 45, 22, 3, 0, 4, 180),
    ],
)
def test_large_pool_stage2_higher_target_search_strictly_improves_stage1(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, min_stage2_gain
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    lp._canonical_cover.cache_clear()
    monkeypatch.setattr(lp, "_refine_higher_targets_exact", lambda _v, _p, _g, _c, tickets: tuple(tickets))
    stage1_wheel, cov1 = lp.generate_large_pool_wheel(pool, pick, g, cap, scores)
    monkeypatch.undo()
    lp._canonical_cover.cache_clear()
    stage2_wheel, cov2 = lp.generate_large_pool_wheel(pool, pick, g, cap, scores)

    assert len(stage2_wheel) == len(stage1_wheel) == len({tuple(t) for t in stage2_wheel})
    if cap == 0:
        assert cov1 == cov2 == 100.0
    else:
        assert cov2 >= cov1 - 1e-9

    p1 = lp._bounded_hit_profile(v, [tuple(n - 1 for n in t) for t in stage1_wheel], lp.MAX_CERTIFIED_DRAW)
    p2 = lp._bounded_hit_profile(v, [tuple(n - 1 for n in t) for t in stage2_wheel], lp.MAX_CERTIFIED_DRAW)
    for th in range(3, min(pick, draw_n) + 1):
        assert _lp_numerator(p2, v, draw_n, max_num, th) >= _lp_numerator(p1, v, draw_n, max_num, th)
    assert _lp_numerator(p2, v, draw_n, max_num, target) - _lp_numerator(p1, v, draw_n, max_num, target) >= min_stage2_gain


def test_dynamic_winner_breaks_4plus_ties_by_5plus_and_6plus_hits():
    # Candidate 0 (frequency): 5 four-plus, 0 five-plus, 0 six-plus
    # Candidate 2 (compact_transition_prior): 5 four-plus, 2 five-plus, 0 six-plus
    # Candidate 4 (markov_lag2): 5 four-plus, 2 five-plus, 1 six-plus
    # Control (-1, random): 3 four-plus
    totals = np.array([
        [5, 0, 0],
        [4, 3, 1],
        [5, 2, 0],
        [5, 1, 0],
        [5, 2, 1],
        [3, 3, 3],
    ], dtype=np.int64)
    winner_idx, reason = dw._winner(totals, dw.MIN_DAYS, (4, 5, 6))
    assert (winner_idx, reason) == (4, "winner")

    # Equal 4+, 5+, 6+ still breaks ties by declaration order (index 2 beats index 4)
    totals_tie = totals.copy()
    totals_tie[4] = [5, 2, 0]
    assert dw._winner(totals_tie, dw.MIN_DAYS, (4, 5, 6)) == (2, "winner")

    # Random control gate remains strict on 4+: higher 5+ cannot bypass <= random on 4+
    totals_no_gain = totals.copy()
    totals_no_gain[-1] = [5, 0, 0]
    assert dw._winner(totals_no_gain, dw.MIN_DAYS, (4, 5, 6)) == (0, "no_gain_over_random")


def test_dynamic_forecasts_and_range_predictor_share_5plus_tie_break(monkeypatch):
    scheme = resolve_lr_scheme("6/49", 57)
    count = dw.WARMUP_DRAWS + dw.WINDOW_DAYS
    pool0 = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18]
    pool4 = [21, 22, 24, 25, 27, 28, 30, 31, 33, 34, 36, 37]
    pool_other = [1, 4, 7, 10, 13, 16, 19, 23, 26, 29, 32, 35]
    first_var_idx = [p - 1 for p in scheme.variants[0]]
    four_only = np.array([*(pool0[i] for i in first_var_idx[:4]), 48, 49])
    full_six = np.array([pool4[i] for i in first_var_idx])

    draws = []
    for i in range(count):
        day_offset = i - dw.WARMUP_DRAWS
        if 0 <= day_offset < 5:
            draws.append(four_only)
        elif 5 <= day_offset < 10:
            draws.append(full_six)
        else:
            draws.append(np.array([40, 41, 42, 43, 44, 45]))
    matrix = np.stack(draws)
    cutoffs = np.arange(count)

    scores = np.zeros((len(dw.CANDIDATES) + 1, 49))
    for n in pool0:
        scores[0, n - 1] = 50.0  # frequency -> pool0 (max_run <= 2)
    for k in (1, 2, 3, -1):
        for n in pool_other:
            scores[k, n - 1] = 50.0  # 0 four-plus hits
    for n in pool4:
        scores[4, n - 1] = 50.0  # markov_lag2 -> pool4 (max_run <= 2)

    monkeypatch.setattr(
        dw, "_score_rows", lambda cands, hist, bnds, univ, rep: (scores, np.zeros(len(cands), dtype=bool))
    )
    monkeypatch.setattr(
        lra, "_score_rows", lambda cands, hist, bnds, univ, rep: (scores, np.zeros(len(cands), dtype=bool))
    )

    live_scores, report = dw.choose_dynamic_winner(matrix, cutoffs, scheme, max_run=2)
    assert report["method"] == "markov_lag2"
    assert report["hits"] == {"4": 5, "5": 5, "6": 5}

    indicators = np.zeros((count + 1, 49), dtype=np.uint8)
    indicators[np.arange(count)[:, None], matrix - 1] = 1
    predictor = lra._dynamic_predictor(matrix, cutoffs, cutoffs[dw.WARMUP_DRAWS:], scheme, 49, indicators, 100)
    pred_pool = predictor(count)(tuple(range(1, 50)))
    assert sorted(pred_pool.tolist()) == pool4


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "min_3plus", "min_4plus"),
    [
        ("6/49", 6, 6, 49, 14, 4, 30, 3011700, 335600),
        ("6/49", 6, 6, 49, 16, 4, 64, 4163000, 648200),
        ("5/40", 5, 6, 40, 19, 4, 40, 1541900, 117720),
        ("joker", 5, 5, 45, 17, 4, 50, 260800, 10040),
    ],
)
def test_zero_temperature_feasible_polish_lifts_small_budget_wheels(
    game, pick, draw_n, max_num, v, g, cap, min_3plus, min_4plus
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    wheel, cov = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)
    assert len(wheel) == cap == len({tuple(t) for t in wheel})
    assert {n for t in wheel for n in t} == set(pool)
    assert cov > 0.0
    nums = _numerators(pool, wheel, draw_n, max_num)
    assert nums[3] >= min_3plus and nums[4] >= min_4plus
    if game == "6/49" and v == 16 and cap == 64:
        assert wfa._wheel_sig(16, "6/49", 4, None, 64).endswith("|sa1")


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "min_4plus"),
    [
        ("6/49", 6, 6, 49, 15, 5, 120, 818000),
        ("6/49", 6, 6, 49, 17, 4, 120, 1016000),
        ("6/49", 6, 6, 49, 18, 4, 150, 1231000),
        ("5/40", 5, 6, 40, 15, 4, 120, 259550),
        ("5/40", 5, 6, 40, 19, 3, 120, 309000),
        ("5/40", 5, 6, 40, 19, 4, 150, 361800),
        ("joker", 5, 5, 45, 18, 4, 140, 25820),
    ],
)
def test_multi_target_budget_climb_and_post_profile_polish_lift_65_to_480(
    game, pick, draw_n, max_num, v, g, cap, min_4plus
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    wheel, cov = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)
    assert len(wheel) == cap == len({tuple(t) for t in wheel})
    assert {n for t in wheel for n in t} == set(pool)
    assert cov > 0.0
    nums = _numerators(pool, wheel, draw_n, max_num)
    assert nums[4] >= min_4plus


@pytest.mark.parametrize(("v", "min_5plus"), [(18, 24885), (19, 31495)])
def test_extended_complete_4cover_higher_hits_lifts_540_5plus(monkeypatch, v, min_5plus):
    import covering.higher_hits as hh

    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    monkeypatch.setattr(hh, "_improve_extended_five_pick", lambda _v, t: (t, 0, 0))
    before, cov0 = generate_wheel("lajolla", pool, 5, 4, 0, scores, None, 6, 40)
    monkeypatch.undo()
    hh._improve_extended_five_pick.cache_clear()
    after, cov1 = generate_wheel("lajolla", pool, 5, 4, 0, scores, None, 6, 40)

    assert cov0 == cov1 == 100.0
    assert len(after) == len(before) == len({tuple(t) for t in after})
    n0 = _numerators(pool, before, 6, 40)
    n1 = _numerators(pool, after, 6, 40)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[5] >= min_5plus > n0[5]
    assert wfa._wheel_sig(v, "5/40", 4, None, 0).endswith("|hh19")
    assert "|hh19" not in wfa._wheel_sig(16, "5/40", 4, None, 0)


def test_large_pool_dual_path_stage2_lifts_capped_22_pool():
    pool = list(range(1, 23))
    scores = {n: float(22 - i) for i, n in enumerate(pool)}
    lp._canonical_cover.cache_clear()
    wheel, cov = lp.generate_large_pool_wheel(pool, 6, 3, 120, scores)
    assert len(wheel) == 120 == len({tuple(t) for t in wheel})
    assert cov > 95.0
    prof = lp._bounded_hit_profile(22, [tuple(n - 1 for n in t) for t in wheel], lp.MAX_CERTIFIED_DRAW)
    assert _lp_numerator(prof, 22, 6, 49, 4) >= 1245000
    assert _lp_numerator(prof, 22, 6, 49, 5) >= 30950


def test_dynamic_winner_sparse_4plus_ties_break_by_pool_4plus_synchronously(monkeypatch):
    # When max 4+ hits in the causal window is sparse (1..2) and 5+/6+ also tie,
    # causal pool 4+ hits break the tie before declaration order.
    totals_sparse = np.array([
        [2, 0, 0],  # frequency
        [1, 0, 0],
        [2, 0, 0],  # compact_transition_prior (more pool 4+ hits)
        [0, 0, 0],
        [2, 0, 0],
        [1, 0, 0],  # random control (< 2)
    ], dtype=np.int64)
    pool_p4 = np.array([3, 1, 9, 0, 4, 2], dtype=np.int64)
    assert dw._winner(totals_sparse, dw.MIN_DAYS, (4, 5, 6), pool_p4) == (2, "winner")

    # Above SPARSE_TIE_MAX_HITS (e.g. 5 four-plus hits), declaration order still wins equal (4+,5+,6+).
    totals_dense = totals_sparse.copy()
    totals_dense[[0, 2, 4], 0] = 5
    assert dw._winner(totals_dense, dw.MIN_DAYS, (4, 5, 6), pool_p4) == (0, "winner")

    # Full causal pipeline check: dynamic_forecasts and lr_range_analysis agree on sparse pool-4+ tie-break.
    scheme = resolve_lr_scheme("6/49", 57)  # 12-number reduced scheme (22 variants, incomplete 4-cover)
    count = dw.WARMUP_DRAWS + dw.WINDOW_DAYS
    pool0 = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18]
    pool4 = [21, 22, 24, 25, 27, 28, 30, 31, 33, 34, 36, 37]
    pool_other = [1, 4, 7, 10, 13, 16, 19, 23, 26, 29, 32, 35]

    v0_idx = [p - 1 for p in scheme.variants[0]]
    ticket_hit_0 = np.array([*(pool0[i] for i in v0_idx[:4]), 48, 49])
    ticket_hit_4 = np.array([*(pool4[i] for i in v0_idx[:4]), 48, 49])
    # Find a 4-subset of pool4 positions that is NOT covered by any variant of Cod 57 (pool 4+ without ticket 4+)!
    covered_4 = {
        tuple(sorted(c))
        for var in scheme.variants
        for c in __import__("itertools").combinations([p - 1 for p in var], 4)
    }
    uncovered_pos = next(
        c for c in __import__("itertools").combinations(range(scheme.n), 4) if c not in covered_4
    )
    pool_only_hit_4 = np.array([*(pool4[i] for i in uncovered_pos), 48, 49])

    draws = []
    for i in range(count):
        off = i - dw.WARMUP_DRAWS
        if off in (0, 1):
            draws.append(ticket_hit_0)  # 2 ticket 4+ hits for frequency
        elif off in (2, 3):
            draws.append(ticket_hit_4)  # 2 ticket 4+ hits for markov_lag2
        elif 4 <= off < 10:
            draws.append(pool_only_hit_4)  # +6 extra pool 4+ hits (0 ticket 4+) for markov_lag2!
        else:
            draws.append(np.array([40, 41, 42, 43, 44, 45]))
    matrix = np.stack(draws)
    cutoffs = np.arange(count)

    scores = np.zeros((len(dw.CANDIDATES) + 1, 49))
    for n in pool0:
        scores[0, n - 1] = 50.0
    for k in (1, 2, 3, -1):
        for n in pool_other:
            scores[k, n - 1] = 50.0
    for n in pool4:
        scores[4, n - 1] = 50.0

    monkeypatch.setattr(
        dw, "_score_rows", lambda cands, hist, bnds, univ, rep: (scores, np.zeros(len(cands), dtype=bool))
    )
    monkeypatch.setattr(
        lra, "_score_rows", lambda cands, hist, bnds, univ, rep: (scores, np.zeros(len(cands), dtype=bool))
    )

    _, report = dw.choose_dynamic_winner(matrix, cutoffs, scheme, max_run=2)
    assert report["method"] == "markov_lag2"
    assert report["hits"] == {"4": 2, "5": 0, "6": 0}

    indicators = np.zeros((count + 1, 49), dtype=np.uint8)
    indicators[np.arange(count)[:, None], matrix - 1] = 1
    predictor = lra._dynamic_predictor(matrix, cutoffs, cutoffs[dw.WARMUP_DRAWS:], scheme, 49, indicators, 100)
    assert sorted(predictor(count)(tuple(range(1, 50))).tolist()) == pool4
