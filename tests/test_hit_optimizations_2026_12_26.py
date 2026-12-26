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
