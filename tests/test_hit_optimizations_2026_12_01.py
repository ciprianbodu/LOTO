"""Regression tests for exact wheeling hit optimizations and LR validation guards."""

from __future__ import annotations

from math import comb

import pandas as pd
import pytest

import covering.final_profile as fp
import covering.guarantee_portfolio as gp
import covering.lr_schemes as lrs
import ui_lr_budget
from covering.dispatch import generate_wheel
from covering.lr_budget import CERTIFIED_PORTFOLIO_MODE, FOUR_PLUS, recommend_games
from covering.probability import wheel_hit_probabilities, wheel_hit_profile
from loto_enterprise.core import walk_forward_adapter as wfa
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_ticket_experts import online_ticket_forecast


def _numerators(pool, wheel, draw_n: int, max_num: int) -> dict[int, int]:
    denom = comb(max_num, draw_n)
    probs = wheel_hit_probabilities(pool, wheel, draw_n, max_num)["ticket"]
    return {t: round(probs[t] * denom) for t in range(3, min(len(wheel[0]), draw_n) + 1)}


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "expected_min"),
    [
        ("6/49", 6, 6, 49, 13, 4, 64, 4, 478338),
        ("6/49", 6, 6, 49, 15, 5, 50, 4, 512948),
        ("5/40", 5, 6, 40, 13, 4, 30, 4, 82554),
        ("5/40", 5, 6, 40, 14, 4, 50, 4, 128373),
        ("joker", 5, 5, 45, 11, 5, 20, 3, 97515),
        ("joker", 5, 5, 45, 15, 3, 50, 4, 9795),
        ("joker", 5, 5, 45, 16, 4, 64, 3, 271922),
    ],
)
def test_final_profile_search_strictly_improves_540_joker_and_mid_649(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, expected_min
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    assert fp.final_profile_applies(v, pick, g, cap, None, draw_n, max_num, "hitcover")
    assert wfa._wheel_sig(v, game, g, None, cap).endswith("|fp1")

    monkeypatch.setattr(fp, "final_profile_applies", lambda *a, **k: False)
    before, cov0 = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)
    monkeypatch.undo()
    after, cov1 = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    assert len(after) == len(before) == cap == len({tuple(t) for t in after})
    assert cov1 >= cov0 - 1e-9
    n0 = _numerators(pool, before, draw_n, max_num)
    n1 = _numerators(pool, after, draw_n, max_num)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[target] >= expected_min > n0[target]


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "cap", "expected_min_5plus"),
    [
        ("6/49", 6, 6, 49, 15, 450, 89053),
        ("5/40", 5, 6, 40, 14, 450, 14522),
        ("5/40", 5, 6, 40, 16, 450, 15376),
    ],
)
def test_guarantee_portfolio_greedy_padding_lifts_top_hits(
    monkeypatch, game, pick, draw_n, max_num, v, cap, expected_min_5plus
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    monkeypatch.setattr(gp, "_greedy_padded_positions", lambda v_, p_, l_, b_, d_, base: base)
    # Measure the greedy padding alone, without the later certified adoption of
    # final lower-guarantee wheels (`covering.dispatch._adopt_final_lower_guarantees`).
    import covering.dispatch as dispatch

    monkeypatch.setattr(dispatch, "_adopt_final_lower_guarantees", lambda *a: (a[-2], a[-1]))
    before, _ = generate_wheel("hitcover", pool, pick, pick, cap, scores, None, draw_n, max_num)
    monkeypatch.undo()
    after, _ = generate_wheel("hitcover", pool, pick, pick, cap, scores, None, draw_n, max_num)

    assert len(after) == len(before) == cap == len({tuple(t) for t in after})
    n0 = _numerators(pool, before, draw_n, max_num)
    n1 = _numerators(pool, after, draw_n, max_num)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[5] >= expected_min_5plus > n0[5]
    assert "|lg2:" in wfa._wheel_sig(v, game, pick, None, cap)


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "expected_min"),
    [
        ("6/49", 6, 6, 49, 9, 5, 14, 4, 103404),
        ("6/49", 6, 6, 49, 10, 5, 31, 5, 7308),
        ("6/49", 6, 6, 49, 12, 4, 24, 4, 258000),
        ("5/40", 5, 6, 40, 17, 4, 489, 4, 726986),
        ("5/40", 5, 6, 40, 17, 4, 500, 4, 732552),
        ("6/49", 6, 6, 49, 12, 6, 86, 5, 20007),
        ("5/40", 5, 6, 40, 15, 5, 391, 5, 13257),
    ],
)
def test_padded_lr_schemes_remove_cliff_above_official_sizes(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, expected_min
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    sig = lrs.padded_lr_signature(v, pick, cap)
    assert sig and f"|plr{sig}" in wfa._wheel_sig(v, game, g, None, cap)
    assert "|lr" not in wfa._wheel_sig(v, game, g, None, cap)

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
    assert n1[target] >= expected_min > n0[target]


def test_fixed_share_inverse_rejects_portfolio_exceeding_half_of_urna2():
    lot = require_lottery("joker", "RO")
    plan, = recommend_games(500, FOUR_PLUS, "joker", single_scheme=True)
    # A multi-zone plan whose catalog_joker_slots exceeds half of Urna 2 (10) cannot run inverse Fixed Share.
    over_half = {**plan, "catalog_joker_slots": 11}
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=30).strftime("%d-%m-%Y"),
        "n1": 1, "n2": 2, "n3": 3, "n4": 4, "n5": 5, "joker": 1,
    })
    scheme = lrs.lr_schemes("joker")[0]
    with pytest.raises(ValueError, match="Urna 2 Joker"):
        online_ticket_forecast(
            lot, over_half, scheme, frame, inverse=True, number_range=None,
            lookback=100, joker_size=5, objective=FOUR_PLUS,
        )


def test_ui_ticket_validation_checks_certified_portfolio_price_and_variants():
    plan, = recommend_games(350, FOUR_PLUS, "6/49", single_scheme=True)
    plan["forecast"] = {"history_hash": "h123", "number_range": None}
    valid_result = {
        "game": "6/49",
        "source": "loto_6_49.csv",
        "history_hash": "h123",
        "scheme_code": 57,
        "ticket_codes": [[49, 57]],
        "price_bani": plan["price_bani"],
        "variants": plan["variants"],
        "settings": {"budget_mode": CERTIFIED_PORTFOLIO_MODE, "scheme": 57, "budget_lei": 350, "restricted": False},
        "summary": {"objective_evaluated": 10, "evaluated": 10},
    }
    evidence = ui_lr_budget._ticket_validation(plan, valid_result)
    assert evidence["price_bani"] == plan["price_bani"]
    assert evidence["variants"] == plan["variants"]

    assert evidence["ticket_codes"] == [[49, 57]]

    for change in ({"price_bani": 24050}, {"variants": 30}, {"ticket_codes": [[50, 57]]}):
        with pytest.raises(ValueError, match="Portofoliul, costul sau numărul de variante"):
            ui_lr_budget._ticket_validation(plan, {**valid_result, **change})


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "expected_min_gain"),
    [
        ("6/49", 6, 6, 49, 13, 5, 100, 5, 36),
        ("6/49", 6, 6, 49, 16, 5, 350, 5, 34),
        ("5/40", 5, 6, 40, 13, 5, 175, 5, 6),
        ("5/40", 5, 6, 40, 15, 4, 100, 4, 75),
        ("5/40", 5, 6, 40, 16, 4, 100, 4, 265),
        ("joker", 5, 5, 45, 15, 4, 220, 4, 30),
        ("joker", 5, 5, 45, 16, 4, 100, 4, 14),
    ],
)
def test_final_profile_extends_to_65_512_without_touching_legacy_pool16_64(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, expected_min_gain
):
    assert not fp.final_profile_applies(16, 6, 4, 64, None, 6, 49, "hitcover")
    assert fp.final_profile_applies(v, pick, g, cap, None, draw_n, max_num, "hitcover")
    assert wfa._wheel_sig(v, game, g, None, cap).endswith("|fp1")

    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    monkeypatch.setattr(fp, "final_profile_applies", lambda *a, **k: False)
    before, cov0 = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)
    monkeypatch.undo()
    after, cov1 = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    assert len(after) == len(before) == cap == len({tuple(t) for t in after})
    assert cov1 >= cov0 - 1e-9
    n0 = _numerators(pool, before, draw_n, max_num)
    n1 = _numerators(pool, after, draw_n, max_num)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[target] - n0[target] >= expected_min_gain


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "expected_min_gain"),
    [
        ("6/49", 6, 6, 49, 21, 3, 40, 4, 1200),
        ("6/49", 6, 6, 49, 23, 3, 80, 4, 7000),
        ("5/40", 5, 6, 40, 21, 3, 40, 4, 500),
        ("joker", 5, 5, 45, 23, 3, 80, 4, 40),
        ("6/49", 6, 6, 49, 20, 4, 0, 5, 2300),
        ("6/49", 6, 6, 49, 21, 3, 0, 4, 48000),
        ("5/40", 5, 6, 40, 22, 3, 0, 4, 4900),
        ("joker", 5, 5, 45, 22, 3, 0, 4, 500),
    ],
)
def test_large_pool_20_25_certified_refinement_lifts_capped_and_uncapped_hits(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, expected_min_gain
):
    import covering.large_pool as lp

    assert lp.certified_refinement_applies(v, pick, g, cap, 0)
    assert wfa._wheel_sig(v, game, g, None, cap).endswith("|lp3")
    assert wfa._wheel_sig(26, game, g, None, cap).endswith("|lp2")

    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    lp._canonical_cover.cache_clear()
    monkeypatch.setattr(lp, "certified_refinement_applies", lambda *a, **k: False)
    before, cov0 = lp.generate_large_pool_wheel(pool, pick, g, cap, scores)
    monkeypatch.undo()
    lp._canonical_cover.cache_clear()
    after, cov1 = lp.generate_large_pool_wheel(pool, pick, g, cap, scores)

    assert len(after) == len(before) == len({tuple(t) for t in after})
    if cap == 0:
        assert cov0 == cov1 == 100.0
    else:
        assert cov1 >= cov0 - 1e-9

    p0 = lp._bounded_hit_profile(v, [tuple(n - 1 for n in t) for t in before], lp.MAX_CERTIFIED_DRAW)
    p1 = lp._bounded_hit_profile(v, [tuple(n - 1 for n in t) for t in after], lp.MAX_CERTIFIED_DRAW)
    denom_num = lambda prof, th: sum(
        prof[sz][th] * comb(max_num - v, draw_n - sz)
        for sz in range(th, min(v, draw_n) + 1)
        if 0 <= draw_n - sz <= max_num - v
    )
    for th in range(3, min(pick, draw_n) + 1):
        assert denom_num(p1, th) >= denom_num(p0, th)
    assert denom_num(p1, target) - denom_num(p0, target) >= expected_min_gain
