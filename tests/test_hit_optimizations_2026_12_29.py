"""Regression tests for 2026-12-29 multi-game, multi-budget ticket & historical hit optimizations."""

from __future__ import annotations

from math import comb
from pathlib import Path
from random import Random

import pandas as pd
import pytest

import covering.anneal_hits as ah
import covering.budget_climb as bc
import covering.large_pool as lp
from covering.budget_climb import _climb_legacy
from covering.dispatch import generate_wheel
from covering.lr_budget import FOUR_PLUS, SINGLE_SCHEME_MODE, official_layout_options, recommend_games
from covering.lr_simple_rows import _GAMES, simple_rows
from covering.lr_schemes import padded_lr_signature
from covering.probability import wheel_hit_probabilities, wheel_hit_profile
from loto_enterprise.core import walk_forward_adapter as wfa
from loto_enterprise.core.lr_auto_catalog import choose_auto_ticket
from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme, recommend_playable_games
from loto_enterprise.core.lr_joint_selection import covered
from loto_enterprise.core.lr_simple_auto import SIMPLE_MODE, simple_label, simple_plan
from loto_enterprise.core.lr_surgical_pack import pack_surgical_rows
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward
from ui_wfv_replay import simple_draws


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
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "min_gain"),
    [
        ("6/49", 6, 6, 49, 14, 4, 30, 3, 6000),
        ("6/49", 6, 6, 49, 16, 4, 64, 4, 800),
        ("5/40", 5, 6, 40, 19, 4, 40, 3, 11000),
        ("5/40", 5, 6, 40, 19, 4, 64, 4, 150),
        ("joker", 5, 5, 45, 19, 4, 64, 3, 300),
    ],
)
def test_deterministic_1ball_sweep_lifts_small_budget_wheels_across_all_games(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, min_gain
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}

    ah._anneal.cache_clear()
    ah._polish_cached.cache_clear()
    monkeypatch.setattr(ah, "_deterministic_sweep", lambda *args, **kwargs: (args[-1], 0))
    before, _ = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    monkeypatch.undo()
    ah._anneal.cache_clear()
    ah._polish_cached.cache_clear()
    after, cov = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    assert len(after) == len(before) == cap == len({tuple(t) for t in after})
    assert {n for t in after for n in t} == set(pool)
    assert cov > 0.0
    n0 = _numerators(pool, before, draw_n, max_num)
    n1 = _numerators(pool, after, draw_n, max_num)
    for t in n0:
        assert n1[t] >= n0[t]
    assert n1[target] - n0[target] >= min_gain
    assert "sw1" in wfa._wheel_sig(v, game, g, None, cap).split("|")


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "min_4plus"),
    [
        ("6/49", 6, 6, 49, 17, 4, 120, 1017000),
        ("6/49", 6, 6, 49, 18, 4, 150, 1241000),
        ("5/40", 5, 6, 40, 15, 4, 120, 259600),
        ("5/40", 5, 6, 40, 19, 4, 150, 363800),
        ("joker", 5, 5, 45, 18, 4, 140, 25850),
        ("joker", 5, 5, 45, 19, 4, 250, 43250),
    ],
)
def test_budget_climb_1ball_sweep_lifts_medium_and_large_budgets_across_all_games(
    game, pick, draw_n, max_num, v, g, cap, min_4plus
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}
    bc._climb_cached.cache_clear()
    wheel, cov = generate_wheel("hitcover", pool, pick, g, cap, scores, None, draw_n, max_num)

    assert len(wheel) == cap == len({tuple(t) for t in wheel})
    assert {n for t in wheel for n in t} == set(pool)
    assert cov > 0.0
    nums = _numerators(pool, wheel, draw_n, max_num)
    assert nums[4] >= min_4plus
    if not padded_lr_signature(v, pick, cap):
        assert "sw1" in wfa._wheel_sig(v, game, g, None, cap).split("|")
    assert _climb_legacy is not None


@pytest.mark.parametrize(
    ("game", "pick", "draw_n", "max_num", "v", "g", "cap", "target", "min_gain"),
    [
        ("6/49", 6, 6, 49, 20, 3, 50, 4, 6800),
        ("6/49", 6, 6, 49, 22, 3, 120, 4, 15000),
        ("6/49", 6, 6, 49, 20, 4, 0, 5, 1500),
        ("5/40", 5, 6, 40, 21, 3, 80, 4, 2500),
        ("5/40", 5, 6, 40, 22, 3, 0, 4, 20000),
        ("joker", 5, 5, 45, 21, 3, 80, 3, 8000),
        ("joker", 5, 5, 45, 22, 3, 0, 4, 1200),
    ],
)
def test_large_pool_1ball_refinement_dominates_capped_and_uncapped_across_all_games(
    monkeypatch, game, pick, draw_n, max_num, v, g, cap, target, min_gain
):
    pool = list(range(1, v + 1))
    scores = {n: float(v - i) for i, n in enumerate(pool)}

    lp._canonical_cover.cache_clear()
    monkeypatch.setattr(lp, "_refine_one_ball_exact", lambda _v, _p, _g, tickets, **_k: tuple(tickets))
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
    assert lp._dominates_bounded_profile(v, pick, g, p0, p1)
    for th in range(3, min(pick, draw_n) + 1):
        assert _lp_numerator(p1, v, draw_n, max_num, th) >= _lp_numerator(p0, v, draw_n, max_num, th)
    assert _lp_numerator(p1, v, draw_n, max_num, target) - _lp_numerator(p0, v, draw_n, max_num, target) >= min_gain
    assert "ob1" in wfa._wheel_sig(v, game, g, None, cap).split("|")


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
@pytest.mark.parametrize("threshold", [3, 4])
@pytest.mark.parametrize("count", [12, 45, 130])
def test_pack_surgical_rows_preserves_slip_contract_and_union_coverage(game, threshold, count):
    maximum, pick, zones, _ = _GAMES[game]
    ranking = Random(2026 + count + threshold).sample(range(1, maximum + 1), maximum)
    initial = simple_rows(game, ranking, count)
    packed = pack_surgical_rows(game, initial, ranking, threshold)

    assert len(packed) == len(set(packed)) == count
    for start in range(0, count, zones):
        slip = packed[start : start + zones]
        assert len({ball for row in slip for ball in row}) == len(slip) * pick
    for row in packed:
        assert tuple(sorted(set(row))) == row and len(row) == pick
        assert all(1 <= ball <= maximum for ball in row)
        assert all(c - a > 2 for a, c in zip(row, row[2:]))
    assert covered(game, packed, 4) >= covered(game, initial, 4)
    assert covered(game, packed, 5) >= covered(game, initial, 5)


@pytest.mark.parametrize(
    ("game", "csv_rel", "budget", "min_4plus", "min_cov4_gain"),
    [
        ("6/49", "_ISTORIC/loto_6_49.csv", 100, 11, 0),
        ("5/40", "_ISTORIC/loto_5_40.csv", 150, 16, 500),
        ("joker", "_ISTORIC/joker.csv", 350, 7, 4),
    ],
)
def test_surgical_pack_lifts_simple_and_auto_historical_and_ticket_hits_with_verified_replay(
    monkeypatch, game, csv_rel, budget, min_4plus, min_cov4_gain
):
    import loto_enterprise.core.lr_surgical_pack as sp_mod

    df = pd.read_csv(csv_rel)
    source = (Path(csv_rel).name, df)

    monkeypatch.setattr(sp_mod, "challenge_simple_surgical", lambda _ch, proof: proof)
    base_plan = simple_plan(game, budget, source, target_day="2027-01-04")
    monkeypatch.undo()
    opt_plan = simple_plan(game, budget, source, target_day="2027-01-04")

    base_wf = base_plan["walk_forward"]
    opt_wf = opt_plan["walk_forward"]
    assert opt_wf["selected"].startswith(("spack3:", "spack4:"))
    assert "Compactare combinatorică" in simple_label(opt_wf["selected"])
    assert opt_wf["summary"]["ticket_5plus"] >= base_wf["summary"]["ticket_5plus"]
    assert opt_wf["summary"]["ticket_4plus"] >= max(base_wf["summary"]["ticket_4plus"], min_4plus)
    assert opt_wf["summary"]["ticket_3plus"] >= base_wf["summary"]["ticket_3plus"]
    assert opt_plan["attained"] - base_plan["attained"] >= min_cov4_gain
    assert opt_wf.get("draw_history") and len(opt_wf["draw_history"]) == opt_wf["summary"]["evaluated"]

    # Full independent replay audit via ui_wfv_replay.simple_draws
    replayed = simple_draws(opt_plan, source)
    assert len(replayed) == opt_wf["summary"]["evaluated"]
    assert sum(r["best"] >= 4 for r in replayed) == opt_wf["summary"]["ticket_4plus"]
    assert sum(r["best"] >= 3 for r in replayed) == opt_wf["summary"]["ticket_3plus"]

    # Verify Auto ticket integration & replay on 5/40 150 lei where Simple wins Auto
    if game == "5/40":
        layout, = recommend_games(
            budget, FOUR_PLUS, game, **official_layout_options(SINGLE_SCHEME_MODE)
        )
        scheme_code = budget_plan_scheme(layout).code
        base_rec, = recommend_playable_games(
            budget,
            FOUR_PLUS,
            game,
            {game: source},
            pool_codes={game: scheme_code},
            lookback=100,
            dynamic=False,
            joker_size=1,
            inverse=False,
            hit_target=4,
            **official_layout_options(SINGLE_SCHEME_MODE),
        )
        wf_res = validate_lr_walk_forward(
            game,
            source,
            budget_lei=budget,
            objective=FOUR_PLUS,
            depth=10,
            replay_policy="fixed",
            budget_mode=SINGLE_SCHEME_MODE,
            scheme=scheme_code,
            inverse=False,
            restricted=False,
            dynamic=False,
            lookback=100,
            hit_target=4,
            joker_size=1,
        )
        wf_settings = dict(
            wf_res["settings"] if "settings" in wf_res else {},
            budget_lei=budget,
            objective=FOUR_PLUS,
            scheme=wf_res["scheme_code"],
            budget_mode=SINGLE_SCHEME_MODE,
            inverse=False,
            restricted=False,
            dynamic=False,
            lookback=100,
            hit_target=4,
            joker_size=1,
            auto_options_result=True,
            requested_lookback=100,
        )
        seeded = dict(
            base_rec,
            walk_forward=dict(
                game=game,
                source=source[0],
                history_hash=wf_res["history_hash"],
                summary=wf_res["summary"],
                settings=wf_settings,
                price_bani=wf_res["price_bani"],
                variants=wf_res["variants"],
                scheme_code=wf_res["scheme_code"],
            ),
        )
        auto_ticket = choose_auto_ticket(seeded, source, requested_budget_lei=budget, target_day="2027-01-04")
        if (
            auto_ticket["budget_mode"] == SIMPLE_MODE
            and not auto_ticket["walk_forward"].get("fusion")
            and not auto_ticket["walk_forward"].get("distinct")
        ):
            auto_replayed = simple_draws(auto_ticket, source)
            assert len(auto_replayed) == auto_ticket["walk_forward"]["summary"]["evaluated"]
