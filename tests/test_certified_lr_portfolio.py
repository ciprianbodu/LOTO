"""A typed budget keeps the nearest official zone unless a portfolio strictly dominates it."""

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest

from covering.lr_budget import (
    ANY_PRIZE, CERTIFIED_PORTFOLIO_MODE, FOUR_PLUS, SINGLE_SCHEME_MODE, recommend_games, scoring_width,
    selects_official_layout, single_scheme_mode,
)
from covering.lr_pool_budget import positional_recipe
from covering.lr_portfolio import _example_pools
from covering.lr_schemes import scheme_numerators
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme
from loto_enterprise.core.lr_played_portfolio import expand_plan


def _codes(plan):
    return [zone["code"] for ticket in plan["tickets"] for zone in ticket]


def _tails(game, codes):
    lot = require_lottery(game, "RO")
    pieces = [resolve_lr_scheme(game, code) for code in codes]
    shared, _pools = _example_pools(pieces, lot.max_n)
    counts = {}
    for threshold in range(4, lot.pick_n + 1):
        assert shared < 2 * threshold - lot.draw_n
        counts[threshold] = sum(scheme_numerators(piece)[threshold] for piece in pieces)
    return counts


@lru_cache(maxsize=32)
def _exact_played_tails(game, codes, pools):
    """Count the union by extending each winning subset within the played pool."""
    lot = require_lottery(game, "RO")
    rows = [
        tuple(pool[position - 1] for position in row)
        for code, pool in zip(codes, pools, strict=True)
        for row in resolve_lr_scheme(game, code).variants
    ]
    numbers = {ball for row in rows for ball in row}
    outside = lot.max_n - len(numbers)
    bits = tuple(1 << (ball - 1) for ball in numbers)
    counts = {}
    for threshold in range(3, lot.pick_n + 1):
        layer = {
            sum(1 << (ball - 1) for ball in subset)
            for row in rows for subset in combinations(row, threshold)
        }
        total = 0
        for inside in range(threshold, lot.draw_n + 1):
            total += len(layer) * comb(outside, lot.draw_n - inside)
            if inside < lot.draw_n:
                layer = {mask | bit for mask in layer for bit in bits if not mask & bit}
        counts[threshold] = total
    return counts


def _played_tails(game, plan):
    zones = [zone for ticket in plan["tickets"] for zone in ticket]
    codes = tuple(zone["code"] for zone in zones)
    pools = tuple(tuple(zone["numbers"]) for zone in zones)
    shared = max((len(set(a) & set(b)) for a, b in combinations(pools, 2)), default=0)
    if shared + require_lottery(game, "RO").draw_n < 8:
        return _tails(game, codes)
    return _exact_played_tails(game, codes, pools)


def test_known_amounts_keep_the_nearest_single_scheme():
    for amount, game, code in ((100, "6/49", 48), (171, "6/49", 57), (200, "6/49", 57), (100, "5/40", 16)):
        plan, = recommend_games(amount, FOUR_PLUS, game, single_scheme=True)
        assert plan["budget_mode"] == SINGLE_SCHEME_MODE
        assert _codes(plan) == [code]
        assert scoring_width(plan) == budget_plan_scheme(plan).n


def test_in_budget_portfolio_raises_every_protected_threshold():
    plan, = recommend_games(300, FOUR_PLUS, "6/49", single_scheme=True)
    nearest, = recommend_games(300, FOUR_PLUS, "6/49", single_scheme=False)
    assert plan["budget_mode"] == CERTIFIED_PORTFOLIO_MODE
    assert _codes(plan) == [49, 57]
    assert plan["price_bani"] <= 300 * 100
    assert scoring_width(plan) == 22
    assert budget_plan_scheme(plan).code == 57
    assert budget_plan_scheme(plan).n == 12
    baseline = _tails("6/49", [50])
    adopted = _tails("6/49", _codes(plan))
    assert adopted[4] > baseline[4]
    assert all(adopted[threshold] >= baseline[threshold] for threshold in baseline)
    assert plan["attained"] == adopted[4]
    assert _codes(nearest) == _codes(plan)


def test_other_games_adopt_only_dominating_portfolios():
    joker, = recommend_games(125, FOUR_PLUS, "joker", single_scheme=True)
    assert _codes(joker) == [35, 35, 45]
    assert joker["price_bani"] <= 125 * 100
    assert scoring_width(joker) <= 24
    five, = recommend_games(200, FOUR_PLUS, "5/40", single_scheme=True)
    assert _codes(five) == [15, 17]
    assert five["price_bani"] <= 200 * 100
    unchanged, = recommend_games(500, FOUR_PLUS, "5/40", single_scheme=True)
    assert unchanged["budget_mode"] == SINGLE_SCHEME_MODE
    assert _codes(unchanged) == [26]


def test_over_budget_portfolio_does_not_replace_a_better_tail():
    plan, = recommend_games(400, FOUR_PLUS, "6/49", single_scheme=True)
    assert plan["budget_mode"] == SINGLE_SCHEME_MODE
    assert _codes(plan) == [56]


def test_played_portfolio_matches_the_typed_price():
    plan, = recommend_games(300, FOUR_PLUS, "6/49", single_scheme=True)
    width = scoring_width(plan)
    played = positional_recipe(plan, width, 0).place(range(1, width + 1))
    played.update(budget_bani=plan["budget_bani"], price_bani=plan["price_bani"],
                  forecast_pool=list(range(1, width + 1)))
    expanded = expand_plan(played)
    assert expanded.price_bani == plan["price_bani"]
    assert expanded.price_bani <= plan["budget_bani"]
    assert scoring_width(played) == width


def _history(rows, draw_size, maximum, bonus=False):
    rng = np.random.default_rng(171)
    frame = pd.DataFrame(
        [rng.choice(range(1, maximum + 1), draw_size, replace=False) for _ in range(rows)],
        columns=[f"n{i + 1}" for i in range(draw_size)],
    )
    frame["date"] = pd.date_range("2024-01-01", periods=rows).strftime("%d-%m-%Y")
    if bonus:
        frame["joker"] = rng.integers(1, 21, rows)
    return frame


def test_walk_forward_places_the_certified_width():
    from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward

    report = validate_lr_walk_forward(
        "6/49", ("fixture.csv", _history(24, 6, 49)), budget_lei=300, objective=FOUR_PLUS, scheme=57,
        inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4, joker_size=5,
        depth=20, budget_mode=CERTIFIED_PORTFOLIO_MODE,
    )
    assert report["price_bani"] == 29650
    played = [draw for draw in report["draws"] if "error" not in draw]
    assert played
    assert all(len(draw["pool"]) == 22 for draw in played)
    assert all(_zone_codes(draw["tickets"]) == (49, 57) for draw in played)


def test_walk_forward_places_every_certified_joker_zone():
    from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward

    report = validate_lr_walk_forward(
        "joker", ("fixture.csv", _history(24, 5, 45, bonus=True)), budget_lei=125, objective=FOUR_PLUS,
        scheme=35, inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4, joker_size=1,
        depth=20, budget_mode=CERTIFIED_PORTFOLIO_MODE,
    )
    played = [draw for draw in report["draws"] if "error" not in draw]
    assert played
    assert all(len(draw["pool"]) == 23 and len(draw["jokers"]) == 3 for draw in played)
    assert all(_zone_codes(draw["tickets"]) == (35, 35, 45) for draw in played)


def test_auto_keeps_and_checks_the_certified_portfolio(monkeypatch):
    from loto_enterprise.core import lr_auto_choices as auto

    frame = _history(40, 6, 49)
    _source, _depth, labels, _start = auto._selection_history("6/49", frame, 30)
    plan, = recommend_games(300, FOUR_PLUS, "6/49", single_scheme=True)
    seen = []

    def fake(_game, _source, **kwargs):
        seen.append(kwargs["budget_mode"])
        return {
            "budget_mode": kwargs["budget_mode"],
            "portfolio_refinement": {"complete": True},
            "draws": [{
                "date": day, "objective_hit": True, "paid_variants": plan["variants"],
                "price_bani": plan["price_bani"], "tickets": plan["tickets"],
            } for day in labels],
        }

    monkeypatch.setattr(auto, "validate_lr_walk_forward", fake)
    options = {
        "budget_lei": 300, "objective": FOUR_PLUS, "scheme": 57, "dynamic": True,
        "lookback": 100, "hit_target": 4, "joker_size": 5, "budget_mode": CERTIFIED_PORTFOLIO_MODE,
    }
    result = auto.select_lr_auto_choices("6/49", frame, options, depth=30)
    assert seen and set(seen) == {CERTIFIED_PORTFOLIO_MODE}
    assert result["hits"] == len(labels)

    def wrong(_game, _source, **kwargs):
        draws = fake(_game, _source, **kwargs)["draws"]
        draws[0] = {**draws[0], "tickets": [[{"code": 50}]], "price_bani": 24050}
        return {"budget_mode": CERTIFIED_PORTFOLIO_MODE, "portfolio_refinement": {"complete": True}, "draws": draws}

    monkeypatch.setattr(auto, "validate_lr_walk_forward", wrong)
    with pytest.raises(ValueError) as rejected:
        auto.select_lr_auto_choices("6/49", frame, options, depth=30)
    assert "Biletul evaluat diferă de portofoliul certificat" in str(rejected.value)


def _zone_codes(tickets):
    return tuple(zone["code"] for ticket in tickets for zone in ticket)


def test_official_layout_modes():
    assert single_scheme_mode(None) is False
    assert single_scheme_mode(SINGLE_SCHEME_MODE) is True
    assert single_scheme_mode(CERTIFIED_PORTFOLIO_MODE) is False
    assert selects_official_layout(None) is False
    assert selects_official_layout(SINGLE_SCHEME_MODE) is True
    assert selects_official_layout(CERTIFIED_PORTFOLIO_MODE) is True


@pytest.mark.parametrize(
    ("game", "amount", "expected_codes", "min_gain_4plus"),
    [
        ("6/49", 350, [49, 57], 404541),
        ("6/49", 650, [49, 56], 404541),
        ("6/49", 1100, [57, 59], 1273234),
        ("6/49", 1500, [56, 59], 1279792),
        ("5/40", 425, [15, 15, 25], 186200),
        ("5/40", 600, [18, 25], 246960),
        ("5/40", 900, [25, 26], 358050),
        ("5/40", 3000, [35, 37], 921271),
        ("joker", 171, [35, 35, 35, 35], 4516),
        ("joker", 225, [24, 35, 35, 35], 6089),
        ("joker", 300, [24, 24, 24], 8106),
        ("joker", 400, [14, 24, 45], 10296),
        ("joker", 500, [15, 15, 15, 45], 13445),
        ("joker", 1000, [12, 15], 23495),
        ("joker", 1200, [12, 23], 26895),
    ],
)
def test_constrained_certified_portfolios_dominate_across_all_thresholds(
    game, amount, expected_codes, min_gain_4plus
):
    from covering.lr_budget import _exact_portfolio_aux, nearest_single_scheme
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game, "RO")
    near_scheme, _ = nearest_single_scheme(lot, amount * 100)
    baseline = scheme_numerators(near_scheme)
    plan, = recommend_games(amount, FOUR_PLUS, game, single_scheme=True)
    assert plan["budget_mode"] == CERTIFIED_PORTFOLIO_MODE
    assert _codes(plan) == expected_codes
    assert plan["price_bani"] <= amount * 100
    assert scoring_width(plan) <= 24
    tails = _played_tails(game, plan)
    assert plan["attained"] == tails[4] == min_gain_4plus > baseline[4]
    for threshold, value in tails.items():
        assert value >= baseline[threshold]
    pools_key = tuple(tuple(z["numbers"]) for t in plan["tickets"] for z in t)
    three_plus, joker_any, joker_2j = _exact_portfolio_aux(game, tuple(expected_codes), pools_key)
    assert three_plus >= baseline[3]
    if 3 in tails:
        assert three_plus == tails[3]
    if lot.geo.second:
        _, base_any, base_2j = _joker_prize_counts(near_scheme)
        assert joker_any >= base_any and joker_2j >= base_2j


def test_joker_urna2_ranks_prioritize_larger_zones_and_survive_placement():
    from covering.lr_budget import _certified_candidates

    # Find a candidate where a later zone has more variants than an earlier zone (e.g. [15, 25, 45], width 24).
    unequal = next(
        item for item in _certified_candidates("joker")
        if item["codes_key"] == (15, 25, 45)
    )
    # Cod 25 (30 variants) > Cod 15 (22 variants) > Cod 45 (5 variants) -> ranks [2, 1, 3].
    assert unequal["joker_numbers"] == [2, 1, 3]
    plan = {
        "game": "joker", "game_name": "Joker", "objective": FOUR_PLUS,
        "budget_bani": unequal["price_bani"], "budget_mode": CERTIFIED_PORTFOLIO_MODE,
        "played_width": unequal["width"], "catalog_joker_slots": 3,
        "price_bani": unequal["price_bani"], "variants": unequal["variants"],
        "attained": unequal["attained"], "denominator": unequal["denominator"],
        "upper": None, "optimal": False, "anchor_size": unequal["anchor_size"],
        "tickets": [[
            {"code": c, "pool_size": len(p), "numbers": list(p), "joker": j}
            for c, p, j in zip(unequal["codes"], unequal["example_pools"], unequal["joker_numbers"], strict=True)
        ]],
    }
    placed = positional_recipe(plan, unequal["width"], 3).place(range(1, unequal["width"] + 1), [19, 7, 3])
    zones = [z for t in placed["tickets"] for z in t]
    assert [z["joker"] for z in zones] == [7, 19, 3]


@pytest.mark.parametrize(
    ("game", "amount", "expected_codes"),
    [
        ("6/49", 250, [49, 49]),
        ("6/49", 300, [49, 57]),
        ("6/49", 1100, [57, 59]),
        ("6/49", 1500, [57, 59]),
        ("5/40", 200, [15, 17]),
        ("5/40", 425, [15, 15, 25]),
        ("5/40", 900, [25, 26]),
        ("5/40", 3000, [35, 37]),
        ("joker", 125, [35, 35, 45]),
        ("joker", 171, [35, 35, 35, 35]),
        ("joker", 225, [35, 45, 45, 45, 45, 45]),
        ("joker", 300, [34, 34, 35, 35, 35, 35]),
        ("joker", 550, [24, 24, 24, 24, 24, 35]),
        ("joker", 1000, [14, 15, 15, 23]),
    ],
)
def test_certified_portfolios_dominate_for_any_prize_without_threshold_regression(
    game, amount, expected_codes
):
    from math import comb
    from covering.lr_budget import _exact_portfolio_aux, nearest_single_scheme
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators

    lot = require_lottery(game, "RO")
    near_scheme, _ = nearest_single_scheme(lot, amount * 100)
    baseline = scheme_numerators(near_scheme)
    plan, = recommend_games(amount, ANY_PRIZE, game, single_scheme=True)
    assert plan["budget_mode"] == CERTIFIED_PORTFOLIO_MODE
    assert _codes(plan) == expected_codes
    assert plan["price_bani"] <= amount * 100
    assert scoring_width(plan) <= 24
    tails = _played_tails(game, plan)
    for threshold, value in tails.items():
        assert value >= baseline[threshold]
    pools_key = tuple(tuple(z["numbers"]) for t in plan["tickets"] for z in t)
    three_plus, joker_any, joker_2j = _exact_portfolio_aux(game, tuple(expected_codes), pools_key)
    assert three_plus >= baseline[3]
    if 3 in tails:
        assert three_plus == tails[3]
    if game == "joker":
        denom, base_any, base_2j = _joker_prize_counts(near_scheme)
        assert plan["denominator"] == denom
        assert plan["attained"] == joker_any > base_any
        assert joker_2j >= base_2j
    elif game == "6/49":
        assert plan["denominator"] == comb(lot.max_n, lot.draw_n)
        assert plan["attained"] == three_plus > baseline[3]
    else:
        assert plan["denominator"] == comb(lot.max_n, lot.draw_n)
        assert plan["attained"] == tails[4] > baseline[4]


def test_walk_forward_places_certified_any_prize_portfolios():
    from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward

    report_649 = validate_lr_walk_forward(
        "6/49", ("fixture.csv", _history(24, 6, 49)), budget_lei=250, objective=ANY_PRIZE, scheme=49,
        inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4, joker_size=5,
        depth=20, budget_mode=CERTIFIED_PORTFOLIO_MODE,
    )
    assert report_649["price_bani"] == 24050
    played_649 = [draw for draw in report_649["draws"] if "error" not in draw]
    assert played_649
    assert all(len(draw["pool"]) == 20 for draw in played_649)
    assert all(_zone_codes(draw["tickets"]) == (49, 49) for draw in played_649)

    report_joker = validate_lr_walk_forward(
        "joker", ("fixture.csv", _history(24, 5, 45, bonus=True)), budget_lei=171, objective=ANY_PRIZE,
        scheme=35, inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4, joker_size=1,
        depth=20, budget_mode=CERTIFIED_PORTFOLIO_MODE,
    )
    played_joker = [draw for draw in report_joker["draws"] if "error" not in draw]
    assert played_joker
    assert all(len(draw["pool"]) == 24 and len(draw["jokers"]) == 4 for draw in played_joker)
    assert all(_zone_codes(draw["tickets"]) == (35, 35, 35, 35) for draw in played_joker)


def test_common_anchor_seven_zone_joker_and_exact_overlap_540_portfolios():
    from covering.lr_budget import _best_certified_portfolio, _exact_union_numerators, nearest_single_scheme
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators
    from loto_enterprise.core.lr_range_analysis import compare_budget_ranges

    # Compare against the original seven-zone catalogue layout, including bonus prizes.
    lot_j = require_lottery("joker", "RO")
    near_j, _ = nearest_single_scheme(lot_j, 27500)
    base_j = scheme_numerators(near_j)
    _, base_any, base_2j = _joker_prize_counts(near_j)
    original = _best_certified_portfolio(lot_j, near_j, 27500, ANY_PRIZE)
    assert original["codes"] == [34, 45, 45, 45, 45, 45, 45]
    original_counts, original_any, original_two, _ = _exact_union_numerators(
        "joker", tuple(original["codes"]), tuple(map(tuple, original["example_pools"]))
    )
    plan_j, = recommend_games(275, ANY_PRIZE, "joker", single_scheme=True)
    assert plan_j["budget_mode"] == CERTIFIED_PORTFOLIO_MODE
    assert _codes(plan_j) == [35, 35, 35, 35, 45, 45, 45]
    assert plan_j["price_bani"] == original["price_bani"] == 27500
    assert scoring_width(plan_j) == 24
    assert plan_j["catalog_joker_slots"] == 7
    pools_j = tuple(tuple(z["numbers"]) for t in plan_j["tickets"] for z in t)
    counts_j, j_any, j_2j, distinct_j = _exact_union_numerators("joker", tuple(_codes(plan_j)), pools_j)
    assert distinct_j == plan_j["variants"] == 39
    assert all(counts_j[t] >= base_j[t] for t in (3, 4, 5))
    assert j_2j >= base_2j and plan_j["attained"] == j_any > base_any
    assert all(counts_j[t] >= original_counts[t] for t in (3, 4, 5))
    assert j_any > original_any and j_2j >= original_two

    # Both layouts now pack four zones on the same slip at the same price.
    lot_5 = require_lottery("5/40", "RO")
    for amount, expected in ((3700, [15, 17, 37, 37]), (4850, [16, 35, 37, 37])):
        near_5, _ = nearest_single_scheme(lot_5, amount * 100)
        base_5 = scheme_numerators(near_5)
        for obj in (FOUR_PLUS, ANY_PRIZE):
            plan_5, = recommend_games(amount, obj, "5/40", single_scheme=True)
            assert plan_5["budget_mode"] == CERTIFIED_PORTFOLIO_MODE
            assert _codes(plan_5) == expected
            assert scoring_width(plan_5) == 24
            pools_5 = tuple(tuple(z["numbers"]) for t in plan_5["tickets"] for z in t)
            counts_5, _, _, distinct_5 = _exact_union_numerators("5/40", tuple(expected), pools_5)
            assert distinct_5 == plan_5["variants"]
            assert all(counts_5[t] >= base_5[t] for t in (3, 4, 5))
            assert plan_5["attained"] == counts_5[4] > base_5[4]

    # Multi-zone inverse range analysis checks portfolio width (22*2 > 36) without running infeasible replay
    comp = compare_budget_ranges(
        300, FOUR_PLUS, "6/49", {"6/49": ("fixture.csv", _history(265, 6, 49))},
        inverse=True, budget_mode=CERTIFIED_PORTFOLIO_MODE,
    )
    assert comp["recommended_range"] is None
    assert comp["ranges"][1]["evaluated"] == 0
