"""A typed budget keeps the nearest official zone unless a portfolio strictly dominates it."""

import numpy as np
import pandas as pd
import pytest

from covering.lr_budget import (
    CERTIFIED_PORTFOLIO_MODE, FOUR_PLUS, SINGLE_SCHEME_MODE, recommend_games, scoring_width,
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
