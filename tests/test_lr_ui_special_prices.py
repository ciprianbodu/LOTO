"""A selected LR code, its nominal validation and its live price must stay together."""

import pytest

import ui_lr_budget as panel
from covering.lr_budget import FOUR_PLUS, recommend_games
from covering.lr_schemes import complete_lr_schemes
from loto_enterprise.core.lr_draw_prices import NEW_YEAR_DAY, SPECIAL_DAY
from loto_enterprise.core.lr_played_portfolio import expand_plan


UNITS = {"6/49": 800, "5/40": 500, "joker": 700}
SCHEMES = [(game, s.code, s.size) for game in UNITS for s in complete_lr_schemes(game)]


@pytest.mark.parametrize("day", [SPECIAL_DAY, NEW_YEAR_DAY])
@pytest.mark.parametrize("game,code,size", SCHEMES)
def test_manual_code_keeps_its_nominal_validation_and_charges_the_draw(game, code, size, day):
    nominal = size * UNITS[game] + 50
    live = size * (UNITS[game] + 100 if day == SPECIAL_DAY else 2 * UNITS[game]) + 50
    amount = live / 100
    plan, = panel.reduced_layouts(amount, FOUR_PLUS, game, auto=False, target_day=day)
    assert plan["tickets"][0][0]["code"] == code
    assert plan["budget_bani"] == plan["price_bani"] == nominal
    assert plan["requested_budget_lei"] == amount
    plan["forecast"] = {"code": code}
    plan["walk_forward"] = {"price_bani": nominal}
    paid, = panel._manual_prices([plan], amount, day)
    assert paid["budget_bani"] == paid["price_bani"] == expand_plan(paid).price_bani == live
    assert paid["walk_forward"]["price_bani"] == paid["reference_budget_bani"] == nominal
    assert paid["forecast"]["target_day"] == day
    assert plan["price_bani"] == nominal


@pytest.mark.parametrize("amount,code", [(100, 16), (127.99, 16), (128, 16), (128.01, 17), (306.5, 18)])
def test_manual_christmas_converts_only_exact_draw_prices(amount, code):
    plan, = panel.reduced_layouts(amount, FOUR_PLUS, "5/40", auto=False, target_day=SPECIAL_DAY)
    assert plan["tickets"][0][0]["code"] == code
    if amount != 306.5:
        assert plan["budget_bani"] == round(amount * 100)


def test_all_games_use_independent_references_for_analysis_and_generation(monkeypatch):
    # 176.50 is both the normal price of 6/49 code 57 and the Christmas price of Joker code 15.
    amount = 176.5
    expected = {"6/49": 176.5, "5/40": 176.5, "joker": 154.5}
    compared, generated = {}, {}

    def compare(reference, goal, game, *, recipe, **kwargs):
        assert recipe is not None and "reference_budgets" not in kwargs
        compared[game] = reference
        return {"game": game}

    def generate(reference, goal, game, *, paid_recipes, **kwargs):
        assert game in paid_recipes and "reference_budgets" not in kwargs
        generated[game] = reference
        plan, = recommend_games(reference, goal, game, single_scheme=True, allow_portfolio=False)
        return [dict(plan, forecast={"code": plan["tickets"][0][0]["code"]})]

    monkeypatch.setattr(panel, "compare_budget_ranges", compare)
    monkeypatch.setattr(panel, "recommend_playable_games", generate)
    _, inputs = panel._budget_input_snapshot(lambda _: {}, None, (amount, FOUR_PLUS, None), SPECIAL_DAY)
    panel._compare_games(amount, FOUR_PLUS, expected, inputs, False)
    plans = panel._generate_selection(amount, FOUR_PLUS, dict.fromkeys(expected), inputs, False, decisions={})
    assert compared == generated == expected
    paid = {p["game"]: p for p in panel._manual_prices(plans, amount, SPECIAL_DAY)}
    assert paid["joker"]["forecast"]["code"] == 15
    assert paid["joker"]["price_bani"] == 17650
    assert paid["6/49"]["forecast"]["code"] == 57
    assert paid["6/49"]["price_bani"] == 19850
