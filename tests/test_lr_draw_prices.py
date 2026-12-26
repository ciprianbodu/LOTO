"""One-zone tariff checks for the Romanian Christmas 2026 draw."""

import pytest

from covering.lr_budget import FOUR_PLUS, recommend_games
from loto_enterprise.core.lr_draw_prices import (
    auto_reference_bani,
    auto_reference_lei,
    effective_price_bani,
)


DAY = "2026-12-24"
NORMAL = "2026-12-20"
# Game, code, variants, standard price, special price (including one ticket fee).
PRICES = (
    ("6/49", 48, 12, 9650, 10850),
    ("6/49", 49, 15, 12050, 13550),
    ("6/49", 50, 30, 24050, 27050),
    ("6/49", 56, 66, 52850, 59450),
    ("6/49", 57, 22, 17650, 19850),
    ("6/49", 58, 132, 105650, 118850),
    ("6/49", 59, 112, 89650, 100850),
    ("5/40", 15, 9, 4550, 5450),
    ("5/40", 16, 21, 10550, 12650),
    ("5/40", 17, 30, 15050, 18050),
    ("5/40", 18, 51, 25550, 30650),
    ("5/40", 25, 66, 33050, 39650),
    ("5/40", 26, 113, 56550, 67850),
    ("5/40", 27, 173, 86550, 103850),
    ("5/40", 28, 255, 127550, 153050),
    ("5/40", 35, 243, 121550, 145850),
    ("5/40", 36, 327, 163550, 196250),
    ("5/40", 37, 348, 174050, 208850),
    ("5/40", 38, 443, 221550, 265850),
    ("5/40", 45, 488, 244050, 292850),
    ("5/40", 46, 562, 281050, 337250),
    ("5/40", 47, 732, 366050, 439250),
    ("5/40", 48, 930, 465050, 558050),
    ("joker", 12, 118, 82650, 94450),
    ("joker", 13, 54, 37850, 43250),
    ("joker", 14, 38, 26650, 30450),
    ("joker", 15, 22, 15450, 17650),
    ("joker", 23, 51, 35750, 40850),
    ("joker", 24, 14, 9850, 11250),
    ("joker", 25, 30, 21050, 24050),
    ("joker", 34, 9, 6350, 7250),
    ("joker", 35, 6, 4250, 4850),
    ("joker", 45, 5, 3550, 4050),
)


@pytest.mark.parametrize("game,code,variants,standard,special", PRICES)
def test_exact_price_selects_original_code(game, code, variants, standard, special):
    assert auto_reference_bani(game, special, DAY) == standard
    assert auto_reference_bani(game, standard, DAY) == standard
    assert auto_reference_bani(game, special, DAY, auto=False) == special
    assert auto_reference_bani(game, special, NORMAL) == special
    assert auto_reference_bani(game, special - 1, DAY) == special - 1
    assert auto_reference_bani(game, special + 1, DAY) == special + 1
    amount = auto_reference_lei(game, special / 100, DAY)
    assert amount == standard / 100
    plan, = recommend_games(amount, FOUR_PLUS, game, single_scheme=True, allow_portfolio=False)
    assert plan["tickets"][0][0]["code"] == code
    assert plan["variants"] == variants
    assert effective_price_bani(plan, NORMAL) == standard
    assert effective_price_bani(plan, DAY) == special
    assert plan["price_bani"] == standard


def test_overlapping_prices_are_game_specific():
    for amount, reference in ((17650, 15450), (24050, 21050)):
        assert auto_reference_bani("6/49", amount, DAY) == amount
        assert auto_reference_bani("joker", amount, DAY) == reference
        assert auto_reference_bani("foreign", amount, DAY) == amount


def test_multiple_tickets_and_already_surcharged_price():
    plan = {"game": "5/40", "variants": 252, "tickets": [[], []], "price_bani": 126100}
    assert effective_price_bani(plan, DAY) == 151300
    simple = {"game": "6/49", "variants": 10, "tickets": [[]] * 4, "price_bani": 9200}
    assert effective_price_bani(simple, DAY) == 9200


def test_invalid_plan_and_unchanged_dates():
    plan = {"game": "6/49", "variants": 12, "tickets": [[]], "price_bani": 9600}
    with pytest.raises(ValueError):
        effective_price_bani(plan, DAY)
    assert effective_price_bani(dict(plan, game="foreign"), DAY) == 9600
    assert auto_reference_bani("6/49", 10850, "2025-12-24") == 10850
    assert auto_reference_lei("6/49", 108.5, DAY, auto=False) == 108.5
    with pytest.raises(ValueError):
        auto_reference_lei("6/49", 108.501, DAY)
