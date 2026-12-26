"""Double-draw ticket pricing, catalogue collisions and Romanian draw dates."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from covering.lr_budget import FOUR_PLUS, scheme_budget_bounds_bani
from covering.lr_schemes import complete_lr_schemes
from loto_enterprise.core import lr_prospective
from loto_enterprise.core.diverse_forecast_649 import live_simple_day
from loto_enterprise.core.lr_auto_catalog import _final_price
from loto_enterprise.core.lr_draw_prices import (
    NEW_YEAR_DAY, auto_reference_bani, effective_price_bani, maximum_draw_budget_bani, minimum_simple_budget_bani,
)
from loto_enterprise.core.lr_played_portfolio import expand_plan
from loto_enterprise.core.lr_simple_auto import simple_quote
from ui_lr_budget import reduced_layouts
from ui_runtime import _next_draw_date_for


UNITS = {"6/49": 1600, "5/40": 1000, "joker": 1400}
SCHEMES = [(game, s.code, s.size) for game in UNITS for s in complete_lr_schemes(game)]


def test_price_range_and_overlapping_code_prices():
    assert len(SCHEMES) == 33
    _, standard_maximum = scheme_budget_bounds_bani()
    assert maximum_draw_budget_bani(NEW_YEAR_DAY, standard_maximum) == 930050
    assert minimum_simple_budget_bani("all", NEW_YEAR_DAY) == 1650
    assert auto_reference_bani("6/49", 105650, NEW_YEAR_DAY) == 52850
    assert auto_reference_bani("6/49", 105650, "2027-01-03") == 105650


@pytest.mark.parametrize("price,code", [(216.49, 48), (216.50, 48), (216.51, 49)])
def test_nearest_code_one_ban_around_a_tie(price, code):
    plan, = reduced_layouts(price, FOUR_PLUS, "6/49", auto=False, target_day=NEW_YEAR_DAY)
    assert plan["tickets"][0][0]["code"] == code


@pytest.mark.parametrize("game,code,size", SCHEMES)
def test_each_code_is_priced_for_two_draws_and_one_slip(game, code, size):
    price = size * UNITS[game] + 50
    standard = size * (UNITS[game] // 2) + 50
    assert auto_reference_bani(game, price, NEW_YEAR_DAY) == standard
    plan, = reduced_layouts(price / 100, FOUR_PLUS, game, auto=False, target_day=NEW_YEAR_DAY)
    assert plan["tickets"][0][0]["code"] == code
    assert plan["budget_bani"] == plan["price_bani"] == standard
    assert effective_price_bani(plan, NEW_YEAR_DAY) == price
    paid = _final_price(dict(plan, forecast={}), price / 100, NEW_YEAR_DAY)
    assert paid["budget_bani"] == paid["price_bani"] == expand_plan(paid).price_bani == price
    with pytest.raises(ValueError):
        expand_plan(dict(paid, reference_budget_bani=standard + 1))
    quote = simple_quote(game, price / 100, NEW_YEAR_DAY)
    n = quote["variants"]
    capacity = {"6/49": 3, "5/40": 4, "joker": 2}[game]
    assert quote["price_bani"] == n * UNITS[game] + 50 * ((n + capacity - 1) // capacity)
    assert quote["price_bani"] <= price < (n + 1) * UNITS[game] + 50 * (n // capacity + 1)


@pytest.mark.parametrize("game,n,slips,price,code", [
    ("6/49", 6, 2, 9700, 48), ("5/40", 9, 3, 9150, 15), ("joker", 7, 4, 10000, 35),
])
def test_actual_100_lei_in_both_modes(game, n, slips, price, code):
    assert simple_quote(game, 100, NEW_YEAR_DAY) == dict(variants=n, price_bani=price, slips=slips)
    for auto in (False, True):
        plan, = reduced_layouts(100, FOUR_PLUS, game, auto=auto, target_day=NEW_YEAR_DAY)
        assert plan["requested_budget_lei"] == 100
        assert plan["tickets"][0][0]["code"] == code


def test_calendar_skips_27_december_only_in_romania(monkeypatch):
    now = datetime(2026, 12, 24, 19, 45, tzinfo=ZoneInfo("Europe/Bucharest"))
    monkeypatch.setattr(lr_prospective, "_clock", lambda: now)
    assert live_simple_day() == NEW_YEAR_DAY
    with pytest.raises(ValueError, match="absentă din program"):
        lr_prospective.draw_target(now, now.date(), requested="2026-12-27")
    assert _next_draw_date_for(today=date(2026, 12, 25), romanian=True) == "31-12-2026"
    assert _next_draw_date_for(today=date(2026, 12, 25)) == "27-12-2026"
    monkeypatch.setattr(lr_prospective, "_clock", lambda: now.replace(day=31))
    assert live_simple_day() == "2027-01-03"
