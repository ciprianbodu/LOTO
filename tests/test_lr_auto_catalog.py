"""Cost boundaries, real paid variants and the Auto calibration contract."""
from math import comb
from pathlib import Path

import pandas as pd
import pytest

from loto_enterprise.core import lr_auto_catalog as auto
from loto_enterprise.core.lr_played_portfolio import grade_plan
from loto_enterprise.core.lr_simple_auto import four_plus_coverage, simple_plan, simple_quote


@pytest.mark.parametrize("game,standard,special,counts", [
    ("6/49", 1056.50, 1188.50, (129, 129)),
    ("5/40", 4650.50, 5580.50, (907, 911)),
    ("joker", 826.50, 944.50, (114, 114)),
])
def test_all_simple_counts_up_to_the_most_expensive_code(game, standard, special, counts):
    lot = auto.require_lottery(game, "RO")
    for day, limit, maximum in zip((None, auto.SPECIAL_DAY), (standard, special), counts, strict=True):
        assert simple_quote(game, limit, day)["variants"] == maximum
        unit = round(lot.price * 100) + (100 if day else 0)
        for n in range(1, maximum + 1):
            slips = (n + lot.per_ticket - 1) // lot.per_ticket
            price = n * unit + slips * 50
            assert simple_quote(game, price / 100, day) == dict(price_bani=price, variants=n, slips=slips)
            if n > 1:
                assert simple_quote(game, (price - 1) / 100, day)["variants"] == n - 1
            else:
                with pytest.raises(ValueError):
                    simple_quote(game, (price - 1) / 100, day)


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_two_disjoint_zones_coverage_and_real_grading(game):
    lot = auto.require_lottery(game, "RO")
    path = Path(__file__).parents[1] / lot.csv
    src = path.name, pd.read_csv(path).tail(130).reset_index(drop=True)
    ticket = simple_plan(game, 2 * (lot.price + 1) + .5, src, target_day=auto.SPECIAL_DAY)
    one, two = ticket["tickets"][0]
    assert set(one["numbers"]).isdisjoint(two["numbers"])
    assert len(ticket["tickets"]) == 1
    if game == "joker":
        assert one["joker"] and two["joker"] and one["joker"] != two["joker"]
    draw = one["numbers"] + two["numbers"][:lot.draw_n - lot.pick_n]
    score = grade_plan(ticket, draw, one["joker"])
    assert score["paid_variants"] == score["distinct_variants"] == 2
    assert score["max_hits"] == lot.pick_n and score["winning_variants"] == 1
    # A draw of at most six balls cannot hit four balls in both disjoint zones.
    single = sum(comb(lot.pick_n, k) * comb(lot.max_n - lot.pick_n, lot.draw_n - k)
                 for k in range(4, lot.pick_n + 1))
    assert ticket["attained"] == 2 * single
    assert ticket["denominator"] == comb(lot.max_n, lot.draw_n)
    assert four_plus_coverage(game, [one["numbers"]] * 2)[0] == single
    proof = ticket["walk_forward"]
    assert auto.hit_order(proof["summary"]) == max(map(auto.hit_order, proof["comparison"].values()))


def test_incomplete_windows_and_changed_calibration_are_ineligible():
    ref = dict(training_rows=40, rows=10, first_date="2026-01-01", last_date="2026-02-01")
    score = dict(ref, objective_hits=2, ticket_4plus=2, objective_evaluated=10, evaluated=10)
    assert auto._full(score, ref)
    for changes in (dict(evaluated=9), dict(objective_evaluated=9), dict(training_rows=41),
                    dict(provisional_draws=1), dict(first_date="2026-01-02"), dict(objective_hits=3)):
        assert not auto._full({**score, **changes}, ref)
    for options in ({}, dict(depth=30, replay_policy="fixed"), dict(depth=10, replay_policy="daily")):
        assert auto.catalog_reference_plans([("6/49", ("history", None), dict(auto_options=options))]) is None


def test_catalogue_ties_favour_five_then_six_then_three_and_are_stable():
    def row(three, four, five, six):
        return dict(ticket_3plus=three, ticket_4plus=four, ticket_5plus=five, ticket_6plus=six)
    assert auto._best({"000": row(9, 6, 5, 3), "001": row(7, 7, 0, 0)}) == "001"
    assert auto._best({"000": row(9, 6, 3, 3), "100": row(7, 6, 4, 0)}) == "100"
    assert auto._best({"001": row(9, 6, 3, 0), "010": row(7, 6, 3, 1)}) == "010"
    assert auto._best({"011": row(6, 6, 3, 0), "010": row(7, 6, 3, 0)}) == "010"
    assert auto._best({"010": row(7, 6, 3, 0), "000": row(7, 6, 3, 0)}) == "000"
