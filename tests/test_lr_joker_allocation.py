from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from loto_enterprise.core import lr_joker_allocation as allocation
from loto_enterprise.core.lr_played_portfolio import expand_plan, grade_draw, layout_identity
from loto_enterprise.core.lr_simple_auto import simple_quote, tickets_for


def test_exact_categories_only_on_the_matching_zone():
    hits = np.asarray([[5, 2, 1, 2], [4, 3, 5, 4], [3, 0, 0, 2]])
    correct = np.asarray([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    stats = allocation._metrics(hits, correct)
    assert stats["exact_5J"].tolist() == [False, True, False]
    assert stats["exact_4J"].tolist() == [False, True, False]
    assert not stats["exact_3J"].any()
    assert stats["exact_2J"].tolist() == [True, False, False]
    assert stats["variants_2J"].tolist() == [2, 0, 0]
    assert stats["paid_winning_variants"].tolist() == [3, 4, 1]


@pytest.mark.parametrize("loss", [None, 4, 7])
def test_each_later_block_has_veto_power(loss):
    values = np.asarray([[2, 0]] * 8)
    attached = np.asarray([[0, 1]] * 8)
    drawn = np.asarray([1, 1, 1, 1, -1, -1, -1, -1])
    if loss is not None:
        drawn[loss] = 0
    proof = allocation._decision(values, attached, drawn, [0, 0, 2, 3, 4, 5, 6, 7])
    assert proof["nominated"]
    assert proof["reversed"] == (loss is None)
    assert [b["stop"] for b in proof["blocks"]] == [4, 6, 8]
    assert proof["candidate"]["exact_2J"] > proof["previous"]["exact_2J"]


def test_short_histories_and_late_only_gain_do_not_promote():
    for days in ([0], [0, 1], [0, 1, 2, 3, 4, 5]):
        n = len(days)
        proof = allocation._decision(np.full((n, 1), 2), np.zeros((n, 1)),
                                      np.asarray([-1] * (n - 1) + [1]), days)
        assert not proof["reversed"]


def test_exchange_reconstructs_paid_slips_and_preserves_every_draw_up_to_relabelling(monkeypatch):
    ranks = list(range(1, 46))
    order = [7, 17]
    quote = simple_quote("joker", 22)
    tickets = tickets_for("joker", ranks, order, quote["variants"], "balanced")
    rows = [z["numbers"] for t in tickets for z in t]
    assert len(rows) == 3
    draw = rows[0][:2] + [v for v in ranks if not any(v in row for row in rows)][:3]
    summary = dict(training_rows=3, evaluated=8, ticket_3plus=0, ticket_4plus=0, ticket_5plus=0,
                   paid_winning_variants=0, any_prize_hits=0, ticket_joker_hits=0)
    forecast = dict(history_hash="abc", joker_selection=dict(source="conditional_set_lr"),
                    ranking=ranks, joker_order=order, jokers=order, selection=dict(placement="balanced"),
                    pool=sorted(set().union(*rows)))
    plan = dict(game="joker", budget_mode="simple_lr", objective="four_plus", price_bani=quote["price_bani"],
                budget_bani=2200, variants=3, tickets=tickets, forecast=forecast, evaluation=dict(tickets=tickets),
                walk_forward=dict(source="joker.csv", history_hash="abc", summary=summary, selected="balanced/test"))
    engine = SimpleNamespace(data=list(range(11)), _draw_matrix=[draw] * 11)
    monkeypatch.setattr(allocation.pattern, "_forecast_engine", lambda *a, **k: engine)
    monkeypatch.setattr(allocation.pattern, "training_cutoffs", lambda x: x)
    monkeypatch.setattr(allocation.pattern, "_joker_series", lambda *a: [(order, 17)] * 8 + [(order, None)])
    choices = SimpleNamespace(rows=lambda key, i: rows)
    source = ("joker.csv", object())
    original = deepcopy(plan)
    after = allocation.allocate_joker(plan, source, choices=choices)
    assert plan == original
    assert after["walk_forward"]["joker_allocation"]["reversed"]
    assert after["walk_forward"]["summary"]["exact_2J"] == 8
    assert after["walk_forward"]["summary"]["played_joker_hits"] == 8
    assert after["evaluation"]["layout"] == layout_identity(after)
    assert after["evaluation"]["tickets"] == after["tickets"]
    assert after["forecast"]["joker_order"] == [17, 7]
    assert allocation.allocate_joker(after, source, choices=choices) is after
    for ball in range(1, 21):
        exchange = {7: 17, 17: 7}.get(ball, ball)
        assert grade_draw(expand_plan(plan), draw, ball) == grade_draw(expand_plan(after), draw, exchange)
    summary["ticket_4plus"] = 1
    with pytest.raises(ValueError, match="Scorurile"):
        allocation.allocate_joker(plan, source, choices=choices)


def test_other_games_and_fixed_share_are_untouched():
    for plan in (dict(game="6/49"), dict(game="5/40"), dict(game="joker", forecast=dict(
            jokers=[4, 5], joker_selection=dict(source="online_ticket_experts")))):
        assert allocation.allocate_joker(plan, None) is plan


def test_single_reduced_zone_uses_its_paid_ball_for_every_expanded_row(monkeypatch):
    order = [7, 17]
    pool = [1, 2, 4, 5, 7, 8, 10]
    draw = [1, 2, 20, 33, 39]
    tickets = [[dict(code=45, pool_size=7, numbers=pool, joker=7)]]
    summary = dict(training_rows=3, evaluated=8, ticket_3plus=0, ticket_4plus=0, ticket_5plus=0,
                   paid_winning_variants=0, paid_winning_variants_min=0, paid_winning_variants_max=0,
                   any_prize_hits=0, ticket_joker_hits=0, joker_hits=8)
    forecast = dict(history_hash="abc", joker_selection=dict(source="conditional_set_lr"),
                    jokers=order, pool=pool)
    plan = dict(game="joker", budget_mode="nearest_single_scheme", objective="four_plus", price_bani=3550,
                budget_bani=3550, variants=5, tickets=tickets, forecast=forecast, evaluation=dict(tickets=tickets),
                walk_forward=dict(source="joker.csv", history_hash="abc", summary=summary,
                                  settings=dict(selection_policy="frequency_100")))
    engine = SimpleNamespace(data=list(range(11)), _draw_matrix=[draw] * 11)
    monkeypatch.setattr(allocation.pattern, "_forecast_engine", lambda *a, **k: engine)
    monkeypatch.setattr(allocation.pattern, "training_cutoffs", lambda x: x)
    monkeypatch.setattr(allocation.pattern, "_joker_series", lambda *a: [(order, 17)] * 8 + [(order, None)])
    monkeypatch.setattr(allocation.pattern, "_recipe", lambda *a: object())
    monkeypatch.setattr(allocation.pattern, "_daily_rankings", lambda *a: {"frequency_100": [pool]*9})
    monkeypatch.setattr(allocation.pattern, "_place", lambda *a: (plan, pool, order))
    result = allocation.allocate_joker(plan, ("joker.csv", object()))
    assert result["tickets"][0][0]["joker"] == 17
    assert {b for _, b, _ in expand_plan(result).variants} == {17}
    assert result["walk_forward"]["joker_allocation"]["previous"]["played_joker_hits"] == 0
    score = result["walk_forward"]["summary"]
    assert score["played_joker_hits"] == score["joker_hits"] == score["exact_2J"] == 8
    assert score["variants_2J"] == score["paid_winning_variants"] == 32
    assert score["paid_winning_variants_min"] == score["paid_winning_variants_max"] == 32
    assert grade_draw(expand_plan(result), draw, 17)["prize_counts"] == {"VII": 4}
