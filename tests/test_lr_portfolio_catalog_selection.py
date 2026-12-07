"""Compare disjoint and overlapping official zones on the same budget and objective."""

import pytest

from covering import lr_budget
from covering.lr_selection import resolve_lr_scheme


def _zones(plan):
    return [zone for ticket in plan["tickets"] for zone in ticket]


def _five_hit_outcomes(zones):
    """Expand each paid row by every possible sixth ball, counting the union."""
    outcomes = set()
    for zone in zones:
        pool = zone["numbers"]
        for positions in resolve_lr_scheme("5/40", zone["code"]).variants:
            row = {pool[position - 1] for position in positions}
            outcomes.update(frozenset(row | {extra}) for extra in range(1, 41) if extra not in row)
    return len(outcomes)


@pytest.mark.parametrize("budget,codes,price,four_hits,five_hits", [
    (1785.50, [26, 35], 178050, 630148, 12311),
    (2320.50, [26, 37], 230550, 763032, 15950),
])
def test_both_540_objectives_consider_both_geometry_families(budget, codes, price, four_hits, five_hits):
    for objective in (lr_budget.FOUR_PLUS, lr_budget.ANY_PRIZE):
        plan, = lr_budget.recommend_games(budget, objective, "5/40", single_scheme=True)
        assert [zone["code"] for zone in _zones(plan)] == codes
        assert (plan["price_bani"], plan["attained"], plan["denominator"]) == (price, four_hits, 3838380)
        assert _five_hit_outcomes(_zones(plan)) == five_hits
        single, = lr_budget.recommend_games(budget, objective, "5/40", single_scheme=True, allow_portfolio=False)
        assert five_hits >= _five_hit_outcomes(_zones(single))
        assert not plan["optimal"]


@pytest.mark.parametrize("objective,attained", [
    (lr_budget.FOUR_PLUS, 1273204),
    (lr_budget.ANY_PRIZE, 5615396),
])
def test_649_compares_both_geometry_families_for_each_objective(objective, attained):
    plan, = lr_budget.recommend_games(1072.50, objective, "6/49", single_scheme=True)
    assert [zone["code"] for zone in _zones(plan)] == [57, 59]
    assert (plan["price_bani"], plan["attained"], plan["denominator"]) == (107250, attained, 13983816)


@pytest.mark.parametrize("objective,attained,denominator", [
    (lr_budget.FOUR_PLUS, 25984, 1221759),
    (lr_budget.ANY_PRIZE, 8553339, 24435180),
])
def test_joker_compares_the_actual_bonus_assignments(objective, attained, denominator):
    plan, = lr_budget.recommend_games(1092.50, objective, "joker", single_scheme=True)
    assert [(zone["code"], zone["joker"]) for zone in _zones(plan)] == [(12, 1), (14, 2)]
    assert (plan["price_bani"], plan["attained"], plan["denominator"]) == (109250, attained, denominator)


def test_over_budget_overlap_skipped_before_exact_enumeration(monkeypatch):
    attempted = set()

    def record(game_id, codes, pools):
        attempted.add(codes)
        return {}, None, None, 0  # No eligible result supplied by this spy.

    monkeypatch.setattr(lr_budget, "_exact_union_numerators", record)
    # Bypass only the outer memoization so the spy observes the enumerator at each tariff boundary.
    overlap = lr_budget._exact_overlap_candidates.__wrapped__
    assert overlap("5/40", 10000) == ()
    assert not attempted
    overlap("5/40", 178049)
    assert (26, 35) not in attempted
    attempted.clear()
    overlap("5/40", 178050)
    assert (26, 35) in attempted
