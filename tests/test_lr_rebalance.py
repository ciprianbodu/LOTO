"""Coverage must improve on the actual paid LR rows, including a full slip."""

from collections import Counter

import numpy as np
import pytest

from covering import lr_budget as budget
from covering.lr_pool_budget import positional_recipe
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_played_portfolio import expand_plan
from scripts.analysis.lr_same_cost_hits_2026_12_13 import direct_counts


@pytest.mark.parametrize(
    "game,amount,slips,variants,previous",
    [
        ("6/49", 1072.50, 1, 134, {3: 5615396, 4: 1273204, 5: 34702, 6: 134}),
        ("5/40", 2215.50, 1, 443, {3: 1748600, 4: 615160, 5: 15092}),
        ("5/40", 2440.50, 1, 488, {3: 1961120, 4: 726480, 5: 16780}),
        ("joker", 498, 2, 71, {3: 245420, 4: 12504, 5: 71}),
    ],
)
def test_independent_paid_profile_dominates_previous_auto(game, amount, slips, variants, previous):
    plan, = budget.recommend_games(amount, budget.FOUR_PLUS, game, single_scheme=True)
    assert len(plan["tickets"]) == slips
    assert plan["variants"] == variants
    assert plan["price_bani"] == budget.budget_in_bani(amount)
    assert not plan["optimal"]
    zones = [zone for ticket in plan["tickets"] for zone in ticket]
    width = budget.scoring_width(plan)
    assert width == 24
    played = positional_recipe(plan, width, plan["catalog_joker_slots"]).place(
        range(1, width + 1), range(1, plan["catalog_joker_slots"] + 1)
    )
    assert played["tickets"] == plan["tickets"]
    profile = direct_counts(require_lottery(game, "RO"), played)
    assert all(profile["counts"][t] >= value for t, value in previous.items())
    assert profile["counts"][4] > previous[4]
    if game == "joker":
        assert [z["joker"] for z in zones] == [1, 2, 3, 4]
        assert profile["joker_any"] >= 7481192
        assert profile["joker_two"] >= 1270053
    if game == "5/40":
        usage = Counter(n for z in zones for n in z["numbers"])
        assert max(usage.values()) == (3 if variants == 488 else 2)
        assert max(usage.values()) - min(usage.values()) == 1
        manual, = budget.recommend_games(
            amount, budget.FOUR_PLUS, game, single_scheme=True, allow_portfolio=False
        )
        assert manual["tickets"][0][0]["code"] == (45 if variants == 488 else 38)
        assert len(expand_plan(manual).variants) == variants


def test_previously_split_portfolio_survives_when_no_safer_layout_exists():
    plan, = budget.recommend_games(528.50, budget.FOUR_PLUS, "6/49", single_scheme=True)
    assert [[z["code"] for z in ticket] for ticket in plan["tickets"]] == [[57, 57, 57]]
    assert plan["attained"] == 728834
    assert plan["price_bani"] == 52850


def test_balancing_is_repeatable_and_keeps_each_official_zone_sorted():
    sizes = (11, 11, 12, 15)
    layouts = budget._balanced_placements(sizes, 24)
    budget._balanced_placements.cache_clear()
    assert layouts == budget._balanced_placements(sizes, 24)
    assert len(set(layouts)) == len(layouts) > 1
    for layout in layouts:
        assert tuple(map(len, layout)) == sizes
        assert all(zone == tuple(sorted(set(zone))) for zone in layout)
        assert set().union(*layout) == set(range(1, 25))


@pytest.mark.parametrize("zone", [(1, 4, 12), (12, 13, 16, 24), (1, 13, 24, 25, 30)])
def test_projection_matches_direct_intersection_across_block_boundaries(zone):
    masks = np.array([0, (1 << 30) - 1, 0x54FA31, 0x20201800], dtype=np.uint32)
    expected = [
        sum(1 << i for i, pos in enumerate(zone) if int(mask) & (1 << (pos - 1)))
        for mask in masks
    ]
    np.testing.assert_array_equal(budget._local_masks(masks, zone), expected)
