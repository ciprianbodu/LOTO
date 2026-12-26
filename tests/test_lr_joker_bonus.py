"""Reproduce the two attached Joker ranks and all bonus counters independently."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from loto_enterprise.core import lr_joker_allocation as allocation
from loto_enterprise.core.lr_played_portfolio import expand_plan, grade_draw, layout_identity
from loto_enterprise.core.lr_simple_auto import simple_quote, tickets_for


def test_rank_choice_has_direct_per_draw_counter_and_chronological_floors():
    rng = np.random.default_rng(413)
    days = [0, 0, *range(2, 47)]
    hits = rng.integers(0, 6, size=(len(days), 19))
    slots = np.broadcast_to(np.arange(19) % 2, hits.shape)
    rows = [rng.permutation(20)+1 for _ in range(len(days)+1)]
    bonus = [(rows[day], rows[day][19 if i % 2 else 4]) for i,day in enumerate(days)]
    bonus.append((rows[-1],None))
    proof = allocation._rank_choice(hits, slots, bonus, days, dict(reversed=False))
    assert proof["compared"] == 380
    assert proof["policy"] != [1,2]
    selected = allocation.joker_orders(bonus,days,0,proof["policy"])
    assert selected[0][0] == selected[1][0]
    assert list(map(int, (rows[-1][i-1] for i in proof["policy"]))) == selected[-1][0]
    direct = np.array([[order[k] == actual for k in slot] for (order,actual),slot in zip(selected,slots)])
    values = allocation._metrics(hits, direct)
    assert all(proof["selected"][k] == int(v.sum()) for k,v in values.items())
    for block in proof["periods"]:
        assert all(block["after"][k]>=v for k,v in block["before"].items())
    # Changing final observations must not change the frozen control policy.
    new_bonus = bonus[:]
    for i in range(proof["validation"]["start"], len(days)):
        new_bonus[i] = (bonus[i][0],bonus[i][0][2])
    held = allocation._rank_choice(hits,slots,new_bonus,days,dict(reversed=True))
    assert held["validation"]["reference_policy"] == proof["validation"]["reference_policy"] == [1,2]
    assert held["validation"]["policy"] == proof["validation"]["policy"]


@pytest.mark.parametrize("policy", [[1,1],[0,2],[8,21],[2,True]])
def test_invalid_or_repeated_rank_rejected(policy):
    with pytest.raises(ValueError):
        allocation.joker_orders([(range(1,21),None)], [], 0, policy)


def test_late_loss_at_one_category_cannot_be_masked_by_more_earlier_prizes():
    days = list(range(20))
    hits = np.full((len(days),2), 2)
    slots = np.tile([0,1],(len(days),1))
    order = list(range(1,21))
    bonus = [(order, 5)]*15 + [(order, 1),(order, 2)]*2 + [(order,1),(order,None)]
    proof = allocation._rank_choice(hits, slots, bonus, days, dict(reversed=True))
    assert proof["policy"] == [2,1]
    assert proof["eligible"] == 2


def test_simple_pair_updates_evaluation_and_final_ticket_without_mutating_previous(monkeypatch):
    ranks = list(range(1,46))
    original = [1,2]
    q = simple_quote("joker",22)
    tickets = tickets_for("joker",ranks,original,q["variants"],"balanced")
    rows = [z["numbers"] for t in tickets for z in t]
    draw = rows[0][:2] + [n for n in ranks if not any(n in t for t in rows)][:3]
    summary = dict(training_rows=3,evaluated=8,ticket_3plus=0,ticket_4plus=0,ticket_5plus=0,
                   paid_winning_variants=0,any_prize_hits=0,ticket_joker_hits=0,joker_hits=0)
    forecast = dict(history_hash="abc",joker_selection=dict(source="conditional_set_lr"),
                    ranking=ranks,joker_order=original,jokers=original,selection=dict(placement="balanced"),
                    pool=sorted(set().union(*rows)))
    plan = dict(game="joker",budget_mode="simple_lr",objective="four_plus",price_bani=q["price_bani"],
                budget_bani=2200,variants=3,tickets=tickets,forecast=forecast,evaluation=dict(tickets=tickets),
                walk_forward=dict(source="joker.csv",history_hash="abc",summary=summary,selected="balanced/test"))
    engine = SimpleNamespace(data=list(range(11)),_draw_matrix=[draw]*11)
    monkeypatch.setattr(allocation.pattern,"_forecast_engine",lambda *a,**k: engine)
    monkeypatch.setattr(allocation.pattern,"training_cutoffs",lambda x:x)
    bonus = [(list(range(1,21)),19)]*8 + [(list(range(1,21)),None)]
    monkeypatch.setattr(allocation.pattern,"_joker_series",lambda *a:bonus)
    choices = SimpleNamespace(rows=lambda key,i:rows)
    before = deepcopy(plan)
    selected = allocation.allocate_joker(plan,("joker.csv",object()),choices=choices)
    assert before == plan
    assert selected["price_bani"] == before["price_bani"]
    assert selected["evaluation"]["layout"] == layout_identity(selected)
    assert selected["forecast"]["joker_order"] == selected["forecast"]["jokers"] == [19,1]
    assert selected["walk_forward"]["joker_allocation"]["policy"] == [19,1]
    assert selected["walk_forward"]["summary"]["any_prize_hits"] == 8
    assert selected["walk_forward"]["summary"]["joker_hits"] == 8
    assert grade_draw(expand_plan(selected),draw,19)["prize_counts"] == {"VII":1}
    assert [v for v,j,m in expand_plan(plan).variants] == [v for v,j,m in expand_plan(selected).variants]
