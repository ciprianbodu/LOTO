from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loto_enterprise.core.lr_played_portfolio import expand_plan
from loto_enterprise.core.lr_simple_auto import EXPERIMENTAL, experimental_plan, require_lottery, tickets_for
from scripts.analysis.predictive_ro.experiment import ensemble
from scripts.analysis.predictive_ro.forward import grade
from scripts.analysis.predictive_ro.trial_stats import binomial_tail, holm, hypergeom, may_advance, total_tail


def test_sum_of_intersections_matches_brute_force():
    mass = hypergeom(5, 2, 2)
    assert mass == pytest.approx([.3, .6, .1])
    survival = total_tail(3, 5, 2, 2)
    for k in range(7):
        assert survival[k] == pytest.approx(sum(mass[i]*mass[j]*mass[l] for i,j,l in product(range(3),repeat=3)
                                                if i+j+l>=k))
    assert binomial_tail(100, 0, 0) == 1
    assert binomial_tail(100, 1, 101) == 0
    assert binomial_tail(100, 0, 1) == 0
    assert binomial_tail(10, .1, 5) == pytest.approx(sum(comb(10,j)*.1**j*.9**(10-j) for j in range(5,11)))


def test_holm_and_guard_require_both_evidence_and_equal_cost_geometry():
    assert holm(dict(a=.03,b=.006,c=.038)) == pytest.approx(dict(a=.06,b=.018,c=.06))
    with pytest.raises(ValueError):
        holm({"bad": np.nan})
    top = dict(holm=.03,positive=3)
    args = [top, dict(holm=.04), [8,2], [8,1], [70,40], [69,40]]
    assert may_advance(*args)
    for i, bad in [(0, dict(holm=.03,positive=2)), (0,dict(holm=.06,positive=4)),
                   (1,dict(holm=.07)),(2,[7,3]),(2,[10,1]),(4,[100,39]),(4,[68,45])]:
        trial = args.copy()
        trial[i] = bad
        assert not may_advance(*trial)


def test_ensemble_updates_once_after_each_complete_day():
    rng = np.random.default_rng(42)
    games = ["frequency_100","conditional_set_lr","pairs_55","multiscale","bayesian","online"]
    ranks = {k:[rng.permutation(16)+1 for _ in range(7)] for k in games}
    matrix = np.stack([rng.choice(16, 5, replace=False)+1 for _ in range(6)])
    bounds = [0,1,1,3,4,4]
    full = ensemble(ranks, matrix, bounds)
    assert full[1]==full[2] and full[4]==full[5]
    for i in [1,3,4,6]:
        assert ensemble({k:v[:i+1] for k,v in ranks.items()},matrix[:i],bounds[:i])==full[:i+1]


@pytest.mark.parametrize("game", ["6/49","5/40","joker"])
def test_online_manual_uses_only_the_replayed_package(game):
    lot = require_lottery(game, "RO")
    path = Path(lot.csv)
    frame = pd.read_csv(path).tail(130).reset_index(drop=True)
    plan = experimental_plan(game,100,(path.name,frame),target_day="2026-12-31")
    proof = plan["walk_forward"]
    assert proof["selected"] == EXPERIMENTAL
    assert not proof.get("auto_comparison")
    assert plan["forecast"]["selection"]["experimental"] is True
    assert plan["tickets"] == tickets_for(game, plan["forecast"]["ranking"], plan["forecast"]["joker_order"],
                                         plan["variants"], "orthogonal")
    paid = expand_plan(plan)
    assert paid.paid == len(paid.variants) == plan["variants"]
    assert paid.price_bani == plan["price_bani"] <= 10000
    trial = proof["prediction_trial"]
    assert trial["five"] == paid.paid * {"6/49":259,"5/40":35,"joker":1}[game]
    assert trial["evaluated"] == proof["summary"]["evaluated"]
    assert trial["top_four"] >= trial["top_five"]


def test_future_grading_keeps_distinct_draws_and_never_joins_zones():
    forecast = dict(top10=list(range(1,11)), online=[[1,2,7,8,9],[3,4,5,6,10]],
                    cases=[dict(code=15,n=2,budget_bani=10000,auto_bani=6000,trial_bani=6100,
                                auto=[[1,2,3,4,5]])])
    row, = grade("5/40", "2026-12-31", forecast, (1,2,3,4,5,6), 2)
    assert row["bilet_test"]==4 and row["bilet_auto"]==5 and row["top10"]==6 and row["extragere"]==2
    with pytest.raises(ValueError):
        grade("5/40", "2026-12-31", forecast, (1,2,3,4,5,5), 1)
