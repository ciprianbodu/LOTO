"""End-to-end Auto LR tie-breaking on paid variants, with a sealed daily history."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from covering.lr_budget import FOUR_PLUS, recommend_games
from loto_enterprise.core import lr_pattern_auto as auto
from loto_enterprise.core.lr_played_portfolio import expand_plan, layout_identity
from loto_enterprise.core.lr_prospective import register_lr_recommendations, latest_validated_recommendations
from ui_lr_budget import _auto_finalists


def incumbent(omitted=()):
    game = "5/40"
    # Two independent draws on the first test day. Dates can repeat.
    draws = [[1, 3, 5, 7, 9, 11]] * 30
    frame = pd.DataFrame(draws, columns=[f"n{i}" for i in range(1, 7)])
    frame["date"] = pd.date_range("2024-01-01", periods=len(frame)).strftime("%d-%m-%Y")
    frame.loc[21, "date"] = frame.loc[20, "date"]
    source = ("loto_5_40.csv", frame)
    lot = auto.require_lottery(game, "RO")
    engine = auto._forecast_engine(lot, source, 0)
    dates = auto.history_dates(engine.data)
    digest = engine.audit["hash"]
    plan, = recommend_games(100, FOUR_PLUS, game, single_scheme=True)
    total = len(frame) - 20 - len(omitted)
    summary = dict(training_rows=20, rows=10, objective_hits=0, objective_evaluated=total,
                   first_date=dates.iloc[20].date().isoformat(), last_date=dates.iloc[-1].date().isoformat())
    settings = dict(budget_mode=plan["budget_mode"], scheme=16, budget_lei=100, objective=FOUR_PLUS, lookback=30,
                    hit_target=4, inverse=True, restricted=True, dynamic=True, selection_policy="online_ticket_experts",
                    auto_options_result=dict(fixed_share=True, restricted=True, inverse=True))
    plan["walk_forward"] = dict(game=game, scheme_code=16, source=source[0], settings=settings,
                                 price_bani=10550, variants=21, summary=summary, history_hash=digest,
                                 omitted_indices=list(omitted))
    plan["forecast"] = dict(history_hash=digest, inverse=True, excluded_pool=[1], selection={"method": "original"})
    return plan, source


@pytest.mark.parametrize("omitted", [(), (0, 9)])
def test_win_replaces_live_plan_and_registered_policy_only_on_common_draws(tmp_path, omitted):
    plan, source = incumbent(omitted)
    original = deepcopy(plan)
    winner, = _auto_finalists([plan], {"histories": {"5/40": source}})
    assert plan == original
    assert auto.select_pattern_ticket(winner, source) == winner
    assert winner["price_bani"] == expand_plan(winner).price_bani == 10550
    assert winner["evaluation"]["layout"] == layout_identity(winner)
    assert winner["evaluation"]["policy"] == auto.PATTERN_POLICY
    assert winner["forecast"]["inverse"] is False and "excluded_pool" not in winner["forecast"]
    evidence = winner["walk_forward"]
    match = evidence["pattern_comparison"]
    assert match["selected"] == auto.PATTERN_POLICY and match["incumbent_hits"] == 0
    assert match["pattern_hits"] == match["evaluated"] == 10 - len(omitted)
    assert match["omitted"] == len(omitted)
    assert evidence["summary"]["rows"] == 10 and evidence["summary"]["days"] == 9
    assert evidence["summary"]["total_cost_bani"] == 10550 * (10 - len(omitted))
    assert evidence["summary"]["first_date"] == original["walk_forward"]["summary"]["first_date"]
    assert evidence["summary"]["last_date"] == original["walk_forward"]["summary"]["last_date"]
    assert evidence["settings"]["selection_policy"] == auto.PATTERN_POLICY
    assert not evidence["settings"]["restricted"] and not evidence["settings"]["inverse"]
    path = tmp_path / "lr.db"
    entries, errors = register_lr_recommendations([winner], settings={"lookback": 30}, registry_path=path)
    assert len(entries) == 1 and not errors
    saved, = latest_validated_recommendations(registry_path=path)
    assert saved["settings"]["lookback"] == 100 and saved["settings"]["requested_lookback"] == 30
    assert saved["tickets"] == winner["tickets"] and saved["walk_forward"]["pattern_comparison"] == match


def test_tie_preserves_incumbent_perfect_score_and_manual_never_competes():
    plan, source = incumbent()
    settings = plan["walk_forward"]["settings"]
    plan["walk_forward"]["summary"]["objective_hits"] = 10
    result = auto.select_pattern_ticket(plan, source)
    assert result["walk_forward"]["pattern_comparison"]["selected"] == "incumbent"
    assert result["tickets"] == plan["tickets"] and result["forecast"] == plan["forecast"]
    settings.pop("auto_options_result")
    assert auto.select_pattern_ticket(plan, None) is plan


@pytest.mark.parametrize("fault", ["price", "history", "window", "omitted", "code"])
def test_mismatched_comparisons_rejected(fault):
    plan, source = incumbent()
    if fault == "price":
        plan["price_bani"] += 1
    elif fault == "history":
        source[1].loc[0, "n1"] = 2
    elif fault == "window":
        plan["walk_forward"]["summary"]["first_date"] = "2024-01-01"
    elif fault == "omitted":
        plan["walk_forward"]["omitted_indices"] = [5]
    else:
        plan["tickets"][0][0]["code"] = 17
    with pytest.raises(ValueError):
        auto.select_pattern_ticket(plan, source)


def test_changes_to_same_day_do_not_change_either_urn_ranking():
    frame = pd.DataFrame({"joker": [1, 2, 3, 4, 5, 6], "date": [
        "01-01-2024","02-01-2024","03-01-2024","03-01-2024","04-01-2024","05-01-2024"]})
    lot = auto.require_lottery("joker", "RO")
    bounds = auto.training_cutoffs(frame)
    data = np.array([[1, 3, 5, 7, n] for n in range(8, 14)])
    a = auto._series(data, 45, bounds, 2)
    j = auto._joker_series(frame, lot, bounds, 2)
    frame.loc[2, "joker"] = 20
    data[2, -1] = 45
    b = auto._series(data, 45, bounds, 2)
    k = auto._joker_series(frame, lot, bounds, 2)
    assert a[0] == a[1] == b[0] == b[1]
    assert j[0][0] == j[1][0] == k[0][0] == k[1][0]
    assert j[-1][0] != k[-1][0] and a[-1] != b[-1]


def test_missing_bonus_observations_do_not_claim_a_win():
    lot = auto.require_lottery("joker", "RO")
    frame = pd.DataFrame({"joker": [2, 1, None, None]})
    assert auto._joker_series(frame, lot, [0, 1, 2, 3], 2) is None
