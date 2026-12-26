"""Auto compares two chronological rankings on identical 6/49 simple tickets."""

from random import Random

import numpy as np
import pandas as pd
import pytest

from covering.diverse_649 import diverse_rows, simple_tickets
from covering.lr_budget import FOUR_PLUS, recommend_games
from loto_enterprise.benchmark.pattern_probabilities import evaluate_patterns
from loto_enterprise.core import diverse_forecast_649 as auto
from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.lr_played_portfolio import expand_plan, layout_identity
from loto_enterprise.core.lr_prospective import (
    latest_validated_recommendations,
    register_lr_recommendations,
)


def _frame(seed):
    rng = Random(seed)
    days = pd.date_range("2024-01-01", periods=30)
    # The first day in the comparison has two draws with the same training cutoff.
    rows = [
        [date.strftime("%d-%m-%Y"), *rng.sample(range(1, 50), 6)]
        for day, date in enumerate(days) for _ in range(2 if day == 21 else 1)
    ]
    return pd.DataFrame(rows, columns=["date", "n1", "n2", "n3", "n4", "n5", "n6"])


def _generate(frame, lookback=100):
    plan, = recommend_games(100, FOUR_PLUS, "6/49", single_scheme=True)
    inputs = {"histories": {"6/49": ("loto_6_49.csv", frame)}, "lookback": lookback}
    result, = auto.diversify_auto([plan], inputs)
    return result


def _strict_ranking(data, bounds):
    # Refit on a physical prefix. Its next forecast must equal the corresponding
    # prediction from the full replay, never the updated final ranking.
    report, _ = evaluate_patterns(data, bounds, 49, 1, streams=14)
    scores = report["probabilities"]
    return sorted(range(1, 50), key=lambda n: (scores[n - 1], n), reverse=True)


@pytest.mark.parametrize("lookback", [1, 55, 100])
def test_pattern_winner_replays_whole_days_then_uses_live_prefix(monkeypatch, lookback):
    frame = _frame(1)
    data = frame.iloc[:, 1:].to_numpy()
    bounds = training_cutoffs(frame)
    predictions, calls = [], []

    def observe(*args, **kwargs):
        calls.append(args[3])
        report, history = evaluate_patterns(*args, **kwargs)
        predictions.extend(history)
        return report, history

    monkeypatch.setattr(auto, "evaluate_patterns", observe)
    plan = _generate(frame, lookback)
    comparison = plan["walk_forward"]["comparison"]
    assert calls == [21]
    np.testing.assert_array_equal(predictions[0], predictions[1])
    hits = []
    for stop, draw, prediction in zip(bounds[21:], data[21:], predictions, strict=True):
        ranking = _strict_ranking(data[:stop], bounds[:stop])
        assert auto._pattern_ranking(prediction) == ranking
        hits.append(max(len(set(draw).intersection(row)) for row in diverse_rows(ranking)))
    assert comparison["patterns_simple"] == {
        "exactly_one": hits.count(1),
        **{f"ticket_{k}plus": sum(h >= k for h in hits) for k in range(3, 7)},
    }
    assert comparison["patterns_simple"]["ticket_4plus"] == 1
    assert comparison["pairs_simple"]["ticket_4plus"] == 0
    assert plan["walk_forward"]["selected"] == "patterns_simple"
    ranking = _strict_ranking(data, bounds)
    assert plan["forecast"]["ranking"] == ranking
    assert plan["tickets"] == simple_tickets(ranking)
    assert plan["evaluation"]["lookback"] == 100
    assert plan["walk_forward"]["settings"]["pair_lookback"] == lookback
    assert plan["walk_forward"]["settings"]["lookback"] == 100
    assert not plan["forecast"]["selection"]["patterns"]["signal"]
    assert "leaders" not in plan["forecast"]["selection"]


@pytest.mark.parametrize("seed,pair_hits", [(3, 0), (12, 1)])
def test_pairs_win_ties_even_if_patterns_hit_more_threes(seed, pair_hits):
    frame = _frame(seed)
    plan = _generate(frame)
    report = plan["walk_forward"]
    pairs = report["comparison"]["pairs_simple"]
    patterns = report["comparison"]["patterns_simple"]
    assert pairs["ticket_4plus"] == pair_hits and patterns["ticket_4plus"] == 0
    if not pair_hits:
        assert patterns["ticket_3plus"] > pairs["ticket_3plus"]
    assert report["selected"] == "pairs_simple"
    assert plan["forecast"]["selection"]["method"] == "pair_max_649"
    state, *_ = auto._replay(frame.iloc[:, 1:].to_numpy(), training_cutoffs(frame), 100)
    assert plan["tickets"] == simple_tickets(state.ranking())
    assert plan["forecast"]["selection"]["leaders"] == state.leaders()


@pytest.mark.parametrize("seed,method", [(1, "conditional_set_649"), (3, "pair_max_649")])
def test_saved_forecast_and_paid_rows_belong_to_the_winner(tmp_path, seed, method):
    plan = _generate(_frame(seed))
    report, forecast, evaluation = plan["walk_forward"], plan["forecast"], plan["evaluation"]
    summary = report["summary"]
    assert report["settings"]["selection_policy"] == forecast["selection_policy"] == method
    assert evaluation["policy"] == forecast["selection"]["method"] == method
    assert report["settings"]["dynamic"] == forecast["dynamic"] == evaluation["dynamic"] == (seed == 3)
    assert evaluation["layout"] == layout_identity(plan)
    assert evaluation["history_hash"] == report["history_hash"] == forecast["history_hash"]
    assert summary["objective_hits"] == report["comparison"][report["selected"]]["ticket_4plus"]
    assert summary["days"] == 9 and summary["evaluated"] == summary["objective_evaluated"] == 10
    assert summary["total_cost_bani"] == 98000 and evaluation["price_bani"] == 9800
    assert summary["paid_variants"] == 120 and expand_plan(plan).paid == 12
    path = tmp_path / "predictions.sqlite3"
    records, errors = register_lr_recommendations([plan], registry_path=path)
    assert records and not errors
    saved, = latest_validated_recommendations(registry_path=path)
    assert saved["tickets"] == plan["tickets"]
    assert saved["walk_forward"] == report
    assert saved["methods"]["selection"]["method"] == saved["settings"]["selection_policy"] == method


@pytest.mark.parametrize("invalid", [[], [6 / 49] * 49, [float("nan")] * 49, [float("inf")] * 49])
def test_unusable_model_cannot_replace_the_pairs(monkeypatch, invalid):
    def broken(*args, **kwargs):
        report, history = evaluate_patterns(*args, **kwargs)
        return dict(report, probabilities=invalid), history

    monkeypatch.setattr(auto, "evaluate_patterns", broken)
    result = _generate(_frame(1))
    assert result["walk_forward"]["selected"] == "pairs_simple"
    assert "patterns_simple" not in result["walk_forward"]["comparison"]
    selection = result["forecast"]["selection"]
    assert selection["fallback"] and selection["patterns_error"]
