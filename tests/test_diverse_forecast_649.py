"""Integration checks from the 6/49 budget through the actual saved simple rows."""
import asyncio
from copy import deepcopy
from random import Random

from nicegui import Client, ui
import pandas as pd
import pytest

from covering.diverse_649 import DIVERSE_MODE, diverse_rows
from covering.lr_budget import FOUR_PLUS, recommend_games
from loto_enterprise.core.diverse_forecast_649 import _replay, diverse_price, diversify_auto
from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine
from loto_enterprise.core.lr_played_portfolio import expand_plan, grade_plan
from loto_enterprise.core.lr_prospective import latest_validated_recommendations, register_lr_recommendations
from loto_enterprise.core.pair_rank_649 import PairRank649
import ui_lr_budget as panel


def _reference(amount=100, game="6/49"):
    plan, = recommend_games(amount, FOUR_PLUS, game, single_scheme=True, allow_portfolio=True)
    return plan


def _history():
    rng = Random(649)
    rows = []
    for i, day in enumerate(pd.date_range("2024-01-01", periods=30)):
        for _ in range(2 if i in (0, 20, 21, 28) else 1):
            rows.append([day.strftime("%d-%m-%Y"), *rng.sample(range(1, 50), 6)])
    return pd.DataFrame(rows, columns=["date", "n1", "n2", "n3", "n4", "n5", "n6"])


def _inputs():
    source = ("loto_6_49.csv", _history())
    engine = _forecast_engine(require_lottery("6/49", "RO"), source, 100)
    plan = _reference()
    plan["forecast"] = {"history_hash": engine.audit["hash"]}
    return plan, {"histories": {"6/49": source}, "lookback": 100}


@pytest.mark.parametrize("price,expected", [(97.99, None), (98, 9800), (100, 9800), (107.61, 9800), (120, None)])
def test_auto_compares_total_including_four_ticket_fees(price, expected):
    assert diverse_price(_reference(price)) == expected


def test_requires_strict_improvement_and_same_number_of_rows():
    plan = _reference()
    assert diverse_price(dict(plan, attained=165648)) is None
    assert diverse_price(dict(plan, variants=13)) is None
    for other in ("5/40", "joker"):
        other_plan = _reference(game=other)
        assert diversify_auto([other_plan], {}) == [other_plan]


@pytest.mark.parametrize("lookback", [1, 55, 100])
def test_walk_forward_recounts_from_strict_prefix_for_both_draws_on_one_day(lookback):
    frame = _history()
    cutoffs = training_cutoffs(frame)
    matrix = frame.iloc[:, 1:].to_numpy()
    state, start, days, comparison = _replay(matrix, cutoffs, lookback)
    assert days == 9 and start == 23 and cutoffs[start] == cutoffs[start + 1]
    observed = []
    for i in range(start, len(matrix) + 1):
        stop = cutoffs[i] if i < len(matrix) else len(matrix)
        begin = cutoffs[stop - max(1, int(stop * lookback / 100))]
        fresh = PairRank649()
        for day in frame.iloc[begin:stop].groupby("date", sort=False):
            fresh.add_day(day[1].iloc[:, 1:].to_numpy())
        if i == len(matrix):
            assert state.ranking() == fresh.ranking()
            break
        observed.append(max(len(set(row) & set(matrix[i])) for row in diverse_rows(fresh.ranking())))
    summary = comparison["pairs_simple"]
    assert summary["exactly_one"] == observed.count(1)
    for k in range(3, 7):
        assert summary[f"ticket_{k}plus"] == sum(x >= k for x in observed)


def test_rejects_changed_history():
    plan, inputs = _inputs()
    inputs["histories"]["6/49"][1].iloc[0, 1:7] = range(1, 7)
    with pytest.raises(ValueError, match="Istoricul"):
        diversify_auto([plan], inputs)


def test_simple_rows_are_the_only_paid_and_graded_numbers(tmp_path):
    reference, inputs = _inputs()
    plan, = diversify_auto([reference], inputs)
    assert reference["tickets"][0][0]["code"] == 48
    assert plan["budget_mode"] == DIVERSE_MODE and plan["price_bani"] == 9800
    assert plan["walk_forward"]["summary"]["evaluated"] == 11
    rows = [zone["numbers"] for slip in plan["tickets"] for zone in slip]
    assert len(rows) == 12 and len(plan["tickets"]) == 4
    expanded = expand_plan(plan)
    assert expanded.paid == len(expanded.variants) == 12
    assert grade_plan(plan, rows[0])["hit6"]
    path = tmp_path / "predictions.sqlite3"
    entries, errors = register_lr_recommendations([plan], registry_path=path)
    assert not errors and len(entries) == 1
    saved, = latest_validated_recommendations(registry_path=path)
    assert [row for row, _, _ in saved["variants"]] == rows
    assert saved["settings"]["main_scheme"] is None
    assert saved["price_bani"] == 9800 and saved["paid_variants"] == 12
    assert saved["walk_forward"]["comparison"] == plan["walk_forward"]["comparison"]
    text = panel._format_ticket_slip_text([saved], {"6/49": "Loto 6/49"})
    assert text.count("Variantă simplă") == 12 and "Cod LR" not in text
    assert "Bilet 4 · Zona C" in text
    assert "98,00 lei" in text

    async def render():
        client = Client(ui.page("/test-649-simple"))
        try:
            with client, ui.column() as host:
                panel._show_recommended_pools([saved], {"6/49": "Loto 6/49"})
                panel._render_recommendations([plan], 100, FOUR_PLUS)
            labels = [node.text for node in host.descendants() if isinstance(node, ui.label)]
            assert not any("Cod LR None" in text for text in labels)
            tables = [t for t in host.descendants() if isinstance(t, ui.table)]
            assert [len(t.rows) for t in tables] == [12, 3]
            assert tables[-1].rows[-1]["ticket_3plus"] == saved["walk_forward"]["summary"]["ticket_3plus"]
        finally:
            client.delete()
    asyncio.run(render())


def test_broken_simple_layout_and_wrong_price_cannot_be_registered():
    ref, inputs = _inputs()
    plan, = diversify_auto([ref], inputs)
    broken = deepcopy(plan)
    broken["tickets"][1][0] = broken["tickets"][0][0]
    for invalid in [broken, dict(plan, budget_bani=9799), dict(plan, price_bani=9650),
                    dict(plan, game="joker"), dict(plan, tickets=plan["tickets"][:3]),
                    dict(plan, budget_mode=ref["budget_mode"])]:
        with pytest.raises(ValueError):
            expand_plan(invalid)


def test_auto_button_uses_dedicated_replay_but_manual_and_forced_bench_do_not(monkeypatch):
    import app_nicegui as app

    events = []
    reference, inputs = _inputs()
    source = inputs["histories"]["6/49"]
    state = {"datasets": [source]}
    monkeypatch.setattr(app, "STATE", state)
    monkeypatch.setattr(app, "_selected_country", lambda: "RO")
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda _: None)
    monkeypatch.setattr(app, "_bench_running", lambda: False)
    monkeypatch.setattr(app, "lr_rebench_running", lambda: False)
    monkeypatch.setattr(app, "lr_walk_forward_running", lambda: False)
    monkeypatch.setattr(app, "_apply_budget_plan", lambda plans: None)
    monkeypatch.setattr(app, "reusable_lr_profiles", lambda jobs: {})

    async def bench(*args, **kwargs):
        events.append("bench")
        return False

    async def generate(jobs, current, profiles, *, simple_reference):
        assert current() and not profiles and simple_reference["tickets"] == reference["tickets"]
        assert "auto_options" in jobs[0][2]
        events.append("simple")
        return True

    monkeypatch.setattr(app, "run_lr_rebench", bench)
    for auto, reuse, price in [(True, True, 100), (False, True, 100), (True, False, 100), (True, True, 97)]:
        choices = dict(lr_budget_game="6/49", lr_auto_options_val=auto, lr_inverse_val=False, lr_restricted_val=False)
        asyncio.run(app._run_selected_rebench(choices, price, lambda: None, generate_ticket=generate, reuse_saved=reuse))
        assert not state["_lr_ticket_flow_active"]
    assert events == ["simple", "bench", "bench", "bench"]
