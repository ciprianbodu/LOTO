"""Integration checks from the 6/49 budget through the actual saved simple rows."""
import asyncio
from copy import deepcopy
from random import Random

from nicegui import Client, ui
import pandas as pd
import pytest

from covering.diverse_649 import DIVERSE_MODE, diverse_rows
from covering.lr_budget import FOUR_PLUS, recommend_games
from covering.lr_schemes import scheme_tickets
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.benchmark.methods_compact import score_compact_multiscale_shrink
from loto_enterprise.core import diverse_forecast_649 as forecast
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


def _history(periods=30):
    rng = Random(649)
    rows = []
    for i, day in enumerate(pd.date_range("2024-01-01", periods=periods)):
        for _ in range(2 if i in (20, 21, 28) or i % 31 == 0 else 1):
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


def test_special_tariff_and_four_slip_fees_are_scoped_to_the_draw():
    day = "2026-12-24"
    assert diverse_price(_reference(91.99), day) is None
    assert diverse_price(_reference(92), day) == 9200
    assert diverse_price(_reference(97), day) == 9200
    assert diverse_price(_reference(100), day) == 9200
    assert diverse_price(_reference(100), "2026-12-27") == 9800
    assert diverse_price(_reference(97), "2026-12-20") is None
    assert forecast.reference_price(_reference(), day) == 10850


def test_special_generation_and_registration_use_the_same_day_and_rows(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from loto_enterprise.core import lr_prospective

    def clock(hour, minute):
        return datetime(2026, 12, 24, hour, minute, tzinfo=ZoneInfo("Europe/Bucharest"))

    monkeypatch.setattr(lr_prospective, "_clock", lambda: clock(15, 29))
    ref, inputs = _inputs()
    plan, = diversify_auto([ref], {**inputs, "target_day": forecast.live_simple_day()})
    assert plan["forecast"]["target_day"] == "2026-12-24"
    summary = plan["walk_forward"]["summary"]
    assert summary["paid_variants"] == 10 * summary["evaluated"]
    assert summary["total_cost_bani"] == 9200 * summary["evaluated"]
    assert expand_plan(plan).paid == plan["variants"] == 10
    assert plan["price_bani"] == plan["evaluation"]["price_bani"] == 9200
    wrong = deepcopy(plan)
    wrong["forecast"]["target_day"] = "2026-12-27"
    with pytest.raises(ValueError):
        expand_plan(wrong)
    path = tmp_path / "recommendations.sqlite3"
    entries, errors = register_lr_recommendations([plan], registry_path=path)
    assert entries and not errors
    saved, = latest_validated_recommendations(registry_path=path)
    text = panel._format_ticket_slip_text([saved], {"6/49": "Loto 6/49"})
    assert text.count("Variantă simplă") == 10 and "92,00 lei" in text
    assert "Bilet 2 · Zona C" not in text and "Bilet 4 · Zona C" not in text
    assert "Bilet 3 · Zona C" in text and saved["tickets"] == plan["tickets"]
    monkeypatch.setattr(lr_prospective, "_clock", lambda: clock(15, 30))
    assert forecast.live_simple_day() == "2026-12-31"
    entries, errors = register_lr_recommendations([plan], registry_path=path)
    assert not entries and errors


def test_auto_compares_columns_and_short_window_using_only_earlier_days():
    frame = _history(170)
    data = frame.iloc[:, 1:].to_numpy()
    cutoffs = training_cutoffs(frame)
    plan, = diversify_auto([_reference()], {"lookback": 100, "target_day": "2026-12-24",
                                            "histories": {"6/49": ("loto_6_49.csv", frame)}})
    evidence = plan["walk_forward"]
    start = evidence["summary"]["training_rows"]
    for k, pct in (("pairs_55_simple", 55), ("pairs_columns_simple", 100)):
        hits = []
        for i, draw in enumerate(data[start:], start):
            stop = cutoffs[i]
            left = cutoffs[stop - max(1, int(stop * (pct / 100)))]
            state = PairRank649()
            for _, day in frame.iloc[left:stop].groupby("date", sort=False):
                state.add_day(day.iloc[:, 1:].to_numpy())
            rank = state.ranking()
            if pct == 100:
                rank = [n for tier in (rank[:11], rank[11:]) for col in range(6) for n in tier[col::6]]
            hits.append(max(len(set(draw).intersection(row)) for row in diverse_rows(rank, 10)))
        for threshold in (3, 4, 5, 6):
            assert evidence["comparison"][k][f"ticket_{threshold}plus"] == sum(h >= threshold for h in hits)
    assert evidence["summary"]["objective_hits"] == max(
        row["ticket_4plus"] for key, row in evidence["comparison"].items() if key.endswith("_simple")
    )


@pytest.mark.parametrize("lookback", [1, 55, 100])
def test_walk_forward_recounts_from_strict_prefix_for_both_draws_on_one_day(lookback):
    frame = _history()
    cutoffs = training_cutoffs(frame)
    matrix = frame.iloc[:, 1:].to_numpy()
    state, start, days, comparison = _replay(matrix, cutoffs, lookback)
    assert days == 9 and start == 23 and cutoffs[start] == cutoffs[start + 1]
    scheme = resolve_lr_scheme("6/49", 48, 9)
    observed = {"pairs_simple": [], "pairs_48": []}
    for i in range(start, len(matrix) + 1):
        stop = cutoffs[i] if i < len(matrix) else len(matrix)
        begin = cutoffs[stop - max(1, int(stop * lookback / 100))]
        fresh = PairRank649()
        for day in frame.iloc[begin:stop].groupby("date", sort=False):
            fresh.add_day(day[1].iloc[:, 1:].to_numpy())
        if i == len(matrix):
            assert state.ranking() == fresh.ranking()
            break
        actual = set(matrix[i])
        for name, rows in (
            ("pairs_simple", diverse_rows(fresh.ranking())),
            ("pairs_48", scheme_tickets(scheme, fresh.pool())),
        ):
            observed[name].append(max(len(actual.intersection(row)) for row in rows))
    for name, hits in observed.items():
        summary = comparison[name]
        assert summary["exactly_one"] == hits.count(1)
        for k in range(3, 7):
            assert summary[f"ticket_{k}plus"] == sum(x >= k for x in hits)


@pytest.mark.parametrize("lookback", [1, 55, 100])
def test_daily_scores_match_strict_prefix_across_384_day_limit(monkeypatch, lookback):
    frame = _history(500)
    cutoffs = training_cutoffs(frame)
    matrix = frame.iloc[:, 1:].to_numpy()
    observed = []
    original = forecast._multiscale_scores

    def record(rates, fair):
        scores = original(rates, fair)
        observed.append(scores)
        return scores

    monkeypatch.setattr(forecast, "_multiscale_scores", record)
    _, start, days, _ = _replay(matrix, cutoffs, lookback)
    stops = dict.fromkeys(cutoffs[start:])
    assert len(observed) == len(stops) == days == 150
    for stop, scores in zip(stops, observed, strict=True):
        begin = cutoffs[stop - max(1, int(stop * (lookback / 100)))]
        assert scores == score_compact_multiscale_shrink(
            matrix[begin:stop],
            49,
            history_cutoffs=[i - begin for i in cutoffs[begin:stop]],
        )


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
            assert [len(t.rows) for t in tables] == [12, 5]
            metrics = ("exactly_one", "ticket_3plus", "ticket_4plus", "ticket_5plus", "ticket_6plus")
            comparison = saved["walk_forward"]["comparison"]
            assert sorted(tuple(row[k] for k in metrics) for row in tables[-1].rows) == sorted(
                tuple(row[k] for k in metrics) for row in comparison.values()
            )
            selected = saved["walk_forward"]["selected"]
            assert comparison[selected]["ticket_3plus"] == saved["walk_forward"]["summary"]["ticket_3plus"]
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


def test_auto_button_replays_the_reference_before_comparing_simple_tickets(monkeypatch):
    import app_nicegui as app
    monkeypatch.setattr(panel, "live_simple_day", lambda: "2027-01-03")

    events = []
    _, inputs = _inputs()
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

    async def bench(jobs, **kwargs):
        events.append(("auto_options" in jobs[0][2], jobs[0][2]["budget_lei"]))
        return False

    async def generate(*args, **kwargs):
        pytest.fail("A failed reference Re-Bench must not be bypassed.")

    monkeypatch.setattr(app, "run_lr_rebench", bench)
    for auto, reuse, price in [(True, True, 100), (False, True, 100), (True, False, 100), (True, True, 97)]:
        choices = dict(lr_budget_game="6/49", lr_auto_options_val=auto, lr_inverse_val=False, lr_restricted_val=False)
        asyncio.run(app._run_selected_rebench(choices, price, lambda: None, generate_ticket=generate, reuse_saved=reuse))
        assert not state["_lr_ticket_flow_active"]
    assert events == [(True, 100), (False, 100), (True, 100), (True, 97)]
