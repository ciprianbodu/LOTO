"""Regression checks for live budget previews, saved tickets and lazy log reads."""
import asyncio
from unittest.mock import Mock

import pytest
from nicegui import Client, ui

import app_nicegui as app
import ui_lr_budget as panel
from loto_enterprise.core.lr_draw_prices import NEW_YEAR_DAY, SPECIAL_DAY


@pytest.mark.parametrize("day, maxima", [
    ("2026-12-20", [105650, 82650, 465050]),
    (SPECIAL_DAY, [118850, 94450, 558050]),
    (NEW_YEAR_DAY, [211250, 165250, 930050]),
])
def test_picker_lists_exact_prices_in_each_game(day, maxima):
    choices = panel._scheme_prices("all", day)
    for lot, expected_count, maximum in zip(panel.games_for_country("RO"), (7, 10, 16), maxima, strict=True):
        rows = choices[lot.name]
        assert len(rows) == len({row[0] for row in rows}) == expected_count
        assert rows[-1][-1] == maximum
        assert rows == sorted(rows, key=lambda row: row[-1])
        assert panel._scheme_prices(lot.game_id, day) == {lot.name: rows}
        for code, size, price in rows:
            plan, = panel.reduced_layouts(price / 100, panel.FOUR_PLUS, lot.game_id, auto=False, target_day=day)
            assert plan["tickets"][0][0]["code"] == code
            assert plan["variants"] == size
            assert panel.effective_price_bani(plan, day) == price


@pytest.mark.parametrize("automatic", [True, False])
def test_standard_over_budget_price_keeps_manual_choice_and_warns_in_auto(automatic):
    settings = 100, panel.FOUR_PLUS, "5/40"
    day = "2026-12-20"
    plans = panel.reduced_layouts(*settings, auto=automatic, target_day=day)
    rows = list(panel._budget_options(panel.games_for_country("RO"), settings, plans, day, auto=automatic, simple=False))
    assert len(rows) == (2 if automatic else 1)
    _, kind, detail, price, gap = rows[-1]
    assert kind == "Scheme reduse" and "Cod 16" in detail and price == 10550
    assert gap == ("Exclusă în Auto · +5,50 lei" if automatic else "Peste buget · +5,50 lei")
    if automatic:
        assert rows[0][3] <= 10000


def test_saved_ticket_filter_keeps_display_and_export_in_sync(monkeypatch):
    rendered = []
    monkeypatch.setattr(panel, "_show_recommended_pools",
                        lambda rows, names: rendered.append([row["game"] for row in rows]))

    async def scenario():
        client = Client(ui.page("/test-loto-saved-batch"))
        try:
            with client, ui.column():
                choices = {"all": "Toate jocurile", "joker": "Joker", "6/49": "Loto 6/49"}
                records = [{"game": game} for game in ("joker", "6/49")]
                control = panel._saved_tickets(records, choices, "6/49")
                control.set_value("joker")
                control.set_value("all")
                assert rendered == [["6/49"], ["joker"], ["joker", "6/49"]]
        finally:
            client.delete()

    asyncio.run(scenario())


def test_console_skips_closed_and_unchanged_logs(monkeypatch):
    async def scenario():
        client = Client(ui.page("/test-console-idle"))
        reads = []

        async def read(function):
            assert function == app._log_snapshot
            reads.append(1)
            return "engine", "benchmark"

        monkeypatch.setattr(app.run, "io_bound", read)
        console = Mock(value=False, is_deleted=False)
        try:
            with client, ui.column() as box:
                refresh = app.logs_panel(console)
                engine, bench = [el for el in box.descendants() if isinstance(el, ui.code)]
                await refresh()
                assert not reads
                console.value = True
                await refresh()
                assert (engine.content, bench.content) == ("engine", "benchmark")
                for widget in (engine, bench):
                    monkeypatch.setattr(widget, "set_content", Mock(side_effect=AssertionError("redundant update")))
                await refresh()
                console.value = False
                await refresh()
                assert len(reads) == 2
        finally:
            client.delete()

    asyncio.run(scenario())
