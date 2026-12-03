"""A saved LR validation keeps its own settings and paginates actual holdout draws."""
import asyncio
from random import Random

import pandas as pd
from nicegui import Client, ui

import ui_lr_walk_forward as panel
from covering.lr_budget import FOUR_PLUS
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward


def test_render_saved_joker_validation_alongside_changed_selection(monkeypatch):
    rng = Random(409)
    history = pd.DataFrame([
        [day.strftime("%d-%m-%Y"), *rng.sample(range(1, 46), 5), rng.randrange(1, 21)]
        for day in pd.date_range("2026-01-01", periods=70)
    ], columns=["date", "n1", "n2", "n3", "n4", "n5", "joker"])
    settings = dict(scheme=24, inverse=True, restricted=True, dynamic=True, lookback=100, hit_target=4,
                    joker_size=2, objective=FOUR_PLUS, budget_lei=100, depth=30)
    result = validate_lr_walk_forward("joker", ("joker.csv", history), **settings)
    entry = dict(game="joker", name="Joker", source="joker.csv", settings=settings, result=result)
    report = dict(entries=[entry], finished_at="2026-11-25T13:15:27+02:00")
    monkeypatch.setattr(panel, "lr_walk_forward_snapshot",
                        lambda since, **_: (1, None, report, "") if since is None else None)
    monkeypatch.setattr(panel.ui, "timer", lambda *args: None)

    async def scenario():
        client = Client(ui.page("/test-ui-walk-forward"))
        try:
            with client:
                rendered = panel.lr_walk_forward_panel(lambda: "Loto 6/49 · Metoda normală", lambda: None)
                nodes = list(rendered.descendants())
                labels = [node.text for node in nodes if isinstance(node, ui.label)]
                assert "Loto 6/49 · Metoda normală" in labels
                assert any("Metoda inversă" in text and "30%" in text and "joker.csv" in text for text in labels)
                assert any("Cod LR 24" in text and "variante" in text and "cost total" in text for text in labels)
                assert any("5 numere din urna principală au fost între 5 și 40" in text for text in labels)
                assert any("Urna 2" in text and "în pool" in text and "pe aceeași variantă cu cel puțin un număr principal" in text for text in labels)
                summary = result["summary"]
                rate = f"{summary['fallback_draws']} din {summary['evaluated']} extrageri jucate"
                assert any("Metodă de rezervă" in text and rate in text for text in labels)
                table = next(node for node in nodes if isinstance(node, ui.table))
                assert len(table.rows) == 10
                assert {"excluded_pool", "excluded_jokers", "ticket_hits", "pool_hits", "ticket_joker_hit"} <= table.rows[0].keys()
                assert table.rows[0]["id"] == len(result["draws"]) - 1
                pager = next(node for node in nodes if isinstance(node, ui.pagination))
                pager.set_value(2)
                assert table.rows[0]["id"] == len(result["draws"]) - 11
        finally:
            client.delete()

    asyncio.run(scenario())

def test_540_saved_zones_show_the_four_numbers_on_one_paid_variant():
    draw = {
        "date": "2026-11-15",
        "numbers": [13, 2, 40, 16, 10, 18],
        "pool": [2, 3, 6, 7, 9, 10, 12, 14, 16, 18, 19, 21, 22, 24, 25, 27, 29, 31, 33, 35, 37, 38, 40],
        "pool_hits": 5,
        "ticket_hits": 4,
        "tickets": [[
            {"code": 25, "pool_size": 11, "numbers": [2, 3, 6, 7, 9, 10, 12, 14, 16, 18, 19], "joker": None},
            {"code": 26, "pool_size": 12, "numbers": [21, 22, 24, 25, 27, 29, 31, 33, 35, 37, 38, 40], "joker": None},
        ]],
    }
    witness = panel._best_witness("5/40", draw)
    assert [ball["n"] for ball in witness["witness_balls"]] == [2, 10, 16, 18, 19]
    assert [ball["n"] for ball in witness["witness_balls"] if ball["hit"]] == [2, 10, 16, 18]
    assert "25" in witness["witness"]


def test_search_draw_date_with_duplicate_draws_and_ticket_filter():
    rows = [
        {"date": "2026-03-08", "ticket_hits": 4},
        {"date": "2026-03-08", "ticket_hits": 3},
        {"date": "2026-03-12", "ticket_hits": 4},
    ]

    async def scenario():
        client = Client(ui.page("/test-lr-history-date"))
        try:
            with client, ui.column() as host:
                panel._draw_table(rows, inverse=False, joker=False)
                nodes = list(host.descendants())
                table = next(x for x in nodes if isinstance(x, ui.table))
                day = next(x for x in nodes if isinstance(x, ui.input))
                hits = next(x for x in nodes if isinstance(x, ui.checkbox))
                day.set_value("2026-03-08")
                assert [r["id"] for r in table.rows] == [1, 0]
                hits.set_value(True)
                assert [r["id"] for r in table.rows] == [0]
                day.set_value("2026-03-09")
                assert table.rows == []
                day.set_value("")
                assert [r["id"] for r in table.rows] == [2, 0]
        finally:
            client.delete()

    asyncio.run(scenario())


def test_recovered_pool_distinguishes_winning_variants_from_winning_draws():
    from ui_lr_budget import _show_recommended_pools

    saved = {
        "game": "5/40", "target_day": "2026-12-03", "paid_variants": 173, "price_bani": 86550,
        "tickets": [[{"code": 27, "pool_size": 13, "numbers": list(range(1, 14))}]],
        "walk_forward": {"summary": {"first_date": "2019-08-04", "last_date": "2026-11-29",
                                     "ticket_4plus": 54, "evaluated": 750, "paid_winning_variants": 84}},
    }

    async def scenario():
        client = Client(ui.page("/test-lr-summary-prizes"))
        try:
            with client, ui.column() as host:
                _show_recommended_pools([saved], {"5/40": "Loto 5/40"})
                labels = [x.text for x in host.descendants() if isinstance(x, ui.label)]
                assert any("Cod 27" in t and "173 de variante" in t and "865,50 lei" in t for t in labels)
                assert any("4+ · 54/750" in t for t in labels)
                assert "Variante premiate în simulare · 84" in labels
        finally:
            client.delete()

    asyncio.run(scenario())
