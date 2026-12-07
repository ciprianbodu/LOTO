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
                buttons = [x for x in host.descendants() if isinstance(x, ui.button)]
                assert {"Copiază biletele", "Descarcă .txt"} <= {b.text for b in buttons}
        finally:
            client.delete()

    asyncio.run(scenario())


def _click_button(btn, client):
    from nicegui import events

    for lst in btn._event_listeners.values():
        if lst.type == "click":
            events.handle_event(lst.handler, events.ClickEventArguments(sender=btn, client=client))


def test_walk_forward_prize_3plus_filter_reset_and_csv_export(monkeypatch):
    downloads = []
    monkeypatch.setattr(panel.ui, "download", lambda content, filename, **_: downloads.append((content, filename)))
    rows = [
        {"date": "2026-03-01", "numbers": [1, 2, 3, 4, 5, 6], "pool": [1, 2, 7, 8, 9, 10],
         "pool_hits": 2, "ticket_hits": 2, "objective_hit": False, "any_prize": False,
         "selected_method": {"method": "frequency"}},
        {"date": "2026-03-05", "numbers": [1, 2, 3, 11, 12, 13], "pool": [1, 2, 3, 8, 9, 10],
         "pool_hits": 3, "ticket_hits": 3, "objective_hit": False, "any_prize": True,
         "selected_method": {"method": "ewma"}},
        {"date": "2026-03-08", "numbers": [1, 2, 3, 4, 12, 13], "pool": [1, 2, 3, 4, 9, 10],
         "pool_hits": 4, "ticket_hits": 4, "objective_hit": True, "any_prize": True,
         "selected_method": {"method": "markov"}},
    ]

    async def scenario():
        client = Client(ui.page("/test-lr-wf-filters-csv"))
        try:
            with client, ui.column() as host:
                panel._draw_table(rows, inverse=False, joker=False, game="6/49")
                nodes = list(host.descendants())
                table = next(x for x in nodes if isinstance(x, ui.table))
                checkboxes = [x for x in nodes if isinstance(x, ui.checkbox)]
                only_4plus, only_prizes = checkboxes[0], checkboxes[1]
                buttons = {x.text: x for x in nodes if isinstance(x, ui.button)}
                reset_btn = buttons["Resetează filtrele"]
                csv_btn = buttons["Descarcă CSV"]

                assert not reset_btn.visible
                assert [r["id"] for r in table.rows] == [2, 1, 0]

                only_prizes.set_value(True)
                assert reset_btn.visible
                assert [r["id"] for r in table.rows] == [2, 1]

                # Exporting CSV respects the active filter and includes UTF-8 BOM
                _click_button(csv_btn, client)
                assert len(downloads) == 1
                payload, fname = downloads[0]
                assert fname == "istoric_walk_forward_6_49.csv"
                text = payload.decode("utf-8-sig")
                lines = [ln for ln in text.strip().splitlines() if ln]
                assert len(lines) == 3  # header + 2 filtered draws
                assert "markov" in lines[1] and "ewma" in lines[2]

                # Reset button clears active filters and hides itself
                _click_button(reset_btn, client)
                assert not only_prizes.value
                assert not only_4plus.value
                assert not reset_btn.visible
                assert [r["id"] for r in table.rows] == [2, 1, 0]
        finally:
            client.delete()

    asyncio.run(scenario())


def test_certified_portfolio_recommendations_show_budget_difference_and_slip_export():
    from covering.lr_budget import CERTIFIED_PORTFOLIO_MODE, SINGLE_SCHEME_MODE
    from ui_lr_budget import _format_ticket_slip_text, _render_recommendations, lr_budget_slider

    portfolio_plan = {
        "game": "joker", "game_name": "Joker",
        "budget_mode": CERTIFIED_PORTFOLIO_MODE,
        "budget_bani": 30150, "price_bani": 29950,
        "variants": 42, "attained": 1200, "denominator": 100000,
        "optimal": False, "upper": None, "refinement_complete": True,
        "objective": FOUR_PLUS,
        "tickets": [
            [
                {"code": 25, "pool_size": 8, "numbers": [1, 2, 3, 4, 5, 6, 7, 8], "joker": 11},
                {"code": 25, "pool_size": 8, "numbers": [9, 10, 11, 12, 13, 14, 15, 16], "joker": 12},
            ]
        ],
    }
    single_plan = {
        "game": "5/40", "game_name": "Loto 5/40",
        "budget_mode": SINGLE_SCHEME_MODE,
        "budget_bani": 30150, "price_bani": 20050,
        "variants": 40, "attained": 1500, "denominator": 100000,
        "optimal": True, "upper": None, "refinement_complete": True,
        "objective": FOUR_PLUS,
        "tickets": [[{"code": 26, "pool_size": 12, "numbers": list(range(1, 13)), "joker": None}]],
    }

    slip = _format_ticket_slip_text([portfolio_plan], {"joker": "Joker"})
    assert "Joker (Urna 2): 11" in slip and "Zona B" in slip

    async def scenario():
        client = Client(ui.page("/test-certified-portfolio-ui"))
        try:
            with client, ui.column() as host:
                slider, entry = lr_budget_slider(100, with_entry=True)
                preset_buttons = {x.text: x for x in host.descendants() if isinstance(x, ui.button)}
                assert "250 lei" in preset_buttons
                _click_button(preset_buttons["250 lei"], client)
                assert slider.value == 250 and entry.value == 250

                _render_recommendations([portfolio_plan, single_plan], 301.50, FOUR_PLUS)
                labels = [x.text for x in host.descendants() if isinstance(x, ui.label)]
                assert "2,00 lei sub suma aleasă" in labels
                tables = [x for x in host.descendants() if isinstance(x, ui.table)]
                comp_table = tables[-1]
                col_names = [c["name"] for c in comp_table.columns]
                assert "difference" in col_names and "bound" not in col_names
                assert comp_table.rows[0]["difference"] == "2,00 lei sub suma aleasă"
                assert comp_table.rows[1]["difference"] == "101,00 lei sub suma aleasă"
        finally:
            client.delete()

    asyncio.run(scenario())


def test_results_pool_body_renders_copy_pool_and_download_variants(monkeypatch):
    import app_nicegui  # noqa: F401  (binds ui_results helpers)
    import ui_results

    downloads = []
    monkeypatch.setattr(ui_results.ui, "download", lambda content, filename, **_: downloads.append((content, filename)))
    sample = {
        "hard_core": [3, 7, 12, 19, 25, 31, 44],
        "hard_core_joker": [9],
        "hard_core_stats": {},
        "variants": [[3, 7, 12, 19, 25, 9], [3, 7, 12, 19, 31, 9]],
        "guarantee": 4,
        "total_draws": 500,
        "context": {"coverage_pct": 100.0},
        "audit": {},
    }

    async def scenario():
        client = Client(ui.page("/test-results-pool-export"))
        try:
            with client, ui.column() as host:
                ui_results._render_pool_body("joker.csv", "joker", sample)
                buttons = {x.text: x for x in host.descendants() if isinstance(x, ui.button)}
                assert "Copiază pool" in buttons
                assert "Descarcă variante (2)" in buttons
                _click_button(buttons["Descarcă variante (2)"], client)
                assert len(downloads) == 1
                payload, fname = downloads[0]
                assert fname == "variante_joker.csv"
                lines = payload.decode("utf-8-sig").strip().splitlines()
                assert len(lines) == 3
                assert '1,"3, 7, 12, 19, 25, 9"' == lines[1]
        finally:
            client.delete()

    asyncio.run(scenario())
