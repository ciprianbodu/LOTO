"""Downloaded walk-forward results retain the physical bets and their valuation."""

import asyncio
import csv
import io
import json

import pytest
from nicegui import Client, events, ui

import ui_lr_walk_forward as panel
from covering.lr_budget import FOUR_PLUS
from loto_enterprise.core.lr_played_portfolio import expand_plan, grade_draw, layout_identity
from loto_enterprise.core.official_prizes import PrizeCategory, PrizeDraw
from ui_prizes import PrizeView, WalkForwardPrizeHistoryLookup


def _download(monkeypatch, game, draws):
    downloads = []
    monkeypatch.setattr(ui, "download", lambda data, filename: downloads.append(data))
    monkeypatch.setattr(ui, "timer", lambda *args, **kwargs: None)

    async def click():
        client = Client(ui.page("/test-wf-csv-" + game.replace("/", "")))
        try:
            with client, ui.column() as host:
                panel._draw_table(draws, inverse=False, joker=game == "joker", game=game,
                                  history_hash="prefix-123", objective=FOUR_PLUS)
                nodes = list(host.descendants())
                next(n for n in nodes if isinstance(n, ui.checkbox) and "premiu" in n.text).set_value(True)
                button = next(n for n in nodes if isinstance(n, ui.button) and "CSV" in n.text)
                event = next(e for e in button._event_listeners.values() if e.type == "click")
                events.handle_event(event.handler, events.ClickEventArguments(sender=button, client=client))
        finally:
            client.delete()

    asyncio.run(click())
    payload, = downloads
    assert payload.startswith(b"\xef\xbb\xbf")
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def test_csv_reconstructs_joker_assignments_categories_and_potential_gross(monkeypatch):
    day = "2026-03-05"
    numbers = [1, 3, 5, 17, 19]
    zones = [[1, 3, 5, 7, 9, 11, 13], [17, 19, 21, 23, 25, 27, 29]]
    categories = tuple(PrizeCategory(code, label, 1, unit, None, unit) for code, label, unit in
                       [("V", "3/5+J", 100), ("VI", "3/5", 200), ("VII", "2/5+J", 300), ("VIII", "1/5+J", 400)])
    official = PrizeDraw("joker", day, tuple(numbers), 2, categories, "https://www.loto.ro/test")
    monkeypatch.setattr(WalkForwardPrizeHistoryLookup, "view", lambda self, row: PrizeView("ready", official))
    rows = []
    for bonuses in [(2, 4), (4, 2)]:
        tickets = [[dict(code=45, numbers=pool, joker=bonus) for pool, bonus in zip(zones, bonuses)]]
        plan = dict(game="joker", tickets=tickets, budget_bani=7050, price_bani=7050, objective=FOUR_PLUS)
        expanded = expand_plan(plan)
        grade = grade_draw(expanded, numbers, 2, draw_date=day)
        rows.append(dict(grade, date=day, numbers=numbers, joker_drawn=2, jokers=[2, 4],
                         pool=sorted(expanded.pool), tickets=tickets, layout_id=layout_identity(plan),
                         ticket_hits=grade["max_hits"], objective_hit=grade["hit4"]))
    recent, earlier = _download(monkeypatch, "joker", rows)
    for record, original, total, payout, counts in [
        (earlier, rows[0], 5, "10,00 lei", {"V": 3, "VII": 1, "VIII": 1}),
        (recent, rows[1], 7, "18,00 lei", {"VI": 3, "VII": 4}),
    ]:
        assert json.loads(record["Bilete și zone LR (JSON)"]) == original["tickets"]
        assert json.loads(record["Variante pe categorie (JSON)"]) == counts
        assert record["Identificator portofoliu"] == original["layout_id"]
        assert record["Joc"] == "joker" and record["Amprenta istoricului"] == "prefix-123"
        assert record["Variante premiate"] == str(total)
        assert record["Variante plătite"] == record["Variante distincte"] == "10"
        assert record["Cost cu taxe (bani)"] == "7050"
        assert record["Câștig potențial brut sau stare"] == payout
        assert record["Sursă premiu"] == official.source_url
    assert recent["Identificator portofoliu"] != earlier["Identificator portofoliu"]


@pytest.mark.parametrize(("state", "expected"), [
    ("pending", "Premiu oficial neîncărcat la export"),
    ("busy", "Premiu oficial neîncărcat la export"),
    ("missing", "Premiu oficial indisponibil"),
])
def test_csv_540_filter_keeps_three_without_prize_and_distinguishes_unavailable(monkeypatch, state, expected):
    numbers = [28, 12, 6, 3, 5, 2]
    base = dict(date="2026-06-28", numbers=numbers, paid_variants=12)
    rows = [dict(base, ticket_hits=2, winning_variants=0, any_prize=False, prize_counts={}),
            dict(base, ticket_hits=3, winning_variants=0, any_prize=False, prize_counts={},
                 official_id="draw-12", draw_order=1, supplementary=False),
            dict(base, ticket_hits=4, winning_variants=1, any_prize=True, prize_counts={"III": 1}),
            dict(base, ticket_hits=4, winning_variants=2, any_prize=True, prize_counts={"III": 1})]
    monkeypatch.setattr(WalkForwardPrizeHistoryLookup, "view", lambda self, row: PrizeView(state))
    inconsistent, won, missed = _download(monkeypatch, "5/40", rows)
    assert [won["Rând în validare"], missed["Rând în validare"]] == ["3", "2"]
    assert won["Numere extrase"] == "28 12 6 3 5 2"
    assert inconsistent["Câștig potențial brut sau stare"] == "Categorii de premiu neconfirmate"
    assert won["Câștig potențial brut sau stare"] == expected
    assert missed["Câștig potențial brut sau stare"] == "0,00 lei"
    assert missed["Identificator oficial"] == "draw-12"
    assert missed["Ordine oficială"] == "1" and missed["Suplimentară"] == "Nu"
