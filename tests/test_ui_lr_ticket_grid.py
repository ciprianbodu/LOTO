"""The result of a confirmed recommendation is one continuous grid."""

import asyncio
from unittest.mock import Mock

import pytest
from nicegui import Client, ui

import ui_lr_budget as panel


def _area(numbers, joker=None):
    return {"code": None, "numbers": numbers, "joker": joker, "pool_size": len(numbers)}


@pytest.mark.parametrize("count", [1, 12, 13, 192, 230])
def test_all_slips_in_one_grid_without_truncating_the_last_zone(count):
    row = _area([4, 5, 12, 18, 26, 39])
    tickets = [[row, row, row] for _ in range(count - 1)] + [[row, _area([6, 8, 24, 30, 43, 48])]]
    markup = panel._simple_slips_html(tickets)
    assert markup.count('<article class="lr-simple-slip"') == count
    assert markup.count('class="lr-simple-row"') == 3 * count - 1
    assert markup.count('class="lr-pool-ball"') == (3 * count - 1) * 6
    assert f'aria-label="Bilet {count} · Zona B"' in markup
    assert f'aria-label="Bilet {count} · Zona C"' not in markup
    assert markup.endswith(">48</span></div></article>")


def test_four_zones_and_separate_joker_balls():
    row = [1, 7, 12, 30, 40]
    five = panel._simple_slips_html([[_area(row)] * 4])
    assert 'aria-label="Bilet 1 · Zona D"' in five
    assert five.count("lr-pool-ball") == 20
    assert "lr-joker" not in five
    joker = panel._simple_slips_html([[_area(row, 3), _area(row, 16)]])
    assert joker.count("lr-pool-ball lr-joker") == 2
    assert joker.index('aria-label="Joker 3"') < joker.index('aria-label="Joker 16"')


@pytest.mark.parametrize("confirmed", [True, False])
def test_scroll_once_after_confirmation_only(monkeypatch, confirmed):
    tickets = [[_area([4, 5, 12, 18, 26, 39])]] * 13
    saved = dict(
        game="6/49",
        target_day="2026-12-31",
        captured_at="2026-12-28T14:53:19+02:00",
        tickets=tickets,
        price_bani=20000,
    )
    state = {panel._LATEST_POOLS: []}
    hooks = []
    scroll = Mock()
    monkeypatch.setattr(panel, "_scroll_to_recommendation", scroll)
    monkeypatch.setattr(panel, "_render_recommendations", lambda *_: None)
    monkeypatch.setattr(panel, "refinement_complete", lambda _: True)
    monkeypatch.setattr(panel, "live_simple_day", lambda: saved["target_day"])

    async def simulate(fn, *args, **kwargs):
        if fn is panel._generate_simple_tickets:
            return [saved], {"histories": {}}
        if fn is panel._same_rebench_histories:
            return True
        if fn is panel._register_live_plans:
            return ([saved], {}) if confirmed else ([], {"6/49": "Eroare"})
        pytest.fail(f"Unexpected operation {fn}")

    monkeypatch.setattr(panel.run, "io_bound", simulate)

    async def scenario():
        client = Client(ui.page(f"/test-grid-{confirmed}"))
        try:
            with client, ui.column() as host:
                slider, entry = panel.lr_budget_slider(500, with_entry=True)
                panel.lr_budget_panel(
                    slider,
                    lambda _: {"histories": {}},
                    initial_game="6/49",
                    initial_simple=True,
                    on_simple_change=lambda _: None,
                    on_auto_options_change=lambda _: None,
                    budget_entry=entry,
                    on_generation_ready=hooks.append,
                    on_request_recommendation=lambda: None,
                    recommendation_state=state,
                )
                jobs = [("6/49", None, {"budget_lei": 500, "objective": panel.FOUR_PLUS})]
                assert not await hooks[0](jobs, lambda: False, {}, manual_simple=True)
                scroll.assert_not_called()
                assert await hooks[0](jobs, lambda: True, {}, manual_simple=True) is confirmed
                assert scroll.call_count == int(confirmed)
                if confirmed:
                    container = scroll.call_args.args[0]
                    assert container.props["id"] == "lr-recommended-pools"
                    grids = [node for node in container.descendants() if isinstance(node, ui.html)]
                    assert len(grids) == 1 and grids[0].content.count("<article") == 13
                    assert not any(isinstance(node, ui.table) for node in container.descendants())
                    assert container in host.descendants()
                else:
                    assert not state[panel._LATEST_POOLS]
        finally:
            client.delete()

    asyncio.run(scenario())
