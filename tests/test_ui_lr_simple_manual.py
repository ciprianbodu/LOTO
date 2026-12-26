"""Manual simple tickets and draw-price routing must share the same live controls."""
import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest
from nicegui import Client, ui

import app_nicegui as app
import ui_lr_budget as panel
import ui_runtime
from loto_enterprise.core.lr_draw_prices import SPECIAL_DAY
from loto_enterprise.core.lr_joint_selection import coverage


def _setup(monkeypatch, games="all", auto=False):
    choices = dict(lr_budget_game=games, lr_auto_options_val=auto, lr_simple_val=True,
                   lr_inverse_val=True, lr_restricted_val=True, lr_fixed_share_val=True)
    data = {}
    for lot in app._LOT.games_for_country("RO"):
        path = Path(app.__file__).parent / lot.csv
        data[lot.game_id] = (path.name, pd.read_csv(path).tail(130).reset_index(drop=True))
    monkeypatch.setattr(app, "STATE", {"datasets": list(data.values())})
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda _: None)
    monkeypatch.setattr(app, "_selected_country", lambda: "RO")
    monkeypatch.setattr(app, "_effective_lookback_pct", lambda: 100)
    monkeypatch.setitem(app.SETTINGS, "wf_depth_pct", 10)
    monkeypatch.setattr(panel, "live_simple_day", lambda: SPECIAL_DAY)
    for check in ("_bench_running", "lr_rebench_running", "lr_walk_forward_running"):
        monkeypatch.setattr(app, check, lambda: False)
    return choices, data


def test_manual_preference_persists_and_auto_ignores_it(monkeypatch, tmp_path):
    choices, _ = _setup(monkeypatch, auto=True)
    path = tmp_path / "settings.json"
    monkeypatch.setattr(ui_runtime, "UI_STATE_FILE", path)
    monkeypatch.setitem(app.SETTINGS, "lr_simple_val", True)
    ui_runtime._save_settings()
    assert json.loads(path.read_text(encoding="utf-8"))["lr_simple_val"] is True
    assert not app._lr_manual_simple(choices)
    jobs = app._lr_rebench_jobs(choices, 176.50)
    options = {game: cfg for game, _, cfg in jobs}
    assert {g: cfg["budget_lei"] for g, cfg in options.items()} == {"6/49": 176.5, "joker": 154.5, "5/40": 176.5}
    assert all("auto_options" in cfg for cfg in options.values())
    assert options["joker"]["scheme"] == 15
    choices.update(lr_simple_val=False, lr_auto_options_val=False)
    # Both modes replay the same nominal prices before charging the live tariff.
    assert {g: cfg["budget_lei"] for g, _, cfg in app._lr_rebench_jobs(choices, 176.5)} == {
        "6/49": 176.5, "joker": 154.5, "5/40": 176.5,
    }


def test_manual_button_generates_and_checks_every_selected_game(monkeypatch):
    choices, data = _setup(monkeypatch)
    registered, hooks, changes, rendered, previews = [], [], [], [], []
    expected = {"6/49": (10, 4, 9200), "joker": (12, 6, 9900), "5/40": (16, 4, 9800)}

    async def direct(fn, *args, **kwargs):
        if fn is panel._register_live_plans:
            plans, inputs = args
            assert inputs["target_day"] == SPECIAL_DAY
            assert inputs["requested_budget_lei"] == 100
            registered.extend(plans)
            return [dict(game=game, captured_at="2026-12-21T12:00:00+02:00", target_day=SPECIAL_DAY)
                    for game in data], {}
        return fn(*args, **kwargs)

    def wrong_mode(*args, **kwargs):
        pytest.fail("The manual simple option must ignore the reduced-scheme controls.")

    monkeypatch.setattr(app, "_lr_rebench_jobs", wrong_mode)
    monkeypatch.setattr(panel, "_compare_games", wrong_mode)
    monkeypatch.setattr(panel, "_generate_rebench_tickets", wrong_mode)
    monkeypatch.setattr(panel, "_render_recommendations", lambda plans, *_: rendered.extend(plans))
    monkeypatch.setattr(panel.run, "io_bound", direct)

    async def exercise():
        window = Client(ui.page("/test-manual-simple"))
        try:
            with window, ui.column() as host:
                slider, entry = panel.lr_budget_slider(100, with_entry=True)
                assert slider.props["max"] == entry.props["max"] == 5580.5
                refresh = panel.lr_budget_panel(
                    slider, lambda _: {"histories": data}, initial_simple=True, budget_entry=entry,
                    on_simple_change=changes.append, on_auto_options_change=lambda _: None,
                    initial_inverse=True, initial_restricted=True, initial_fixed_share=True,
                    on_budget_plan=previews.append, on_generation_ready=hooks.append,
                    on_request_recommendation=wrong_mode,
                )
            toggle, = (el for el in host.descendants() if isinstance(el, ui.toggle))
            auto, inverse, restricted, fixed = [el for el in host.descendants() if isinstance(el, ui.switch)]
            await refresh()
            assert toggle.visible and toggle.value == "simple"
            assert slider.min == entry.min == 9.5
            assert not inverse.parent_slot.parent.visible
            assert not previews
            labels = [el.text for el in host.descendants() if isinstance(el, ui.label)]
            assert any(all(amount in label for amount in ("92,00 lei", "99,00 lei", "98,00 lei")) for label in labels)
            await app._run_selected_rebench(choices, 100, lambda: None, generate_ticket=hooks[0], reuse_saved=True)
            assert app.STATE["_lr_ticket_flow_stage"] == "done", app.STATE["_lr_ticket_flow_status"]
            assert len(rendered) == len(registered) == 3
            for plan in registered:
                assert (plan["variants"], len(plan["tickets"]), plan["price_bani"]) == expected[plan["game"]]
                assert all(zone["code"] is None for slip in plan["tickets"] for zone in slip)
                evidence = plan["walk_forward"]
                selected = evidence["comparison"][evidence["selected"]]
                joint = evidence["joint_selection"]
                assert joint["selected"] == evidence["selected"]
                assert joint["selected_hits"] == [selected[f"ticket_{k}plus"] for k in (4, 5)]
                assert joint["selected_counts"] == list(coverage(plan))
                for metric in ("hits", "counts"):
                    assert all(a <= b for a, b in zip(joint["previous_" + metric],
                                                       joint["selected_" + metric], strict=True))
                for start in (0, joint["control_start"], joint["recent_start"]):
                    for threshold in (4, 5):
                        assert sum(h >= threshold for h in joint["selected_series"][start:]) >= sum(
                            h >= threshold for h in joint["reference_series"][start:])
                assert len(joint["discovery"]) == 16
            auto.set_value(True)
            await refresh()
            assert not toggle.visible and toggle.value == "simple" and previews
            assert slider.min == entry.min == 35.5
            auto.set_value(False)
            await refresh()
            assert toggle.visible and not inverse.parent_slot.parent.visible and not changes
            game, = (el for el in host.descendants() if isinstance(el, ui.select) and el.label == "Joc")
            game.set_value("5/40")
            await refresh()
            assert slider.min == entry.min == 6.5
            slider.set_value(6.5)
            await refresh()
            assert entry.value == 6.5
            monkeypatch.setattr(panel, "_compare_games", lambda *_: [])
            monkeypatch.setattr(panel, "_budget_input_snapshot", lambda *_: ("current", {}))
            toggle.set_value("reduced")
            await refresh()
            assert inverse.parent_slot.parent.visible and changes == [False]
            assert all(control.value and control.enabled for control in (inverse, restricted, fixed))
            assert slider.min == entry.min == slider.value == entry.value == 35.5
        finally:
            window.delete()
    asyncio.run(exercise())


def test_manual_simple_reports_a_missing_game(monkeypatch):
    choices, data = _setup(monkeypatch)
    app.STATE["datasets"] = [data["joker"]]
    jobs, missing = app._lr_simple_jobs(choices, 100, 10)
    assert [game for game, _, _ in jobs] == ["joker"]
    assert len(missing) == 2
    assert jobs[0][1][1] is not data["joker"][1]
    assert set(jobs[0][2]) == {"budget_lei", "objective", "depth", "lookback"}


@pytest.mark.parametrize(("game", "standard"), [("6/49", 8.5), ("5/40", 5.5), ("joker", 7.5)])
@pytest.mark.parametrize("day", ["2026-12-20", SPECIAL_DAY])
def test_one_paid_variant_including_fee(monkeypatch, game, standard, day):
    choices, _ = _setup(monkeypatch, game)
    minimum = standard + (day == SPECIAL_DAY)
    assert panel.minimum_simple_budget_bani(game, day) == minimum * 100
    jobs, _ = app._lr_simple_jobs(choices, minimum, 10)
    plans, _ = panel._generate_simple_tickets(jobs, day)
    plan, = plans
    assert plan["price_bani"] == minimum * 100
    assert len(plan["tickets"]) == len(plan["tickets"][0]) == plan["variants"] == 1
