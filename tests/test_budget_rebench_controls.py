"""Budget changes must update the actual job configuration, even before a new pool exists."""
import asyncio
import json

import pandas as pd
import pytest

import app_nicegui as app
from covering.lr_budget import FOUR_PLUS, recommend_games


@pytest.fixture(autouse=True)
def regular_tariff(monkeypatch):
    """Keep these historical price examples independent of the machine's date."""
    monkeypatch.setattr("ui_lr_budget.live_simple_day", lambda: "2026-12-20")


@pytest.mark.parametrize("country", ["RO", "DE"])
def test_general_rebench_scores_each_draw_for_the_current_country(tmp_path, monkeypatch, country):
    for game in app._LOT.games_for_country(country):
        history = tmp_path / game.csv
        history.parent.mkdir(parents=True, exist_ok=True)
        history.touch()
    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(app, "STATE", {"datasets": [object()]})
    monkeypatch.setattr(app, "_selected_country", lambda: country)
    monkeypatch.setattr(app, "_bench_running", lambda: False)
    monkeypatch.setattr(app, "lr_rebench_running", lambda: False)
    monkeypatch.setattr(app, "_istoric_has_data", lambda: True)
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda: None)
    calls = []
    monkeypatch.setattr(app, "_launch_bench", lambda args, label: calls.append(args))
    app.run_rebench()
    args, = calls
    assert args[args.index("--block-size") + 1] == "1"
    assert "--no-shuffled-control" in args and "--methods" not in args
    if country == "RO":
        assert "--country" not in args
    else:
        assert args[args.index("--country") + 1] == country


def test_budget_changes_update_the_next_lottery_job(monkeypatch):
    for key in ("country_val", "games_val", "lr_budget_lei", *app._POOL_KEYS.values(), *app._LR_CODE_KEYS.values()):
        monkeypatch.setitem(app.SETTINGS, key, app.DEFAULTS[key])
    frame = pd.DataFrame({"date": ["19-11-2026"], **{f"n{i}": [i] for i in range(1, 7)}})
    monkeypatch.setitem(app.STATE, "datasets", [("loto_6_49.csv", frame)])
    saves = []
    monkeypatch.setattr(app, "_save_settings", lambda: saves.append(app.SETTINGS["lr_budget_lei"]))
    for amount, code, width in ((200, 57, 12), (100, 48, 9), (200, 57, 12)):
        plans = recommend_games(amount, FOUR_PLUS, "6/49", single_scheme=True)
        app._apply_budget_plan(plans)
        app._apply_budget_plan(plans)
        config = json.loads(app._build_config_json())
        task, = config["datasets"][0]["tasks"]
        assert (task["lr_scheme_code"], task["pool_size"]) == (code, width)
        assert task["max_consecutive_run"] == 2
        assert (app._lr_scheme_for("6/49").code, app.SETTINGS["lr_budget_lei"]) == (code, amount)
    assert saves == [200, 100, 200]


@pytest.mark.parametrize(("inverse", "restricted"), [(False, False), (True, False), (False, True), (True, True)])
def test_rebench_click_uses_selected_game_budget_and_both_switches(monkeypatch, inverse, restricted):
    choices = dict(lr_budget_game="6/49", lr_budget_objective=FOUR_PLUS,
                   lr_inverse_val=inverse, lr_restricted_val=restricted)
    dates = pd.DataFrame({"date": ["19-11-2026"], **{f"n{i}": [i] for i in range(1, 7)}})
    monkeypatch.setitem(app.STATE, "datasets", [("loto_6_49.csv", dates)])
    monkeypatch.setattr(app, "_selected_country", lambda: app._LOT.RO)
    monkeypatch.setattr(app, "_bench_running", lambda: False)
    monkeypatch.setattr(app, "lr_rebench_running", lambda: False)
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda games: None)
    calls = []
    monkeypatch.setattr(app, "run_rebench", lambda: calls.append("standard"))

    async def record(jobs):
        calls.extend(jobs)

    monkeypatch.setattr(app, "run_lr_rebench", record)
    asyncio.run(app._run_selected_rebench(choices, 171, lambda: calls.append("scoped")))
    shown, (game, (name, history), settings) = calls
    assert (shown, game, name) == ("scoped", "6/49", "loto_6_49.csv")
    assert settings["inverse"] is inverse and settings["restricted"] is restricted
    assert settings["scheme"] == 57  # 176.50 lei is the closest single scheme to 171 lei.
    dates.loc[0, "n1"] = 44
    assert history.loc[0, "n1"] == 1


def test_scoped_rebench_respects_client_game_selection_and_keeps_missing_game(monkeypatch):
    choices = dict(lr_budget_game="all", lr_budget_objective=FOUR_PLUS,
                   lr_inverse_val=True, lr_restricted_val=True)
    monkeypatch.setitem(app.STATE, "datasets", [("joker.csv", pd.DataFrame({"joker": [1]}))])
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda games: None)
    jobs = app._lr_rebench_jobs(choices, 171)
    sources = {game: history for game, history, _ in jobs}
    assert sources.keys() == {"joker", "6/49", "5/40"}
    assert sources["6/49"] is None and sources["5/40"] is None
    assert sources["joker"][0] == "joker.csv"


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize(("force_range", "base", "expected"), [
    (False, {}, False), (True, {}, True), (False, {"6/49": "auto"}, None),
])
def test_walk_forward_captures_selected_lr_settings(monkeypatch, inverse, force_range, base, expected):
    choices = dict(lr_budget_game="6/49", lr_budget_objective=FOUR_PLUS,
                   lr_inverse_val=inverse, lr_restricted_val=force_range,
                   base_choices={(game, inverse): value for game, value in base.items()})
    history = pd.DataFrame({"date": ["19-11-2026"], **{f"n{i}": [i] for i in range(1, 7)}})
    monkeypatch.setitem(app.STATE, "datasets", [("loto_6_49.csv", history)])
    monkeypatch.setitem(app.SETTINGS, "wf_depth_pct", 70)
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda games: None)
    monkeypatch.setattr(app, "lr_walk_forward_running", lambda: False)
    jobs = []

    async def record(selection):
        jobs.extend(selection)

    monkeypatch.setattr(app, "run_lr_walk_forward", record)
    asyncio.run(app._run_selected_lr_walk_forward(choices, 171))
    (game, (name, captured_history), settings), = jobs
    assert (game, name) == ("6/49", "loto_6_49.csv")
    assert settings["inverse"] is inverse and settings["restricted"] is expected
    assert "auto_budget" not in settings
    assert (settings["scheme"], settings["budget_lei"], settings["objective"], settings["depth"]) == (
        57, 171, FOUR_PLUS, 70,
    )
    history.loc[0, "n1"] = 44
    assert captured_history.loc[0, "n1"] == 1


def test_other_country_uses_general_rebench_with_any_saved_lr_options(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "_selected_country", lambda: "DE")
    monkeypatch.setattr(app, "lr_rebench_running", lambda: False)
    monkeypatch.setattr(app, "run_rebench", lambda: calls.append("general"))
    asyncio.run(app._run_selected_rebench({"lr_inverse_val": True, "lr_restricted_val": True}, 171,
                                          lambda: calls.append("scoped")))
    assert calls == ["general"]


def test_rebench_uses_individual_bases_until_the_global_range_is_forced(monkeypatch):
    choices = dict(lr_budget_game="all", lr_budget_objective=FOUR_PLUS, lr_inverse_val=False,
                   lr_restricted_val=False, base_choices={("joker", False): "auto", ("5/40", False): "5–40"})
    monkeypatch.setitem(app.STATE, "datasets", [])
    monkeypatch.setattr(app, "_load_missing_bench_histories", lambda games: None)
    options = {game: settings for game, _, settings in app._lr_rebench_jobs(choices, 171)}
    assert not options["6/49"]["restricted"] and "auto_budget" not in options["6/49"]
    assert options["5/40"]["restricted"] and options["joker"]["auto_budget"] == (171, FOUR_PLUS)
    choices["lr_restricted_val"] = True
    assert all(s["restricted"] and "auto_budget" not in s for _, _, s in app._lr_rebench_jobs(choices, 171))


def test_recommendation_uses_same_uploaded_draws_as_rebench_after_job_recovery(monkeypatch):
    original = pd.DataFrame({"n1": [1, 2]})
    corrected = pd.DataFrame({"n1": [3, 2]})
    monkeypatch.setitem(app.STATE, "result_sources", {"source.csv": original})
    for frame, reusable in ((corrected, False), (original.copy(), True)):
        histories = {"6/49": ("source.csv", frame)}
        generated = {"6/49": ("source.csv", {"hard_core": list(range(1, 11))})}
        app._align_budget_sources(histories, generated)
        assert histories["6/49"][1] is frame
        assert ("6/49" in generated) is reusable


@pytest.mark.parametrize("preferred", ["fixed", "daily"])
def test_manual_fixed_share_displays_its_required_daily_validation(monkeypatch, preferred):
    from nicegui import Client, ui
    import ui_lr_walk_forward as panel

    timers, changes = [], []
    selected = {"fixed_share": False}
    monkeypatch.setattr(panel.ui, "timer", lambda _, callback: timers.append(callback))
    monkeypatch.setattr(panel, "lr_walk_forward_snapshot", lambda **kwargs: None)

    async def scenario():
        client = Client(ui.page("/test-fixed-share-validation-policy"))
        try:
            with client:
                card = panel.lr_walk_forward_panel(
                    lambda: "5/40", on_replay_change=changes.append, initial_replay_policy=preferred,
                    fixed_share_active=lambda: selected["fixed_share"],
                )
                selector = next(n for n in card.descendants() if isinstance(n, ui.select))
                daily = next(n for n in card.descendants() if isinstance(n, ui.label) and "zilnică prin Fixed Share" in n.text)
                assert selector.visible and selector.value == preferred and not daily.visible
                selected["fixed_share"] = True
                timers[0]()
                assert daily.visible and not selector.visible
                selected["fixed_share"] = False
                timers[0]()
                assert selector.visible and selector.value == preferred and not daily.visible
                assert not changes
        finally:
            client.delete()

    asyncio.run(scenario())
