"""Verifică progresul, persistența și anularea walk-forward LR cu date fictive."""
import asyncio
import json
import sys
from concurrent.futures import CancelledError
from types import SimpleNamespace

import pandas as pd
import pytest

import lr_walk_forward_run as workflow


def _engine(*_args, **_kwargs):
    raise AssertionError("Testul trebuie să furnizeze propriul rezultat.")


@pytest.fixture(autouse=True)
def isolated_workflow(monkeypatch, tmp_path):
    monkeypatch.setattr(workflow, "_state", workflow._RunState())
    monkeypatch.setattr(workflow, "_RESULT_PATH", tmp_path / ".nicegui" / "lr_walk_forward_latest.json")
    monkeypatch.setitem(
        sys.modules, "loto_enterprise.core.lr_walk_forward",
        SimpleNamespace(validate_lr_walk_forward=_engine),
    )


def _options(scheme=24):
    return dict(scheme=scheme, inverse=True, restricted=None, dynamic=True, lookback=80, hit_target=4,
                joker_size=2, budget_lei=200, objective="four_plus", depth=10)


def test_walk_forward_keeps_sources_and_settings_fixed_after_navigation(monkeypatch):
    frame = pd.DataFrame({"n1": [6]})
    options = _options(SimpleNamespace(code=24))

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def evaluate(function, game, history, *, progress_cb, cancel_path, **settings):
            assert function is _engine and game == "joker"
            progress_cb(4, 10)
            started.set()
            await release.wait()
            assert not cancel_path.exists()
            assert history[0] == "original.csv" and history[1].iloc[0]["n1"] == 6
            assert settings["lookback"] == 80 and settings["scheme"] == 24
            assert settings["restricted"] is None
            return {"restricted": True, "requested_restricted": None, "draws": [{"date": "2026-11-22"}]}

        monkeypatch.setattr(workflow.run, "io_bound", evaluate)
        jobs = [("joker", ("original.csv", frame), options)]
        launch = asyncio.create_task(workflow.run_lr_walk_forward(jobs))
        await asyncio.wait_for(started.wait(), timeout=2)
        revision, active, old, notice = workflow.lr_walk_forward_snapshot()
        assert active["current"] == (1, "Joker")
        assert active["progress"] == {"done": 4, "total": 10}
        assert active["current_settings"]["restricted"] is None
        assert old is None and not notice
        active["current_settings"]["lookback"] = 1
        assert workflow.lr_walk_forward_snapshot()[1]["current_settings"]["lookback"] == 80
        assert workflow.lr_walk_forward_snapshot(since=revision) is None
        assert not await workflow.run_lr_walk_forward(jobs)

        options["lookback"] = 99
        frame.loc[0, "n1"] = 8
        launch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await launch
        assert workflow.lr_walk_forward_running()
        release.set()
        await asyncio.wait_for(asyncio.shield(workflow._state.task), timeout=2)

        assert not workflow.lr_walk_forward_running()
        completed, = workflow.lr_walk_forward_snapshot()[2]["entries"]
        assert completed["settings"]["lookback"] == 80
        assert completed["result"]["restricted"] is True

    asyncio.run(scenario())


def test_walk_forward_reports_game_errors_and_restores_independently(monkeypatch, tmp_path):
    ordinary_report = tmp_path / "ordinary_walk_forward.json"
    ordinary_report.write_text('{"ordinary":true}', encoding="utf-8")
    frame = pd.DataFrame({"n1": [6]})
    calls = []

    async def evaluate(_function, game, _history, *, progress_cb, **_kwargs):
        calls.append(game)
        if game == "5/40":
            raise ValueError("Baza aleasă este indisponibilă.")
        progress_cb(1, 1)
        return {"game": game, "summary": {"evaluated": 1}}

    monkeypatch.setattr(workflow.run, "io_bound", evaluate)
    assert asyncio.run(workflow.run_lr_walk_forward([
        ("5/40", ("cinci.csv", frame), _options(15)),
        ("6/49", ("șase.csv", None), _options(57)),
        ("joker", ("joker.csv", frame), _options()),
    ]))
    assert calls == ["5/40", "joker"]
    saved = json.loads(workflow._RESULT_PATH.read_text(encoding="utf-8"))
    assert saved["entries"][0]["error"] == "Baza aleasă este indisponibilă."
    assert saved["entries"][1]["source"] == "șase.csv"
    assert saved["entries"][1]["error"] == "Istoricul jocului este indisponibil."
    assert saved["entries"][2]["result"]["summary"]["evaluated"] == 1
    assert ordinary_report.read_text(encoding="utf-8") == '{"ordinary":true}'
    monkeypatch.setattr(workflow, "_state", workflow._RunState())
    assert workflow.lr_walk_forward_snapshot()[2] == saved


@pytest.mark.parametrize(("previous_saved", "worker_raises"), [(True, False), (False, True)])
def test_walk_forward_cancellation_discards_late_worker_result_and_retains_previous_report(
    monkeypatch, previous_saved, worker_raises,
):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        frame = pd.DataFrame({"n1": [6]})
        markers = []

        async def first(*_args, **_kwargs):
            return {"draws": [{"date": "2026-11-22"}]}

        if previous_saved:
            monkeypatch.setattr(workflow.run, "io_bound", first)
            await workflow.run_lr_walk_forward([("joker", ("old.csv", frame), _options())])
            before = workflow._RESULT_PATH.read_bytes()
        else:
            assert not workflow._RESULT_PATH.parent.exists()

        async def evaluate(_fn, _game, _history, *, cancel_path, **_options_at_launch):
            markers.append(cancel_path)
            started.set()
            await release.wait()
            assert cancel_path.exists()
            if worker_raises:
                raise CancelledError()
            return {"draws": [{"date": "2026-11-25"}]}

        monkeypatch.setattr(workflow.run, "io_bound", evaluate)
        task = asyncio.create_task(workflow.run_lr_walk_forward([
            ("joker", ("joker.csv", frame), _options()),
            ("6/49", ("șase.csv", frame), _options(57)),
        ]))
        await asyncio.wait_for(started.wait(), timeout=2)
        assert workflow.cancel_lr_walk_forward()
        assert not workflow.cancel_lr_walk_forward()
        assert workflow.lr_walk_forward_snapshot()[1]["cancelled"]
        release.set()
        assert await asyncio.wait_for(task, timeout=2)
        assert len(markers) == 1 and not markers[0].exists()
        assert "a fost anulată" in workflow.lr_walk_forward_snapshot()[3]
        if previous_saved:
            assert workflow._RESULT_PATH.read_bytes() == before
        else:
            assert not workflow._RESULT_PATH.exists()

    asyncio.run(scenario())


def test_progress_poll_skips_completed_draws_already_available_to_the_panel():
    class DrawRows:
        def __deepcopy__(self, memo):
            raise AssertionError("Progress display must not copy a historical draw array")

    workflow._state.active = {
        "progress": {"done": 3, "total": 10},
        "entries": [{"result": {"draws": DrawRows()}}],
    }
    workflow._state.latest = {"entries": [{"result": {"draws": DrawRows()}}]}
    _, active, latest, _ = workflow.lr_walk_forward_snapshot(
        include_active_entries=False, include_previous=False,
    )
    assert active == {"progress": {"done": 3, "total": 10}}
    active["progress"]["done"] = 9
    assert workflow._state.active["progress"]["done"] == 3
    assert latest is None

    workflow._state.latest = {"entries": [{"result": {"draws": [1, 2, 3]}}]}
    _, _, previous, _ = workflow.lr_walk_forward_snapshot(include_active_entries=False)
    assert previous == workflow._state.latest and previous is not workflow._state.latest

    workflow._state.active = None
    _, active, latest, _ = workflow.lr_walk_forward_snapshot(
        include_active_entries=False, include_previous=False,
    )
    assert active is None
    assert latest == workflow._state.latest and latest is not workflow._state.latest


def test_full_validation_is_reused_after_restart_with_original_time(monkeypatch):
    from loto_enterprise.core import lr_validation_cache
    from loto_enterprise.core.lr_validation_cache import ValidationReuse

    frame = pd.DataFrame({"n1": [6, 8]})
    options = dict(_options(), budget_mode="nearest_single_scheme", restricted=True)
    job = ("joker", ("joker.csv", frame), options)
    calls = []

    async def evaluate(_function, game, source, *, progress_cb, cancel_path, report_cache, **settings):
        digest = str(source[1].iloc[0, 0]) * 64
        engine = SimpleNamespace(audit={"history_sha256": digest})
        reused = report_cache.lookup(None, None, engine, SimpleNamespace(complete=True))
        if reused is not None:
            return reused
        calls.append(game)
        return dict(game=game, scheme_code=settings["scheme"], objective=settings["objective"],
                    budget_mode=settings["budget_mode"], history_hash=digest[:16], history_rows=2,
                    restricted_range=list(workflow.LR_RESTRICTED_RANGE), variants=14, price_bani=9850,
                    draws=[dict(ticket_hits=4)],
                    summary=dict(rows=1, training_rows=1, evaluated=1, objective_evaluated=1,
                                 objective_hits=1, provisional_draws=0, fallback_draws=0),
                    portfolio_refinement={"complete": True, "issues": []})

    def signature(settings, lot, scheme, engine, recipe):
        return lr_validation_cache._digest((settings, engine.audit["history_sha256"]))

    monkeypatch.setattr(lr_validation_cache, "_signature", signature)
    monkeypatch.setattr(workflow.run, "io_bound", evaluate)
    initial = {}
    assert asyncio.run(workflow.run_lr_walk_forward([job], completed_results=initial))
    saved = workflow._RESULT_PATH.read_bytes()
    workflow._state = workflow._RunState()
    second = {}
    assert asyncio.run(workflow.run_lr_walk_forward([job], completed_results=second))
    assert second == initial and calls == ["joker"]
    assert workflow._RESULT_PATH.read_bytes() == saved and "reutilizată" in workflow.lr_walk_forward_notice()
    second["joker"]["settings"]["scheme"] = -1
    assert workflow.lr_walk_forward_snapshot()[2]["entries"][0]["settings"]["scheme"] == 24

    # A corrected older row and a changed configuration both need a fresh evaluation.
    frame.iloc[0, 0] = 9
    assert asyncio.run(workflow.run_lr_walk_forward([job], completed_results={}))
    options["inverse"] = False
    assert asyncio.run(workflow.run_lr_walk_forward([job], completed_results={}))
    assert calls == ["joker"] * 3

    saved_report = workflow.lr_walk_forward_snapshot()[2]
    entry, = saved_report["entries"]
    entry["result"]["draws"][0]["ticket_hits"] = 0
    cache = ValidationReuse(entry["settings"], entry)
    assert cache.lookup(None, None, SimpleNamespace(audit={"history_sha256": "9" * 64}),
                        SimpleNamespace(complete=True)) is None
    for field in ("fallback_draws", "provisional_draws", "low_confidence_draws"):
        result = {**entry["result"], "summary": {**entry["result"]["summary"], field: 1}}
        assert cache.receipt(result) is None

    # A calculation that failed to persist can be viewed but must retry on the next request.
    options["lookback"] = 25

    def fail_save(*_):
        raise OSError("disc indisponibil")

    with monkeypatch.context() as failed:
        failed.setattr(workflow, "atomic_write_json", fail_save)
        assert not asyncio.run(workflow.run_lr_walk_forward([job], completed_results={}))
    assert asyncio.run(workflow.run_lr_walk_forward([job], completed_results={}))
    assert calls == ["joker"] * 5


def test_reuse_identity_includes_paid_slots_cost_rules_and_data(monkeypatch):
    from loto_enterprise.core import lr_validation_cache as cache, method_selector

    recipe = SimpleNamespace(complete=True, identity="paid-positions-slot-1", source_layout="code-24")
    engine = SimpleNamespace(audit={"history_sha256": "including-the-Joker"}, data=pd.DataFrame(columns=["n1", "joker"]),
                             _decision_config_path=lambda: None)
    formulas = {"formulas": "scorer implementation A", "catalog": "code 24 A"}
    monkeypatch.setattr(cache, "lr_semantics", lambda *args: formulas)
    monkeypatch.setattr(cache, "_module_rules", lambda *args: "loaded replay modules")
    monkeypatch.setattr(method_selector, "_load_config", lambda *args: {})
    settings = _options()

    def key():
        return cache._signature(settings, None, None, engine, recipe)

    keys = [key()]
    settings.update(replay_policy="fixed", selection_policy=None, budget_mode=None)
    assert key() == keys[-1]
    for option, value in (("inverse", False), ("restricted", True), ("joker_size", 3),
                          ("selection_policy", "online_ticket_experts"), ("budget_lei", 500),
                          ("scheme", 23), ("budget_mode", "certified_portfolio")):
        settings[option] = value
        keys.append(key())
    for name in ("identity", "source_layout"):
        setattr(recipe, name, "new-recipe")
        keys.append(key())
    for name in ("formulas", "catalog"):
        formulas[name] = "changed"
        keys.append(key())
    engine.audit["history_sha256"] = "corrected sixth ball or bonus"
    keys.append(key())
    assert len(set(keys)) == len(keys)
