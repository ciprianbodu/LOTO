"""Revisions cover the executed optimizer in both persisted WFV and worker keys."""

from pathlib import Path

import pandas as pd
import pytest

import worker
from loto_enterprise.core import dynamic_winner, method_selector
from loto_enterprise.core import walk_forward_adapter as wf


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.delenv("LOTO_WHEEL_METHOD", raising=False)
    monkeypatch.setattr(worker, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(wf, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(method_selector, "_DEFAULT_CONFIG_PATH", tmp_path / "best_methods.json")


def _worker_key(game, size, guarantee, cap, **options):
    task = dict(game_label=game, pool_size=size, guarantee=guarantee,
                max_variants=cap, **options)
    return worker._pipeline_cache_key("same-input", {"datasets": [{"tasks": [task]}]})


@pytest.mark.parametrize("game,size,g,cap,revision", [
    ("6/49", 14, 4, 30, "polish1"),
    ("6/49", 16, 4, 1, "polish1"),
    ("6/49", 16, 4, 64, "polish1"),
    ("joker", 17, 4, 50, "polish1"),
    ("5/40", 19, 4, 40, "polish1"),
    ("6/49", 16, 4, 65, "climb2"),
    ("6/49", 16, 4, 100, "climb2"),
    ("5/40", 17, 4, 120, "climb2"),
    ("5/40", 19, 4, 480, "climb2"),
    ("6/49", 22, 3, 120, "higher2"),
    ("6/49", 21, 4, 0, "higher2"),
])
def test_optimizer_revision_separates_worker_and_decision(monkeypatch, game, size, g, cap, revision):
    signature = wf._wheel_sig
    assert revision in signature(size, game, g, None, cap).split("|")

    def keys():
        return (wf._decision_sig(game, size, guarantee=g, max_variants=cap),
                _worker_key(game, size, g, cap))

    current = keys()
    assert current == keys()
    monkeypatch.setattr(wf, "_wheel_sig", lambda *a, **k: signature(*a, **k).replace("|" + revision, ""))
    old = keys()
    assert old[0] != current[0] and old[1] != current[1]


@pytest.mark.parametrize("game,size,g,cap,options", [
    ("6/49", 10, 4, 15, {"lr_scheme_code": 49}),
    ("6/49", 16, 4, 0, {}),
    ("6/49", 16, 4, 152, {}),
    ("6/49", 16, 4, 64, {"method_override": "greedy"}),
    ("5/40", 19, 4, 481, {}),
    ("5/40", 19, 4, 930, {}),
    ("joker", 26, 4, 50, {}),
    ("joker", 22, 4, 1, {}),
])
def test_unaffected_designs_retain_their_keys(game, size, g, cap, options):
    signature = wf._wheel_sig(size, game, g, None, cap, **options)
    assert {"polish1", "climb2", "higher2"}.isdisjoint(signature.split("|"))


@pytest.mark.parametrize("unavailable", [False, True])
def test_old_file_ignored_on_normal_and_fallback_paths(monkeypatch, unavailable):
    if unavailable:
        def fail(*args, **kwargs):
            raise RuntimeError("no decision available")
        monkeypatch.setattr(method_selector, "recommend_optimal_config", fail)
    history = pd.read_csv("_ISTORIC/loto_6_49.csv").tail(20).reset_index(drop=True)

    def read():
        return wf.run_honest_walk_forward(history, "6/49", 16, guarantee=4,
                                          max_variants=64, cache_only=True)[1]

    with monkeypatch.context() as legacy:
        legacy.setattr(wf, "_wheel_sig", lambda *a, **k: "hitcover|g4|c4|cap64|rt1|hp1|sa1")
        old = Path(read()["cache_file"])
        wf.pickle_store_path_atomic(old, dict(flat=[], n_predictions=0, n_test_draws=0))
        assert read()["from_cache"]
    new = read()
    assert new["cache_miss"] and not new["from_cache"]
    assert old.is_file() and old != Path(new["cache_file"])


def test_dynamic_lr_revision_isolated_from_fixed_lr(monkeypatch):
    def keys(dynamic):
        opts = dict(lr_scheme_code=49, dynamic_method=dynamic)
        return (wf._decision_sig("6/49", 10, guarantee=4, max_variants=15, **opts),
                _worker_key("6/49", 10, 4, 15, **opts))

    fixed, active = keys(False), keys(True)
    monkeypatch.setattr(dynamic_winner, "DYNAMIC_VERSION", "earlier-selector")
    previous = keys(True)
    assert fixed == keys(False)
    assert previous[0] != active[0] and previous[1] != active[1]
