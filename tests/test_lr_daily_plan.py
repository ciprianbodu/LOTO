"""Reusing the budget layout must leave each paid day independently reproducible."""

from copy import deepcopy
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from covering import lr_budget, lr_portfolio, lr_schemes
from covering.lr_catalog_cache import refresh_catalog
from loto_enterprise.core import lr_budget_forecast as forecast, lr_walk_forward as wf


def _run(game, amount, *, progress=None):
    lot = wf.require_lottery(game, "RO")
    rng = np.random.default_rng(706)
    history = pd.DataFrame(
        [rng.choice(lot.max_n, lot.draw_n, replace=False) + 1 for _ in range(30)],
        columns=[f"n{i + 1}" for i in range(lot.draw_n)],
    )
    history["date"] = pd.date_range("2025-01-01", periods=len(history)).strftime("%d-%m-%Y")
    if lot.geo.second:
        history["joker"] = rng.integers(1, lot.geo.second.max_n + 1, len(history))
    plan, = lr_budget.recommend_games(amount, lr_budget.FOUR_PLUS, game, single_scheme=True)
    return wf.validate_lr_walk_forward(
        game, history, budget_lei=amount, objective=lr_budget.FOUR_PLUS,
        scheme=wf.budget_plan_scheme(plan).code, budget_mode=plan["budget_mode"],
        inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4,
        joker_size=5, depth=10, replay_policy="daily", progress_cb=progress,
    )


@pytest.mark.parametrize("game,amount", [("5/40", 100), ("joker", 500)])
def test_daily_plan_matches_regenerating_every_day(monkeypatch, game, amount):
    original = forecast.recommend_playable_games

    def regenerate(*args, **kwargs):
        kwargs.pop("_replay_plan", None)
        return original(*args, **kwargs)

    with monkeypatch.context() as baseline:
        baseline.setattr(forecast, "recommend_playable_games", regenerate)
        expected = _run(game, amount)

    def unexpected(*args, **kwargs):
        pytest.fail("The daily forecast should reuse the validated template")

    monkeypatch.setattr(forecast, "recommend_games", unexpected)
    templates = []

    def inspect(*args, **kwargs):
        source = kwargs["_replay_plan"]
        before = deepcopy(source)
        result = original(*args, **kwargs)
        assert source == before
        templates.append(source)
        return result

    monkeypatch.setattr(forecast, "recommend_playable_games", inspect)
    actual = _run(game, amount)
    assert actual == expected
    assert actual["summary"]["evaluated"] == len(templates) == 3
    assert all(plan is templates[0] for plan in templates)
    first, second, _ = actual["draws"]
    first["tickets"][0][0]["numbers"].clear()
    assert second == expected["draws"][1] and templates[0]["tickets"][0][0]["numbers"]


@pytest.mark.parametrize("change", ["catalog", "tariff", "replaced_then_restored"])
def test_daily_run_rejects_mixed_catalog_or_prices(tmp_path, monkeypatch, change):
    directory = tmp_path / "lr"
    shutil.copytree(lr_schemes.LR_DIR, directory)
    monkeypatch.setattr(lr_schemes, "LR_DIR", directory)

    def replace(done, total):
        if done != 1:
            return
        if change == "tariff":
            monkeypatch.setattr(lr_portfolio, "FEE_BANI", lr_portfolio.FEE_BANI + 1)
            return
        path = directory / "LR_540_cod16.txt"
        stamp, data = path.stat(), path.read_bytes()
        rows = data.splitlines(keepends=True)
        i = next(i for i, row in enumerate(rows) if row[:1].isdigit())
        rows[i], rows[i + 1] = rows[i + 1], rows[i]
        assert b"".join(rows) != data
        path.write_bytes(b"".join(rows))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        if change == "replaced_then_restored":
            refresh_catalog(directory)
            path.write_bytes(data)
            refresh_catalog(directory)

    with pytest.raises(ValueError, match="Catalogul LR sau tarifele"):
        _run("5/40", 100, progress=replace)
