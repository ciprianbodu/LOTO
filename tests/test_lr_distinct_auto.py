"""A cross-budget candidate may use the day's rankings, never the outcome."""

from types import SimpleNamespace
import pytest
from loto_enterprise.core import lr_distinct_auto as app
from loto_enterprise.core.lr_fusion import combine
from loto_enterprise.core.lr_joint_selection import covered


def recipe(code):
    return dict(code=code, fit=[["consensus", "pairs", 0, "diverse"]])


def ranks(n):
    seq = [*range(1, n + 1, 2), *range(2, n + 1, 2)]
    return dict(consensus=[seq[:] for _ in range(5)], recent_pairs=[seq[::-1] for _ in range(5)])


@pytest.mark.parametrize("game,code,n", [("6/49", 58, 49), ("5/40", 48, 40)])
def test_prior_day_only_and_repeated_draw(monkeypatch, game, code, n):
    monkeypatch.setattr(app, "WINDOW", 1)
    data = ranks(n)
    prior = [None] * 5

    def replay():
        return app.routes(game, data, [0, 1, 1, 3], recipe(code), prior)

    result = replay()
    assert result[0] is None
    assert result[1] == result[2] and result[1]["version"] == 5
    for series in data.values():
        for row in series[2:]:
            row.reverse()
    new = replay()
    assert new[:3] == result[:3] and new[-1] != result[-1]
    prior[2] = {"version": 2}
    with pytest.raises(ValueError):
        replay()


@pytest.mark.parametrize(
    "fit",
    [
        [],
        [["consensus", "base", False, "close"]],
        [["consensus", "base", -1, "close"]],
        [["consensus", "base", 20000, "close"]],
        [["consensus", "bad", 1, "close"]],
        [["bad", "pairs", 1, "close"]],
        [["consensus", "base", 1, "bad"]],
        [["consensus", "base", 1, "close"]] * 4,
    ],
)
def test_bad_projections(fit):
    with pytest.raises(ValueError):
        app.routes("5/40", ranks(40), [0, 1, 2, 3], dict(code=15, fit=fit), [None] * 5)


def test_base_is_not_changed_before_warmup():
    prior = [{"version": 2}] * 5
    assert app.routes("6/49", ranks(49), [0, 1, 2, 3], recipe(57), prior) == prior
    with pytest.raises(ValueError):
        app.routes("6/49", ranks(49), [0, 1, 3, 2], recipe(57), prior)


@pytest.mark.parametrize("game,width,version", [("6/49", 6, 2), ("5/40", 5, 3)])
def test_combined_transfer_preserves_both_unions(game, width, version):
    base = [tuple(range(i, i + width * 4, 4)) for i in range(1, 5)]
    a = dict(rule="diverse", anchor=list(range(11, 11 + width * 3, 3)))
    b = dict(rule="close", anchor=list(range(20, 20 + width * 3, 3)))
    prior = dict(version=2, **a) if version == 2 else dict(version=3, edits=[a])
    reference = combine(game, base, prior)
    spec = dict(version=5, prior=prior, edits=[b])
    changed = combine(game, base, spec)
    assert changed == app.apply_edits(game, reference, [b])
    for k in (4, 5):
        assert covered(game, changed, k) >= covered(game, reference, k)
    assert len(set(changed)) == len(base)
    with pytest.raises(ValueError):
        combine(game, base, dict(spec, prior=spec))
    with pytest.raises(ValueError):
        combine(game, base, dict(spec, edits=[]))


def test_missing_nomination_keeps_original(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "POLICY", tmp_path / "absent.json")
    plan = dict(
        game="5/40",
        walk_forward=dict(
            settings=dict(requested_lookback=100),
            auto_comparison=dict(joint_selection=dict(integral_floor=dict(start=2))),
        ),
    )
    assert app.challenge_distinct(plan, SimpleNamespace(extended_input=([], []))) is plan


def test_other_budgets_and_future_draws_do_not_double_count():
    assert app.additions([1, 4, 0], [5, 5, 5], [5, 4], 2) == {1}
    assert not app.additions([4, 1, 0], [3, 5, 5], [2, 1], 2)
