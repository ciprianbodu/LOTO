"""Independent checks for the fixed-size chronological pattern model."""
from itertools import combinations
from math import prod

import numpy as np
import pytest

from loto_enterprise.benchmark.chronological_validation import add_patterns
from loto_enterprise.benchmark.pattern_probabilities import evaluate_patterns, set_distribution


@pytest.mark.parametrize("size", [1, 2, 4, 6])
def test_exact_fixed_size_marginals_match_enumeration(size):
    weights = np.array([[0.5, 1, 3, 0.1, 2, 2.3], [1] * 6])
    probabilities, total = set_distribution(weights, size)
    for i, row in enumerate(weights):
        mass = {s: prod(row[k] for k in s) for s in combinations(range(len(row)), size)}
        assert total[i] == pytest.approx(sum(mass.values()))
        assert probabilities[i] == pytest.approx([
            sum(v for s, v in mass.items() if k in s) / sum(mass.values()) for k in range(len(row))
        ])
        assert probabilities[i].sum() == pytest.approx(size)


def test_same_day_is_blind_to_both_draws_and_to_the_future():
    data = np.array([[1, 3], [2, 4], [3, 4], [2, 3], [1, 4], [1, 2]])
    bounds = [0, 1, 2, 2, 4, 5]
    report, original = evaluate_patterns(data, bounds, 4, 2, streams=14)
    data[2:] = [1, 2]
    _, changed = evaluate_patterns(data, bounds, 4, 2, streams=14)
    np.testing.assert_array_equal(original[0], original[1])
    np.testing.assert_array_equal(original[:2], changed[:2])
    assert not np.allclose(original[2], changed[2])
    assert original.sum(axis=1) == pytest.approx([2] * 4)
    assert report["n"] == 4 and report["log_threshold"] == pytest.approx(np.log(280))
    assert report["component_log_ratios"]["uniform"] == pytest.approx(0.0, abs=1e-12)
    assert report["uniform_brier"] == pytest.approx(0.25)


def test_clear_synthetic_signal_and_stable_first_day():
    data = np.tile([[1], [2]], (200, 1))
    report, predictions = evaluate_patterns(data, np.arange(len(data)), 20, 200, streams=14)
    assert report["signal"] and report["brier"] < report["uniform_brier"]
    assert predictions.min() > 0 and predictions.max() < 1
    assert np.allclose(predictions.sum(axis=1), 1.0)
    assert np.argmax(report["probabilities"]) == 0


@pytest.mark.parametrize("data,bounds,start", [
    ([[1], [2], [3]], [0, 1, 1], 2),
    ([[1], [0], [3]], [0, 1, 2], 1),
    ([[1], [4], [3]], [0, 1, 2], 1),
    ([[1, 1], [2, 3]], [0, 1], 1),
    ([[1], [2], [3]], [0, 2, 2], 1),
])
def test_invalid_or_partial_day_rejected(data, bounds, start):
    with pytest.raises(ValueError):
        evaluate_patterns(data, bounds, 3, start, streams=14)


def test_pattern_report_must_match_stream_and_content_and_cannot_change_selection():
    report = {"best_policy": "frequency", "end": "2026-01-01", "sha256": "abc"}
    study = dict(key="joker_urna1", end=report["end"], sha256="abc")
    for invalid in [dict(study, sha256="xyz"), dict(study, key="joker_urna2"), dict(study, end="2025-12-01")]:
        with pytest.raises(ValueError):
            add_patterns(report, "joker_urna1", invalid)
    add_patterns(report, "joker_urna1", study)
    assert report["best_policy"] == "frequency" and report["patterns"] == study


@pytest.mark.parametrize("picks", [1, 5])
def test_experimental_ranking_discloses_weak_evidence(monkeypatch, picks):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import ui_nested_wfv

    labels = []

    def label(text):
        labels.append(text)
        return SimpleNamespace(classes=lambda _: None)

    def expansion(*args, **kwargs):
        assert kwargs["value"] is False
        return SimpleNamespace(classes=lambda _: nullcontext())

    monkeypatch.setattr(ui_nested_wfv, "ui", SimpleNamespace(label=label, expansion=expansion))
    study = dict(signal=False, n=20, streams=14, start="2025-01-03", end="2025-03-16",
                 probabilities=[0.1] * 8 + [0.2], fair=1 / 9, brier=0.1, uniform_brier=0.09)
    ui_nested_wfv._pattern_summary(study, picks)
    assert any("fără avantaj" in line for line in labels)
    assert any(line.startswith("9 (20.00%)") and line.count("%") == picks for line in labels)
    assert any("nu justifică" in line for line in labels)
