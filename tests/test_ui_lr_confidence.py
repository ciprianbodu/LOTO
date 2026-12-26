"""The applied LR method, its confidence and use of a fallback are independent."""
import asyncio
import csv
import io

import pytest
from nicegui import Client, events, ui

import ui_lr_budget as budget
import ui_lr_rebench as bench
import ui_lr_walk_forward as wf


@pytest.mark.parametrize("fallback", [False, True])
def test_general_result_distinguishes_weak_selection_from_replacement(monkeypatch, fallback):
    import ui_results

    entry = {"scorer": "frequency", "low_confidence": True, "fallback": fallback}
    monkeypatch.setattr(ui_results, "_decision_entry", lambda *args: entry)
    key = "loto_6_49"
    text = " ".join(ui_results._decision_notes({key: {"method": "frequency", "pool_hint": 9}}, key, 9))
    assert ("metoda de rezervă" in text) is fallback
    assert ("Încredere scăzută" in text) is not fallback


@pytest.mark.parametrize("fallback,low", [(False, False), (False, True), (True, False), (True, True)])
def test_applied_method_and_history_keep_independent_flags(fallback, low):
    flags = {"fallback": fallback, "low_confidence": low}
    urn = {"name": "Urna principală", "game_key": "loto_6_49", "target": 4,
           "eligible_count": 49, "pool_size": 9, "method": "frequency", **flags,
           "decision": {"members": [{"method": "frequency", "weight": 1.0}], "target": 4,
                        "evaluated": 12, "folds": [10], **flags}}
    entry = {
        "game": "6/49", "source": "fixture.csv",
        "settings": dict(scheme=48, inverse=False, restricted=False, dynamic=True, lookback=100,
                         hit_target=4, joker_size=2, restricted_range=[5, 40]),
        "result": {"game": "6/49", "urns": [urn], "semantics": {"version": 1},
                   "scheme_code": 48, "history_hash": "sample", "history_rows": 120,
                   "max_consecutive_run": 2, "restricted_range": [5, 40]},
    }
    stamp = "2026-12-10T00:00:00+02:00"
    profile = bench._compact_profile(entry, stamp)
    saved, = profile["result"]["urns"]
    previous = bench._decision_summary(profile, stamp)
    historical, = previous["urns"]
    assert bench.lr_selection_flags(historical) == bench.lr_selection_flags(saved) == (fallback, low)
    applied = budget._bench_method({"method": "frequency", "source": "lr_rebench", **flags})

    async def render():
        client = Client(ui.page("/test-lr-selection-status"))
        try:
            with client, ui.column() as host:
                bench._urn_report(urn)
                bench._historical_decision(previous)
            texts = [node.text for node in host.descendants()
                     if isinstance(node, ui.label) and "frequency" in node.text]
            assert len(texts) == 2
            for line in [applied, *texts]:
                assert ("metodă de rezervă" in line) is fallback
                assert ("încredere scăzută" in line) is low
        finally:
            client.delete()

    asyncio.run(render())


def test_legacy_rebench_report_is_not_counted_as_a_known_substitution():
    old = {"method": "frequency", "source": "lr_rebench", "fallback": True}
    assert bench.lr_selection_flags(old) == (None, None)
    assert "raport vechi" in budget._bench_method(old)
    assert "metodă de rezervă" not in budget._bench_method(old)
    assert bench.lr_selection_flags({**old, "source": "training_frequency"}) == (True, None)
    legacy = wf.lr_validation_notes({"evaluated": 10, "fallback_draws": 8}, "fixed")
    assert "8 din 10" in legacy[0] and "nu separă" in legacy[0]
    assert not any("Încredere scăzută · 0" in text for text in legacy)


def test_roles_are_not_added_together_and_fixed_selection_is_explained():
    summary = {"evaluated": 7, "fallback_draws": 1, "low_confidence_draws": 7,
               "fallback_by_role": {"direct_selection": 1},
               "low_confidence_by_role": {"selected_method": 7, "joker_selection": 7}}
    fallback, low, explanation = wf.lr_validation_notes(summary, "fixed")
    assert "Metodă de rezervă · 1 din 7" in fallback and "Pool direct exclus 1" in fallback
    assert "Încredere scăzută · 7 din 7" in low and "Urna 2 Joker 7" in low
    assert "o singură dată" in explanation
    assert wf.lr_validation_notes(summary, "daily") == [fallback, low]


def test_walk_forward_rows_and_csv_preserve_each_urn_and_unknowns(monkeypatch):
    exports = []
    monkeypatch.setattr(ui, "download", lambda blob, *_: exports.append(blob))
    rows = [
        {"date": "2026-03-05", "selected_method": {"method": "old", "fallback": True}},
        {"date": "2026-03-08",
         "selected_method": {"method": "frequency", "fallback": False, "low_confidence": True},
         "joker_selection": {"method": "bonus", "fallback": True, "low_confidence": False},
         "direct_selection": {"method": "reference", "fallback": False, "low_confidence": False},
         "direct_joker_selection": {"method": "both", "fallback": True, "low_confidence": True}},
    ]

    async def render():
        client = Client(ui.page("/test-lr-roles-csv"))
        try:
            with client, ui.column() as host:
                wf._draw_table(rows, inverse=True, joker=True)
                table = next(x for x in host.descendants() if isinstance(x, ui.table))
                current, old = table.rows
                assert current["selected_method"] == "frequency · încredere scăzută"
                assert current["joker_selection"] == "bonus · metodă de rezervă"
                assert current["direct_selection"] == "reference"
                assert current["direct_joker_selection"] == "both · metodă de rezervă · încredere scăzută"
                assert "raport vechi" in old["selected_method"]
                button = next(x for x in host.descendants() if isinstance(x, ui.button) and x.text == "Descarcă CSV")
                listener = next(item for item in button._event_listeners.values() if item.type == "click")
                events.handle_event(listener.handler, events.ClickEventArguments(sender=button, client=client))
        finally:
            client.delete()

    asyncio.run(render())
    current, old = csv.DictReader(io.StringIO(exports[0].decode("utf-8-sig")))
    assert current["Metoda"] == "frequency"
    assert current["Metodă de rezervă · Urna principală"] == "Nu"
    assert current["Încredere scăzută · Urna principală"] == "Da"
    assert current["Metodă de rezervă · Urna 2 Joker"] == "Da"
    assert current["Încredere scăzută · Urna 2 Joker"] == "Nu"
    assert old["Metodă de rezervă · Urna principală"] == old["Încredere scăzută · Urna principală"] == ""
