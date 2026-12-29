"""Mesajele afișate de lansatoare când lipsește directorul de istoric."""

import pytest

import update_csv as updater


def test_missing_history_warns_for_all_games_without_fetching(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(updater, "__file__", str(tmp_path / "update_csv.py"))

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("Lipsa istoricului trebuie semnalată înainte de accesul la loto.ro.")

    monkeypatch.setattr(updater, "_official_draws", unexpected_fetch)
    assert updater.update_all() == 0

    # START_8000 afișează doar liniile care conțin marcajul.
    warnings = [line for line in capsys.readouterr().out.splitlines() if "NEACTUALIZATE" in line]
    assert len(warnings) == 1
    assert "_ISTORIC" in warnings[0]
    for game in updater.GAME_CONFIGS.values():
        assert game["display_name"] in warnings[0]
    assert not list(tmp_path.iterdir())
