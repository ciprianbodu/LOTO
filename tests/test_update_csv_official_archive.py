"""Verifică în izolare completarea arhivei recente cu rezultatele oficiale."""
from datetime import date

import pytest

import update_csv as updater
from loto_enterprise.core import official_prizes


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 11, 25)


def run_update(tmp_path, monkeypatch, game, stored, official):
    from testdata.official_draw_pages import draw_block, month_page

    config = updater.GAME_CONFIGS[game]
    tail = "joker" if config["has_joker"] else "n6"
    target = tmp_path / config["csv_name"]
    target.write_text("\n".join((f"date,n1,n2,n3,n4,n5,{tail}", *stored, "")), encoding="utf-8")
    before = target.read_bytes()
    monkeypatch.setattr(updater, "date", FixedDate)
    monkeypatch.setattr(updater, "GAME_CONFIGS", {game: config})
    monkeypatch.setattr(updater, "_find_istoric_dir", lambda: tmp_path)

    def fetch(key, year, month, *, timeout):
        assert key == game and timeout == updater.TIMEOUT_S
        if month == 11 and isinstance(official, str):
            return official
        rows = official if not isinstance(official, str) else []
        body = "".join(draw_block(game, date.fromisoformat(day), numbers, joker)
                       for day, numbers, joker in rows if day.startswith(f"{year}-{month:02d}-"))
        return month_page(game, year, month, body)

    monkeypatch.setattr(official_prizes, "_fetch_month_html", fetch)
    return updater.update_all(), target, before


@pytest.mark.parametrize("stored_latest", [False, True])
def test_joker_official_archive_adds_or_confirms_latest_with_joker_ball(tmp_path, monkeypatch, capsys, stored_latest):
    final_row = "22-11-2026,14,15,29,18,25,20"
    stored = ["19-11-2026,44,7,18,15,16,06"]
    if stored_latest:
        stored.append(final_row)
    official = [
        ("2026-11-19", (44, 7, 18, 15, 16), 6),
        ("2026-11-22", (14, 15, 29, 18, 25), 20),
    ]
    count, target, before = run_update(
        tmp_path, monkeypatch, "joker", stored, official,
    )
    assert count == (0 if stored_latest else 1)
    assert target.read_text(encoding="utf-8").splitlines()[1:] == [
        "19-11-2026,44,7,18,15,16,06", final_row,
    ]
    if stored_latest:
        assert target.read_bytes() == before
    status = capsys.readouterr().out
    assert "site=22-11-2026" in status
    assert "NEACTUALIZATE" not in status


def test_joker_official_archive_refuses_conflicting_joker_ball_in_overlap(tmp_path, monkeypatch, capsys):
    official = [
        ("2026-11-19", (44, 7, 18, 15, 16), 7),
        ("2026-11-22", (14, 15, 29, 18, 25), 20),
    ]
    count, target, before = run_update(
        tmp_path, monkeypatch, "joker", ["19-11-2026,44,7,18,15,16,6"],
        official,
    )
    assert count == 0 and target.read_bytes() == before
    status = capsys.readouterr().out
    assert "diferă" in status and "+ 6" in status and "+ 7" in status


@pytest.mark.parametrize("game", ["loto_5_40", "loto_6_49", "joker"])
def test_official_outage_preserves_each_history(tmp_path, monkeypatch, capsys, game):
    count, target, before = run_update(
        tmp_path, monkeypatch, game, ["19-11-2026,1,2,3,4,5,6"], "<html>offline</html>",
    )
    assert count == 0 and target.read_bytes() == before
    assert "NEACTUALIZATE" in capsys.readouterr().out


@pytest.mark.parametrize(("stored_latest", "count_expected"), [
    ("22-11-2026,12,37,20,9,21,06", 1),
    ("22-11-2026,6,12,9,20,21,37", 0),
])
def test_540_official_tail_checks_sixth_ball_without_reordering_first_five(
    tmp_path, monkeypatch, capsys, stored_latest, count_expected,
):
    official = [
        ("2026-11-19", (37, 9, 19, 20, 33, 17), None),
        ("2026-11-22", (37, 12, 9, 20, 21, 6), None),
        ("2026-11-23", (1, 2, 3, 4, 5, 6), None),
    ]
    stored = ["19-11-2026,9,37,19,20,33,17", stored_latest]
    count, target, before = run_update(tmp_path, monkeypatch, "loto_5_40", stored, official)
    status = capsys.readouterr().out
    assert count == count_expected
    if count_expected:
        assert target.read_text(encoding="utf-8").splitlines()[1:] == [*stored, "23-11-2026,1,2,3,4,5,6"]
        assert "NEACTUALIZATE" not in status
    else:
        assert target.read_bytes() == before
        assert "extragerile din 22-11-2026 diferă" in status



def _draw_block(heading, day, main, joker=None, *, supplementary=False):
    marker = "EXTRAGERI SPECIALE " if supplementary else ""
    balls = "".join(f'<img src="/images/bile/{number}.png">' for number in main)
    if joker is not None:
        balls += f'<img src="/images/bile/joker/{joker}.png">'
    labels = (
        ("I (5/5+J)", "II (5/5)", "III (4/5+J)", "IV (4/5)",
         "V (3/5+J)", "VI (3/5)", "VII (2/5+J)", "VIII (1/5+J)")
        if joker is not None else ("I (5/5)", "II (5/6)", "III (4/6)")
    )
    categories = "".join(
        f"<tr><td>{label}</td><td>1</td><td>10,00</td><td></td></tr>"
        for label in labels
    )
    return (
        '<div class="rezultate-extrageri-content">'
        f'<div class="button-open-details">Detalii câștiguri {marker}la {heading} din {day}</div>'
        f'<div class="numere-extrase">{balls}</div>'
        f'<table class="results-table">{categories}</table></div>'
    )


@pytest.mark.parametrize("game", ["loto_5_40", "joker"])
@pytest.mark.parametrize("stored_kind", ["none", "main", "supplement", "both"])
def test_official_archive_saves_main_before_supplement(tmp_path, monkeypatch, game, stored_kind):
    heading = "joker" if game == "joker" else "5/40"
    previous, main, supplement = (1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (13, 15, 17, 19, 21, 23)
    if game == "joker":
        previous, main, supplement = previous[:5], main[:5], supplement[:5]
        jokers = (5, 17, 17)
    else:
        jokers = (None, None, None)
        # The last ball determines category I. These are two different official draws.
        supplement = (*main[:4], main[5], main[4])

    def csv_row(day, values, joker):
        return ",".join(map(str, (day, *values, *((joker,) if joker is not None else ()))))

    prior_row = csv_row("19-11-2026", previous, jokers[0])
    main_row = csv_row("22-11-2026", main, jokers[1])
    supplement_row = csv_row("22-11-2026", supplement, jokers[2])
    stored = [prior_row]
    if stored_kind in ("main", "both"):
        stored.append(main_row)
    if stored_kind in ("supplement", "both"):
        stored.append(supplement_row)
    html = (
        '<select name="select-year"><option value="2026" selected>2026</option></select>'
        '<select name="select-month"><option value="11" selected>Noiembrie</option></select>'
        + _draw_block(heading, "22.11.2026", supplement, jokers[2], supplementary=True)
        + _draw_block(heading, "22.11.2026", main, jokers[1])
        + _draw_block(heading, "19.11.2026", previous, jokers[0])
    )

    count, target, _ = run_update(tmp_path, monkeypatch, game, stored, html)

    assert count == 3 - len(stored)
    assert target.read_text("utf-8").splitlines()[1:] == [prior_row, main_row, supplement_row]
    current = target.read_bytes()
    assert updater.update_all() == 0
    assert target.read_bytes() == current


def test_unlabelled_double_draw_keeps_existing_order_when_completing_the_date(tmp_path, monkeypatch):
    prior, first, second = (1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (2, 4, 6, 8, 12, 10)
    saved = ["19-11-2026,1,3,5,7,9,11", "22-11-2026,2,4,6,8,12,10"]
    html = ('<select name="select-year"><option value="2026" selected>2026</option></select>'
            '<select name="select-month"><option value="11" selected>Noiembrie</option></select>'
            + _draw_block("5/40", "22.11.2026", first)
            + _draw_block("5/40", "22.11.2026", second)
            + _draw_block("5/40", "19.11.2026", prior))
    count, target, _ = run_update(tmp_path, monkeypatch, "loto_5_40", saved, html)
    assert count == 1
    assert target.read_text("utf-8").splitlines()[1:] == [*saved, "22-11-2026,2,4,6,8,10,12"]


def test_concurrent_supplement_is_recognized_and_only_the_new_day_is_reordered(tmp_path):
    target = tmp_path / "loto_5_40.csv"
    rows = ["19-11-2026,2,4,6,8,12,10", "19-11-2026,2,4,6,8,10,12"]
    target.write_text("\n".join(("date,n1,n2,n3,n4,n5,n6", *rows, "22-11-2026,2,4,6,8,12,10", "")))
    def pair(day):
        return [{"date": day, "main": nums, "supplementary": supp}
                for supp, nums in [(True, (2, 4, 6, 8, 12, 10)), (False, (2, 4, 6, 8, 10, 12))]]
    current = pair(date(2026, 11, 22))
    args = dict(expected=[row.split(",") for row in rows], source_rows=[*pair(date(2026, 11, 19)), *current])
    assert updater._append_rows_atomic(target, current, False, 6, **args) == 1
    assert target.read_text().splitlines()[1:] == [*rows, "22-11-2026,2,4,6,8,10,12", "22-11-2026,2,4,6,8,12,10"]
    snapshot = target.read_bytes()
    assert updater._append_rows_atomic(target, current, False, 6, **args) == 0
    assert target.read_bytes() == snapshot


@pytest.mark.parametrize("page_kind", ["previous", "empty", "mixed", "truncated"])
@pytest.mark.parametrize("published,header_bonus", [
    (date(2026, 11, 29), 6), (date(2026, 11, 29), 7), (date(2026, 12, 1), 6),
])
def test_latest_official_header_must_agree_with_the_monthly_archive(monkeypatch, page_kind, published, header_bonus):
    from testdata.official_draw_pages import archived_numbers, draw_block, latest_panel, month_page

    game = "joker"
    latest = date(2026, 11, 29)
    previous = archived_numbers(game, 2026, 11, "2026-11-29 1 2 3 4 5 + 6")
    numbers = (1, 2, 3, 4, 5)
    body = latest_panel(game, published, numbers, header_bonus)
    if page_kind != "empty":
        body += draw_block(game, latest, numbers, 6)
    if page_kind == "mixed":
        body += draw_block(game, date(2026, 12, 1), numbers, 6)
    current = month_page(game, 2026, 12, body)
    if page_kind == "truncated":
        current = current.removesuffix("</html>")
    calls = []

    def official_only(key, year, month, *, timeout):
        assert (key, year) == (game, 2026)
        calls.append(month)
        return {11: previous, 12: current}[month]

    monkeypatch.setattr(official_prizes, "_fetch_month_html", official_only)
    if page_kind in {"previous", "empty"} and published == latest and header_bonus == 6:
        draws, cutoff = updater._official_draws(game, date(2026, 11, 1), date(2026, 12, 2))
        assert cutoff == (latest if page_kind == "previous" else None)
        assert [(d["date"], d["joker"]) for d in draws] == [(latest, 6)]
    else:
        with pytest.raises(ValueError):
            updater._official_draws(game, date(2026, 11, 1), date(2026, 12, 2))
    assert calls == [11, 12]
