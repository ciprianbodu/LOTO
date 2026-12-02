"""Small offline copies of the loto.ro monthly archive markup for importer tests."""

from datetime import date
import re
from urllib.parse import urlparse

from loto_enterprise.core import official_prizes

_HEADINGS = {"loto_6_49": "6/49", "joker": "joker", "loto_5_40": "5/40"}


def month_page(game, year, month, body=""):
    return (
        f'<html><title>{_HEADINGS[game]}</title><form class="cautare-rezultate">'
        f'<select name="select-year"><option value="{year}" selected>{year}</option></select>'
        f'<select name="select-month"><option value="{month}" selected>{month}</option></select>'
        '</form><img class="img-joc">'
        + body + '</html>'
    )


def draw_block(game, draw_date, numbers, bonus=None, *, supplementary=False):
    heading = "extrageri speciale " if supplementary else ""
    balls = "".join(f'<img src="/images/bile/{number}.png">' for number in numbers)
    if bonus is not None:
        balls += f'<img src="/images/bile/joker/{bonus}.png">'
    return (
        '<div class="rezultate-extrageri-content"><div class="button-open-details">'
        f'Detalii câștiguri {heading}la {_HEADINGS[game]} din {draw_date:%d.%m.%Y}</div>'
        f'<div class="numere-extrase">{balls}</div></div>'
    )


def latest_panel(game, day, main, bonus=None):
    path = urlparse(official_prizes.ARCHIVE_URLS[game]).path
    balls = "".join(f'<img src="/images/bile/{n}.png">' for n in main)
    if bonus is not None:
        balls += f'<img src="/images/bile/joker/{bonus}.png">'
    return (
        f"""<div class="col-rezultate" onclick="location.href='{path}'">"""
        f'<p class="info-data">Extrageri {day:%d-%m-%Y}</p><div class="first-row">{balls}</div></div>'
    )


def archived_numbers(game, year, month, rows):
    """Expand compact YYYY-MM-DD fixture rows into per-game official image blocks."""
    parts = re.split(r"(\d{4}-\d{2}-\d{2})", rows)
    body = []
    latest = None
    for iso, values in zip(parts[1::2], parts[2::2]):
        day = date.fromisoformat(iso)
        main, _, bonus = values.partition("+")
        numbers = main.split()
        joker = bonus.strip() or None
        if not latest or day > latest[0]:
            latest = day, numbers, joker
        if (day.year, day.month) == (year, month):
            body.append(draw_block(game, day, numbers, joker))
    if latest:
        body.append(latest_panel(game, *latest))
    return month_page(game, year, month, "".join(body))


def use_archive(monkeypatch, pages, today=date(2026, 10, 29)):
    import update_csv

    class FixedDate(date):
        @classmethod
        def today(cls):
            return today

    calls = []

    def fetch(game, year, month, *, timeout):
        calls.append((game, year, month))
        return archived_numbers(game, year, month, pages[game])

    monkeypatch.setattr(update_csv, "date", FixedDate)
    monkeypatch.setattr(official_prizes, "_fetch_month_html", fetch)
    return calls
