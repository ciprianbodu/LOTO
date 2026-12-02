"""Verifica istoricele din _ISTORIC inainte de commit-ul automat al lansatorului.

`scripts/launcher_git.ps1 -Mode PushHistory` trimite aici CSV-urile care au
trecut de verificarea git (numai randuri adaugate). Fiecare trebuie sa fie
istoricul unui joc din registrul loteriilor, cu antetul geometriei lui, date
ZZ-LL-AAAA in ordine nedescrescatoare si cel mult cu o zi dupa azi, extrageri
valide dupa `valid_draw_matrix`, inclusiv a doua urna si bila a sasea la 5/40.
Modul --official-appends verifica zilele modificate in copia care va fi comisa
fata de rezultatele lunare loto.ro. Verificarea structurala simpla ramane offline.
Istoricele versionate trec toate; un fisier respins ramane local, necomis.

Iesire: cate o linie pe stdout pentru fiecare argument, in aceeasi ordine,
`ok` sau motivul refuzului, numai ASCII. Cod 0 cand verificarea a rulat; orice
alt cod inseamna ca nu a rulat, iar lansatorul nu comite nimic.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import datetime as dt
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

from loto_enterprise.core.draw_validation import valid_draw_matrix
from loto_enterprise.core.lotteries import GAMES


def _shown(cells: list[str]) -> str:
    text = ",".join(cells)
    return text if len(text) <= 60 else text[:57] + "..."


def check_history(
    path: str, root: Path | None = None, today: dt.date | None = None
) -> str | None:
    """Motivul refuzului sau None. `path` e relativ la radacina, ca in git."""
    # O zi de toleranta, ca update_externe.validate_draw (ceasul statiei).
    latest = (today or dt.date.today()) + dt.timedelta(days=1)
    lottery = next((lot for lot in GAMES if lot.csv == path), None)
    if lottery is None:
        return "nu e istoricul unui joc din registrul loteriilor"
    geo = lottery.geo
    main = [f"n{i}" for i in range(1, geo.draw_n + 1)]
    second = list(geo.second.columns) if geo.second else []
    header = ["date", *main, *second]
    try:
        text = ((root or Path.cwd()) / path).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return "nu e text UTF-8"
    except OSError as exc:
        return f"nu se poate citi: {exc.strerror or type(exc).__name__}"
    reader = csv.reader(io.StringIO(text, newline=""))
    rows: list[list[str]] = []
    lines: list[int] = []
    previous: dt.date | None = None
    try:
        first = next(reader, None)
        if first != header:
            got = _shown(first) if first else "lipsa"
            return f"antet {got}, astept {','.join(header)}"
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                return (
                    f"randul {reader.line_num}: astept {len(header)} valori separate "
                    f"prin virgula, am gasit {len(row)}: {_shown(row)}"
                )
            try:
                day = dt.datetime.strptime(row[0], "%d-%m-%Y").date()
            except ValueError:
                return f"randul {reader.line_num}: data nu e ZZ-LL-AAAA: {_shown(row)}"
            # strptime accepta si "4-10-2026"; actualizatoarele compara data scrisa.
            if row[0] != day.strftime("%d-%m-%Y"):
                return f"randul {reader.line_num}: data nu e ZZ-LL-AAAA: {_shown(row)}"
            # Un an gresit tastat de mana (27-09-2062) devenea ultima extragere:
            # update_csv raporta apoi "la zi" pe toate statiile, pentru totdeauna.
            if day > latest:
                return f"randul {reader.line_num}: data e in viitor: {_shown(row)}"
            if previous is not None and day < previous:
                return (
                    f"randul {reader.line_num}: data e inaintea randului "
                    f"{lines[-1]} ({rows[-1][0]}): {_shown(row)}"
                )
            previous = day
            rows.append(row)
            lines.append(reader.line_num)
    except csv.Error as exc:
        return f"CSV ilizibil la randul {reader.line_num}: {exc}"
    if not rows:
        return "CSV fara extrageri"
    df = pd.DataFrame(rows, columns=header)
    drawn, valid = valid_draw_matrix(df, main, draw_n=geo.draw_n, max_num=geo.max_n)
    if geo.second:
        _, valid_second = valid_draw_matrix(
            df, second, draw_n=geo.second.draw_n, max_num=geo.second.max_n
        )
        valid &= valid_second
    if not valid.all():
        bad = int(valid.argmin())
        return (
            f"randul {lines[bad]}: numere invalide pentru {geo.name}: "
            f"{_shown(rows[bad])}"
        )
    # Actualizatoarele citesc numerele cu int(): "1.0" sau "1e0" trec de
    # valid_draw_matrix, dar ar opri update_externe/update_csv pe toate statiile.
    seen = {}
    for row, line in zip(rows, lines):
        try:
            values = tuple(map(int, row[1:]))
            split = 5 if lottery.game_id == "5/40" else geo.draw_n
            key = (row[0], tuple(sorted(values[:split])), tuple(sorted(values[split:])))
            if key in seen:
                return f"randul {line} repeta numerele randului {seen[key]} din aceeasi zi"
            seen[key] = line
        except ValueError:
            return f"randul {line}: numere invalide pentru {geo.name}: {_shown(row)}"
    return None


def _draw_days(text: str) -> dict[str, list[tuple[int, ...]]]:
    days = defaultdict(list)
    rows = csv.reader(io.StringIO(text))
    next(rows, None)  # structural validation already checked the candidate header
    for row in rows:
        if row:
            days[row[0]].append(tuple(map(int, row[1:])))
    return days


def _check_official_appends(path: str, root: Path, git: str) -> str | None:
    game = next(lot for lot in GAMES if lot.csv == path)
    if not game.is_romanian:
        return None
    from loto_enterprise.core import official_prizes as official

    try:
        baseline = subprocess.run(
            [git, "show", f"HEAD:{path}"], capture_output=True, check=True, timeout=15,
        ).stdout.decode("utf-8")
        previous = _draw_days(baseline)
        proposed = _draw_days((root / path).read_text(encoding="utf-8"))
        changed = sorted(day for day in proposed if previous.get(day) != proposed[day])
        months = defaultdict(list)
        for day in changed:
            date = dt.datetime.strptime(day, "%d-%m-%Y").date()
            months[date.year, date.month].append((day, date.isoformat()))
        name = Path(path).stem
        for (year, month), days in months.items():
            html = official._fetch_month_html(name, year, month)
            draws = official.parse_month_numbers_html(name, html, year, month)
            published = defaultdict(list)
            for draw in draws:
                numbers = draw.numbers if draw.joker is None else (*draw.numbers, draw.joker)
                if numbers not in published[draw.draw_date]:
                    published[draw.draw_date].append(numbers)
            for day, iso in days:
                if proposed[day] != published[iso]:
                    return f"loto.ro nu confirma numerele si ordinea extragerilor din {day}"
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as exc:
        return f"verificarea pe loto.ro a esuat: {exc}"
    return None


def main(argv: list[str]) -> int:
    git = None
    root = None
    if argv[:1] == ["--official-appends"]:
        if len(argv) < 4:
            return 2
        git, root = argv[1], Path(argv[2])
        argv = argv[3:]
    for path in argv:
        reason = check_history(path, root)
        if reason is None and git is not None:
            reason = _check_official_appends(path, root, git)
        reason = reason or "ok"
        # Citit de PowerShell cu pagina de cod a consolei: o linie, numai ASCII.
        reason = " ".join(reason.split())
        print(reason.encode("ascii", "backslashreplace").decode("ascii"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
