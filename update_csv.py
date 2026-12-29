"""Actualizează istoricele românești cu numerele extrase publicate pe loto.ro.

Fiecare joc se verifică separat, lună cu lună, până la data curentă. Rândurile
noi se adaugă atomic după confruntarea celor 60 de zile de suprapunere.
O eroare se raportează fără să întrerupă pornirea aplicației.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from history_write_lock import history_write_lock

# Consola Windows e cp1252 by default -> diacriticele (ă, î) arunca UnicodeEncodeError.
# Reconfiguram stdout/stderr pe UTF-8 cu fallback 'replace' ca sa nu mai crape.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_VERBOSE = "--verbose" in sys.argv

GAME_CONFIGS = {
    "loto_6_49": {
        "display_name": "Loto 6/49",
        "num_main": 6,
        "has_joker": False,
        "csv_name": "loto_6_49.csv",
        "max_num": 49,
    },
    "joker": {
        "display_name": "Joker",
        "num_main": 5,
        "has_joker": True,
        "csv_name": "joker.csv",
        "max_num": 45,
        "joker_max": 20,
    },
    "loto_5_40": {
        "display_name": "Loto 5/40",
        "num_main": 6,
        "has_joker": False,
        "csv_name": "loto_5_40.csv",
        "max_num": 40,
    },
}

TIMEOUT_S = 12  # secunde per request — nu blocăm pornirea dacă site-ul e lent
CHECK_DAYS = 60

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_istoric_dir() -> Path | None:
    root = Path(__file__).parent
    for name in ("_ISTORIC", "_istoric", "ISTORIC", "istoric"):
        p = root / name
        if p.is_dir():
            return p
    return None


def _csv_date_to_date(s: str) -> date | None:
    """Parsează 'dd-mm-yyyy' (formatul scris în CSV de noi)."""
    try:
        parts = s.strip().split("-")
        return date(int(parts[2]), int(parts[1]), int(parts[0]))
    except Exception:
        return None


def _last_date_in_csv(csv_path: Path) -> date | None:
    """Cea mai RECENTĂ dată din CSV (maxim peste toate rândurile), NU data
    ultimului rând citit — fișierele sunt de obicei ordonate crescător, dar
    nimic din acest script nu impune sau verifică invariantul. Cu "ultimul
    rând citit" ca proxy pentru "cea mai recentă", o corecție manuală, o
    îmbinare care reordonează liniile, sau o adăugare din altă parte care nu
    respectă ordinea ar face `update_all()` fie să reintroducă extrageri deja
    prezente ca duplicate (nedetectate — validarea nu verifică duplicate
    între rânduri), fie să sară tăcut extrageri noi reale. None dacă fișierul
    e gol/lipsă/fără niciun rând cu dată parsabilă."""
    if not csv_path.exists():
        return None
    max_date = None
    try:
        with open(csv_path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                d = _csv_date_to_date(row.get("date", ""))
                if d and (max_date is None or d > max_date):
                    max_date = d
    except Exception:
        return None
    return max_date


def _draw_key(row: list) -> tuple:
    """Identitatea unei extrageri: data, numerele principale ca mulțime, Joker.

    Ordinea numerelor nu contează: același rând scris în altă ordine (import
    vechi, sursă diferită) rămâne aceeași extragere, nu una nouă.
    """
    cells = [str(x).strip() for x in row]
    try:
        nums = tuple(sorted(int(x) for x in cells[1:]))
    except ValueError:
        return tuple(cells)
    return (cells[0], nums)


def _draw_key_with_joker(row: list, has_joker: bool, ordered_sixth=False) -> tuple:
    if not (has_joker or ordered_sixth) or len(row) < 2:
        return _draw_key(row)
    return (*_draw_key(row[:-1]), str(row[-1]).strip())


def _stored_rows(csv_path: Path) -> list[list[str]]:
    """Rândurile de date ale CSV-ului (fără antet și rânduri goale), în ordinea din fișier."""
    if not csv_path.exists():
        return []
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return [r for r in rows[1:] if r]


def _site_row(rec: dict, has_joker: bool) -> list:
    row = [rec["date"].strftime("%d-%m-%Y")] + list(rec["main"])
    if has_joker:
        row.append(rec["joker"])
    return [str(x) for x in row]


def _canonical_key(day: date, key: tuple) -> tuple:
    """Cheia cu data ZZ-LL-AAAA și Joker-ul ca număr: „4-10-2026” sau „09”
    scrise de mână sunt aceeași extragere ca „04-10-2026” / „9” de pe site."""
    rest = list(key[1:])
    if len(rest) == 2:
        try:
            rest[1] = str(int(rest[1]))
        except ValueError:
            pass
    return (f"{day:%d-%m-%Y}", *rest)


def _row_identity(row: list, has_joker: bool, ordered_sixth=False) -> tuple:
    """Identitatea unui rând (stocat sau de pe site), cu data și Joker-ul canonice."""
    key = _draw_key_with_joker(row, has_joker, ordered_sixth)
    day = _csv_date_to_date(str(row[0]).strip()) if row else None
    return _canonical_key(day, key) if day is not None else key


def _shown_key(key: tuple) -> str:
    """Extragerea din cheie, lizibilă: '1 2 3 4 5 6' sau '1 2 3 4 5 + 7'."""
    if len(key) > 1 and isinstance(key[1], tuple):
        nums = " ".join(str(n) for n in key[1])
        return f"{nums} + {key[2]}" if len(key) > 2 else nums
    return ",".join(str(x) for x in key)  # rând stocat necitibil


def _site_refusal(
    stored: list[list[str]],
    all_draws: list[dict],
    last: date | None,
    has_joker: bool,
    ordered_sixth: bool = False,
) -> str | None:
    """Motivul pentru care NU scriem nimic pentru joc, sau None.

    Toate cazurile lasă altfel istoricul greșit fără urmă: rândurile noi se
    adaugă numai după ultima dată stocată, deci o extragere sărită nu mai vine
    niciodată, iar PushHistory publică fișierul (numai rânduri adăugate)."""
    if not all_draws:
        return "pagina nu conține nicio extragere (structura site-ului s-a schimbat?)"
    # PushHistory cere ordine cronologică, iar controlul copiei de mai jos
    # compară cu ultimul rând fizic. Nu adăuga peste un istoric neordonat.
    days = [_csv_date_to_date(row[0]) for row in stored if row]
    days = [day for day in days if day is not None]
    if any(later < earlier for earlier, later in zip(days, days[1:])):
        return "CSV-ul nu este ordonat cronologic; verifică și corectează istoricul"
    # O pagina ramasa in urma CSV-ului nu poate confirma ca nu exista extrageri
    # noi, chiar daca datele mai vechi care se suprapun coincid.
    if last is not None and all_draws[-1]["date"] < last:
        return (
            f"pagina se oprește la {all_draws[-1]['date']:%d-%m-%Y}, înainte de "
            f"ultima extragere din CSV ({last:%d-%m-%Y}); nu pot verifica actualitatea"
        )
    # 3. Zilele comune site–CSV din ultimele CHECK_DAYS zile trebuie să coincidă.
    # În ziua ultimei extrageri stocate, site-ul poate avea în plus a doua
    # extragere a zilei; un rând stocat care nu mai e pe site (corectat pe site
    # sau local) ar intra altfel drept a doua extragere a aceleiași zile.
    if last is not None:
        start = max(last - timedelta(days=CHECK_DAYS), min(days))
        end = min(last, all_draws[-1]["date"])
        site_days: dict[date, set] = {}
        for d in all_draws:
            key = _draw_key_with_joker(_site_row(d, has_joker), has_joker, ordered_sixth)
            site_days.setdefault(d["date"], set()).add(_canonical_key(d["date"], key))
        stored_days: dict[date, set] = {}
        for row in stored:
            day = _csv_date_to_date(row[0])
            if day is not None:
                key = _draw_key_with_joker(row, has_joker, ordered_sixth)
                stored_days.setdefault(day, set()).add(_canonical_key(day, key))
        for day in sorted(set(site_days) | set(stored_days)):
            if not start <= day <= end:
                continue
            got, mine = site_days.get(day, set()), stored_days.get(day, set())
            same = (mine <= got) if day == last else (mine == got)
            if same:
                continue
            only_csv = "; ".join(map(_shown_key, sorted(mine - got, key=str))) or "-"
            only_site = "; ".join(map(_shown_key, sorted(got - mine, key=str))) or "-"
            return (
                f"extragerile din {day:%d-%m-%Y} diferă: CSV {only_csv}, site "
                f"{only_site}. Confruntă ziua în rearhivarea oficială"
            )
    return None


def _append_rows_atomic(
    csv_path: Path, new_rows: list, has_joker: bool, num_main: int, *, expected=None, source_rows=None
) -> int:
    with history_write_lock():
        return _merge_rows(csv_path, new_rows, has_joker, num_main, expected, source_rows)


def _merge_rows(csv_path, new_rows, has_joker, num_main, expected, source_rows):
    ordered_sixth = csv_path.name.casefold() == "loto_5_40.csv"
    """Citește CSV existent, adaugă rândurile noi, rescrie atomic (tmp + rename).
    Întoarce numărul de rânduri EFECTIV scrise (poate fi mai mic decât
    len(new_rows) dacă aceeași extragere — aceeași dată ȘI aceleași numere,
    în orice ordine — e deja în CSV; o a doua extragere în aceeași zi, cu
    numere diferite, se adaugă)."""
    # Citește rândurile existente
    existing: list[list[str]] = []
    header: list[str] | None = None
    if csv_path.exists():
        with open(csv_path, encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
        if rows:
            header = rows[0]
            existing = rows[1:]

    if expected is not None and [r for r in existing if r] != expected:
        # Accept independent additions, but do not append onto a concurrently corrected
        # prefix or disagree with the authoritative page on a date covered by both.
        identities = {_row_identity(r, has_joker, ordered_sixth) for r in existing if r}
        old = {_row_identity(r, has_joker, ordered_sixth) for r in expected}
        source = {_row_identity(_site_row(r, has_joker), has_joker, ordered_sixth) for r in source_rows}
        covered_days = {key[0] for key in source}
        if not old <= identities or any(k[0] in covered_days and k not in source for k in identities - old):
            raise OSError("Istoricul s-a modificat între timp și diferă de pagina verificată.")
    if header is None:
        header = ["date"] + [f"n{i + 1}" for i in range(num_main)]
        if has_joker:
            header.append("joker")

    # Plasă de siguranță INDEPENDENTĂ de `_last_date_in_csv`: nu re-adăugăm
    # o extragere deja stocată (dată + numere, în orice ordine). Zilele cu două
    # extrageri diferite rămân permise — istoricul le stochează deja, WF le
    # tratează separat.
    seen = {_row_identity(row, has_joker, ordered_sixth) for row in existing if row}
    to_add = []
    for rec in new_rows:
        row = _site_row(rec, has_joker)
        key = _row_identity(row, has_joker, ordered_sixth)
        if key not in seen:
            seen.add(key)
            to_add.append(row)
    if not to_add:
        return 0

    # Reorder a day only when this write completes a clearly labelled official pair.
    # Without both labels, the previous order remains the only available evidence.
    touched = {_csv_date_to_date(row[0]) for row in to_add}
    official_roles = {}
    for rec in source_rows or ():
        role = rec.get("supplementary")
        if rec["date"] in touched and isinstance(role, bool):
            identity = _row_identity(_site_row(rec, has_joker), has_joker, ordered_sixth)
            official_roles.setdefault(rec["date"], {})[identity] = role
    paired = {day: roles for day, roles in official_roles.items()
              if len(roles) == 2 and set(roles.values()) == {False, True}}
    merged = [row for row in existing if row] + to_add
    for row in merged:
        day = _csv_date_to_date(row[0])
        if day in paired and _row_identity(row, has_joker, ordered_sixth) not in paired[day]:
            del paired[day]

    def chronological_position(row):
        day = _csv_date_to_date(row[0])
        return day, paired[day][_row_identity(row, has_joker, ordered_sixth)] if day in paired else False

    merged.sort(key=chronological_position)
    # Scriere atomică: scrie în tmp, rename
    dir_ = csv_path.parent
    dir_.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(dir_), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(merged)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, csv_path)
        if os.name == "posix":
            directory_fd = os.open(dir_, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise
    return len(to_add)


def _official_draws(game_key: str, start: date, today: date) -> tuple[list[dict], date | None]:
    from loto_enterprise.core import official_prizes as official

    month = start.replace(day=1)
    current = today.replace(day=1)
    current_html = None
    if month.year < today.year - 1:
        current_html = official._fetch_month_html(game_key, today.year, today.month, timeout=TIMEOUT_S)
        years = official.archive_available_years(current_html)
        if not years:
            raise ValueError("loto.ro nu indică anii arhivei pentru acest joc")
        month = max(month, date(min(years), 1, 1))

    draws = []
    verified_until = None
    while month <= current:
        html = (current_html if month == current and current_html is not None
                else official._fetch_month_html(game_key, month.year, month.month, timeout=TIMEOUT_S))
        previous_results = False
        try:
            rows = official.parse_month_numbers_html(game_key, html, month.year, month.month)
        except official.PreviousMonthResults:
            if month != current:
                raise
            previous_results = True
            rows = []

        # A dated result in the current page header may already have appeared
        # while its month list is still empty or repeats old draws. Use the
        # header solely to check the latest draw actually read from its month.
        if month == current and not rows and (draws or previous_results):
            latest = official.latest_published_numbers(game_key, html)
            day = date.fromisoformat(latest.draw_date)
            matched = any(draw["date"] == day and tuple(draw["main"]) == latest.numbers
                          and draw["joker"] == latest.joker for draw in draws)
            if not matched or day != max(draw["date"] for draw in draws):
                raise ValueError("ultimul rezultat din antetul loto.ro nu se confirmă în arhiva lunară")
            if previous_results:
                previous_month = current - timedelta(days=1)
                if (day.year, day.month) != (previous_month.year, previous_month.month):
                    raise ValueError("ultimul rezultat publicat nu aparține lunii precedente")
                verified_until = day
        for row in rows:
            day = date.fromisoformat(row.draw_date)
            if day > today:
                raise ValueError(f"extragere oficială în viitor: {day:%d-%m-%Y}")
            if day >= start:
                draws.append({"date": day, "main": list(row.numbers), "joker": row.joker,
                              "supplementary": row.supplementary})
        month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    return sorted(draws, key=lambda row: row["date"]), verified_until


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def update_all() -> int:
    """Verifică și actualizează toate jocurile. Returnează numărul total de rânduri adăugate."""
    istoric_dir = _find_istoric_dir()
    if not istoric_dir:
        games = ", ".join(cfg["display_name"] for cfg in GAME_CONFIGS.values())
        print(f"[UPDATE-CSV] NEACTUALIZATE: {games}. Folderul _ISTORIC lipsește sau nu este accesibil.")
        return 0

    total_added = 0
    not_updated: list[str] = []
    limited = False
    today = date.today()
    print(f"[UPDATE-CSV] Sursa: loto.ro | Data curentă: {today:%d-%m-%Y}")

    for game_key, cfg in GAME_CONFIGS.items():
        csv_path = istoric_dir / cfg["csv_name"]
        last = _last_date_in_csv(csv_path)
        last_str = last.strftime("%d-%m-%Y") if last else "N/A"

        if csv_path.exists() and last is None:
            # Fisierul EXISTA dar n-are niciun rand cu data parsabila — trunchiat
            # sau corupt, nu "prima rulare vreodata" (fisierele din _ISTORIC/ sunt
            # versionate cu mii de randuri deja). A trata asta ca "totul de pe
            # site e nou" ar rescrie CSV-ul cu doar cateva luni de istoric — si
            # START_8000.bat :push_istoric ar face auto-commit + push pe
            # origin/main la urmatoarea pornire, fara niciun avertisment.
            print(
                f"  {cfg['display_name']:<12}: CSV EXISTA dar fara nicio data valida — "
                "pare trunchiat/corupt. EROARE verificare: CSV-ul stocat nu are nicio "
                "data lizibila. NU scriu nimic. SAR peste (nu tratez ca prima rulare)."
            )
            # Nici verificat, nici actualizat: fara NEACTUALIZATE, rezumatul
            # spunea "la zi", iar START_8000 nu avertiza in consola.
            not_updated.append(cfg["display_name"])
            continue

        if last is None:
            print(f"  {cfg['display_name']:<12}: EROARE verificare: CSV-ul lipsește. "
                  "Folosește rearhivarea completă din loto.ro.")
            not_updated.append(cfg["display_name"])
            continue

        try:
            stored = _stored_rows(csv_path)
            start = last - timedelta(days=CHECK_DAYS)
            all_draws, verified_until = _official_draws(game_key, start, today)
        except Exception as exc:
            print(f"  {cfg['display_name']:<12}: CSV={last_str} | loto.ro | "
                  f"EROARE verificare: {exc}. NU scriu nimic.")
            not_updated.append(cfg["display_name"])
            continue

        if verified_until is not None:
            limited = True
            print(f"  {cfg['display_name']:<12}: pagina {today:%m-%Y} afișează rezultate anterioare. "
                  f"Antetul și arhiva loto.ro confirmă ultima extragere la {verified_until:%d-%m-%Y}.")
        site_last = all_draws[-1]["date"] if all_draws else None
        site_str = site_last.strftime("%d-%m-%Y") if site_last else "N/A"
        gap = (today - site_last).days if site_last else None
        gap_str = f"{gap} zile în urmă" if gap is not None else "?"

        if last is not None and all_draws and all_draws[0]["date"] > last:
            # Pagina recentă nu mai ajunge până la ultima extragere stocată:
            # extragerile dintre ele nu se văd. Adăugate, ar lăsa o gaură pe care
            # rulările următoare n-o mai completează (adaugă numai după ultima
            # dată), iar PushHistory ar publica fișierul.
            print(
                f"  {cfg['display_name']:<12}: CSV={last_str} | site={site_str} — pagina "
                f"începe la {all_draws[0]['date']:%d-%m-%Y}, după ultima extragere "
                "stocată. EROARE verificare: lipsește suprapunerea cu loto.ro. NU scriu nimic."
            )
            not_updated.append(cfg["display_name"])
            continue

        refusal = _site_refusal(
            stored, all_draws, last, cfg["has_joker"], game_key == "loto_5_40"
        )
        if refusal:
            # „EROARE” în text: ACTUALIZARI.bat afișează atunci avertismentul.
            print(
                f"  {cfg['display_name']:<12}: CSV={last_str} | site={site_str} | "
                f"EROARE verificare: {refusal}. NU scriu nimic."
            )
            not_updated.append(cfg["display_name"])
            continue

        ordered_sixth = game_key == "loto_5_40"
        has_joker = cfg["has_joker"]
        known = {_row_identity(row, has_joker, ordered_sixth) for row in stored}
        new_draws = []
        for draw in all_draws:
            key = _row_identity(_site_row(draw, has_joker), has_joker, ordered_sixth)
            if draw["date"] >= last and key not in known:
                known.add(key)
                new_draws.append(draw)

        if new_draws:
            try:
                written = _append_rows_atomic(
                    csv_path, new_draws, cfg["has_joker"], cfg["num_main"], expected=stored, source_rows=all_draws
                )
            except OSError as exc:
                # Fișier deschis în alt program (Excel pe Windows) sau disc plin:
                # celelalte jocuri continuă, iar scriptul iese tot cu 0.
                print(
                    f"  {cfg['display_name']:<12}: CSV={last_str} -> site={site_str} | "
                    f"NU am putut scrie CSV-ul ({type(exc).__name__}: {exc})."
                )
                not_updated.append(cfg["display_name"])
                continue
            dates_str = ", ".join(r["date"].strftime("%d-%m-%Y") for r in new_draws)
            print(
                f"  {cfg['display_name']:<12}: CSV={last_str} -> site={site_str} (azi: {gap_str}) | +{written} extrageri noi: {dates_str}"
            )
            total_added += written
        else:
            print(
                f"  {cfg['display_name']:<12}: CSV={last_str} | site={site_str} (azi: {gap_str}) | "
                + ("la zi." if verified_until is None else f"verificat până la {verified_until:%d-%m-%Y}.")
            )

    if not_updated:
        print(
            f"[UPDATE-CSV] Total adăugate: {total_added}. NEACTUALIZATE: "
            f"{', '.join(not_updated)} (vezi motivul de mai sus)."
        )
    elif limited:
        print(f"[UPDATE-CSV] Total adăugate: {total_added}. Datele confirmate pe loto.ro sunt indicate la fiecare joc.")
    elif total_added > 0:
        print(
            f"[UPDATE-CSV] Total adăugate: {total_added} extrageri noi. CSV-urile din _ISTORIC/ sunt la zi."
        )
    else:
        print(
            "[UPDATE-CSV] Toate jocurile sunt la zi (nicio extragere nouă pe loto.ro)."
        )

    # Registrul prospectiv este local și consultă loto.ro numai dacă are
    # predicții ajunse la termen. Un eșec aici nu anulează importul istoricului.
    try:
        from loto_enterprise.core.lr_prospective import read_prospective_report, refresh_official_evaluations

        settled, problems = refresh_official_evaluations()
        if settled or problems:
            report = read_prospective_report()
            active = len(report["active_evaluations"])
            conflicts = len(report["conflicts"])
            pending = report["legacy_pending_count"]
            print(f"[REGISTRU-LR] {settled} evaluări adăugate, {active} active, "
                  f"{conflicts} conflicte consemnate, {pending} evaluări vechi în curs de reconciliere.")
        for problem in problems:
            print(f"[REGISTRU-LR] EROARE la evaluare: {problem}")
    except Exception as exc:
        print(f"[REGISTRU-LR] EROARE la evaluare: {exc}")

    return total_added


if __name__ == "__main__":
    update_all()
    sys.exit(0)  # mereu 0 — best-effort, nu blochează nimic
