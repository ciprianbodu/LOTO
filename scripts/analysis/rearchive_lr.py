"""Rebuild dated Romanian draw exports in an isolated directory using loto.ro.

python scripts/analysis/rearchive_lr.py OUTPUT
python scripts/analysis/rearchive_lr.py OUTPUT --replay

The input histories are snapshotted. This command never writes to the
operational history directory. Empty, inaccessible or inconsistent pages
contribute no draws; existing unconfirmed rows remain in the reconciled copy.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import replace
from datetime import date, datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
from threading import Event
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loto_enterprise.core.official_prizes import (
    ARCHIVE_URLS, ArchiveError, _fetch_month_html, archive_available_years,
    parse_month_numbers_html,
)


# This day has two unlabelled draws in each monthly archive. The official
# printed tables explicitly distinguish P/S. Use them only when BOTH full
# ordered results match, including the sixth ball or the separate Joker ball.
_DECEMBER_2019_PAIR = {
    "loto_6_49": ((40, 22, 5, 33, 2, 32), (28, 39, 40, 25, 32, 31),
                  "https://www.loto.ro/storage/2022/04/2021-03.pdf#page=4"),
    "loto_5_40": ((3, 6, 20, 24, 21, 30), (15, 24, 3, 39, 33, 5),
                  "https://www.loto.ro/storage/2022/04/2021-49.pdf#page=9"),
    "joker": ((5, 23, 37, 45, 8, 18), (12, 38, 25, 42, 7, 20),
              "https://www.loto.ro/storage/2022/04/2021-03.pdf#page=6"),
}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data):
    return sha256(data).hexdigest()


def download_month(out, game, year, month, rate_limited):
    row = dict(game=game, year=year, month=month, url=ARCHIVE_URLS[game])
    if rate_limited.is_set():
        return dict(row, error="Cereri suspendate după limita HTTP 429")
    try:
        page = _fetch_month_html(game, year, month, timeout=8)
    except (ArchiveError, TimeoutError, OSError) as exc:
        if getattr(exc, "retry_seconds", None) is not None:
            rate_limited.set()
        return dict(row, error=str(exc))
    data = page.encode("utf-8")
    name = f"{game}_{year}_{month:02}.html.gz"
    (out / "capturi" / name).write_bytes(gzip.compress(data, mtime=0))
    return dict(row, file=name, sha256=digest(data))


def retry_local_months(out, manifest):
    """Retry transient failures that left known local draws without a witness."""
    if any("429" in row.get("error", "") or "rate limit" in row.get("error", "")
           for row in manifest["months"]):
        return
    local_months = {}
    rate_limited = Event()
    for game in ARCHIVE_URLS:
        history = read_history((out / "inainte" / f"{game}.csv").read_bytes(), game)
        local_months[game] = {day[:7] for day in history}
    for idx, row in enumerate(manifest["months"]):
        game, y, m = row["game"], row["year"], row["month"]
        if "error" in row and (not local_months[game] or f"{y}-{m:02}" in local_months[game]):
            updated = download_month(out, game, y, m, rate_limited)
            updated["previous_errors"] = [*row.get("previous_errors", []), row["error"]]
            manifest["months"][idx] = updated
    save_json(out / "manifest.json", manifest)


def capture(out, history, asof):
    out.mkdir(parents=True, exist_ok=False)
    (out / "capturi").mkdir()
    (out / "inainte").mkdir()
    sources = {}
    missing_source = []
    years = {}
    for game in ARCHIVE_URLS:
        path = out / "inainte" / f"{game}.csv"
        source = history / path.name
        if source.exists():
            shutil.copyfile(source, path)
        else:
            path.write_text(",".join(columns(game)) + "\n", encoding="utf-8")
            missing_source.append(game)
        sources[game] = digest(path.read_bytes())
        page = _fetch_month_html(game, asof.year, asof.month)
        years[game] = list(archive_available_years(page))
        if asof.year not in years[game]:
            raise ArchiveError(f"{game}: anul de referință lipsește din selector")
        (out / "capturi" / f"selector-{game}.html.gz").write_bytes(
            gzip.compress(page.encode("utf-8"), mtime=0)
        )
    tasks = [(g, y, m) for g, available in years.items() for y in available
             for m in range(1, 13) if (y, m) <= (asof.year, asof.month)]
    # Most recent observations first. The server may not serve pre-launch months.
    tasks.sort(key=lambda t: (t[1], t[2]), reverse=True)

    rate_limited = Event()
    entries = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(download_month, out, *task, rate_limited) for task in tasks]
        for future in as_completed(futures):
            entries.append(future.result())
            if len(entries) % 100 == 0:
                print(f"{len(entries)}/{len(tasks)} luni consultate", flush=True)
    manifest = dict(
        asof=asof.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
        available_years=years, original_sha256=sources, missing_originals=missing_source,
        months=sorted(entries, key=lambda e: (e["game"], e["year"], e["month"])),
    )
    save_json(out / "manifest.json", manifest)
    retry_local_months(out, manifest)


def columns(game):
    balls = [f"n{i}" for i in range(1, 6 if game == "joker" else 7)]
    return ["date", *balls, *(["joker"] if game == "joker" else [])]


def read_history(raw, game):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if next(reader, None) != columns(game):
        raise ValueError(f"{game}: antet CSV incompatibil")
    days = defaultdict(list)
    for row in reader:
        if len(row) != 7:
            raise ValueError(f"{game}: lungime rând invalidă {row}")
        day = datetime.strptime(row[0], "%d-%m-%Y").date().isoformat()
        numbers = tuple(map(int, row[1:]))
        main = numbers[:-1] if game == "joker" else numbers
        limit = {"joker": 45, "loto_5_40": 40, "loto_6_49": 49}[game]
        if (len(set(main)) != len(main) or any(n < 1 or n > limit for n in main)
                or game == "joker" and not 1 <= numbers[-1] <= 20):
            raise ValueError(f"{game}: numere invalide în CSV la {day}")
        days[day].append(numbers)
    return dict(days)


def export_csv(path, game, days):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns(game))
        for day in sorted(days):
            for numbers in days[day]:
                writer.writerow([date.fromisoformat(day).strftime("%d-%m-%Y"), *numbers])


def observe(out, manifest):
    asof = date.fromisoformat(manifest["asof"])
    expected = set()
    for game in ARCHIVE_URLS:
        selector = gzip.decompress((out / "capturi" / f"selector-{game}.html.gz").read_bytes())
        years = archive_available_years(selector.decode("utf-8"))
        if list(years) != manifest["available_years"][game]:
            raise ValueError(f"{game}: selectorul anilor diferă de manifest")
        expected.update((game, y, m) for y in years for m in range(1, 13)
                        if (y, m) <= (asof.year, asof.month))
    events = {game: defaultdict(list) for game in ARCHIVE_URLS}
    coverage = []
    for item in manifest["months"]:
        game, y, m = item["game"], item["year"], item["month"]
        if (game, y, m) not in expected or item["url"] != ARCHIVE_URLS[game]:
            raise ValueError(f"Intrare neașteptată în manifest: {item}")
        expected.remove((game, y, m))
        audit = dict(game=game, month=f"{y}-{m:02}", rows=0)
        if "error" in item:
            coverage.append(dict(audit, status="transport_indisponibil", error=item["error"]))
            continue
        name = f"{game}_{y}_{m:02}.html.gz"
        if item["file"] != name:
            raise ValueError(f"Nume greșit în manifest: {name}")
        raw = gzip.decompress((out / "capturi" / name).read_bytes())
        if digest(raw) != item["sha256"]:
            raise ValueError(f"Amprenta diferă pentru {name}")
        try:
            rows = parse_month_numbers_html(game, raw.decode("utf-8"), y, m)
            if any(row.draw_date > asof.isoformat() for row in rows):
                raise ArchiveError("Extrageri ulterioare datei de referință")
        except ArchiveError as exc:
            coverage.append(dict(audit, status="pagina_neutilizabila", error=str(exc)))
            continue
        for row in rows:
            events[game][row.draw_date].append(row)
        coverage.append(dict(audit, status="extrageri" if rows else "fara_rezultate_afisate",
                             rows=len(rows)))
    if expected:
        raise ValueError(f"Manifest incomplet, lipsesc {len(expected)} luni")
    return events, coverage


def reconcile(out, manifest, events, coverage):
    official = out / "oficial"
    reconciled = out / "reconciliat"
    official.mkdir(exist_ok=True)
    reconciled.mkdir(exist_ok=True)
    result = {}
    unmatched = []
    changes = []
    conflicts = []
    identities = []
    uncertain_order = []
    documented_roles = []
    for game, dates in events.items():
        name = f"{game}.csv"
        raw = (out / "inainte" / name).read_bytes()
        if digest(raw) != manifest["original_sha256"][game]:
            raise ValueError(f"Snapshotul local diferă de manifest: {name}")
        local = read_history(raw, game)
        merged = dict(local)
        published = {}
        confirmed = 0
        for day, rows in sorted(dates.items()):
            ordered = [tuple(row.numbers) + ((row.joker,) if game == "joker" else ())
                       for row in rows]
            document = None
            if day == "2019-12-01" and len(rows) == 2 and all(r.supplementary is False for r in rows):
                main, supplement, url = _DECEMBER_2019_PAIR[game]
                if set(ordered) == {main, supplement}:
                    main_row, supplement_row = rows[ordered.index(main)], rows[ordered.index(supplement)]
                    ordered = [main, supplement]
                    rows = [main_row, replace(supplement_row, supplementary=True)]
                    document = url
                    documented_roles.append(dict(game=game, date=day, primary=main,
                                                 supplementary=supplement, url=url))
            ids = [(row.official_id, row.supplementary, row.draw_order) for row in rows]
            for row, balls in zip(rows, ordered):
                identities.append(dict(game=game, date=day, numbers=balls,
                                       supplementary=row.supplementary, draw_order=row.draw_order,
                                       monthly_supplementary=False if document else row.supplementary,
                                       role_source=document or row.source_url,
                                       official_id=row.official_id, result_version=row.result_version))
            counts = Counter(zip(ids, ordered))
            official_ids = [row.official_id for row in rows if row.official_id is not None]
            if len(set(official_ids)) != len(official_ids) or any(n > 1 for n in counts.values()):
                conflicts.append(dict(game=game, date=day, local=local.get(day, []),
                                      published=ordered, reason="identitate oficială repetată"))
                continue
            published[day] = ordered
            old = local.get(day, [])
            confirmed += sum((Counter(old) & Counter(ordered)).values())
            ordinals = [(row.supplementary, row.draw_order) for row in rows]
            order_clear = len(set(ordinals)) == len(rows)
            if not order_clear:
                uncertain_order.append(dict(game=game, date=day, published=ordered))
            if old == ordered or (not order_clear and Counter(old) == Counter(ordered)):
                continue
            if order_clear and Counter(old) <= Counter(ordered):
                merged[day] = ordered
                changes.append(dict(game=game, date=day, local=old, published=ordered))
            else:
                conflicts.append(dict(game=game, date=day, local=old, published=ordered,
                                      reason=("ordine oficială ambiguă" if not order_clear else
                                              "rezultate locale neconfirmate pe o dată comună")))
        for day, balls in local.items():
            for numbers, count in (Counter(balls) - Counter(published.get(day, []))).items():
                unmatched.extend(dict(game=game, date=day, numbers=numbers) for _ in range(count))
        export_csv(official / name, game, published)
        if merged == local:
            (reconciled / name).write_bytes(raw)
        else:
            export_csv(reconciled / name, game, merged)
        last = max(published) if published else None
        result[game] = dict(
            local=sum(map(len, local.values())), official=sum(map(len, published.values())),
            exact=confirmed, reconciled=sum(map(len, merged.values())),
            supplementary=sum(row["supplementary"] is True for row in identities if row["game"] == game),
            latest=last, latest_draws=published.get(last),
            original_sha256=digest(raw), reconciled_sha256=digest((reconciled / name).read_bytes()),
            official_sha256=digest((official / name).read_bytes()),
        )
    save_json(out / "evenimente.json", identities)
    save_json(out / "raport.json", dict(
        asof=manifest["asof"], games=result, months=coverage, changes=changes,
        missing_originals=manifest.get("missing_originals", []), documented_roles=documented_roles,
        conflicts=conflicts, ambiguous_same_day_order=uncertain_order, unconfirmed_by_monthly=unmatched,
    ))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"{len(changes)} zile completate/reordonate, {len(conflicts)} conflicte")
    return len(conflicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="director NOU pentru capturi și CSV-uri verificate")
    parser.add_argument("--history", type=Path, default=ROOT / "_ISTORIC",
                        help="directorul celor trei CSV-uri locale de confruntat")
    parser.add_argument("--replay", action="store_true", help="reverifică offline capturile existente")
    args = parser.parse_args()
    out, history = args.out.resolve(), args.history.resolve()
    if out == history or out.is_relative_to(history) or history.is_relative_to(out):
        parser.error("Directorul de ieșire trebuie să fie separat de istorice")
    if not args.replay:
        capture(out, history, datetime.now(ZoneInfo("Europe/Bucharest")).date())
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    events, coverage = observe(out, manifest)
    if reconcile(out, manifest, events, coverage):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
