"""Complete gaps in a loto.ro rebuild with historical evidence from loto49.ro.

The comparison requires the transcribed official magazine witnesses. It records
both sources and produces a separate reconciled copy for review.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
import sys
from shutil import copyfile
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.rearchive_lr import digest, export_csv, read_history, save_json
from loto_enterprise.core.official_prizes import ArchiveError, _Document


SOURCES = {
    "loto_6_49": "https://www.loto49.ro/arhiva-loto49-1993-2000.php",
    "loto_5_40": "https://www.loto49.ro/arhiva-superloto.php",
}
LIMITS = {"loto_6_49": 49, "loto_5_40": 40}
CUTOFF = "1998-01-01"
MAX_PAGE_BYTES = 2_000_000


class _SecondaryRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if target.scheme != "https" or target.netloc.lower() not in {"loto49.ro", "www.loto49.ro"}:
            raise ArchiveError("Redirecționare în afara sursei secundare loto49.ro")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url):
    request = Request(url, headers={"User-Agent": "LOTO historical verification/1.0"})
    with build_opener(_SecondaryRedirect()).open(request, timeout=15) as result:
        raw = result.read(MAX_PAGE_BYTES + 1)
    if len(raw) > MAX_PAGE_BYTES:
        raise ArchiveError("Pagina arhivei secundare depășește limita de dimensiune")
    return raw


def _cells(row):
    return [" ".join(cell.text().split()) for cell in row.nodes("td")]


def _published_draws(game, raw):
    html = raw.decode("utf-8-sig")
    if not re.search(r"</html\s*>", html, re.I):
        raise ArchiveError(f"{game}: pagina secundară pare incompletă")
    headings = [f"Nr.{i}" for i in range(1, 7)]
    tables = []
    for table in _Document(html).root.nodes("table"):
        rows = list(table.nodes("tr"))
        if rows and _cells(rows[0])[1:] == headings:
            tables.append(rows[1:])
    if len(tables) != 1 or not tables[0]:
        raise ArchiveError(f"{game}: tabelul de extrageri lipsește ori este ambiguu")

    found = defaultdict(list)
    for row in tables[0]:
        cells = _cells(row)
        if not cells or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", cells[0]):
            continue
        day = date.fromisoformat(cells[0]).isoformat()
        # The pages also include modern draws. Only the old tables can supply
        # details for an existing witness with an unconfirmed date or ball order.
        if len(cells) != 7 or any(not re.fullmatch(r"[0-9]{1,2}", n) for n in cells[1:]):
            if day < CUTOFF:
                raise ArchiveError(f"{game}: rând secundar necitibil în {day}")
            continue
        numbers = tuple(map(int, cells[1:]))
        if len(set(numbers)) != 6 or any(not 1 <= n <= LIMITS[game] for n in numbers):
            if day < CUTOFF:
                raise ArchiveError(f"{game}: bile secundare invalide în {day}")
            continue
        found[tuple(sorted(numbers))].append((day, numbers))
    return found


def _compare(witnesses, candidates, local, official):
    observations = []
    counts = Counter()
    by_day = Counter(witness["local_date"] for witness in witnesses)
    for witness in witnesses:
        day = datetime.strptime(witness["local_date"], "%d-%m-%Y").date().isoformat()
        balls = tuple(sorted(witness["numbers"]))
        if day >= CUTOFF or len(balls) != 6 or len(set(balls)) != 6:
            raise ValueError(f"Martor istoric invalid: {witness}")
        existing = [row for row in local.get(day, ()) if tuple(sorted(row)) == balls]
        dates = [(d, n) for d, n in candidates.get(balls, ()) if d < CUTOFF]
        published = [row for row in official.get(day, ()) if tuple(sorted(row)) == balls]
        observation = dict(witness, date=day, candidates=dates)
        conflicting_history = bool(local.get(day)) and (
            len(existing) != 1 or len(dates) == 1 and existing[0] != dates[0][1]
        )
        ambiguous_gap = not existing and by_day[witness["local_date"]] != 1

        if published:
            observation["status"] = "oficial"
        elif not dates:
            observation["status"] = "absent_din_sursa_secundara"
        elif len(dates) != 1 or dates[0][0] != day or day in official:
            observation["status"] = "conflict_data_sau_identitate"
        elif conflicting_history or ambiguous_gap:
            observation["status"] = "conflict_numere_sau_ordine"
        else:
            observation["status"] = "confirmat_secundar"
            observation["ordered_numbers"] = dates[0][1]
            observation["added"] = not existing
        count = observation["status"]
        counts[count] += 1
        if not witness["date_verified"] and count == "confirmat_secundar":
            counts["date_neconfirmate_oficial_coroborate"] += 1
        observations.append(observation)
    return observations, counts


def compare_archive(archive, output, witnesses_path=None):
    primary = json.loads((archive / "raport.json").read_text("utf-8"))
    manifest_path = output / "surse.json"
    proof_path = output / "verificare_reviste.json"
    if witnesses_path is not None:
        output.mkdir(parents=True, exist_ok=False)
        copyfile(witnesses_path, proof_path)
        provenance = {
            "official_witnesses_sha256": digest(proof_path.read_bytes()),
            "sources": {},
            "captured_utc": datetime.now(timezone.utc).isoformat(),
        }
        for game, url in SOURCES.items():
            raw = _download(url)
            (output / f"{game}.html").write_bytes(raw)
            provenance["sources"][game] = {"url": url, "sha256": digest(raw)}
        save_json(manifest_path, provenance)
    else:
        provenance = json.loads(manifest_path.read_text("utf-8"))

    proof = proof_path.read_bytes()
    if digest(proof) != provenance["official_witnesses_sha256"]:
        raise ValueError("Amprenta transcrierilor din reviste diferă")
    proof = json.loads(proof)
    result = {}
    output_history = output / "reconciliat"
    output_history.mkdir(exist_ok=True)
    for game in primary["games"]:
        name = f"{game}.csv"
        local_raw = (archive / "reconciliat" / name).read_bytes()
        official_raw = (archive / "oficial" / name).read_bytes()
        expected = primary["games"][game]
        if (digest(local_raw) != expected["reconciled_sha256"]
                or digest(official_raw) != expected["official_sha256"]):
            raise ValueError(f"{game}: CSV-ul reconcilierii oficiale diferă de raport")
        if game in SOURCES:
            source = (output / f"{game}.html").read_bytes()
            if provenance["sources"][game] != {"url": SOURCES[game], "sha256": digest(source)}:
                raise ValueError(f"{game}: adresa sau amprenta capturii secundare diferă")
            local = read_history(local_raw, game)
            official = read_history(official_raw, game)
            candidates = _published_draws(game, source)
            observations, counts = _compare(
                [row for row in proof["checked"] if row["game"] == game], candidates, local, official,
            )
            for row in observations:
                if row.get("added"):
                    local[row["date"]] = [row["ordered_numbers"]]
            result[game] = {"counts": counts, "observations": observations}
            if game == "loto_6_49":
                result[game]["ordinale_fara_data"] = {
                    ordinal: dict(row, candidates=candidates.get(tuple(row["numbers"]), []))
                    for ordinal, row in proof["undated_ordinals"].items()
                }
            if any(row.get("added") for row in observations):
                export_csv(output_history / name, game, local)
                continue
        (output_history / name).write_bytes(local_raw)
    save_json(output / "raport_secundar.json", result)
    return {game: values["counts"] for game, values in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ieșirea verificată a scriptului rearchive_lr.py")
    parser.add_argument("output", type=Path, help="director nou, separat de CSV-urile aplicației")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witnesses", type=Path, help="verificare_reviste.json din auditul oficial")
    mode.add_argument("--replay", action="store_true", help="folosește numai capturile secundare salvate")
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    live_history = (ROOT / "_ISTORIC").resolve()
    if (archive == output or archive.is_relative_to(output) or output.is_relative_to(live_history)
            or any(output.is_relative_to(archive / name) for name in ("inainte", "oficial", "reconciliat"))):
        parser.error("Directorul de ieșire trebuie să fie separat de fișierele reconcilierii oficiale")
    print(json.dumps(compare_archive(archive, output, args.witnesses), ensure_ascii=False))


if __name__ == "__main__":
    main()
