"""Freeze a paired experiment before 31 December. Only the CLI scores it later."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from covering.lr_orthogonal import orthogonal_rows
from loto_enterprise.core.history import history_dates
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_joint_selection import main_rows
from .experiment import GAMES, FINAL, DOUBLE, fingerprint, ARCHIVE_HASH


def freeze(out, archive, dest):
    """Never recreate or replace the dated record after the target draw."""
    now = datetime.now(ZoneInfo("Europe/Bucharest"))
    if now.date().isoformat() >= DOUBLE or fingerprint(archive) != ARCHIVE_HASH:
        raise ValueError("Înregistrare prea târzie sau reper Auto diferit.")
    record = dict(captured_at=now.isoformat(), source_end=FINAL, target=DOUBLE, games={})
    with ZipFile(archive) as z:
        for game in GAMES:
            label = game.replace("/", "")
            meta = json.loads((out / f"{label}.json").read_bytes())
            with np.load(out / f"{label}.npz", allow_pickle=False) as arrays:
                order = arrays["online"][-1].tolist()
            cases = [c for c in meta["cases"] if c["tariff"] == DOUBLE]
            simple = orthogonal_rows(game, order, max(c["n"] for c in cases))
            index = {}
            for file in z.namelist():
                if file.startswith("rulare/protected/31_") and file.endswith(".json"):
                    obj = json.loads(z.read(file))
                    if obj["game"] == game:
                        index[obj["budget_bani"]] = obj
            rows = []
            for c in cases:
                base = index[c["price"]]
                if (base["forecast"]["history_hash"] != meta["digest"]
                        or base["price_bani"] != c["auto_cost"]):
                    raise ValueError("Different Auto history or cost")
                rows.append(dict(code=c["code"], budget_bani=c["price"], auto_bani=c["auto_cost"],
                                 trial_bani=c["simple_cost"], n=c["n"], auto=main_rows(base)))
            record["games"][game] = dict(top10=order[:10], online=simple, cases=rows)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, separators=(",", ":"))


def grade(game, day, forecast, draw, ordinal):
    """Evaluate every case, including losses, on each draw of the target date."""
    lot = require_lottery(game, "RO")
    if len(set(draw)) != lot.draw_n or len(draw) != lot.draw_n or min(draw) < 1 or max(draw) > lot.max_n:
        raise ValueError("Extragere nevalidă")
    actual = set(draw)
    scores = [len(actual.intersection(row)) for row in forecast["online"]]
    result = []
    for case in forecast["cases"]:
        n = case["n"]
        if not 0 < n <= len(scores) or max(case["auto_bani"], case["trial_bani"]) > case["budget_bani"]:
            raise ValueError("Pachet nevalid")
        result.append(dict(joc=game, data=day, extragere=ordinal, cod=case["code"],
                           buget_bani=case["budget_bani"], cost_auto_bani=case["auto_bani"],
                           cost_test_bani=case["trial_bani"], top10=len(actual.intersection(forecast["top10"])),
                           bilet_auto=max(len(actual.intersection(r)) for r in case["auto"]),
                           bilet_test=max(scores[:n])))
    return result


def score(path):
    record = json.loads(path.read_bytes())
    if (record["target"] != DOUBLE or record["source_end"] != FINAL or set(record["games"]) != set(GAMES)
            or datetime.fromisoformat(record["captured_at"]).date().isoformat() >= DOUBLE):
        raise ValueError("Înregistrare invalidă")
    for game in GAMES:
        lot = require_lottery(game, "RO")
        frame = pd.read_csv(lot.csv)
        dates = history_dates(frame)
        if dates is None or dates.isna().any():
            raise ValueError("Lipsesc datele extragerilor")
        rows = frame[dates.dt.strftime("%Y-%m-%d") == DOUBLE]
        fields = [f"n{i}" for i in range(1, lot.draw_n+1)]
        for idx, draw in enumerate(rows[fields].itertuples(index=False, name=None), 1):
            if any(not float(x).is_integer() for x in draw):
                raise ValueError("Numere invalide")
            yield from grade(game, DOUBLE, record["games"][game], tuple(map(int, draw)), idx)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    digest = (args.snapshot.parent/"SHA256.txt").read_text(encoding="utf-8").splitlines()
    if f"{fingerprint(args.snapshot)}  {args.snapshot.name}" not in digest:
        raise ValueError("Fișierul de predicții nu mai corespunde amprentei inițiale.")
    rows = list(score(args.snapshot))
    if not rows:
        print("Nu există încă rezultate în istoric pentru 31.12.2026.")
    else:
        with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} comparații pentru extragerile disponibile.")
        for g in GAMES:
            print(g, len({r['extragere'] for r in rows if r['joc'] == g}), "extrageri disponibile")
