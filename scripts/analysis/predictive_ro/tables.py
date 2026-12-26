"""Export one immutable family of comparisons, with explicit denominators."""
import argparse
import csv
import json
from math import comb
from pathlib import Path

from .experiment import GAMES, CONTROLS, CANDIDATES, counts
from .trial_stats import holm, may_advance


def fmt(x, digits=9):
    return f"{x:.{digits}f}".replace(".", ",")


def save(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(records)


def export(out, folder):
    records, family = {}, {}
    folder.mkdir(exist_ok=True, parents=True)
    for game in GAMES:
        label = game.replace("/", "")
        meta = json.loads((out / f"{label}.json").read_bytes())
        for method in CANDIDATES + CONTROLS:
            data = json.loads((out / f"{label}_{method}.json").read_bytes())
            records[game, method] = meta, data
            if method in CANDIDATES:
                for row in [data["top"], *data["packages"].values()]:
                    if row["key"] in family:
                        raise ValueError("Duplicate hypothesis")
                    family[row["key"]] = row["p"]
    adjusted = holm(family)
    levels, bills, windows, day_log = [], [], [], []
    for (game, method), (meta, data) in records.items():
        name = "Joker" if game == "joker" else game
        dates = meta["dates"]
        edges = meta["blocks"]
        n = len(dates)
        general = dict(joc=name, model=method, extrageri=n)
        top = data["top"]
        top["holm"] = adjusted.get(top["key"])
        levels.append(dict(**general, top10=top["observed"], asteptat=fmt(top["expected"], 3),
                           blocuri_pozitive=top["positive"], p_unilateral=fmt(top["p"]),
                           p_holm=fmt(top["holm"]) if method in CANDIDATES else "",
                           din=dates[0], pana=dates[-1], intalniri_4=counts(top["top"])[0],
                           intalniri_5=counts(top["top"])[1]))
        for i, dt in enumerate(dates):
            day_log.append(dict(joc=name, model=method, data=dt, nr=i+1, top10=top["top"][i]))
        for j, (a, b) in enumerate(zip(edges, edges[1:]), 1):
            windows.append(dict(joc=name, model=method, perioada=j, din=dates[a], pana=dates[b-1],
                                extrageri=b-a,top10=top["block_totals"][j-1],
                                asteptat=fmt(top["expected"]*(b-a)/n, 3)))
        for case in meta["cases"]:
            ref = case["controls"]["auto"]
            window = len(ref["series"])
            auto = counts(ref["series"])
            denominator = comb(meta["maximum"], meta["draw"])
            for kind in ("fixed", "balanced", "orthogonal"):
                fixed = kind == "fixed"
                tag = str(case["code"] if fixed else case["n"])
                row = data["packages"][f"{kind}:{tag}"]
                row["holm"] = adjusted.get(row["key"])
                if row["paid"] != (case["fixed_n"] if fixed else case["n"]) or len(row["peak"]) != n:
                    raise ValueError("Mismatched comparison")
                observed = counts(row["peak"][-window:])
                partner = counts(case["controls"]["fixed" if fixed else "simple"]["series"])
                eligible = ""
                if method in CANDIDATES:
                    eligible = "da" if may_advance(top, row, observed, auto, row["coverage"], ref["counts"]) else "nu"
                item = dict(**general, tarif=case["tariff"], cod=case["code"], buget_lei=fmt(case["price"]/100,2),
                            cost_lei=fmt((case["price"] if fixed else case["simple_cost"])/100, 2),
                            mod="fix" if fixed else kind, variante=row["paid"],
                            hits_4=row["counts"][0], hits_5=row["counts"][1],
                            prob_4_pct=fmt(100*row["coverage"][0]/denominator),
                            prob_5_pct=fmt(100*row["coverage"][1]/denominator),
                            auto_test_4=auto[0], auto_test_5=auto[1], test_4=observed[0], test_5=observed[1],
                            n_test=window, p_holm=fmt(row["holm"]) if method in CANDIDATES else "", eligibil=eligible,
                            p_unilateral_limita=fmt(row["p"]), plafon_asteptat_5=fmt(n*row["p_upper"], 5),
                            cod_test=row["key"], test_din=dates[-window],
                            reper_acelasi_tip_test_4=partner[0], reper_acelasi_tip_test_5=partner[1],
                            auto_cost_lei=fmt(case["auto_cost"]/100,2), auto_mod=case["auto_mode"],
                            acoperire_4=row["coverage"][0], acoperire_5=row["coverage"][1],
                            auto_acoperire_4=ref["counts"][0], auto_acoperire_5=ref["counts"][1], univers=denominator,
                            selectie_marime=row.get("width",""), selectie_hits=sum(row["pool"]) if fixed else "",
                            selectie_4=counts(row["pool"])[0] if fixed else "", selectie_5=counts(row["pool"])[1] if fixed else "")
                for j, pair in enumerate(row["periods"], 1):
                    item[f"perioada_{j}_4"], item[f"perioada_{j}_5"] = pair
                bills.append(item)
    if len(levels) != 18 or len(bills) != 1188:
        raise ValueError("Incomplete trial")
    save(folder/"Clasamente.csv", levels)
    save(folder/"Bilete.csv", bills)
    save(folder/"Perioade.csv", windows)
    save(folder/"Pe_extragere.csv", day_log)
    save(folder/"Online_vs_Auto.csv", [r for r in bills if r["model"]=="online" and r["mod"]=="orthogonal"])
    details = dict(tests=len(adjusted), rejected=[k for k, v in adjusted.items() if v <= .05],
                   eligible=sum(r["eligibil"] == "da" for r in bills), cells=len(bills))
    print(details)
    (folder/"Teste.json").write_text(json.dumps(dict(**details, raw=family, holm=adjusted), indent=2),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    export(args.out, args.folder)
