"""Chronological replay on the real main-urn rows of the Romanian tickets.

Reads the preceding Auto control series from the archived report, never a
ranking fit to all the evaluated days. No UI, decision or registry writes.
"""
import json
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random
from zipfile import ZipFile

import numpy as np
import pandas as pd

from covering.lr_budget import (FOUR_PLUS, SINGLE_SCHEME_MODE, official_layout_options, played_joker_slots,
                               recommend_games, scoring_width)
from covering.lr_pool_budget import positional_recipe
from covering.lr_pool_ranking import select_ranked_lr_pool
from covering.lr_simple_rows import simple_rows
from loto_enterprise.benchmark.lr_prequential_models import predictive_rankings
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine, budget_plan_scheme
from loto_enterprise.core.lr_draw_prices import effective_price_bani
from loto_enterprise.core.lr_joint_selection import covered, main_rows
from loto_enterprise.core.lr_pattern_auto import _daily_rankings
from loto_enterprise.core.lr_simple_auto import simple_quote
from .trial_stats import binomial_tail, hypergeom, total_tail

GAMES = ("6/49", "5/40", "joker")
CANDIDATES = ("bayesian", "online", "ensemble")
CONTROLS = ("frequency_100", "conditional_set_lr", "random")
DAYS = 1000
WARM_UP = 200
FINAL = "2026-12-24"
DOUBLE = "2026-12-31"
ARCHIVE_HASH = "b433b068d3bbedbcb97a938096d9e1f90e7eb26fbc5547286c71494b5ab548f0"
SEED = 24122026


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def daily_starts(bounds):
    return np.flatnonzero(np.asarray(bounds) == np.arange(len(bounds)))


def ensemble(ranks, matrix, bounds):
    """Discounted vote. Predict once, then update from the complete day's top-10 hits."""
    experts = ("frequency_100", "conditional_set_lr", "pairs_55", "multiscale", "bayesian", "online")
    arrays = np.array([ranks[k] for k in experts])
    m, n, size = arrays.shape
    if n != len(matrix) + 1 or len(bounds) != n - 1:
        raise ValueError("Incompatible ensemble history")
    credits = np.zeros(m)
    bank = np.argsort(arrays, axis=2)
    result = []
    left = 0
    while left < n:
        end = left + 1
        while end < n - 1 and bounds[end] == bounds[left]:
            end += 1
        w = np.exp(.1 * (credits - credits.max()))
        w = .5 / m + .5 * w / w.sum()
        order = np.argsort((w @ bank[:, left]).round(10), kind="stable") + 1
        result.extend([order.tolist()] * (end - left))
        if left < n - 1:
            actual = np.asarray(matrix[left:end])
            hits = (bank[:, left, :][:, actual-1] < 10).sum(axis=2).mean(axis=1)
            credits = credits * (.5 ** .01) + hits - hits.mean()
        left = end
    return result


def rankings(matrix, maximum, bounds, first, start):
    """Burn in the ensemble before any reported observations."""
    ranks = _daily_rankings(matrix, maximum, bounds, first)
    ranks.update(predictive_rankings(matrix, maximum, bounds, first))
    ranks["ensemble"] = ensemble(ranks, matrix[first:], bounds[first:])
    rng = Random(SEED + maximum)
    random = []
    for i, j in enumerate(bounds):
        if i == j:
            order = rng.sample(range(1, maximum + 1), maximum)
        if i >= first:
            random.append(order)
    ranks["random"] = [*random, rng.sample(range(1, maximum + 1), maximum)]
    output = {}
    for key in CANDIDATES + CONTROLS:
        sequence = np.asarray(ranks[key][start-first:], dtype=np.int16)
        if (sequence.shape != (len(matrix)-start+1, maximum)
                or not np.all(np.sort(sequence) == np.arange(1, maximum+1))
                or not np.array_equal(sequence[:-1], sequence[np.asarray(bounds[start:])-start])):
            raise ValueError(f"Incomplete or inconsistent daily orders for {key}")
        output[key] = sequence
    return output


def load_history(game, root):
    lot = require_lottery(game, "RO")
    path = Path(root) / lot.csv
    frame = pd.read_csv(path)
    dates = history_dates(frame)
    if dates is None or dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Missing or unsorted dates")
    frame = frame.loc[dates.dt.strftime("%Y-%m-%d") <= FINAL].reset_index(drop=True)
    engine = _forecast_engine(lot, (path.name, frame), 0)
    if len(frame) != len(engine.data):
        raise ValueError("Incomplete history")
    days = history_dates(engine.data).dt.strftime("%Y-%m-%d").tolist()
    if days[-1] != FINAL:
        raise ValueError("Missing final draw")
    return lot, days, engine._draw_matrix, training_cutoffs(engine.data), engine.audit["hash"]


def load_cases(archive, game, dates, digest):
    """Verify matched prices, time stamps and the pre-cut decision used by Auto."""
    if fingerprint(archive) != ARCHIVE_HASH:
        raise ValueError("Use the original 24.12.2026 Auto control archive")
    output = []
    with ZipFile(archive) as z:
        def read(folder, name):
            return json.loads(z.read(f"rulare/{folder}/{name}"))
        for path in sorted(z.namelist()):
            if not path.startswith("rulare/fixed/") or not path.endswith(".json"):
                continue
            name = path.split("/")[-1]
            fixed = read("fixed", name)
            if fixed["game"] != game:
                continue
            auto, simple = read("protected", name), read("manual", name)
            tariff = fixed["tariff"]
            day = DOUBLE if tariff == DOUBLE else None
            price = fixed["budget_bani"]
            quote = simple_quote(game, price/100, day)
            if (fixed["dates"] != dates[-len(fixed["dates"]):] or fixed["history_hash"] != digest
                or quote["variants"] != simple["variants"] or quote["price_bani"] != simple["price_bani"]
                or not auto["price_bani"] <= auto["budget_bani"] == price == simple["budget_bani"]):
                raise ValueError("Mismatched benchmark")
            controls = {}
            for key, plan in (("auto", auto), ("simple", simple), ("fixed", fixed)):
                wf = plan.get("walk_forward", {})
                proof = plan.get("proof") or wf.get("auto_comparison", wf)["joint_selection"]
                held = proof["validation"]
                cutoff = proof["recent_start"]
                v = held["selected_series"]
                if (len(v) != len(fixed["dates"]) - cutoff or min(v) < 0 or held["calibration"]["evaluated"] != cutoff
                        or fixed["dates"][cutoff-1] == fixed["dates"][cutoff]):
                    raise ValueError("Invalid comparison window")
                controls[key] = dict(series=v, counts=proof["selected_counts"],
                                     key=held["calibration"]["selected"], full=proof["selected_hits"])
            if len({len(v["series"]) for v in controls.values()}) != 1:
                raise ValueError("Unpaired control dates")
            output.append(dict(code=fixed["code"], tariff=tariff, price=price, n=quote["variants"],
                               simple_cost=quote["price_bani"], fixed_n=fixed["rows"], controls=controls,
                               auto_cost=auto["price_bani"], auto_mode=auto["budget_mode"]))
    if len(output) != {"6/49": 14, "5/40": 32, "joker": 20}[game]:
        raise ValueError("Incomplete price grid")
    return sorted(output, key=lambda x: (x["tariff"] != "standard", x["price"]))


def shapes(game, cases):
    result = {}
    for case in cases:
        code = case["code"]
        if case["tariff"] == "standard":
            layout, = recommend_games(case["price"]/100, FOUR_PLUS, game,
                                      **official_layout_options(SINGLE_SCHEME_MODE))
            width = scoring_width(layout)
            slots = played_joker_slots(layout, 2) if game == "joker" else 0
            recipe = positional_recipe(layout, width, slots)
            if not recipe.complete or budget_plan_scheme(layout).code != code:
                raise ValueError("Uncertified ticket shape")
            shape = recipe.place(range(1, width+1), tuple(range(1, slots+1)))
            rows = main_rows(shape)
            counts = [covered(game, rows, k) for k in (4, 5)]
            if len(set(map(tuple, rows))) != len(rows) or counts != case["controls"]["fixed"]["counts"]:
                raise ValueError("Paid scheme coverage mismatch")
            result[code] = (layout, width, np.array(rows) - 1, counts)
        layout, width, positions, _ = result[code]
        if (case["price"] != effective_price_bani(layout, DOUBLE if case["tariff"] == DOUBLE else None)
                or case["fixed_n"] != len(positions)):
            raise ValueError("Paid variant count or price mismatch")
    return result


def prepare(game, root, archive, out):
    lot, dates, matrix, bounds, digest = load_history(game, root)
    indices = daily_starts(bounds)
    start, first = map(int, (indices[-DAYS], indices[-DAYS-WARM_UP]))
    cases = load_cases(archive, game, dates, digest)
    designs = shapes(game, cases)
    meta = dict(game=game, dates=dates[start:], start=start, histories=len(matrix),
                digest=digest, cases=cases, maximum=lot.max_n, draw=lot.draw_n, pick=lot.pick_n,
                blocks=(indices[-DAYS::200]-start).tolist() + [len(dates)-start])
    ranks = rankings(matrix, lot.max_n, bounds, first, start)
    # A shorter history must reproduce the forecast made for its next complete day.
    check = int(indices[-200])
    earlier = rankings(matrix[:check], lot.max_n, bounds[:check], first, start)
    for k in ranks:
        if not np.array_equal(earlier[k], ranks[k][:check-start+1]):
            raise ValueError(f"Prefix mismatch {game} {k}")
    label = game.replace("/", "")
    (out / f"{label}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out / f"{label}.npz", draws=matrix[start:], **ranks,
                        **{f"code_{c}": v[2] for c, v in designs.items()})
    return game, start, dates[start], len(dates)-start, len(cases)


def counts(values):
    return [int(np.count_nonzero(np.asarray(values) >= k)) for k in (4, 5)]


def chunks(values, edges):
    return [values[i:j] for i, j in zip(edges, edges[1:])]


def packed_scores(placed, flags, ns):
    """Reuse prefixes only after constructing the actual paid rows for each date."""
    largest = max(ns)
    best = np.empty((len(flags), len(ns)), dtype=np.uint8)
    for i, indicator in enumerate(flags):
        package = placed(i)
        if len(package) != largest or len(set(package)) != largest:
            raise ValueError("Duplicate or missing row")
        grades = indicator[np.asarray(package)].sum(axis=1)
        best[i] = np.maximum.accumulate(grades)[np.asarray(ns)-1]
    return best


def evaluate(game, method, out):
    from covering.lr_orthogonal import orthogonal_rows
    label = game.replace("/", "")
    meta = json.loads((out / f"{label}.json").read_bytes())
    with np.load(out / f"{label}.npz", allow_pickle=False) as arrays:
        draws, ranks = arrays["draws"], arrays[method].tolist()
        designs = {int(k[5:]): arrays[k] for k in arrays.files if k.startswith("code_")}
    size, pick, draw = meta["maximum"], meta["pick"], meta["draw"]
    universe = comb(size, draw)
    n = len(draws)
    flags = np.zeros((n, size+1), dtype=np.uint8)
    np.put_along_axis(flags, draws, 1, axis=1)
    top = np.take_along_axis(flags, np.asarray(ranks[:-1])[:, :10], axis=1).sum(axis=1)
    frequency = draw * 10 / size
    blocks = chunks(top, meta["blocks"])
    summary = dict(key=f"{game}:{method}:top", game=game, method=method, n=n, top=top.tolist(),
                   observed=int(top.sum()), expected=n*frequency, positive=sum(int(x.mean() > frequency) for x in blocks),
                   block_totals=[int(x.sum()) for x in blocks], p=total_tail(n, size, 10, draw)[int(top.sum())])
    results = {}
    pools = {}
    for code, positions in designs.items():
        w = int(positions.max())+1
        if w not in pools:
            pools[w] = np.asarray([sorted(select_ranked_lr_pool(order, w)) for order in ranks])
        marked = np.take_along_axis(flags, pools[w][:-1], axis=1)
        hits = marked[:, positions].sum(axis=2).max(axis=1)
        package = pools[w][-1][positions].tolist()
        results[f"fixed:{code}"] = dict(peak=hits.tolist(), pool=marked.sum(axis=1).tolist(), width=w,
                                        paid=len(package), rows=package)
    ns = sorted({case["n"] for case in meta["cases"]})
    for tag, produce in (("balanced", simple_rows), ("orthogonal", orthogonal_rows)):
        best = packed_scores(lambda i: produce(game, ranks[i], max(ns)), flags, ns)
        future = produce(game, ranks[-1], max(ns))
        for col, width in enumerate(ns):
            package = list(future[:width])
            if list(produce(game, ranks[-1], width)) != package:
                raise ValueError("Unstable prefix")
            results[f"{tag}:{width}"] = dict(peak=best[:, col].tolist(), paid=width, rows=package)
    for key, item in results.items():
        rows = item.pop("rows")
        item["coverage"] = [covered(game, rows, k) for k in (4, 5)]
        item["key"] = f"{game}:{method}:{key}"
        item["counts"] = counts(item["peak"])
        if key.startswith("fixed:"):
            upper = item["coverage"][1]/universe
        else:
            upper = min(1., item["paid"] * sum(hypergeom(size, pick, draw)[5:]))
        item["p_upper"] = upper
        item["p"] = binomial_tail(n, upper, item["counts"][1])
        item["periods"] = [counts(part) for part in chunks(item["peak"], meta["blocks"])]
    record = dict(top=summary, packages=results)
    (out / f"{label}_{method}.json").write_text(json.dumps(record), encoding="utf8")
    return game, method, len(results)
