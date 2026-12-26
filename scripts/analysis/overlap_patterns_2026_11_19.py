"""Replay five overlap hypotheses on complete draw dates, without touching production state.

Run from the repository with python -m scripts.analysis.overlap_patterns_2026_11_19
or supply --output PATH to save a deterministic JSON snapshot.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from math import comb, log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from covering.lr_schemes import _best_position
from covering.lr_selection import lr_scheme_signature, resolve_lr_scheme
from loto_enterprise.benchmark import overlap_patterns as model
from loto_enterprise.core.draw_validation import valid_draw_matrix
from loto_enterprise.core.history import chronological_history, history_dates
from loto_enterprise.core.lotteries import GAMES, lottery_by_bench_key
from loto_enterprise.core.pool_selection import select_pool_from_scores

ROOT = Path(__file__).resolve().parents[2]
WARMUP = 16
BLOCK_DAYS = 64
SEED = 20261119
ALPHA = 0.05
RO_CODES = {"6/49": 48, "joker": 24, "5/40": 16}
THRESHOLDS = (3, 4, 5)
PROTOCOL = {
    "date": "2026-11-19",
    "expert_names": model.PATTERN_NAMES,
    "warmup_dates": WARMUP,
    "test": "Last 30% (rounded up) of distinct dates after the initial 16. Learn from all earlier dates. "
            "Every draw on a given date receives the same forecast before any update from that date.",
    "model": "Five overlap distributions relative to the previous 1st, 2nd and 4th draw dates, numerical "
             "neighbors of the 1st, and the hottest third in the last 16 dates. Each histogram is "
             "stratified by reference size, with prior mass of 64 uniform draws. The full-draw probability "
             "is uniform conditional on overlap count. Expert weights learn on preceding dates.",
    "evidence": "Average likelihood ratio across draws of a date, then multiply across dates. Start test "
                "capital at 1, retaining fitted weights and histograms from training. Under conditionally "
                "uniform draws given prior dates, the date-average remains valid even for dependent draws "
                "on the same date. Natural logs. Threshold 14/0.05 across registered urns, using the maximum "
                "since the split including the initial log value 0. Expert components and hit counts are "
                "descriptive. Source histories were previously studied; this is an exploratory replay.",
    "geometry": "Official Romanian 6/49 code 48, Joker code 24, 5/40 code 16; K10 pool abroad; "
                "Joker second drum top-1. Both arms use canonical pool selection (ties favor larger ball, "
                "at most two consecutive numbers). Pool hits count all drawn main balls, including six "
                "at 5/40. A ticket outcome counts one draw with at least one qualifying official variant. "
                "Joker main counts exclude the second drum. No prize category or amount is inferred.",
    "baseline": "Raw unweighted ball counts on every previous row, all dates strictly earlier. "
                "The production scorer named frequency uses recency weighting. Uniform expectations "
                "use exact finite-population combinatorics for the same pool and official scheme.",
    "ticket_evidence": "Three official schemes vs raw frequency on best-ticket 5+, plus Joker Urna 2 top-1. "
                       "Compute the within-date mean difference in indicators. Mix equally the capital "
                       "processes with fixed stakes 0.2, 0.5, 0.8. Family of four, threshold 80. "
                       "Under uniform draws given the past and date size, both arms have identical "
                       "conditional success probability by relabelling pool positions.",
    "controls": "For each registered stream shuffle complete days within consecutive blocks of 64 dates "
                "and within strata of equal row count. Shuffle training and test independently so no "
                "draw crosses the split. One seeded permutation per series; diagnostic, not a p-value. "
                "Artificial 6/49: 600 days, exactly three repeats from the previous day, and a separate "
                "600-day independent uniform sequence; seeds fixed. Identical forward evaluation.",
    "seed": SEED,
    "shuffle_block_dates": BLOCK_DAYS,
    "alpha": ALPHA,
    "ticket_e_threshold": 4 / ALPHA,
}


def test_start(n_dates):
    if n_dates <= WARMUP:
        raise ValueError("Insufficient distinct draw dates")
    return WARMUP + (n_dates - WARMUP) * 7 // 10


def read_series(lottery, second):
    content = (ROOT / lottery.csv).read_bytes()
    frame = chronological_history(pd.read_csv(BytesIO(content)))
    size = lottery.geo.second.draw_n if second else lottery.draw_n
    universe = lottery.geo.second.max_n if second else lottery.max_n
    columns = list(lottery.geo.second.columns) if second else [f"n{i}" for i in range(1, size + 1)]
    matrix, valid = valid_draw_matrix(frame, columns, draw_n=size, max_num=universe)
    dates = history_dates(frame)
    if dates is None or not valid.all():
        raise ValueError(f"Invalid dated history: {lottery.csv}")
    days, starts = np.unique(dates.to_numpy().astype("datetime64[D]"), return_index=True)
    return days, np.split(matrix, starts[1:]), universe, sha256(content).hexdigest()


def permuted_groups(groups, split, key):
    """Permute whole same-size days, preserving local era, test boundary and within-day structure."""
    key_seed = int.from_bytes(sha256(key.encode("utf-8")).digest()[:4], "big")
    rng = np.random.default_rng([SEED, key_seed])
    result = list(groups)
    for first, last in ((0, split), (split, len(groups))):
        for start in range(first, last, BLOCK_DAYS):
            strata = {}
            for index in range(start, min(start + BLOCK_DAYS, last)):
                strata.setdefault(len(groups[index]), []).append(index)
            for indices in strata.values():
                for dest, source in zip(indices, rng.permutation(indices), strict=True):
                    result[dest] = groups[source]
    return result


def scheme_info(lottery, second):
    if second or not lottery.is_romanian:
        return (1 if second else 10), None, None
    scheme = resolve_lr_scheme(lottery.geometry, RO_CODES[lottery.geometry])
    # Ascending real pool positions match the official terminal mapping.
    best = np.array([_best_position(scheme, mask)[1] for mask in range(1 << scheme.n)])
    info = {"code": scheme.code, "variants": scheme.size, "label": lottery.geometry,
            "signature": lr_scheme_signature(lottery.geometry, scheme.code)}
    return scheme.n, info, best


def pool_from_scores(scores, size):
    pool = select_pool_from_scores(dict(enumerate(scores, start=1)), size, set(), max_num=len(scores),
                                   max_consecutive_run=2)
    if len(pool) != size:
        raise ValueError("A scored pool has the wrong size")
    return pool


def observed_hits(pool, rows, universe, best):
    bits = np.zeros(universe + 1, dtype=np.int64)
    bits[pool] = 1 << np.arange(len(pool))
    masks = bits[rows].sum(axis=1)
    return np.bitwise_count(masks), best[masks] if best is not None else None


def summarize_hits(pools, tickets, single):
    pools = np.concatenate(pools)
    tickets = np.concatenate(tickets) if tickets else None
    return {"pool_hit_sum": int(pools.sum()), "pool_mean": float(pools.mean()),
            "top1": int(np.count_nonzero(pools)) if single else None,
            **{f"pool_{t}plus": int(np.count_nonzero(pools >= t)) if not single else None
               for t in THRESHOLDS},
            **{f"ticket_{t}plus": int(np.count_nonzero(tickets >= t)) if tickets is not None else None
               for t in THRESHOLDS}}


def uniform_hits(universe, draw_size, pool_size, n_rows, best):
    """Uniform draw probability of each exact pool-position hit mask."""
    denominator = comb(universe, draw_size)
    total_mass = 0
    expected_pool = dict.fromkeys(THRESHOLDS, 0)
    expected_tickets = dict.fromkeys(THRESHOLDS, 0)
    for mask in range(1 << pool_size):
        hits = mask.bit_count()
        outside = draw_size - hits
        if not 0 <= outside <= universe - pool_size:
            continue
        mass = comb(universe - pool_size, outside)
        total_mass += mass
        for threshold in THRESHOLDS:
            if hits >= threshold:
                expected_pool[threshold] += mass
            if best is not None and best[mask] >= threshold:
                expected_tickets[threshold] += mass
    if total_mass != denominator:
        raise ValueError("Incomplete uniform probability mass")
    mean = pool_size * draw_size / universe
    single = draw_size == pool_size == 1
    return {"pool_hit_sum": n_rows * mean, "pool_mean": mean,
            "top1": n_rows * mean if single else None,
            **{f"pool_{t}plus": n_rows * value / denominator if not single else None
               for t, value in expected_pool.items()},
            **{f"ticket_{t}plus": n_rows * value / denominator if best is not None else None
               for t, value in expected_tickets.items()}}


def paired_success(model_hits, frequency_hits, dates, threshold):
    """Compare equal-budget success rates, allowing dependence between rows of a day."""
    stakes = np.array([0.2, 0.5, 0.8])
    log_capital = np.zeros(len(stakes))
    log_e, peak, crossing = 0.0, 0.0, None
    wins, losses = 0, 0
    for a, b, day in zip(model_hits, frequency_hits, dates, strict=True):
        a, b = a >= threshold, b >= threshold
        gained = int(np.count_nonzero(a & ~b))
        lost = int(np.count_nonzero(b & ~a))
        wins += gained
        losses += lost
        daily_difference = (gained - lost) / len(a)
        log_capital += np.log1p(stakes * daily_difference)
        maximum = float(log_capital.max())
        log_e = maximum + log(float(np.exp(log_capital - maximum).mean()))
        peak = max(peak, log_e)
        if crossing is None and log_e >= log(PROTOCOL["ticket_e_threshold"]):
            crossing = str(day)
    return {"target": threshold, "model_only": wins, "frequency_only": losses,
            "log_e": log_e, "peak_log_e": peak, "first_crossing": crossing}


def replay(days, groups, universe, pool_size, best, threshold, *, measure_hits):
    split = test_start(len(days))
    draw_size = groups[0].shape[1]
    detector = model.OverlapPatternDetector(universe, draw_size)
    frequency = np.zeros(universe, dtype=np.int64)
    pool_hits = {"model": [], "frequency": []}
    ticket_hits = {"model": [], "frequency": []}
    peak, crossing = 0.0, None
    peak_date = None
    for idx, (day, rows) in enumerate(zip(days, groups, strict=True)):
        if idx == split:
            detector.reset_evidence()
        if idx >= split and measure_hits:
            for name, scores in (("model", detector.predict()), ("frequency", frequency)):
                pool = pool_from_scores(scores, pool_size)
                hits, tickets = observed_hits(pool, rows, universe, best)
                pool_hits[name].append(hits)
                if tickets is not None:
                    ticket_hits[name].append(tickets)
        detector.observe(day, rows)
        if idx >= split:
            log_e = float(detector.log_evidence)
            if log_e > peak:
                peak, peak_date = log_e, str(day)
            if crossing is None and log_e >= log(threshold):
                crossing = str(day)
        if measure_hits:
            frequency += np.bincount(rows.ravel(), minlength=universe + 1)[1:]
    result = {
        "start": str(days[split]), "end": str(days[-1]),
        "dates": len(days) - split, "draws": sum(map(len, groups[split:])),
        "log_e": float(detector.log_evidence), "peak_log_e": peak, "peak_date": peak_date,
        "first_crossing": crossing,
        "expert_log_e": dict(zip(model.PATTERN_NAMES, map(float, detector.expert_log_evidence), strict=True)),
    }
    if measure_hits:
        single = pool_size == draw_size == 1
        for name in pool_hits:
            result[name] = summarize_hits(pool_hits[name], ticket_hits[name], single)
        result["uniform"] = uniform_hits(universe, draw_size, pool_size, result["draws"], best)
        if best is not None or single:
            daily = pool_hits if single else ticket_hits
            result["paired"] = paired_success(daily["model"], daily["frequency"], days[split:], 1 if single else 5)
    return result


def study_game(item):
    key, threshold = item
    lottery = lottery_by_bench_key(key)
    if lottery is None:
        raise ValueError(f"Unregistered stream: {key}")
    second = key == lottery.bench_key_urna2
    days, groups, universe, digest = read_series(lottery, second)
    pool_size, scheme, best = scheme_info(lottery, second)
    shuffled = permuted_groups(groups, test_start(len(days)), key)
    return {
        "key": key, "name": lottery.display + (" · Urna 2" if second else ""),
        "csv": lottery.csv, "csv_sha256": digest, "history_draws": sum(map(len, groups)),
        "history_dates": len(days), "universe": universe, "draw_size": groups[0].shape[1],
        "pool_size": pool_size, "scheme": scheme,
        "real": replay(days, groups, universe, pool_size, best, threshold, measure_hits=True),
        "shuffled": replay(days, shuffled, universe, pool_size, best, threshold, measure_hits=False),
    }


def synthetic_control(planted, threshold):
    rng = np.random.default_rng([SEED, int(planted)])
    balls = np.arange(1, 50)
    groups = []
    for _ in range(600):
        if groups and planted:
            previous = groups[-1][0]
            row = np.r_[rng.choice(previous, 3, replace=False),
                        rng.choice(np.setdiff1d(balls, previous), 3, replace=False)]
        else:
            row = rng.choice(balls, 6, replace=False)
        groups.append(row.reshape(1, 6))
    days = np.datetime64("2000-01-01") + np.arange(len(groups))
    return replay(days, groups, 49, 9, None, threshold, measure_hits=True)


def code_digest(path):
    # Hash LF-normalized text to permit identical Git checkouts on Windows and Unix.
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON path (stdout if omitted)")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    keys = [key for lottery in GAMES for key in lottery.bench_keys]
    threshold = len(keys) / ALPHA
    items = [(key, threshold) for key in keys]
    if args.workers == 1:
        series = list(map(study_game, items))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            series = list(pool.map(study_game, items))
    report = {
        "protocol": {**PROTOCOL, "e_threshold": threshold, "series_count": len(keys),
                     "script_sha256": code_digest(Path(__file__)), "model_sha256": code_digest(Path(model.__file__))},
        "series": series,
        "positive_control": synthetic_control(True, threshold),
        "uniform_control": synthetic_control(False, threshold),
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is None:
        print(encoded)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as staging:
            staged = Path(staging) / "report.json"
            staged.write_text(encoded + "\n", encoding="utf-8", newline="\n")
            staged.replace(args.output)


if __name__ == "__main__":
    main()
