"""Audit paid LR layouts and replay the same historical window in two checkouts.

Run this file with the desired checkout as current directory. Use distinct,
isolated LOTO_RUNTIME_DIR values. No predictions or decisions are published.
"""

import argparse
from datetime import datetime
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Running from either checkout also lets Windows subprocesses import the same engine.
project = Path.cwd() if Path("covering/lr_budget.py").is_file() else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project))

from covering.lr_budget import FOUR_PLUS, recommend_games
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme
from loto_enterprise.core.lr_played_portfolio import expand_plan, ticket_codes
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward


CASES = {
    "6/49": (528.50, 1952.50),
    "5/40": (865.50, 1320.50, 1430.50, 1635.50, 1680.50, 2260.50),
    "joker": (407, 897),
}

# One case per distinct paid Auto layout improved over a0f2e04. These prices
# are for the offline audit only. Production searches the live catalogue.
REBALANCED_CASES = {
    "6/49": (1072.50,),
    "5/40": (
        1780.50, 2215.50, 2305.50, 2440.50, 2490.50, 2590.50, 2605.50, 2810.50,
        2850.50, 2955.50, 3675.50, 3915.50, 3990.50, 4025.50, 4650.50,
    ),
    "joker": (
        358, 358.50, 365.50, 428.50, 435, 435.50, 442.50, 484, 491, 498, 526.50,
        582, 582.50, 589.50, 1652.50,
    ),
}


def direct_counts(lot, plan):
    """Independently intersect every possible pool subset with the terminal rows."""
    played = expand_plan(plan)
    assert played.paid == len(played.variants) == plan["variants"]
    assert played.price_bani == plan["price_bani"] == plan["budget_bani"]
    width = len(played.pool)
    assert played.pool == set(range(1, width + 1))
    masks = np.array([sum(1 << (x - 1) for x in row) for row, _, _ in played.variants], dtype=np.uint32)
    bonus = np.array([j for _, j, _ in played.variants]) if lot.geo.second else None
    counts = {t: 0 for t in range(3, lot.pick_n + 1)}
    by_size = {}
    any_prize = two_j = 0
    for h in range(min(lot.draw_n, width) + 1):
        outcomes = np.fromiter(
            (sum(1 << i for i in subset) for subset in combinations(range(width), h)),
            dtype=np.uint32, count=comb(width, h),
        )
        weight = comb(lot.max_n - width, lot.draw_n - h)
        hist = np.zeros(lot.pick_n + 1, dtype=np.int64)
        for start in range(0, len(outcomes), 2048):
            hits = np.bitwise_count(outcomes[start:start + 2048, None] & masks)
            best = hits.max(axis=1)
            hist += np.bincount(best, minlength=len(hist))
            if bonus is not None:
                any_prize += weight * lot.geo.second.max_n * int((best >= 3).sum())
                for ball in np.unique(bonus):
                    same_ball = hits[:, bonus == ball]
                    any_prize += weight * int(((best < 3) & (same_ball.max(axis=1) >= 1)).sum())
                    two_j += weight * int((same_ball == 2).any(axis=1).sum())
        assert hist.sum() == comb(width, h)
        by_size[h] = hist.tolist()
        for t in counts:
            counts[t] += weight * int(hist[t:].sum())
    assert counts[4] == plan["attained"] and plan["denominator"] == comb(lot.max_n, lot.draw_n)
    return dict(width=width, by_size=by_size, counts=counts, denominator=plan["denominator"],
                joker_any=any_prize, joker_two=two_j)


def replay(game, price, window, through=None):
    lot = require_lottery(game, "RO")
    plan, = recommend_games(price, FOUR_PLUS, game, single_scheme=True)
    profile = direct_counts(lot, plan)
    data = pd.read_csv(lot.csv)
    if through is not None:
        dates = pd.to_datetime(data["date"], format="%d-%m-%Y")
        data = data.loc[dates <= through].reset_index(drop=True)
    if window:
        data = data.tail(window).reset_index(drop=True)
    report = validate_lr_walk_forward(
        game, data, budget_lei=price, objective=FOUR_PLUS, scheme=budget_plan_scheme(plan).code,
        inverse=False, restricted=False, dynamic=True, lookback=100, hit_target=4, joker_size=2,
        depth=30, replay_policy="fixed", budget_mode=plan["budget_mode"],
    )
    summary = report["summary"]
    assert report["history_rows"] == len(data)
    assert report["portfolio_refinement"]["complete"] and summary["infeasible"] == 0
    assert summary["rows"] == summary["objective_evaluated"] == summary["evaluated"]
    assert summary["total_cost_bani"] == summary["evaluated"] * plan["price_bani"]
    codes = ticket_codes(plan["tickets"])
    checks = []
    for row in report["draws"]:
        assert ticket_codes(row["tickets"]) == codes
        assert row["price_bani"] == plan["price_bani"] and row["paid_variants"] == plan["variants"]
        assert row["duplicates"] == 0 and row["training_rows"] > 0
        cutoff = datetime.strptime(data.iloc[row["training_rows"] - 1]["date"], "%d-%m-%Y")
        assert cutoff.date().isoformat() < row["date"]
        checks.append((row["date"], row["numbers"], row["joker_drawn"], row["training_rows"]))
    return dict(game=game, price=price, codes=codes, variants=plan["variants"], **profile,
                summary=summary, history=report["history_hash"], training_end=report["training_end"],
                evaluation=hashlib.sha256(json.dumps(checks).encode()).hexdigest())


def compare(before_path, after_path):
    """Check that the two runs concern identical draws, stakes and validation cutoffs."""
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]

    baseline, current = read(before_path), read(after_path)
    assert baseline and len(baseline) == len(current)
    for old, new in zip(baseline, current, strict=True):
        assert all(old[k] == new[k] for k in (
            "game", "price", "variants", "denominator", "history", "training_end", "evaluation",
        ))
        assert len(old["codes"]) == len(new["codes"])
        assert all(new["counts"][t] >= value for t, value in old["counts"].items())
        assert new["counts"]["4"] > old["counts"]["4"]
        assert new["joker_any"] >= old["joker_any"] and new["joker_two"] >= old["joker_two"]
        assert old["summary"]["total_cost_bani"] == new["summary"]["total_cost_bani"]
        print(new["game"], new["price"], old["codes"], "->", new["codes"],
              old["summary"]["ticket_4plus"], "->", new["summary"]["ticket_4plus"])
    for key in ("evaluated", "pool_4plus", "ticket_3plus", "ticket_4plus", "ticket_5plus",
                "ticket_6plus", "any_prize_hits", "paid_winning_variants", "fallback_draws"):
        print(key, sum(r["summary"][key] for r in baseline), "->", sum(r["summary"][key] for r in current))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebalance", action="store_true", help="Audit the rebalanced layouts against a0f2e04")
    parser.add_argument("--through", type=datetime.fromisoformat, help="Last included draw date (YYYY-MM-DD)")
    parser.add_argument("--window", type=int, default=0, help="Positive number of recent rows or 0 for the full archive")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        sys.exit(0)
    if args.window < 0:
        parser.error("--window must be nonnegative")
    cases = REBALANCED_CASES if args.rebalance else CASES
    for game, budgets in cases.items():
        for budget in budgets:
            print(json.dumps(replay(game, budget, args.window, args.through)), flush=True)
