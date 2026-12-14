"""One fixed 6/49 strategy, replayed before each draw date and on the live prefix."""

from collections import Counter
from math import comb

import numpy as np

from covering.diverse_649 import DIVERSE_MODE, coverage_counts, diverse_rows, simple_tickets
from covering.lr_budget import FOUR_PLUS, SINGLE_SCHEME_MODE, budget_in_lei
from covering.lr_pool_ranking import rank_lr_pool
from covering.lr_portfolio import cost_bani
from covering.lr_schemes import scheme_numerators, scheme_tickets
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.benchmark.methods_compact import score_compact_multiscale_shrink
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine, playable_plan_order
from loto_enterprise.core.lr_played_portfolio import expand_plan, ticket_codes
from loto_enterprise.core.pair_rank_649 import PairRank649


def diverse_price(plan):
    """Compare only an Auto reference of 12 paid rows against the same 12-row stake."""
    if (plan.get("game") != "6/49" or plan.get("objective") != FOUR_PLUS
            or plan.get("budget_mode") != SINGLE_SCHEME_MODE or plan.get("variants") != 12
            or ticket_codes(plan["tickets"]) != [[48]]):
        return None
    lot = require_lottery("6/49", "RO")
    price = cost_bani(12, 12, round(lot.price * 100), lot.per_ticket)
    if price > plan["budget_bani"]:
        return None
    reference = scheme_numerators(resolve_lr_scheme("6/49", 48, 9))
    best = coverage_counts()
    if (sum(best[4:]) <= plan["attained"] or sum(best[4:]) <= reference[4]
            or any(sum(best[k:]) < reference[k] for k in range(3, 7))):
        return None
    return price


def _results(histogram):
    return {"exactly_one": histogram[1], **{
        f"ticket_{k}plus": sum(histogram[h] for h in range(k, 7)) for k in range(3, 7)
    }}


def _replay(matrix, cutoffs, lookback):
    """A fixed test period, no search for a winning split or a winning subset.

    Compare the same 12 rows of code 48 under two rankings, then change only
    the layout. Refresh before every day, including the first day of the test.
    """
    starts = list(dict.fromkeys(cutoffs))
    if len(starts) < 2:
        raise ValueError("Validarea perechilor necesită cel puțin două zile de extrageri.")
    split = len(starts) * 7 // 10
    scheme = resolve_lr_scheme("6/49", 48, 9)
    state = PairRank649()
    left = 0
    hits = {name: Counter() for name in ("multiscale_48", "pairs_48", "pairs_simple")}
    bounds = np.asarray(cutoffs)
    for day, stop in enumerate([*starts, len(matrix)]):
        if day:
            state.add_day(matrix[starts[day - 1]:stop])
        if day < split:
            continue
        # Round the lookback out to the start of a complete day, never into
        # the target day. Drop whole old days as the window advances.
        wanted = stop - max(1, int(stop * (lookback / 100)))
        while left + 1 < day and starts[left + 1] <= wanted:
            state.remove_day(matrix[starts[left]:starts[left + 1]])
            left += 1
        if day == len(starts):
            break
        begin = starts[left]
        scores = score_compact_multiscale_shrink(
            matrix[begin:stop], 49, history_cutoffs=bounds[begin:stop] - begin,
        )
        layouts = {
            "multiscale_48": scheme_tickets(scheme, rank_lr_pool(scores, 9)),
            "pairs_48": scheme_tickets(scheme, state.pool()),
            "pairs_simple": diverse_rows(state.ranking()),
        }
        end = starts[day + 1] if day + 1 < len(starts) else len(matrix)
        for draw in matrix[stop:end]:
            actual = set(draw)
            for name, rows in layouts.items():
                hits[name][max(len(actual.intersection(row)) for row in rows)] += 1
    return state, starts[split], len(starts) - split, {k: _results(v) for k, v in hits.items()}


def _forecast(plan, price, source, lookback):
    """The LR decision remains a reference only. Rebuild all evidence for the simple tickets."""
    lot = require_lottery("6/49", "RO")
    if source is None:
        raise ValueError("Lipsește istoricul 6/49 pentru clasamentul perechilor.")
    engine = _forecast_engine(lot, source, 100, expected_hash=plan.get("forecast", {}).get("history_hash"))
    frame = engine.data
    dates = history_dates(frame)
    if dates is None or engine.audit.get("invalid_draw_rows_dropped"):
        raise ValueError("Validarea perechilor cere extrageri complete, cu date calendaristice.")
    if not 0 < lookback <= 100:
        raise ValueError("Procentul de istoric pentru perechi trebuie să fie între 0 și 100, exclusiv 0.")
    state, start, days, comparison = _replay(engine._draw_matrix, training_cutoffs(frame), lookback)
    ranking = state.ranking()
    counts = coverage_counts()
    evaluated = len(frame) - start
    summary = {
        **comparison["pairs_simple"], "training_rows": start, "days": days,
        "evaluated": evaluated, "rows": evaluated, "first_date": dates.iloc[start].date().isoformat(),
        "last_date": dates.iloc[-1].date().isoformat(), "total_cost_bani": price * evaluated,
        "paid_variants": 12 * evaluated, "distinct_variants": 12 * evaluated, "duplicate_variants": 0,
        "objective_hits": comparison["pairs_simple"]["ticket_4plus"], "objective_evaluated": evaluated,
    }
    method = "pair_max_649"
    history_hash = engine.audit["hash"]
    settings = {
        "budget_mode": DIVERSE_MODE, "budget_lei": budget_in_lei(plan["budget_bani"]),
        "objective": FOUR_PLUS, "lookback": lookback, "replay_policy": "daily",
        "selection_policy": method, "test_percent_days": 30, "scheme": None,
    }
    forecast = {
        "pool": list(range(1, 50)), "ranking": ranking, "code": None, "rows": len(frame),
        "date": summary["last_date"], "filename": source[0], "history_hash": history_hash,
        "history_sha256": engine.audit["history_sha256"], "inverse": False, "dynamic": True,
        "max_consecutive_run": 2, "selection_policy": method,
        "selection": {"method": method, "fallback": False, "leaders": state.leaders()},
    }
    candidate = {
        "game": lot.game_id, "game_name": lot.name, "objective": FOUR_PLUS,
        "budget_bani": plan["budget_bani"], "budget_mode": DIVERSE_MODE,
        "price_bani": price, "tickets": simple_tickets(ranking), "variants": 12,
        "attained": sum(counts[4:]), "denominator": comb(49, 6), "upper": None, "optimal": False,
        "forecast": forecast,
        "walk_forward": {
            "game": lot.game_id, "source": source[0], "scheme_code": None, "settings": settings,
            "history_hash": history_hash, "price_bani": price, "variants": 12, "summary": summary,
            "comparison": comparison,
        },
    }
    expand_plan(candidate)
    return candidate


def diversify_auto(plans, inputs):
    """A different method must never inherit validation of the reference code."""
    result = []
    for plan in plans:
        price = diverse_price(plan)
        if price is not None:
            source = inputs["histories"]["6/49"]
            plan = _forecast(plan, price, source, inputs["lookback"])
        result.append(plan)
    return sorted(result, key=playable_plan_order)
