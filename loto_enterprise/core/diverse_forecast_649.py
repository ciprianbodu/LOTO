"""Compare 6/49 rankings on the exact simple rows offered for a draw."""

from collections import Counter
from datetime import timedelta
from math import comb, isclose

from covering.diverse_649 import DIVERSE_MODE, SPECIAL_PRICES_BANI, coverage_counts, diverse_rows, simple_tickets
from covering.lr_budget import FOUR_PLUS, SINGLE_SCHEME_MODE, budget_in_lei
from covering.lr_pool_ranking import rank_lr_pool, select_ranked_lr_pool
from covering.lr_portfolio import cost_bani
from covering.lr_schemes import scheme_numerators, scheme_tickets
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.benchmark.methods_compact import _daily_rates, _multiscale_scores
from loto_enterprise.benchmark.pattern_probabilities import evaluate_patterns
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import GAMES, require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine, playable_plan_order
from loto_enterprise.core.lr_played_portfolio import evaluation_contract, ticket_codes
from loto_enterprise.core.pair_rank_649 import PairRank649
from loto_enterprise.core.ranking import rank_by_score
from loto_enterprise.core.score_validation import has_usable_score_variance


def live_simple_day():
    from loto_enterprise.core.lr_prospective import _clock, draw_target
    now = _clock()
    return draw_target(now, now.date() - timedelta(days=1))[0].isoformat()


def _unit_price(target_day):
    return SPECIAL_PRICES_BANI.get(target_day, round(require_lottery("6/49", "RO").price * 100))


def reference_price(plan, target_day):
    return cost_bani(plan["variants"], 1, _unit_price(target_day), 3)


def diverse_price(plan, target_day=None):
    offer = simple_offer(plan, target_day)
    return offer[1] if offer is not None else None


def simple_offer(plan, target_day=None):
    """Compare to code 48. A special tariff may require a smaller layout."""
    if (plan.get("game") != "6/49" or plan.get("objective") != FOUR_PLUS
            or plan.get("budget_mode") != SINGLE_SCHEME_MODE or plan.get("variants") != 12
            or ticket_codes(plan["tickets"]) != [[48]]):
        return None
    lot = require_lottery("6/49", "RO")
    unit = _unit_price(target_day)
    variants = 12
    price = cost_bani(variants, variants, unit, lot.per_ticket)
    if price > plan["budget_bani"] and target_day in SPECIAL_PRICES_BANI:
        variants = 10
        price = cost_bani(variants, variants, unit, lot.per_ticket)
    if price > plan["budget_bani"]:
        return None
    reference = scheme_numerators(resolve_lr_scheme("6/49", 48, 9))
    best = coverage_counts(variants)
    # Ten rows have fewer jackpot combinations than twelve. Use them only
    # when the reference is unaffordable and 3+ and 4+ coverage both improve.
    thresholds = (3, 4) if variants == 10 and reference_price(plan, target_day) > plan["budget_bani"] else range(3, 7)
    if (sum(best[4:]) <= plan["attained"] or sum(best[4:]) <= reference[4]
            or any(sum(best[k:]) < reference[k] for k in thresholds)):
        return None
    return variants, price


def _results(histogram):
    return {"exactly_one": histogram[1], **{
        f"ticket_{k}plus": sum(histogram[h] for h in range(k, 7)) for k in range(3, 7)
    }}


def _by_columns(ranking):
    # Reorder each tier separately to keep the very same repeated numbers.
    return [n for tier in (ranking[:11], ranking[11:]) for i in range(6) for n in tier[i::6]]


def _replay(matrix, cutoffs, lookback, variants=12, *, pairs_only=False):
    """A fixed test period, no search for a winning split or a winning subset.

    Keep the reduced scheme as a separate reference. Refresh before every
    day, including the first day of the test.
    """
    starts = list(dict.fromkeys(cutoffs))
    if len(starts) < 2:
        raise ValueError("Validarea perechilor necesită cel puțin două zile de extrageri.")
    split = len(starts) * 7 // 10
    state = PairRank649()
    left = 0
    hits = {"pairs_simple": Counter()}
    if not pairs_only:
        scheme = resolve_lr_scheme("6/49", 48, 9)
        hits.update(multiscale_48=Counter(), pairs_48=Counter())
        if variants == 10:
            hits["pairs_columns_simple"] = Counter()
        # Rates are local to each day. Below we slice strictly before the target.
        rates, fair = _daily_rates(matrix, 49, cutoffs, all_days=True)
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
        ranking = state.ranking()
        layouts = {"pairs_simple": diverse_rows(ranking, variants)}
        if not pairs_only:
            scores = _multiscale_scores(rates[left:day], fair)
            layouts["multiscale_48"] = scheme_tickets(scheme, rank_lr_pool(scores, 9))
            layouts["pairs_48"] = scheme_tickets(scheme, sorted(select_ranked_lr_pool(ranking, 9)))
            if variants == 10:
                layouts["pairs_columns_simple"] = diverse_rows(_by_columns(ranking), variants)
        end = starts[day + 1] if day + 1 < len(starts) else len(matrix)
        for draw in matrix[stop:end]:
            actual = set(draw)
            for name, rows in layouts.items():
                hits[name][max(len(actual.intersection(row)) for row in rows)] += 1
    return state, starts[split], len(starts) - split, {k: _results(v) for k, v in hits.items()}


def _pattern_ranking(probabilities):
    scores = dict(enumerate(probabilities, 1))
    if (len(scores) != 49 or not has_usable_score_variance(scores)
            or not all(0 <= p <= 1 for p in scores.values())
            or not isclose(sum(scores.values()), 6)):
        raise ValueError("Modelul probabilistic nu oferă un clasament valid pentru 6/49.")
    return rank_by_score(scores, 49)


def _pattern_replay(matrix, cutoffs, start, variants=12):
    """The study uses all earlier days, including when pairs have a shorter lookback."""
    report, forecasts = evaluate_patterns(
        matrix, cutoffs, 49, start, streams=sum(len(game.bench_keys) for game in GAMES),
    )
    hits = Counter()
    previous = None
    for stop, probabilities, draw in zip(cutoffs[start:], forecasts, matrix[start:], strict=True):
        if stop != previous:
            rows = diverse_rows(_pattern_ranking(probabilities), variants)
            previous = stop
        actual = set(draw)
        hits[max(len(actual.intersection(row)) for row in rows)] += 1
    # Only the next recommendation can use the probabilities after the last day.
    return _results(hits), _pattern_ranking(report["probabilities"]), report


def _forecast(plan, price, source, lookback, *, target_day=None, variants=12):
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
    cutoffs = training_cutoffs(frame)
    state, start, days, comparison = _replay(engine._draw_matrix, cutoffs, lookback, variants)
    selected = "pairs_simple"
    selection = {"fallback": False, "metric": "ticket_4plus"}
    try:
        scores, pattern_ranking, report = _pattern_replay(engine._draw_matrix, cutoffs, start, variants)
    except (ArithmeticError, ValueError) as exc:
        selection.update(fallback=True, patterns_error=str(exc))
    else:
        comparison["patterns_simple"] = scores
        selection["patterns"] = report
    # A shorter trailing window may compete when Auto has all the history.
    # A user-specified shorter horizon remains the only pairs horizon.
    if lookback == 100:
        try:
            shorter, _, _, trailing = _replay(engine._draw_matrix, cutoffs, 55, variants, pairs_only=True)
            shorter.ranking()
        except ValueError as exc:
            selection["short_window_error"] = str(exc)
        else:
            comparison["pairs_55_simple"] = trailing["pairs_simple"]
    for key in ("patterns_simple", "pairs_55_simple", "pairs_columns_simple"):
        if key in comparison and comparison[key]["ticket_4plus"] > comparison[selected]["ticket_4plus"]:
            selected = key
    if selected == "patterns_simple":
        method, ranking, effective_lookback = "conditional_set_649", pattern_ranking, 100
        selection["version"] = report["version"]
    else:
        if selected == "pairs_55_simple":
            state = shorter
        effective_lookback = 55 if selected == "pairs_55_simple" else lookback
        method, ranking = "pair_max_649", state.ranking()
        if selected == "pairs_columns_simple":
            ranking = _by_columns(ranking)
            selection["placement"] = "six_columns"
        selection["leaders"] = state.leaders()
    dynamic = selected != "patterns_simple"
    selection.update(method=method, lookback=effective_lookback, validation_draws=len(frame) - start)
    counts = coverage_counts(variants)
    evaluated = len(frame) - start
    summary = {
        **comparison[selected], "training_rows": start, "days": days,
        "evaluated": evaluated, "rows": evaluated, "first_date": dates.iloc[start].date().isoformat(),
        "last_date": dates.iloc[-1].date().isoformat(), "total_cost_bani": price * evaluated,
        "paid_variants": variants * evaluated, "distinct_variants": variants * evaluated, "duplicate_variants": 0,
        "objective_hits": comparison[selected]["ticket_4plus"], "objective_evaluated": evaluated,
    }
    history_hash = engine.audit["hash"]
    settings = {
        "budget_mode": DIVERSE_MODE, "budget_lei": budget_in_lei(plan["budget_bani"]),
        "objective": FOUR_PLUS, "lookback": effective_lookback, "pair_lookback": lookback,
        "pattern_lookback": 100, "dynamic": dynamic, "inverse": False, "restricted": False,
        "replay_policy": "daily",
        "selection_policy": method, "test_percent_days": 30, "scheme": None,
        "reference_price_bani": reference_price(plan, target_day),
    }
    forecast = {
        "pool": list(range(1, 50)), "ranking": ranking, "code": None, "rows": len(frame),
        "date": summary["last_date"], "filename": source[0], "history_hash": history_hash,
        "history_sha256": engine.audit["history_sha256"], "inverse": False, "dynamic": dynamic,
        "max_consecutive_run": 2, "selection_policy": method,
        "selection": selection,
        "target_day": target_day,
    }
    candidate = {
        "game": lot.game_id, "game_name": lot.name, "objective": FOUR_PLUS,
        "budget_bani": plan["budget_bani"], "budget_mode": DIVERSE_MODE,
        "price_bani": price, "tickets": simple_tickets(ranking, variants), "variants": variants,
        "attained": sum(counts[4:]), "denominator": comb(49, 6), "upper": None, "optimal": False,
        "forecast": forecast,
        "walk_forward": {
            "game": lot.game_id, "source": source[0], "scheme_code": None, "settings": settings,
            "history_hash": history_hash, "price_bani": price, "variants": variants, "summary": summary,
            "comparison": comparison, "selected": selected,
        },
    }
    candidate["evaluation"] = evaluation_contract(
        candidate, history_hash=history_hash, inverse=False, number_range=None,
        dynamic=dynamic, lookback=effective_lookback, hit_target=4, policy=method,
    )
    return candidate


def diversify_auto(plans, inputs):
    """A different method must never inherit validation of the reference code."""
    result = []
    for plan in plans:
        target_day = inputs.get("target_day")
        offer = simple_offer(plan, target_day=target_day)
        if offer is not None:
            variants, price = offer
            source = inputs["histories"]["6/49"]
            plan = _forecast(plan, price, source, inputs["lookback"], target_day=target_day, variants=variants)
        result.append(plan)
    return sorted(result, key=playable_plan_order)
