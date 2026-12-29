"""Daily candidate rankings, actual paid variants and matched historical evidence."""
from functools import lru_cache

import numpy as np

from covering.lr_budget import (
    ANY_PRIZE, FOUR_PLUS, budget_in_bani, official_layout_options, played_joker_slots,
    recommend_games, scoring_width, selects_official_layout,
)
from covering.lr_pool_budget import positional_recipe
from covering.lr_pool_ranking import LR_MAX_CONSECUTIVE_RUN, select_ranked_lr_pool
from loto_enterprise.benchmark.pattern_probabilities import VERSION, evaluate_patterns
from loto_enterprise.core.draw_validation import valid_draw_matrix
from loto_enterprise.core.lr_blend import BLEND_NAMES, blended_rankings
from loto_enterprise.core.lr_chrono import CHRONO_NAMES, daily_orders
from loto_enterprise.core.lr_integral_floor import JOKER_BASE, JOKER_LABELS, joker_rankings
from loto_enterprise.core.lr_joker_extended import EXTENDED, LABEL as LONG_LABEL, extended_orders, has_warmup
from loto_enterprise.core.lr_residual import RESIDUAL, LABEL, residual_orders
from loto_enterprise.core.lr_hybrid import HYBRID_NAMES, hybrid_rankings
from loto_enterprise.core.lr_discovery import DISCOVERY, VERSION as DISCOVERY_VERSION, reduced_rankings
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import GAMES, require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine, budget_plan_scheme
from loto_enterprise.core.lr_played_portfolio import evaluation_contract, grade_plan, ticket_codes
from loto_enterprise.core.lr_walk_forward import _summary
from loto_enterprise.core.ranking import rank_by_score


PATTERN_POLICY = "conditional_set_lr"
STREAMS = sum(len(lot.bench_keys) for lot in GAMES)


@lru_cache(maxsize=12)
def _rankings(values, width, maximum, cutoffs, start):
    """Reuse only an identical matrix and day boundaries, never a saved future forecast."""
    matrix = np.frombuffer(values, dtype=np.int64).reshape(-1, width)
    report, forecasts = evaluate_patterns(matrix, cutoffs, maximum, start, streams=STREAMS)
    ordered = []
    for p in [*forecasts, report["probabilities"]]:
        ranked = rank_by_score(dict(enumerate(p, 1)), maximum)
        if len(ranked) != maximum:
            raise ValueError("Clasament probabilistic incomplet.")
        ordered.append(tuple(ranked))
    return tuple(ordered)


def _series(matrix, maximum, bounds, start):
    return _rankings(np.asarray(matrix, dtype=np.int64).tobytes(), matrix.shape[1], maximum,
                     tuple(map(int, bounds)), start)


def _joker_series(frame, lot, bounds, start):
    if not lot.geo.second:
        return [((), None)] * (len(frame) - start + 1)
    maximum = lot.geo.second.max_n
    bonus, valid = valid_draw_matrix(frame, ["joker"], draw_n=1, max_num=maximum)
    positions = np.flatnonzero(valid)
    first = int(np.searchsorted(positions, start))
    if first == 0 or first == len(bonus):
        return None
    orders = _series(bonus, maximum, training_cutoffs(frame.loc[valid]), first)
    # Missing bonus observations do not consume a forecast. A whole day
    # (including a second draw) must use the same preceding prefix.
    series = []
    for i in range(start, len(frame)):
        prior = int(np.searchsorted(positions, bounds[i]))
        ball = int(bonus[np.searchsorted(positions, i), 0]) if valid[i] else None
        series.append((orders[prior - first], ball))
    return [*series, (orders[-1], None)]


def _recipe(game, settings, evidence):
    mode = settings["budget_mode"]
    if not selects_official_layout(mode) or settings["objective"] not in (FOUR_PLUS, ANY_PRIZE):
        raise ValueError("Auto necesită un portofoliu LR și un obiectiv cunoscut.")
    layout, = recommend_games(settings["budget_lei"], settings["objective"], game, **official_layout_options(mode))
    if (layout.get("budget_mode") != mode or budget_plan_scheme(layout).code != evidence["scheme_code"]
            or settings["scheme"] != evidence["scheme_code"]):
        raise ValueError("Planul Auto s-a schimbat după validare.")
    width = scoring_width(layout)
    slots = played_joker_slots(layout, settings["joker_size"]) if game == "joker" else 0
    recipe = positional_recipe(layout, width, slots)
    if not recipe.complete:
        raise ValueError("Planul probabilistic folosește un portofoliu provizoriu.")
    return recipe


def _check_price(plan, evidence):
    expected = evidence.get("ticket_codes", [[evidence["scheme_code"]]])
    if (plan["game"] != evidence["game"] or plan.get("budget_mode") != evidence["settings"]["budget_mode"]
            or plan["objective"] != evidence["settings"]["objective"]
            or plan["budget_bani"] != budget_in_bani(evidence["settings"]["budget_lei"])
            or plan["price_bani"] != evidence["price_bani"] or plan["variants"] != evidence["variants"]
            or ticket_codes(plan["tickets"]) != expected):
        raise ValueError("Codurile, prețul sau variantele comparate în Auto nu coincid.")


def _place(recipe, ranking, joker_order):
    pool = sorted(select_ranked_lr_pool(ranking, recipe.width))
    jokers = list(joker_order[:recipe.slots])
    plan = recipe.place(pool, jokers)
    plan["forecast_pool"] = pool
    return plan, pool, jokers


def _comparison(incumbent, challenger, omitted):
    n = incumbent["objective_evaluated"]
    baseline, model = incumbent["objective_hits"], challenger["objective_hits"]
    if (type(n) is not int or n <= 0 or challenger["objective_evaluated"] != n
            or any(type(h) is not int or not 0 <= h <= n for h in (baseline, model))):
        raise ValueError("Auto necesită rezultate comparabile pe aceleași extrageri.")
    return {"version": VERSION, "evaluated": n, "incumbent_hits": baseline, "pattern_hits": model,
            "selected": PATTERN_POLICY if model > baseline else "incumbent", "omitted": len(omitted)}


# Names persisted alongside the winning ticket, including its actual lookback.
RANKING_NAMES = {
    PATTERN_POLICY: "Model probabilistic",
    "pairs_100": "Perechi pe tot istoricul",
    "pairs_55": "Perechi pe 55% din istoric",
    "frequency_100": "Frecvență pe tot istoricul",
    "multiscale": "Frecvențe pe mai multe intervale",
    "pairs_55_patterns": "Ranguri combinate, perechi 55% și tipare",
}
BASE_RANKINGS = frozenset(RANKING_NAMES)
RANKING_NAMES.update({
    "decay_104": "Frecvență cu ponderi descrescătoare",
    "transitions": "Tranziții între zile consecutive de tragere",
    "consensus": "Media rangurilor din patru clasamente",
    "recent_pairs": "Perechi cu ponderi descrescătoare",
})


ALL_NAMES = RANKING_NAMES | BLEND_NAMES | DISCOVERY | HYBRID_NAMES | CHRONO_NAMES | JOKER_LABELS | {
    RESIDUAL: LABEL, EXTENDED: LONG_LABEL,
}


def _daily_rankings(matrix, maximum, bounds, start):
    from loto_enterprise.core.lr_candidate_rankings import candidate_rankings, additional_rankings

    patterns = _series(matrix, maximum, bounds, start)
    base = {PATTERN_POLICY: patterns, **candidate_rankings(
        matrix, maximum, bounds, start, pattern_rankings=patterns,
    )}
    return {**base, **additional_rankings(matrix, maximum, bounds, start, base)}


def _replay_ranking(recipe, rankings, bonus, labels, draws, evidence, omitted, *, audit=None):
    """Measure the best single paid row, keeping the draw order and Joker attachment."""
    sample = []
    objective = evidence["settings"]["objective"]
    for offset, (label, numbers) in enumerate(zip(labels, draws, strict=True)):
        if offset in omitted:
            sample.append(dict(date=label, numbers=numbers, pool_hits=None))
            continue
        order, extra = bonus[offset]
        ticket, _, jokers = _place(recipe, rankings[offset], order)
        _check_price(ticket, evidence)
        grade = grade_plan(ticket, numbers, extra, draw_date=label)
        hit = grade["any_prize" if objective == ANY_PRIZE else "hit4"]
        bonus_hit = extra in jokers if extra is not None else None
        ticket_bonus = None if extra is None else any(
            zone.get("joker") == extra and set(zone["numbers"]).intersection(numbers)
            for slip in ticket["tickets"] for zone in slip
        )
        sample.append(dict(grade, date=label, numbers=numbers, ticket_hits=grade["max_hits"],
                           objective_hit=hit, joker_hit=bonus_hit, ticket_joker_hit=ticket_bonus,
                           portfolio_refinement=ticket["portfolio_refinement"]))
    if audit is not None:
        audit.extend(sample)
    return _summary(sample, len(set(labels)), evidence["summary"]["training_rows"])


def _ranked_ticket(method, recipe, ranking, joker_order, source, engine, evidence, summary):
    ticket, pool, jokers = _place(recipe, ranking, joker_order)
    _check_price(ticket, evidence)
    lookback = 55 if method == "pairs_55" else 100
    selection = {"method": ALL_NAMES[method], "source": method,
                 "version": ("joker-extended-v1" if method == EXTENDED else
                             "joker-vote-26-v1" if method in JOKER_BASE else
                             "daily-residual-1" if method == RESIDUAL else
                             "paid-chronological-1" if method in CHRONO_NAMES else
                             "online-hybrid-1" if method in HYBRID_NAMES else
                             DISCOVERY_VERSION if method in DISCOVERY else VERSION),
                 "fallback": False, "validation_draws": summary["objective_evaluated"]}
    bonus = dict(selection, method=RANKING_NAMES[PATTERN_POLICY], source=PATTERN_POLICY, version=VERSION) if jokers else None
    ticket["forecast"] = {
        "selection_policy": method, "selection": selection,
        "joker_selection": bonus, "pool": pool, "jokers": jokers,
        "eligible_count": len(ranking), "number_range": None, "inverse": False, "generated": False,
        "dynamic": False, "code": evidence["scheme_code"], "rows": len(engine.data),
        "max_consecutive_run": LR_MAX_CONSECUTIVE_RUN, "filename": source[0],
        "history_hash": engine.audit["hash"], "history_sha256": engine.audit.get("history_sha256"),
        "date": summary["last_date"], "portfolio_refinement": ticket["portfolio_refinement"],
    }
    settings = evidence["settings"]
    ticket["evaluation"] = evaluation_contract(
        ticket, history_hash=evidence["history_hash"], inverse=False, number_range=None,
        dynamic=False, lookback=lookback, hit_target=settings["hit_target"], policy=method,
    )
    selected = dict(settings, selection_policy=method, replay_policy="daily", dynamic=False,
                    restricted=False, inverse=False, lookback=lookback)
    selected.pop("auto_options_result", None)
    ticket["walk_forward"] = dict(evidence, summary=summary, settings=selected)
    return ticket


def ranked_plans(plan, source, *, hit_series=None, include_blends=False, include_discovery=False,
                 include_hybrid=False, chronological=None, include_residual=False):
    """Compare direct rankings for the same budget, dates and physical layout."""
    evidence = plan["walk_forward"]
    settings = evidence["settings"]
    game, summary = plan["game"], evidence["summary"]
    lot = require_lottery(game, "RO")
    if (not source or not evidence.get("history_hash") or source[0] != evidence["source"]
            or plan["forecast"].get("history_hash") != evidence["history_hash"]):
        raise ValueError("Istoricul biletului Auto nu coincide cu cel validat.")
    _check_price(plan, evidence)
    engine = _forecast_engine(lot, source, 0, expected_hash=evidence["history_hash"])
    frame, matrix = engine.data, engine._draw_matrix
    dates, bounds = history_dates(frame), training_cutoffs(frame)
    start = summary["training_rows"]
    omitted = set(evidence.get("omitted_indices", ()))
    if (dates is None or not 0 < start < len(frame) or bounds[start] != start
            or summary["rows"] != len(frame) - start
            or summary["first_date"] != dates.iloc[start].date().isoformat()
            or summary["last_date"] != dates.iloc[-1].date().isoformat()
            or not omitted.issubset(range(summary["rows"]))
            or summary["objective_evaluated"] != summary["rows"] - len(omitted)):
        raise ValueError("Intervalele de evaluare Auto nu coincid.")
    bonus = _joker_series(frame, lot, bounds, start)
    if bonus is None:
        return
    recipe = _recipe(game, settings, evidence)
    labels = dates.iloc[start:].dt.strftime("%Y-%m-%d").tolist()
    draws = matrix[start:].tolist()
    rankings = _daily_rankings(matrix, lot.max_n, bounds, start)
    if include_blends:
        rankings.update(blended_rankings(rankings))
    if include_discovery and not omitted:
        rankings.update(reduced_rankings(recipe, matrix, lot.max_n, bounds, start, rankings))
    if (include_hybrid or chronological is not None) and not omitted:
        rankings.update(hybrid_rankings(matrix, lot.max_n, bounds, start, rankings))
    if chronological is not None and hit_series is None:
        raise ValueError("Selecția cronologică cere seriile zilnice pe bilete.")

    def evaluate(method, ranks):
        replay = [] if hit_series is not None else None
        score = _replay_ranking(recipe, ranks, bonus, labels, draws, evidence, omitted, audit=replay)
        if hit_series is not None:
            hit_series[method] = [row.get("ticket_hits", -1) for row in replay]
        if score["objective_evaluated"] != summary["objective_evaluated"]:
            raise ValueError("Clasamentele Auto nu au fost evaluate pe aceleași extrageri.")
        return _ranked_ticket(method, recipe, ranks[-1], bonus[-1][0], source, engine, evidence, score)

    for method, ranks in rankings.items():
        yield method, evaluate(method, ranks)
    if chronological is not None and not omitted:
        if include_residual:
            forecast = residual_orders(matrix, bounds, lot.max_n, start)
            chronological[RESIDUAL] = lambda at: _place(recipe, forecast[at], bonus[at][0])[0]
            yield RESIDUAL, evaluate(RESIDUAL, forecast)
        orders = daily_orders(rankings, hit_series, bounds[start:])
        for method, ranks in orders.items():
            # Rebuild the first control-day ticket from the same prefix ranks.
            chronological[method] = lambda at, orders=ranks: _place(recipe, orders[at], bonus[at][0])[0]
            yield method, evaluate(method, ranks)
        if game == "joker" and include_residual:
            for method, vote in JOKER_BASE.items():
                ranks = joker_rankings(bounds[start:], hit_series["frequency_100"], hit_series[vote],
                                       rankings["frequency_100"], orders[vote])
                chronological[method] = lambda at, orders=ranks: _place(recipe, orders[at], bonus[at][0])[0]
                yield method, evaluate(method, ranks)
            if has_warmup(bounds, start):
                orders, long_test = extended_orders(recipe, matrix, bounds, start)
                chronological[EXTENDED] = lambda at, seq=orders: _place(recipe, seq[at], bonus[at][0])[0]
                trial = evaluate(EXTENDED, orders)
                trial["walk_forward"]["extended_replay"] = long_test
                yield EXTENDED, trial


def replay_daily(method, recipe, rankings, days, bonus, draws):
    """Rebuild the paid daily rankings for both the UI and Joker allocation."""
    from loto_enterprise.core.lr_chrono import ARMS
    from loto_enterprise.core.lr_played_portfolio import expand_plan

    def replay(orders):
        hits = []
        for i, draw in enumerate(draws):
            ticket = _place(recipe, orders[i], bonus[i][0])[0]
            actual = set(draw)
            hits.append(max(len(actual.intersection(row)) for row, _, _ in expand_plan(ticket).variants))
        return hits

    series = {arm: replay(rankings[arm]) for arm in ARMS}
    orders = daily_orders(rankings, series, days)
    if method in JOKER_BASE:
        votes = orders[JOKER_BASE[method]]
        return joker_rankings(days, series["frequency_100"], replay(votes), rankings["frequency_100"], votes)
    return orders[method]


def select_pattern_ticket(plan, source):
    """Keep the original plan on a tie. Manual selections never enter the contest."""
    evidence = plan.get("walk_forward") or {}
    settings = evidence.get("settings") or {}
    if not settings.get("auto_options_result") or evidence.get("pattern_comparison"):
        return plan
    ranked = dict(ranked_plans(plan, source))
    if not ranked:
        message = "Date insuficiente despre bila Joker. Auto păstrează selecția inițială."
        return {**plan, "walk_forward": {**evidence, "pattern_unavailable": message}}
    plans = {"incumbent": plan, **ranked}
    scores = {k: item["walk_forward"]["summary"] for k, item in plans.items()}
    choice = _comparison(scores["incumbent"], scores[PATTERN_POLICY], evidence.get("omitted_indices", ()))
    selected = max(scores, key=lambda k: scores[k]["objective_hits"])
    choice.update(selected=selected, scores={k: v["objective_hits"] for k, v in scores.items()})
    if selected != "incumbent":
        choice["incumbent_options"] = settings["auto_options_result"]
    winner = plans[selected]
    return {**winner, "walk_forward": {**winner["walk_forward"], "pattern_comparison": choice}}
