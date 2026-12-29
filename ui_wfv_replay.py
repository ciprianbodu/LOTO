"""Reproduce the saved simple winner only, without reselecting a method."""
from collections import Counter

import pandas as pd

from loto_enterprise.core import lr_simple_auto as simple
from loto_enterprise.core.lr_budget_forecast import _ROOT, _forecast_engine
from loto_enterprise.core.lr_chrono import CHRONO_NAMES
from loto_enterprise.core.lr_joker_allocation import joker_orders
from loto_enterprise.core.lr_played_portfolio import PlayedPortfolio, grade_draw


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _rankings(lot, key, matrix, bounds, start, draws, bonus, n, *, paid_floor=False, template=None):
    """Rebuild only the ranking families used by this paid-row recipe."""
    methods = set()
    if paid_floor:
        methods.add("paid_floor")
    for label in (key, template):
        if not label:
            continue
        if label.startswith(("spack3:", "spack4:")):
            label = label[7:]
        while "|" in label:
            _, _, other, label, _ = simple.decode_exchange(label)
            methods.add(other.split("/")[1])
        label = label.rpartition(":")[2]
        parts = simple.decode_mix(label)[:2] if "+" in label else (label,)
        methods.update(part.split("/")[1] for part in parts)
    ranks = simple._daily_rankings(matrix, lot.max_n, bounds, start)
    if simple.RESIDUAL in methods:
        ranks[simple.RESIDUAL] = simple.residual_orders(matrix, bounds, lot.max_n, start)

    def balanced_series(experts):
        return {name: simple.simple_scores(lot.game_id, ranks[name], draws, bonus, n, "balanced")[0].max(axis=1)
                for name in experts}

    if methods.intersection(simple.HYBRID_NAMES) or methods.intersection(CHRONO_NAMES):
        ranks.update(simple.hybrid_rankings(matrix, lot.max_n, bounds, start, ranks))
    if methods.intersection(simple.LEARNED) or simple.ADAPTIVE in methods:
        ranks.update(simple.learned_rankings(matrix, lot.max_n, bounds, start))
    if simple.ADAPTIVE in methods:
        experts = ("conditional_set_lr", "pairs_55", "frequency_100", "multiscale", *simple.LEARNED)
        ranks[simple.ADAPTIVE] = simple.adaptive_rankings(ranks, balanced_series(experts), bounds[start:])
    if methods.intersection(CHRONO_NAMES):
        ranks.update(simple.daily_orders(ranks, balanced_series(simple.ARMS), bounds[start:]))
    return ranks


def _prefix(lot, record, evidence, start, size, source):
    expected = evidence["history_hash"]
    _check(isinstance(expected, str) and expected, "Lipsește amprenta istoricului validat.")
    if source is None:
        path = _ROOT / lot.csv
        source = path.name, pd.read_csv(path)
    name, data = source
    _check(len(data) >= size, "Istoricul disponibil este mai scurt decât istoricul validat.")
    # New results may have been appended since registration, including a supplementary draw.
    try:
        engine = _forecast_engine(lot, (name, data.iloc[:size]), 0, expected_hash=expected)
    except ValueError:
        if len(data) == size:
            raise
        # A newest-first import prepends later draws. Never relax the saved hash.
        engine = _forecast_engine(lot, (name, data.iloc[-size:]), 0, expected_hash=expected)
    stamp = record.get("history") or {}
    _check(len(engine.data) == size and stamp.get("rows", size) == size
           and stamp.get("engine_hash", expected) == expected
           and stamp.get("sha256", engine.audit["history_sha256"]) == engine.audit["history_sha256"],
           "Istoricul nu corespunde recomandării salvate.")
    dates = simple.history_dates(engine.data)
    bounds = simple.training_cutoffs(engine.data)
    _check(dates is not None and bounds[start] == start, "Perioada validării nu este completă.")
    labels = [day.date().isoformat() for day in dates.iloc[start:]]
    summary = evidence["summary"]
    _check(summary["first_date"] == labels[0] and summary["last_date"] == labels[-1]
           and summary.get("days", len(set(labels))) == len(set(labels)),
           "Datele extragerilor diferă de validarea salvată.")
    return engine, bounds, labels


def _replay(record, source):
    game = record["game"]
    lot = simple.require_lottery(game, "RO")
    evidence = record["walk_forward"]
    summary = evidence["summary"]
    settings = evidence["settings"]
    _check(settings["budget_mode"] == simple.SIMPLE_MODE and evidence["game"] == game
           and not evidence.get("omitted_indices"), "Lipsește validarea integrală a variantelor simple.")
    key = evidence["selected"]
    n, price = evidence["variants"], evidence["price_bani"]
    start, count = summary["training_rows"], summary["evaluated"]
    _check(all(type(v) is int and v > 0 for v in (start, count, n, price)) and n <= simple.MAX_ROWS
           and count == summary["rows"] and count * n == summary["paid_variants"]
           and count * price == summary["total_cost_bani"] and price == record["price_bani"],
           "Numărul variantelor sau costul diferă de validarea salvată.")
    day = record.get("target_day") or (record.get("forecast") or {}).get("target_day")
    quote = simple.simple_quote(game, settings["budget_lei"], day)
    _check(n == quote["variants"] and price == quote["price_bani"] and len(record["tickets"]) == quote["slips"],
           "Tariful și biletele nu reproduc costul din simulare.")
    engine, bounds, labels = _prefix(lot, record, evidence, start, start + count, source)
    matrix = engine._draw_matrix
    draws = matrix[start:].tolist()
    bonus = simple._joker_series(engine.data, lot, bounds, start)
    if game == "joker":
        _check(bonus and all(ball is not None for _, ball in bonus[:-1]), "Lipsește o bilă Joker extrasă.")
        allocation = evidence.get("joker_allocation") or {}
        policy = allocation.get("policy", [2, 1] if allocation.get("reversed") else [1, 2])
        bonus = joker_orders(bonus, bounds, start, policy)
    cross = evidence.get("distinct")
    _check(bool(cross) == key.startswith("distinct:") and (not cross or game in ("6/49", "5/40")),
           "Optimizarea între bugete nu corespunde biletului salvat.")
    key = key.removeprefix("distinct:")
    fusion = evidence.get("fusion")
    _check(bool(fusion) == key.startswith(simple.lr_fusion.PREFIX),
           "Regula de combinare nu corespunde biletului salvat.")
    key = key.removeprefix(simple.lr_fusion.PREFIX)
    projected = key.startswith("fs649:")
    five = key.startswith("fs540:")
    distinct = key.startswith("distinct:")
    template = (fusion or {}).get("template")
    _check((projected or five or distinct) == bool(fusion and "fit" in fusion)
           and (not distinct or game == "joker") and (not projected or game == "6/49")
           and five == bool(template) and (not five or game == "5/40"),
           "Metoda Fixed Share nu corespunde biletului salvat.")
    key = key.removeprefix("fs649:").removeprefix("fs540:").removeprefix("distinct:")
    ranks = _rankings(lot, key, matrix, bounds, start, draws, bonus, n, paid_floor=projected, template=template)
    choices = simple.SimpleChoices(simple.SlipReplays(lot.per_ticket), n, ranks, {}, 0, None, game)
    if fusion:
        if distinct:
            from loto_enterprise.core.lr_joker_distinct import projections
            _, _, route = projections(ranks, bounds[start:], fusion["code"], fusion["fit"])
        elif projected:
            from loto_enterprise.core.lr_fixed_share_649 import projections, route_for
            forecasts = projections(choices, bounds[start:], fusion["code"], fusion["pairs"])
            route = route_for(forecasts, fusion["fit"])
        elif five:
            from loto_enterprise.core.lr_fixed_share_five import projections, route_for
            forecasts = projections(choices, bounds[start:], fusion["code"], fusion["pairs"], template)
            route = route_for(forecasts, fusion["fit"])
        else:
            route = simple.lr_fusion.routes(game, fusion["code"], bounds[start:], draws, fusion["pairs"])
    if cross:
        from loto_enterprise.core.lr_distinct_auto import routes
        route = routes(game, ranks, bounds[start:], cross, route if fusion else [None] * (count + 1))
    if fusion or cross:
        _check(route[-1] == record["forecast"]["selection"]["placement"]["fusion"],
               "Perechea de selecții nu corespunde următorului bilet.")

    def variants(i):
        order, _ = bonus[i]
        rows = choices.rows(key, i)
        if fusion or cross:
            rows = simple.lr_fusion.combine(game, rows, route[i])
        _check(len(rows) == n, "Numărul variantelor reconstituite nu corespunde biletului.")
        return tuple((tuple(map(int, row)), order[j % 2] if order else None, 1) for j, row in enumerate(rows))

    paid = [(tuple(zone["numbers"]), zone.get("joker"), 1) for slip in record["tickets"] for zone in slip
            if zone.get("code") is None]
    _check(list(variants(-1)) == paid and sum(map(len, record["tickets"])) == n
           and record.get("paid_variants", n) == n, "Metoda nu reproduce biletul salvat.")
    if isinstance(record.get("variants"), (list, tuple)):
        saved = [(tuple(row), joker, times) for row, joker, times in record["variants"]]
        _check(saved == paid, "Variantele plătite nu coincid cu cele de pe bilet.")
    results = []
    joker_totals = Counter()
    for i, (day, actual) in enumerate(zip(labels, draws, strict=True)):
        rows = variants(i)
        portfolio = PlayedPortfolio(game, frozenset(x for row, _, _ in rows for x in row), rows, price, n)
        ball = bonus[i][1]
        # Ordering is essential for category I vs II at 5/40.
        grade = grade_draw(portfolio, actual, ball, draw_date=day)
        drawn = set(actual)
        hits = [len(drawn.intersection(row)) for row, _, _ in rows]
        best = hits.index(max(hits))
        extra = [h for h, (_, chosen, _) in zip(hits, rows) if ball is not None and chosen == ball]
        for hits_with_ball, amount in Counter(extra).items():
            if hits_with_ball:
                joker_totals[f"exact_{hits_with_ball}J"] += 1
                joker_totals[f"variants_{hits_with_ball}J"] += amount
        results.append(dict(grade, date=day, numbers=actual, joker_drawn=ball,
                            best=hits[best], ticket_hits=hits[best], variant=list(rows[best][0]),
                            variant_joker=rows[best][1], v3=sum(h >= 3 for h in hits), v4=sum(h >= 4 for h in hits),
                            ticket_joker_hit=any(extra), joker_hit=bool(extra), training_rows=bounds[start+i],
                            objective_hit=grade["hit4"]))
    joint = evidence.get("joint_selection") or (evidence.get("auto_comparison") or {}).get("joint_selection") or {}
    if "selected_series" in joint:
        _check(joint["selected_series"] == [r["best"] for r in results],
               "Rezultatele pe extrageri diferă de selecția Auto.")
    checks = {f"ticket_{k}plus": sum(r["best"] >= k for r in results) for k in range(3, 7)}
    if game == "joker":
        checks.update({f"{name}_{k}J": joker_totals[f"{name}_{k}J"]
                       for name in ("exact", "variants") for k in range(1, 6)})
    checks.update(variants_4plus=sum(r["v4"] for r in results),
                  paid_winning_variants=sum(r["winning_variants"] for r in results),
                  any_prize_hits=sum(r["any_prize"] for r in results),
                  ticket_joker_hits=sum(r["ticket_joker_hit"] for r in results),
                  played_joker_hits=sum(r["joker_hit"] for r in results))
    _check(all(summary.get(f"ticket_{k}plus") is not None for k in range(3, lot.pick_n + 1))
           and all(summary.get(k) is not None for k in ("paid_winning_variants", "any_prize_hits"))
           and all(summary.get(k, v) == v for k, v in checks.items()),
           "Potrivirile sau categoriile premiate diferă de validarea salvată.")
    return results


def simple_draws(record, source=None):
    """Return all verified paid draws or raise ValueError. Run outside the UI loop."""
    try:
        return _replay(record, source)
    except (AttributeError, IndexError, KeyError, TypeError, OSError, OverflowError) as exc:
        raise ValueError("Lipsesc date pentru reconstituirea variantelor simple.") from exc
