"""Select an ordered pair of Joker ranks with all primary rows frozen.

A global exchange of two labels is a permutation of the 20 possible bonus
outcomes. It preserves all category probabilities and all primary-hit series.
"""
import numpy as np

from loto_enterprise.core import lr_pattern_auto as pattern
from loto_enterprise.core.lr_dual_hits import day_split
from loto_enterprise.core.lr_played_portfolio import expand_plan, layout_identity


def _metrics(hits, matching):
    """Daily counts on the variant carrying the matched ball, never on a pool."""
    prizes = (hits >= 3) | ((hits >= 1) & matching)
    result = {"played_joker_hits": matching.any(axis=1),
              "ticket_joker_hits": (matching & (hits >= 1)).any(axis=1),
              "paid_winning_variants": prizes.sum(axis=1),
              "any_prize_hits": prizes.any(axis=1)}
    for k in range(1, 6):
        exact = matching & (hits == k)
        result[f"exact_{k}J"] = exact.any(axis=1)
        result[f"variants_{k}J"] = exact.sum(axis=1)
    return result


def _decision(hits, attached, drawn, bounds):
    """Ranks are encoded as 0/1. A drawn ball outside the pair is -1."""
    old = _metrics(hits, attached == drawn[:, None])
    new = _metrics(hits, (1 - attached) == drawn[:, None])
    split = day_split(bounds)
    recent = split + day_split(bounds[split:])

    def totals(series, a=0, b=None):
        return {key: int(values[a:b].sum()) for key, values in series.items()}

    # The first block alone nominates the exchange. Each further block
    # can veto it, so this evidence is retrospective.
    blocks = []
    for a, b in ((0, split), (split, recent), (recent, len(bounds))):
        before, after = totals(old, a, b), totals(new, a, b)
        blocks.append(dict(start=a, stop=b, before=before, after=after,
                           passed=b > a and all(after[k] >= v for k, v in before.items())))
    first = blocks[0]
    targets = ("exact_5J", "exact_4J", "exact_3J", "exact_2J", "any_prize_hits", "paid_winning_variants")
    nominated = first["passed"] and any(first["after"][k] > first["before"][k] for k in targets)
    return dict(reversed=nominated and all(b["passed"] for b in blocks), nominated=nominated,
                previous=totals(old), candidate=totals(new), blocks=blocks)


def joker_orders(bonus, bounds, start, policy):
    """Replay two one-based rank positions on each preceding-day forecast."""
    if len(bonus) != len(bounds) - start + 1:
        raise ValueError("Numărul clasamentelor Joker nu coincide cu istoricul.")
    a, b = policy
    if a == b or any(type(x) is not int or not 1 <= x <= 20 for x in policy):
        raise ValueError("Cele două ranguri Joker trebuie să fie distincte și valide.")
    return [([int(order[a-1]), int(order[b-1])], ball) for order, ball in bonus]


def _rank_choice(hits, attached, bonus, days, incumbent):
    """Regrade each pair by looking up one of three possible results per draw.

    Freeze the existing order/exchange first. Each candidate uses a single
    ordered pair of positions for the whole replay. Record the separate
    first-half selection and untouched last quarter as a diagnostic only.
    """
    base = [2, 1] if incumbent["reversed"] else [1, 2]
    first = day_split(days)
    last = first + day_split(days[first:])
    if not 0 < first < last < len(days) or any(len(row) != 20 for row, _ in bonus):
        return None
    ranked = np.asarray([order for order, _ in bonus], dtype=np.int16)
    if not np.all(np.sort(ranked, axis=1) == np.arange(1, 21)):
        raise ValueError("Clasament incomplet pentru urna secundară.")
    actual = np.asarray([ball for _, ball in bonus[:-1]])
    matched = (ranked[:-1] == actual[:, None]).T
    # Slot 0, slot 1, or neither. Preserve the paid multiplicity of LR rows.
    options = [_metrics(hits, attached == k) for k in (0, 1, -1)]
    columns = list(options[0])
    effects = np.asarray([[o[k] for k in columns] for o in options], dtype=np.int64)
    pairs = np.array([base] + [[a, b] for a in range(1, 21) for b in range(1, 21)
                               if a != b and [a, b] != base], dtype=np.int16) - 1
    scores = []
    for lo, hi in ((0, first), (first, last), (last, len(days))):
        flags = matched[:, lo:hi].astype(np.int64)
        empty = effects[2, :, lo:hi]
        zero, one = [flags @ (effects[k, :, lo:hi] - empty).T for k in (0,1)]
        values = empty.sum(axis=1) + zero[pairs[:,0]] + one[pairs[:,1]]
        count = flags.sum(axis=1)
        scores.append(np.column_stack((values, count[pairs].sum(axis=1))))
    columns.append("joker_hits")
    priorities = [columns.index(k) for k in ("any_prize_hits", "paid_winning_variants")]
    total = sum(scores)
    valid = np.logical_and.reduce([(s >= s[0]).all(axis=1) for s in scores])

    def pick(values, allowed):
        return max(np.flatnonzero(allowed), key=lambda i: tuple(values[i, priorities]))

    # Use canonical ranks (1, 2) for the diagnostic, because the old
    # exchange can itself have been vetoed by the last quarter.
    train = scores[0]
    canonical = int(np.flatnonzero((pairs == (0, 1)).all(axis=1))[0])
    eligible = np.flatnonzero((train >= train[canonical]).all(axis=1))
    challenger = max(eligible, key=lambda i: (*train[i, priorities], -int(pairs[i, 0]), -int(pairs[i, 1])))
    held = challenger if (scores[1][challenger] >= scores[1][canonical]).all() else canonical
    chosen = pick(total, valid)

    def label(i):
        return (pairs[i]+1).tolist()

    def details(values, i):
        return dict(zip(columns, values[i].tolist()))

    return dict(policy=label(chosen), reference_policy=base, compared=len(pairs),
                eligible=int(valid.sum()), retrospective=True,
                reference=details(total, 0), selected=details(total, chosen),
                validation=dict(policy=label(held), reference_policy=label(canonical),
                                start=last, before=details(scores[-1], canonical),
                                after=details(scores[-1], held)),
                periods=[dict(before=details(s, 0), after=details(s, chosen)) for s in scores])


def _exchange(plan, order=None):
    """Return a distinct plan, keeping the original available for paired comparisons."""
    forecast = dict(plan["forecast"])
    first, second = forecast["jokers"]
    order = [second, first] if order is None else order
    swap = dict(zip((first, second), order, strict=True))
    tickets = [[dict(z, joker=swap[z["joker"]]) for z in ticket] for ticket in plan["tickets"]]
    forecast["jokers"] = order
    if "joker_order" in forecast:
        forecast["joker_order"] = order
    forecast["joker_selection"] = dict(forecast["joker_selection"], allocation="reversed" if order == [second, first] else "ranks")
    result = dict(plan, forecast=forecast, tickets=tickets)
    if "evaluation" in result:
        result["evaluation"] = dict(result["evaluation"], tickets=tickets, layout=layout_identity(result))
    if expand_plan(result).variants != tuple((v, swap[j], m) for v, j, m in expand_plan(plan).variants):
        raise ValueError("Repartizarea Joker a modificat variantele principale.")
    return result


def allocate_joker(plan, source, *, choices=None):
    """Apply once to the winning plan, with exactly the same prefix ranks as its replay."""
    if plan.get("game") != "joker":
        return plan
    evidence = plan.get("walk_forward") or {}
    settings = evidence.get("settings") or {}
    forecast = plan.get("forecast") or {}
    bonus_method = (forecast.get("joker_selection") or {}).get("source")
    simple = plan.get("budget_mode") == "simple_lr"
    method = settings.get("selection_policy")
    if ("joker_allocation" in evidence or bonus_method != pattern.PATTERN_POLICY
            or len(forecast.get("jokers", ())) != 2 or evidence.get("omitted_indices")
            or (simple and choices is None)
            or (not simple and method not in pattern.ALL_NAMES)):
        return plan
    summary = evidence["summary"]
    if not source or source[0] != evidence["source"] or forecast["history_hash"] != evidence["history_hash"]:
        raise ValueError("Istoricul Joker diferă de cel validat.")
    lot = pattern.require_lottery("joker", "RO")
    engine = pattern._forecast_engine(lot, source, 0, expected_hash=evidence["history_hash"])
    frame, matrix = engine.data, engine._draw_matrix
    start = summary["training_rows"]
    bounds = pattern.training_cutoffs(frame)
    if not 0 < start < len(frame) or bounds[start] != start or summary["evaluated"] != len(frame) - start:
        raise ValueError("Fereastra Joker nu coincide cu validarea.")
    bonus = pattern._joker_series(frame, lot, bounds, start)
    if bonus is None or any(ball is None for _, ball in bonus[:-1]):
        return plan
    if list(bonus[-1][0][:2]) != forecast["jokers"]:
        raise ValueError("Ordinea bilelor Joker nu corespunde clasamentului.")
    if simple:
        key = evidence["selected"]

        def variants(i):
            return [(tuple(row), j % 2) for j, row in enumerate(choices.rows(key, i))]
    else:
        recipe = pattern._recipe("joker", settings, evidence)
        rankings = pattern._daily_rankings(matrix, lot.max_n, bounds, start)
        if method == pattern.EXTENDED:
            rankings[method], _ = pattern.extended_orders(recipe, matrix, bounds, start)
        elif method == pattern.RESIDUAL:
            rankings[method] = pattern.residual_orders(matrix, bounds, lot.max_n, start)
        elif method in pattern.BLEND_NAMES:
            rankings = pattern.blended_rankings(rankings)
        elif method in pattern.CHRONO_NAMES or method in pattern.JOKER_BASE:
            rankings.update(pattern.hybrid_rankings(matrix, lot.max_n, bounds, start, rankings))
            rankings[method] = pattern.replay_daily(method, recipe, rankings, bounds[start:], bonus, matrix[start:])
        elif method in pattern.HYBRID_NAMES:
            rankings = pattern.hybrid_rankings(matrix, lot.max_n, bounds, start, rankings)
        elif method in pattern.DISCOVERY:
            rankings = pattern.reduced_rankings(recipe, matrix, lot.max_n, bounds, start, rankings)

        def variants(i):
            ticket, _, order = pattern._place(recipe, rankings[method][i], bonus[i][0])
            return [(row, order.index(ball)) for row, ball, count in expand_plan(ticket).variants
                    for _ in range(count)]

    actual = [(row, forecast["jokers"].index(ball)) for row, ball, count in expand_plan(plan).variants
              for _ in range(count)]
    if variants(-1) != actual:
        raise ValueError("Biletul Joker nu reproduce repartizarea validată.")
    hits = np.empty((len(frame) - start, len(actual)), dtype=np.int8)
    attached = np.empty_like(hits)
    drawn = np.empty(len(hits), dtype=np.int8)
    for i, (order, ball) in enumerate(bonus[:-1]):
        values = set(matrix[start+i])
        rows = variants(i)
        hits[i] = [len(values.intersection(v)) for v, _ in rows]
        attached[i] = [j for _, j in rows]
        drawn[i] = order[:2].index(ball) if ball in order[:2] else -1
    proof = _decision(hits, attached, drawn, bounds[start:])
    checks = {f"ticket_{k}plus": int((hits >= k).any(axis=1).sum()) for k in (3, 4, 5)}
    checks.update(ticket_joker_hits=proof["previous"]["ticket_joker_hits"],
                  paid_winning_variants=proof["previous"]["paid_winning_variants"],
                  any_prize_hits=proof["previous"]["any_prize_hits"])
    if any(summary[k] != v for k, v in checks.items()):
        raise ValueError("Scorurile Joker nu reproduc variantele jucate.")
    updated = dict(summary, **proof["candidate" if proof["reversed"] else "previous"])
    contest = _rank_choice(hits, attached, bonus, bounds[start:], proof)
    policy = [2, 1] if proof["reversed"] else [1, 2]
    if contest is not None:
        policy = contest["policy"]
        updated.update(contest["selected"])
        proof["rank_selection"] = contest
    proof["policy"] = policy
    for suffix in ("min", "max"):
        field = "paid_winning_variants_" + suffix
        if field in updated:
            updated[field] = updated["paid_winning_variants"]
    result = plan
    if policy != [1, 2]:
        selected = joker_orders(bonus, bounds, start, policy)
        result = _exchange(plan, selected[-1][0])
        info = result["forecast"]["joker_selection"]
        info["ranks"] = policy
        info["method"] = f'{info.get("method", "Joker")} · ranguri {policy[0]} și {policy[1]}'
    result = dict(result, walk_forward=dict(evidence, summary=updated, joker_allocation=proof))
    if simple and evidence.get("auto_comparison"):
        from loto_enterprise.core.lr_joker_distinct import challenge
        return challenge(result, choices, joker_orders(bonus, bounds, start, policy))
    if not simple and evidence.get("auto_comparison"):
        from loto_enterprise.core.lr_fixed_share_joker import challenge
        selected = joker_orders(bonus, bounds, start, policy)
        return challenge(result, lot, engine, bounds, recipe, rankings[method], selected)
    return result
