"""Choose on paid 4+ results across complete, comparable RO ticket histories."""
from functools import lru_cache
from itertools import product
import json

from covering.lr_budget import (FOUR_PLUS, SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE,
                               budget_in_bani, budget_in_lei, nearest_single_scheme,
                               official_layout_options, recommend_games)
from covering.lr_pool_ranking import LR_RESTRICTED_RANGE
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme, recommend_playable_games
from loto_enterprise.core.lr_draw_prices import SPECIAL_DAY as SPECIAL_DAY, effective_price_bani, is_special_day
from loto_enterprise.core.lr_pattern_auto import (BASE_RANKINGS, PATTERN_POLICY, ALL_NAMES, DISCOVERY, HYBRID_NAMES,
                                                   RANKING_NAMES, _check_price, _recipe,
                                                   ranked_plans, select_pattern_ticket)
from loto_enterprise.core.lr_blend import BLEND_NAMES
from loto_enterprise.core.lr_joint_selection import JointSelection, coverage, main_rows
from loto_enterprise.core.lr_dual_hits import best_at_floor, dual_winner, hit_counts
from loto_enterprise.core.lr_played_portfolio import expand_plan, layout_identity, ticket_codes
from loto_enterprise.core.lr_chrono import ARMS, CHRONO_NAMES, DYNAMIC_NAMES
from loto_enterprise.core.lr_residual import RESIDUAL
from loto_enterprise.core.lr_integral_floor import JOKER_BASE
from loto_enterprise.core.lr_joker_extended import EXTENDED, compare_extended
from loto_enterprise.core.lr_slip_exchange import optimize_slips
from loto_enterprise.core.lr_simple_auto import SIMPLE_MODE, hit_order, simple_label, simple_plan, simple_quote
from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward
from runtime_paths import PROJECT_ROOT

CATALOG = PROJECT_ROOT / "decisions" / "lr_auto_ro.json"
SWITCHES = ("inverse", "restricted", "fixed_share")
SWITCH_IDS = tuple("".join(p) for p in product("01", repeat=3))


def switch_name(bits):
    return " / ".join(("invers" if bits[0] == "1" else "direct",
                       "interval 5–40" if bits[1] == "1" else "integral",
                       "Fixed Share" if bits[2] == "1" else "standard"))


def _options(settings, bits):
    return dict(inverse=bits[0] == "1", restricted=bits[1] == "1",
                selection_policy=ONLINE_TICKET_EXPERTS if bits[2] == "1" else None,
                **{k: settings[k] for k in ("scheme", "budget_mode", "budget_lei", "objective",
                                            "dynamic", "lookback", "hit_target", "joker_size")})


def _compact_score(summary):
    return {f"ticket_{k}plus": summary[f"ticket_{k}plus"] for k in range(3, 7)}


def _full(summary, ref):
    return (summary.get("training_rows") == ref["training_rows"]
            and summary.get("first_date") == ref["first_date"] and summary.get("last_date") == ref["last_date"]
            and summary.get("objective_evaluated") == summary.get("evaluated") == summary.get("rows") == ref["rows"]
            and not summary.get("provisional_draws")
            and summary.get("objective_hits") == summary.get("ticket_4plus"))


def _best(scores):
    return max(sorted(scores), key=lambda k: hit_order(scores[k]))


@lru_cache(maxsize=2)
def _load(path, stamp, size):
    return json.loads(path.read_bytes())


def _cached(layout, ev):
    """Reuse a full refit only if history, paid template, settings and engine still match."""
    from loto_enterprise.benchmark.lr_provenance import lr_semantics
    try:
        st = CATALOG.stat()
        store = _load(CATALOG, st.st_mtime_ns, st.st_size)
        if store.get("schema") != 2:
            return None
        settings = ev["settings"]
        entry = store["layouts"][layout_identity(layout)]
        profile = entry["profile"]
        result = profile["result"]
        lot = require_lottery(layout["game"], "RO")
        best = entry["best"]
        scores = entry["scores"]
        summary = entry["summary"]
        if (set(scores).difference(SWITCH_IDS) or not scores or _best(scores) != best
                or scores[best] != _compact_score(summary) or not _full(summary, ev["summary"])
                or entry["recipe"] != _recipe(layout["game"], settings, ev).identity
                or result["history_hash"] != ev["history_hash"] or profile["source"] != ev["source"]
                or profile["game"] != layout["game"] or result["history_rows"] != summary["training_rows"] + summary["rows"]
                or any(profile["settings"].get(k) != v for k, v in _options(settings, best).items())
                or result["semantics"] != lr_semantics(lot, budget_plan_scheme(layout), 4, layout=layout)):
            return None
        sequences = entry["hits"]
        if set(sequences).difference(SWITCH_IDS) or not set(scores).issubset(sequences):
            return None
        for key, seq in sequences.items():
            if (len(seq) != summary["rows"] or any(type(n) is not int or not -1 <= n <= lot.pick_n for n in seq)
                    or (key in scores and (min(seq) < 0 or hit_counts(seq) != scores[key]))):
                return None
        for score in scores.values():
            values = [score[f"ticket_{k}plus"] for k in range(3, 7)]
            if (not all(type(n) is int and 0 <= n <= summary["rows"] for n in values)
                    or values != sorted(values, reverse=True)):
                return None
        return entry
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None


def _matching_card(layout, ev):
    """Reuse a single-code replay between tariffs only for identical paid zones."""
    card = _cached(layout, ev)
    if card or layout["budget_mode"] != SINGLE_SCHEME_MODE or layout["price_bani"] == layout["budget_bani"]:
        return card
    amount = budget_in_lei(layout["price_bani"])
    nominal, = recommend_games(amount, FOUR_PLUS, layout["game"], **official_layout_options(SINGLE_SCHEME_MODE))
    if layout_identity(nominal) != layout_identity(dict(layout, budget_bani=layout["price_bani"])):
        return None
    ref = _layout_evidence(nominal, ev)
    ref["settings"]["budget_lei"] = amount
    cached = _cached(nominal, ref)
    if cached:
        # Keep the scores, refit at the actual requested amount if LR wins.
        return {key: value for key, value in cached.items() if key != "profile"}
    return None


def _recompute(layout, ev, source):
    """A changed CSV invalidates cached settings. Replay all eight on the same whole days."""
    summary = ev["summary"]
    rows = summary["training_rows"] + summary["rows"]
    depth = min(100, 100 * (summary["rows"] + .5) / rows)
    eligible = {}
    sequences = {}
    unavailable = {}
    for bits in SWITCH_IDS:
        try:
            result = validate_lr_walk_forward(layout["game"], source, depth=depth, replay_policy="fixed",
                                              **_options(ev["settings"], bits))
        except ValueError as exc:
            unavailable[bits] = str(exc)
            continue
        if result.get("profile_reference_mismatch"):
            unavailable[bits] = "Profil incompatibil"
            continue
        sequences[bits] = [d["ticket_hits"] if d.get("ticket_hits") is not None else -1 for d in result["draws"]]
        if not _full(result["summary"], summary):
            unavailable[bits] = "Validare incompletă"
            continue
        if result["price_bani"] != ev["price_bani"] or result["variants"] != ev["variants"]:
            raise ValueError("Costul validat nu corespunde structurii de bilete.")
        eligible[bits] = result["summary"]
    if not eligible:
        return None
    best = _best(eligible)
    return dict(best=best, summary=eligible[best], scores={k: _compact_score(v) for k, v in eligible.items()},
                unavailable=unavailable, hits=sequences)


def _refit(entry, ev, source):
    from loto_enterprise.benchmark.lr_hypotheses import benchmark_lr_hypotheses

    game = ev["game"]
    opts = _options(ev["settings"], entry["best"])
    policy = opts.get("selection_policy")
    profile = entry.get("profile")
    if profile is None:
        result = benchmark_lr_hypotheses(game, source, **{k:v for k,v in opts.items() if k != "selection_policy"})
        profile = dict(game=game, settings=opts, source=source[0], result=result)
    plan, = recommend_playable_games(
        opts["budget_lei"], FOUR_PLUS, game, {game: source}, pool_codes={game: opts["scheme"]},
        lookback=opts["lookback"], dynamic=opts["dynamic"], joker_size=opts["joker_size"],
        inverse=opts["inverse"], hit_target=4, number_range=LR_RESTRICTED_RANGE if opts["restricted"] else None,
        lr_rebench_entries=[profile], selection_policy=policy, **official_layout_options(opts["budget_mode"]))
    forecast = plan.get("forecast") or {}
    if (forecast.get("history_hash") != ev["history_hash"]
            or (forecast.get("selection") or {}).get("source") != (policy or "lr_rebench")):
        raise ValueError("Predicția nu folosește profilul recalibrat al metodei câștigătoare.")
    _check_price(plan, ev)
    settings = dict(opts, restricted_range=list(LR_RESTRICTED_RANGE), replay_policy="daily" if policy else "fixed")
    plan["walk_forward"] = dict(ev, summary=entry["summary"], settings=settings)
    return plan


def _layout_evidence(layout, ev):
    scheme = budget_plan_scheme(layout).code
    settings = dict(ev["settings"], budget_mode=layout["budget_mode"], scheme=scheme)
    return dict(ev, settings=settings, variants=layout["variants"], price_bani=layout["price_bani"],
                scheme_code=scheme, ticket_codes=ticket_codes(layout["tickets"]))


def _label(layout):
    return " + ".join(str(z["code"]) for slip in layout["tickets"] for z in slip)


def catalog_reference_plans(jobs):
    """Reuse fully validated Auto profiles only for identical jobs and histories."""
    from loto_enterprise.core.history import history_dates, training_cutoffs
    from loto_enterprise.core.lr_budget_forecast import _forecast_engine
    from loto_enterprise.core.lr_walk_forward import _holdout

    pending = []
    for game, source, settings in jobs:
        auto = settings.get("auto_options") or {}
        if (not source or auto.get("depth") != 10 or auto.get("replay_policy") != "fixed"
                or settings.get("objective") != FOUR_PLUS or settings.get("hit_target") != 4
                or settings.get("budget_mode") not in (SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE)):
            return None
        lot = require_lottery(game, "RO")
        amount = budget_in_bani(settings["budget_lei"])
        if nearest_single_scheme(lot, amount)[1] != amount:
            return None
        layout, = recommend_games(settings["budget_lei"], FOUR_PLUS, game,
                                  **official_layout_options(settings["budget_mode"]))
        if layout["budget_mode"] != settings["budget_mode"] or budget_plan_scheme(layout).code != settings["scheme"]:
            return None
        engine = _forecast_engine(lot, source, 0)
        dates = history_dates(engine.data)
        if dates is None:
            return None
        start = _holdout(training_cutoffs(engine.data), auto["depth"])
        window = dict(training_rows=int(start), rows=len(dates) - start,
                      first_date=dates.iloc[start].date().isoformat(), last_date=dates.iloc[-1].date().isoformat())
        ev = _layout_evidence(layout, dict(game=game, source=source[0], settings=settings,
                                          history_hash=engine.audit["hash"], summary=window))
        card = _cached(layout, ev)
        if card is None:
            return None
        pending.append((card, ev, source))
    plans = []
    for card, ev, source in pending:
        plan = _refit(card, ev, source)
        plan["walk_forward"]["settings"]["catalog_calibrated"] = True
        plans.append(plan)
    return plans or None


def _final_price(plan, request, day):
    if not is_special_day(day) or plan["budget_mode"] == SIMPLE_MODE:
        return plan
    # Keep the reference layout for checking the nominal selection. Charge the
    # actual number of variants on the target day, once per physical slip.
    price = effective_price_bani(plan, day)
    output = dict(plan, budget_bani=budget_in_bani(request), reference_budget_bani=plan["budget_bani"],
                  price_bani=price, forecast=dict(plan["forecast"], target_day=day))
    expanded = expand_plan(output)
    if "evaluation" in plan:
        output["evaluation"] = dict(plan["evaluation"], price_bani=expanded.price_bani,
                                     budget_bani=output["budget_bani"], layout=layout_identity(output))
    return output


def _joint_finalist(winner, contest, choices, simple_key, simple_name, reduced, validation_trials, request, day,
                    new_trials=None, hybrid_trials=None, chronological=None, direct=None):
    """Preserve the deployed choice as a floor before considering new layouts."""
    previous = contest["selected"]
    old_hits = choices.hits(simple_key) if previous == simple_name else reduced[previous][0]
    race = JointSelection(winner["game"], previous, old_hits, coverage(winner), choices.split, choices.recent,
                          reduced_keys=reduced)
    if race.floor != hit_order(winner["walk_forward"]["summary"])[:2]:
        raise ValueError("Seria de referință nu corespunde biletului Auto.")
    keys = {}

    def challengers():
        for label, (values, _) in reduced.items():
            yield label, values
        for key, values in choices.candidates():
            label = "Simple · " + simple_label(key)
            keys[label] = key
            yield label, values

    def paid_rows(label):
        if label in keys:
            return choices.rows(keys[label])
        return main_rows(reduced[label][1]())

    race.choose(challengers(), paid_rows)
    selected = race.activate(choices.validate_policy(validation_trials))
    # Recreate the previous deployment before raising either floor. Internally
    # a simple strategy is identified by its reproducible key, not its UI text.
    key = keys.get(selected, selected)
    daily = reduced[key][0] if key in reduced else choices.hits(key)
    trials = {name: (hits, lambda build=build: main_rows(build()))
              for name, (hits, build) in reduced.items()}
    proof = choices.optimize(key, daily, tuple(reversed(race.score[2:])),
                             race.validation, trials, validation_trials)
    def extend(options):
        for name, (hits, build) in (options or {}).items():
            reduced[name] = validation_trials[name] = hits, build
            trials[name] = hits, lambda build=build: main_rows(build())
            contest["scores"][name] = _compact_score(build()["walk_forward"]["summary"])

    extend(new_trials)
    proof = choices.discover(proof, trials, validation_trials)
    extend(hybrid_trials)
    proof = choices.combine(proof, trials, validation_trials)
    proof = optimize_slips(choices, proof, validation_trials)
    options = {}
    dynamic_reduced = set()
    residual_reduced = {}
    joker_reduced = {}
    long_trials = {}
    for label, (values, rows_at, ticket) in (chronological or {}).items():
        policy = ticket["walk_forward"]["settings"].get("selection_policy")
        if policy == EXTENDED:
            long_trials[label] = values, ticket
        elif policy == RESIDUAL:
            residual_reduced[label] = values, rows_at
        elif policy in JOKER_BASE:
            parent = label.rsplit(" · ", 1)[0] + " · " + CHRONO_NAMES[JOKER_BASE[policy]]
            joker_reduced[label] = (parent, values, rows_at)
        else:
            options[label] = values, rows_at
        if policy in DYNAMIC_NAMES:
            dynamic_reduced.add(label)
        reduced[label] = values, lambda plan=ticket: plan
        contest["scores"][label] = _compact_score(ticket["walk_forward"]["summary"])
    original_keys = reduced.keys() - residual_reduced.keys() - joker_reduced.keys() - long_trials.keys()
    proof = choices.chronological(proof, options, direct, reduced_keys=original_keys,
                                  dynamic_reduced=dynamic_reduced, residual_reduced=residual_reduced,
                                  joker_reduced=joker_reduced)
    if len(long_trials) == 1:
        label, = long_trials
        values, trial = long_trials[label]
        incumbent = None
        if proof["selected"] in reduced:
            baseline = reduced[proof["selected"]][1]()
            if ticket_codes(baseline["tickets"]) == ticket_codes(trial["tickets"]):
                incumbent = baseline["walk_forward"]["settings"].get("selection_policy")
        proof = compare_extended(proof, label, values, trial["walk_forward"]["extended_replay"],
                                 incumbent, coverage(trial))
    key = proof["reference"]
    best = proof["selected"]
    if best not in reduced:
        winner = choices.build(best)
        for record in contest["comparisons"]:
            if record["layout"] == "simple":
                record["selected"] = best
        contest.update(simple_hits=proof["selected_hits"][0], simple_five=proof["selected_hits"][1])
        selected = "Simple · " + simple_label(best)
    else:
        winner = _final_price(reduced[best][1](), request, day)
        contest.update(reduced_hits=proof["selected_hits"][0], reduced_five=proof["selected_hits"][1])
        selected = best
    summary = winner["walk_forward"]["summary"]
    if (list(hit_order(summary)[:2]) != proof["selected_hits"]
            or list(coverage(winner)) != proof["selected_counts"]
            or winner["attained"] != proof["selected_counts"][0] or winner["denominator"] != race.denominator):
        raise ValueError("Biletul Auto nu reproduce acoperirea și rezultatul selectate.")
    proof.update(selected_key=best, reference_key=key, selected=selected, reference=key if key in reduced else "Simple · " + simple_label(key))
    contest["scores"][selected] = _compact_score(summary)
    contest.update(selected=selected, joint_selection=proof)
    return winner


def choose_auto_ticket(plan, source, *, requested_budget_lei=None, target_day=None):
    """Use one calendar window for simple tickets, the reference code and the portfolio."""
    ev = plan.get("walk_forward") or {}
    settings = ev.get("settings") or {}
    if not (settings.get("auto_options_result") or settings.get("catalog_calibrated")) or ev.get("auto_comparison"):
        return plan
    summary = ev["summary"]
    # Legacy pattern-only records lack paid threshold counts and a complete
    # option profile. They cannot enter a joint comparison.
    if (settings.get("objective") != FOUR_PLUS or ev.get("omitted_indices")
            or "ticket_4plus" not in summary or "ticket_5plus" not in summary):
        return select_pattern_ticket(plan, source)
    _check_price(plan, ev)
    game = plan["game"]
    request = settings["budget_lei"] if requested_budget_lei is None else requested_budget_lei
    require_lottery(game, "RO")
    candidates = []
    compared = []
    original = {}
    preferred = set()
    series = {}
    guard = None
    reduced_trials = {}
    new_trials = {}
    hybrid_trials = {}
    chronological = {}
    direct = {}
    validation_trials = {}
    pending = []
    if effective_price_bani(plan, target_day) <= budget_in_bani(request):
        # The nearest single code remains eligible even when the theoretical
        # coverage optimizer proposed a certified multi-zone portfolio.
        modes = [SINGLE_SCHEME_MODE]
        if plan["budget_mode"] == CERTIFIED_PORTFOLIO_MODE:
            modes.append(CERTIFIED_PORTFOLIO_MODE)
        for mode in modes:
            layout, = recommend_games(settings["budget_lei"], FOUR_PLUS, game, **official_layout_options(mode))
            if effective_price_bani(layout, target_day) > budget_in_bani(request):
                continue
            ref = _layout_evidence(layout, ev)
            title = _label(layout)
            card = _matching_card(layout, ref) or _recompute(layout, ref, source)
            if card:
                name = f"LR {title} · {switch_name(card['best'])}"
                candidates.append((name, card["summary"], lambda c=card, e=ref: _refit(c, e, source)))
                reduced_trials[name] = card["hits"][card["best"]], candidates[-1][2]
                original[name] = card["summary"]
                compared.append(dict(layout=title, switches=card["scores"], selected=card["best"]))
                for bits in sorted(card["hits"]):
                    series[f"LR {title} · {bits}"] = (True, False, card["hits"][bits])
            template = dict(layout, walk_forward=ref, forecast=plan["forecast"])
            daily = {}
            prefix = {}
            for method, trial in ranked_plans(template, source, hit_series=daily, include_blends=True,
                                                include_discovery=True, include_hybrid=True, chronological=prefix,
                                                include_residual=mode == SINGLE_SCHEME_MODE):
                name = f"LR {title} · {ALL_NAMES[method]}"
                if method in ARMS:
                    direct[name] = daily[method]
                if method in CHRONO_NAMES or method in (RESIDUAL, EXTENDED) or method in JOKER_BASE:
                    chronological[name] = daily[method], prefix[method], trial
                    continue
                if method in HYBRID_NAMES:
                    hybrid_trials[name] = daily[method], lambda t=trial: t
                    continue
                if method in DISCOVERY:
                    new_trials[name] = daily[method], lambda t=trial: t
                    continue
                reduced_trials[name] = daily[method], lambda t=trial: t
                validation_trials[name] = reduced_trials[name]
                if method in BLEND_NAMES:
                    continue
                candidates.append((name, trial["walk_forward"]["summary"], lambda t=trial: t))
                if method in BASE_RANKINGS:
                    original[name] = trial["walk_forward"]["summary"]
                if method == PATTERN_POLICY and game == "joker":
                    preferred.add(name)
                series[name] = (method in BASE_RANKINGS, name in preferred, daily[method])
            if card:
                # A switch changes the chosen numbers, not the positional design.
                # Use the same geometry even if a switch later becomes unavailable.
                shape = validation_trials[f"LR {title} · {RANKING_NAMES[PATTERN_POLICY]}"][1]
                for bits in sorted(card["hits"]):
                    validation_trials[f"LR {title} · {bits}"] = card["hits"][bits], shape
    else:
        compared.append(dict(layout=_label(plan), over_budget=True,
                             price_bani=effective_price_bani(plan, target_day)))
    reduced_scores = {key: _compact_score(score) for key, score, _ in candidates}
    old_four = max((s["ticket_4plus"] for s in original.values()), default=0)
    simple_name = None
    try:
        simple_quote(game, request, target_day)
    except ValueError:
        pass
    else:
        simple = simple_plan(game, request, source, target_day=target_day, start=summary["training_rows"],
                             lookback=settings["lookback"], other_floor=old_four, reduced_series=series, pending=pending)
        proof = simple["walk_forward"]
        guard = proof["promotion"]
        if (proof["history_hash"] != ev["history_hash"] or not _full(proof["summary"], summary)):
            raise ValueError("Perioadele pentru variante simple și scheme reduse diferă.")
        name = "Simple · " + simple_label(proof["selected"])
        simple_name = name
        previous = proof["reference"]
        original["Simple · " + simple_label(previous)] = proof["comparison"][previous]
        candidates.append((name, proof["summary"], lambda: simple))
        compared.append(dict(layout="simple", rankings=proof["comparison"], selected=proof["selected"]))
    if not candidates:
        raise ValueError("Nu există o metodă evaluată integral.")
    results = {name: _compact_score(row) for name, row, _ in candidates}
    reference = max(original, key=lambda k: hit_order(original[k]))
    baseline = _compact_score(original[reference])
    floor = baseline["ticket_4plus"]
    # The best simple method may already have displaced the old simple winner.
    # Include the latter's threshold even when the new plan is strictly better.
    # Reconstruct the historical incumbent. The joint race below compares
    # actual paid coverage and resolves ties between ticket types.
    selected = best_at_floor(results, floor, preferred)
    if guard and not guard["accepted"]:
        selected = reference
    score = results[selected]
    if score["ticket_4plus"] < floor or score["ticket_5plus"] < baseline["ticket_5plus"]:
        raise ValueError("Scorul Auto a scăzut față de selecția de referință.")
    make_plan = next(build for name, _, build in candidates if name == selected)
    winner = _final_price(make_plan(), request, target_day)
    reduced_name = None
    if reduced_scores:
        reduced_name, _ = dual_winner(reduced_scores, (k for k in original if k in reduced_scores),
                                  other_floor=floor, preferred=preferred)
    contest = dict(selected=selected, evaluated=summary["rows"], scores=results, comparisons=compared,
                   reference=reference, baseline=baseline, promotion=guard,
                   reduced_hits=results[reduced_name]["ticket_4plus"] if reduced_name else None,
                   reduced_five=results[reduced_name]["ticket_5plus"] if reduced_name else None,
                   simple_hits=results[simple_name]["ticket_4plus"] if simple_name else None,
                   simple_five=results[simple_name]["ticket_5plus"] if simple_name else None)
    if pending:
        winner = _joint_finalist(winner, contest, pending[0], simple["walk_forward"]["selected"],
                                 simple_name, reduced_trials, validation_trials, request, target_day, new_trials, hybrid_trials,
                                 chronological, direct)
        score = results[contest["selected"]]
    proof = dict(winner["walk_forward"], auto_comparison=contest)
    if _compact_score(proof["summary"]) != score:
        raise ValueError("Scorul variantei finale diferă de scorul selectat.")
    if winner["price_bani"] > budget_in_bani(request):
        raise ValueError("Prețul Auto depășește bugetul introdus.")
    result = {**winner, "walk_forward": proof}
    if game in ("6/49", "5/40") and pending and result["budget_mode"] == SIMPLE_MODE:
        from loto_enterprise.core.lr_fusion_auto import challenge
        result = challenge(result, pending[0], source)
        from loto_enterprise.core.lr_distinct_auto import challenge_distinct
        result = challenge_distinct(result, pending[0])
    if game == "joker":
        from loto_enterprise.core.lr_joker_allocation import allocate_joker
        result = allocate_joker(result, source, choices=pending[0] if pending else None)
    if pending and result["budget_mode"] == SIMPLE_MODE:
        from loto_enterprise.core.lr_surgical_pack import challenge_auto_surgical
        result = challenge_auto_surgical(result, pending[0])
    return result
