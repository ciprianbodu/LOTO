"""Fill budget tickets from a pool ranked by the production selector."""

from __future__ import annotations

from covering.lr_catalog_cache import catalog_cache
import io
import json
import logging
import math
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from covering.lr_budget import budget_in_bani, official_layout_options, recommend_games
from covering.lr_pool_budget import positional_recipe, required_pool_size, restrict_to_pool
from covering.lr_refinement_status import merge_refinements, refinement_complete
from covering.lr_pool_ranking import LR_MAX_CONSECUTIVE_RUN, LR_RESTRICTED_RANGE, lr_pool_capacity, rank_lr_pool
from covering.lr_selection import lr_pool_sizes, resolve_lr_scheme, select_lr_scheme
from covering.probability import _integer
from loto_engine import LotoEngine
from loto_enterprise.benchmark import decision
from loto_enterprise.benchmark.lr_provenance import dynamic_formulas, layout_formulas, lr_semantics
from loto_enterprise.benchmark.methods import call_method, list_methods
from loto_enterprise.benchmark.restricted_decision import restricted_bench_scores
from loto_enterprise.core.draw_validation import valid_draw_matrix
from loto_enterprise.core.dynamic_winner import choose_dynamic_winner
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS, online_ticket_forecast
from loto_enterprise.core.method_selector import combine_ensemble_scores
from loto_enterprise.core.ranking import longest_consecutive_run, rank_by_score


_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def budget_plan_scheme(plan):
    """Official scoring scheme for the full set of positions the budget needs."""
    game = plan["game"]
    zones = [zone for ticket in plan["tickets"] for zone in ticket]
    if not zones:
        raise ValueError("Bugetul nu permite nicio schemă LR pentru acest joc.")
    if len(zones) == 1:
        return resolve_lr_scheme(game, zones[0]["code"], pool_size=zones[0]["pool_size"])
    from covering.lr_budget import CERTIFIED_PORTFOLIO_MODE

    if plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
        anchor = max(zones, key=lambda zone: (zone["pool_size"], zone["code"]))
        return resolve_lr_scheme(game, anchor["code"], pool_size=anchor["pool_size"])
    required = required_pool_size(plan)
    sizes = lr_pool_sizes(game)
    size = next((width for width in sizes if width >= required), sizes[-1])
    return select_lr_scheme(game, size)


@catalog_cache(maxsize=32, semantic_key=dynamic_formulas)
def _dynamic_scores(game, code, draws, cutoffs, excluded_numbers=()):
    lot = require_lottery(game, "RO")
    matrix = np.frombuffer(draws, dtype=np.int32).reshape(-1, lot.draw_n)
    return choose_dynamic_winner(
        matrix, cutoffs, resolve_lr_scheme(game, code), excluded_numbers=excluded_numbers,
        max_run=LR_MAX_CONSECUTIVE_RUN,
    )


@catalog_cache(maxsize=24, semantic_key=lambda: (dynamic_formulas(), layout_formulas()), cache_if=refinement_complete)
def _live_budget_forecast(game, code, layout_json, draws, dates, bonus, inverse, dynamic, lookback, joker_size, limits,
                          recipe):
    from loto_enterprise.benchmark.lr_budget_scoring import replay_budget_portfolios

    lot = require_lottery(game, "RO")
    layout = json.loads(layout_json)
    matrix = np.frombuffer(draws, dtype=np.int32).reshape(-1, lot.draw_n)
    frame = pd.DataFrame({"date": dates})
    if bonus is not None:
        frame["joker"] = bonus
    size = len(matrix)
    return replay_budget_portfolios(
        layout, lot, resolve_lr_scheme(lot.geometry, code), matrix, frame, [size],
        inverse=inverse, dynamic=dynamic, lookback=lookback, joker_size=joker_size, number_range=limits, recipe=recipe,
    )[size]


def _paid_budget_forecast(plan, lot, scheme, full_frame, full_matrix, engine, *,
                          limits, inverse, dynamic, lookback, joker_size, recipe, prepared=None):
    dates = history_dates(full_frame)
    if dates is None:
        return None
    bonus = None
    if lot.geo.second:
        values, valid = valid_draw_matrix(full_frame, ["joker"], draw_n=1, max_num=lot.geo.second.max_n)
        aligned = np.zeros(len(full_matrix), dtype=np.int32)
        aligned[valid] = values[:, 0]
        bonus = tuple(map(int, aligned))
    if prepared is not None:
        from loto_enterprise.benchmark.lr_budget_scoring import paid_snapshot_identities

        origin = len(full_matrix)
        identities = paid_snapshot_identities(
            recipe, scheme, full_matrix, dates, bonus, [origin], inverse=inverse, dynamic=dynamic,
            lookback=lookback, joker_size=joker_size, number_range=limits,
        )
        if (prepared.get("portfolio_refinement") != recipe.portfolio_refinement
                or prepared.get("paid_snapshot_sha256") != identities[origin]):
            prepared = None
    if prepared is None:
        prepared = _live_budget_forecast(
            lot.game_id, scheme.code, json.dumps(plan, sort_keys=True),
            np.ascontiguousarray(full_matrix, dtype=np.int32).tobytes(),
            tuple(dates.dt.strftime("%Y-%m-%d")), bonus, inverse, dynamic, lookback, joker_size, limits, recipe,
        )
    if error := prepared.get("error"):
        raise ValueError(error)
    forecast = deepcopy(prepared)
    forecast.update(
        generated=False, dynamic=dynamic, code=scheme.code, inverse=inverse, number_range=limits,
        inverse_range=limits if inverse else None, max_consecutive_run=LR_MAX_CONSECUTIVE_RUN,
        rows=len(engine.data), date=dates.iloc[-1].strftime("%d-%m-%Y"),
        history_hash=engine.audit.get("hash"), history_sha256=engine.audit.get("history_sha256"),
    )
    return forecast


def _forecast_engine(lot, source, lookback, expected_hash=None):
    engine = LotoEngine(lot.geometry, game_key=lot.bench_key, country=lot.country)
    if source is None:
        loaded = engine.load_data(str(_ROOT / lot.csv))
    else:
        # Replay the worker's index-free CSV serialization, including dtype inference,
        # chronological normalization and the content hash of the complete valid history.
        with io.StringIO(source[1].to_csv(index=False)) as stream:
            loaded = engine.load_data(stream)
    if not loaded:
        raise ValueError("Istoricul jocului nu conține extrageri valide.")
    if expected_hash and engine.audit["hash"] != expected_hash:
        raise ValueError("Istoricul disponibil diferă de cel al pool-ului generat. Regenerați pool-ul.")
    engine._bind_lr_decision()
    return _apply_lookback(engine, lookback)


def _apply_lookback(engine, lookback):
    if 0 < lookback < 100:
        rows = max(1, int(len(engine.data) * (lookback / 100)))
        engine.data = engine.data.tail(rows)
        engine._draw_matrix = engine._draw_matrix[-rows:]
    return engine


def _stored_members_valid(members, methods):
    return isinstance(members, list) and bool(members) and all(
        isinstance(member, dict) and isinstance(member.get("method"), str) and member["method"] in methods
        and type(member.get("weight")) in (int, float) and math.isfinite(member["weight"]) and member["weight"] > 0
        for member in members
    )


def _rebench_candidates(entries, lot, scheme, number_range, dynamic, lookback, hit_target, joker_size, layout,
                        current_recipe):
    """Keep complete, reusable profiles for this geometry before validating the full CSV hash."""
    if not entries or number_range not in (None, LR_RESTRICTED_RANGE):
        return []
    urn_keys = {lot.bench_key}
    if lot.bench_key_urna2:
        urn_keys.add(lot.bench_key_urna2)
    methods = set(list_methods())
    candidates = []
    target = decision.BENCH_HIT_TARGET if hit_target is None else hit_target
    semantics = lr_semantics(lot, scheme, target, layout=layout)
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("game") != lot.game_id:
            continue
        settings, report = entry.get("settings"), entry.get("result")
        if (not isinstance(settings, dict) or not isinstance(report, dict) or not report.get("history_hash")
                or report.get("max_consecutive_run") != LR_MAX_CONSECUTIVE_RUN
                or report.get("semantics") != semantics):
            continue
        if number_range is not None:
            expected_range = list(number_range)
            if (report.get("restricted_range") != expected_range
                    or settings.get("restricted_range", expected_range) != expected_range):
                continue
        if (settings.get("restricted") is not (number_range is not None)
                or settings.get("dynamic") is not dynamic or type(settings.get("inverse")) is not bool
                or str(settings.get("scheme")) != str(scheme.code)
                or type(settings.get("lookback")) not in (int, float)
                or (settings["lookback"] or 100) != (lookback or 100)
                or settings.get("hit_target") != (decision.BENCH_HIT_TARGET if hit_target is None else hit_target)
                or (lot.bench_key_urna2 and settings.get("joker_size") != joker_size)):
            continue
        portfolio = report.get("portfolio") or {}
        if not isinstance(portfolio, dict):
            continue
        paid_profile = bool(portfolio) or settings.get("budget_lei") is not None
        evidence = report.get("portfolio_refinement", portfolio.get("portfolio_refinement"))
        if evidence is not None:
            if not isinstance(evidence, dict) or evidence.get("complete") is not True:
                continue
            if paid_profile and not evidence.get("recipe_sha256"):
                continue
            if evidence.get("recipe_sha256"):
                from covering.lr_budget import played_joker_slots, scoring_width

                width = scoring_width(layout)
                slots = played_joker_slots(layout, joker_size) if lot.geo.second else 0
                current = current_recipe(width, slots)
                if evidence != current.portfolio_refinement:
                    continue
        elif paid_profile:
            # A paid profile needs the positional recipe that its comparison used.
            continue
        urns = {}
        for urn in report.get("urns") or ():
            if not isinstance(urn, dict) or urn.get("game_key") not in urn_keys:
                continue
            profile = urn.get("decision")
            if isinstance(profile, dict) and _stored_members_valid(profile.get("members"), methods):
                urns[urn["game_key"]] = profile
        if urns.keys() == urn_keys:
            candidates.append((report["history_hash"], settings["inverse"], urns))
    return candidates


def _profile_scores(choice, matrix, cutoffs, maximum, excluded, count):
    profile, member_key = choice
    contributions = []
    blocked = set(excluded)
    for member in profile[member_key]:
        method = member["method"]
        scores, _ = call_method(method, matrix, maximum, history_cutoffs=cutoffs)
        eligible = {n: score for n, score in scores.items() if 1 <= n <= maximum and n not in blocked}
        contributions.append((method, eligible, member["weight"]))
    audit = {}
    scores = combine_ensemble_scores(contributions, audit)
    if len(scores) < count:
        raise ValueError("Metoda salvată de Re-Bench nu a produs suficiente scoruri pentru acest pool.")
    active = audit["ensemble_active"]
    reference = member_key == "reference_members"
    return scores, {
        "method": " + ".join(name for name, _ in active),
        "members": [{"method": name, "weight": weight} for name, weight in active],
        "source": "lr_rebench_reference" if reference else "lr_rebench",
        "fallback": bool(profile.get("fallback")) and not reference,
        "low_confidence": bool(profile.get("low_confidence")) and not reference,
        "hit_target": profile.get("target"), "evaluated": profile.get("evaluated"), "folds": profile.get("folds", []),
    }


def _same_profile_recipe(actual, expected):
    return isinstance(expected, list) and bool(expected) and len(actual) == len(expected) and all(
        isinstance(reference, dict) and member["method"] == reference.get("method")
        and type(reference.get("weight")) in (int, float) and member["weight"] == reference["weight"]
        for member, reference in zip(actual, expected, strict=True)
    )


def _mismatched_inverse_references(lot, engine, scheme, dynamic, profile, direct_profiles, direct_forecast):
    """Ensure a paid inverse profile excludes the reference policy it evaluated."""
    from loto_enterprise.benchmark.lr_budget_scoring import LIVE_BUDGET_REFERENCE

    mismatched = []
    for key, (inverse, _) in profile.items():
        if inverse.get("reference_policy") == LIVE_BUDGET_REFERENCE:
            if (direct_forecast.get("selection") or {}).get("source") != "paid_budget" or direct_profiles:
                mismatched.append(key)
            continue
        expected = inverse.get("reference_members")
        current = direct_profiles.get(key)
        if current is not None:
            actual, member_key = current
            if not _same_profile_recipe(actual[member_key], expected):
                mismatched.append(key)
        elif key == lot.bench_key and dynamic and expected in ([], ()):
            if direct_forecast["generated"]:
                scores, _ = _dynamic_scores(
                    lot.game_id, scheme.code, engine._draw_matrix.tobytes(), training_cutoffs(engine.data), (),
                )
                if set(rank_lr_pool(scores, len(direct_forecast["pool"]))) != set(direct_forecast["pool"]):
                    mismatched.append(key)
        else:
            mismatched.append(key)
    return sorted(mismatched)


def _check_capacity(name, maximum, count, excluded):
    remaining = maximum - len(excluded)
    if remaining < count:
        raise ValueError(
            f"{name}: rămân {remaining} numere eligibile după excluderea celor "
            f"{len(excluded)} din pool-ul normal. Sunt necesare {count}."
        )


def _score_pool(lot, engine, scheme, dynamic, joker_size, *, excluded=(), excluded_jokers=(), hit_target=None,
                profiles=None, bonus_history=None, width=None):
    width = scheme.n if width is None else width
    eligible = set(range(1, lot.max_n + 1)).difference(excluded)
    capacity = lr_pool_capacity(eligible)
    if capacity < width:
        raise ValueError(
            f"Din {len(eligible)} numere eligibile se pot alege cel mult {capacity} fără trei consecutive. "
            + (f"Cod {scheme.code} necesită {scheme.n}." if width == scheme.n
               else f"Portofoliul necesită {width} numere.")
        )
    engine._winner_pool_hint = width
    profiles = profiles or {}
    if lot.bench_key in profiles:
        scores, selection = _profile_scores(
            profiles[lot.bench_key], engine._draw_matrix, training_cutoffs(engine.data), lot.max_n, excluded, width,
        )
    elif dynamic:
        scores, selection = _dynamic_scores(
            lot.game_id, scheme.code, engine._draw_matrix.tobytes(), training_cutoffs(engine.data), excluded,
        )
    elif excluded:
        scores, selection = restricted_bench_scores(
            engine._draw_matrix, training_cutoffs(engine.data), lot.bench_key, width, excluded, hit_target,
            strict_lr=True,
        )
    else:
        scores = engine._get_timesfm_scores()
        selection = engine.audit.get("bench_winner", {}).get(
            lot.bench_key, {"method": "frequency", "fallback": True},
        )
    if not scores:
        scores, _ = call_method("frequency", engine._draw_matrix, lot.max_n)
    pool = rank_lr_pool({int(n): s for n, s in scores.items() if int(n) in eligible}, width)
    jokers, bonus = (), None
    if lot.bench_key_urna2:
        maximum = lot.geo.second.max_n
        if lot.bench_key_urna2 in profiles or excluded_jokers:
            history = bonus_history if bonus_history is not None and lot.bench_key_urna2 in profiles else engine.data
            matrix, valid = valid_draw_matrix(history, ["joker"], draw_n=1, max_num=maximum)
            if not len(matrix):
                raise ValueError("Istoricul Urnei 2 Joker nu conține extrageri valide.")
            bounds = training_cutoffs(history.loc[valid])
            if lot.bench_key_urna2 in profiles:
                bonus_scores, bonus = _profile_scores(
                    profiles[lot.bench_key_urna2], matrix, bounds, maximum, excluded_jokers, joker_size,
                )
            else:
                bonus_scores, bonus = restricted_bench_scores(
                    matrix, bounds, lot.bench_key_urna2, 1, excluded_jokers, hit_target,
                )
            jokers = tuple(rank_by_score({
                n: score for n, score in bonus_scores.items() if 1 <= n <= maximum and n not in excluded_jokers
            }, joker_size))
            if len(jokers) != joker_size:
                raise ValueError("Pool-ul eligibil al Urnei 2 Joker nu poate fi completat.")
        elif engine._valid_joker_values().size:
            bonus_scores = engine._get_timesfm_scores(is_joker_drum=True)
            ranked = rank_by_score({n: s for n, s in bonus_scores.items() if 1 <= n <= maximum}, joker_size)
            if not ranked:
                ranked = engine._get_hard_core_joker(engine.analyze_joker_frequency(), pool_size=joker_size)
            jokers = tuple(ranked)
            bonus = engine.audit.get("bench_winner", {}).get(
                lot.bench_key_urna2, {"method": "frequency", "fallback": True},
            )
    dates = history_dates(engine.data)
    return {
        "pool": pool, "jokers": jokers, "selection": deepcopy(selection), "joker_selection": bonus,
        "date": dates.iloc[-1].strftime("%d-%m-%Y") if dates is not None else None,
        "rows": len(engine.data), "history_hash": engine.audit.get("hash"),
        "history_sha256": engine.audit.get("history_sha256"),
        "code": scheme.code, "dynamic": dynamic, "generated": False,
    }


def _generated_pool(lot, result):
    audit = result.get("audit") or {}
    winners = audit.get("bench_winner") or {}
    main = winners.get(lot.bench_key) or {}
    selection = audit.get("dynamic_selection") or main.get("dynamic_selection")
    context = result.get("context") or {}
    days = context.get("last_3") or []
    date = days[-1].get("date") if days else None
    return {
        "pool": result.get("hard_core"),
        "jokers": result.get("joker_pool") or result.get("hard_core_joker") or (),
        "selection": selection or main,
        "joker_selection": winners.get(lot.bench_key_urna2),
        "date": date if date and date != "N/A" else None,
        "rows": result.get("total_draws") or 0,
        "history_hash": audit.get("hash"),
        "history_sha256": audit.get("history_sha256"),
        "code": (result.get("lr_scheme_code") or (audit.get("lr_scheme") or {}).get("code")
                 or context.get("lr_scheme_code") or (selection or {}).get("scheme_code")),
        "dynamic": bool(selection), "generated": True,
    }


def _balls(values, maximum):
    balls = tuple(_integer(n) for n in (values or ()))
    if len(set(balls)) != len(balls) or any(not 1 <= n <= maximum for n in balls):
        raise ValueError("Pool-ul conține numere duplicate sau în afara urnei.")
    return balls


def _number_range(limits):
    if limits is None:
        return None
    if not isinstance(limits, (list, tuple)) or len(limits) != 2:
        raise ValueError("Intervalul numerelor principale necesită două limite întregi.")
    low, high = map(_integer, limits)
    if low > high:
        raise ValueError("Limita inferioară a intervalului depășește limita superioară.")
    return low, high


def main_pool_shortfall(scheme, base_size, excluded_count, number_range, needed=None):
    """Explain a cardinality shortfall before selecting or grading any tickets."""
    needed = scheme.n if needed is None else needed
    # If even the direct pool does not fit, no excluded pool can be formed.
    excluded = excluded_count if base_size >= needed else 0
    remaining = base_size - excluded
    if remaining >= needed:
        return None
    scope = f"În intervalul {number_range[0]}–{number_range[1]}" if number_range else "În urna principală"
    exclusion = (f" după excluderea pool-ului normal ({base_size} − {excluded} = {remaining})"
                 if excluded else "")
    demand = (f"Cod {scheme.code} necesită {scheme.n}." if needed == scheme.n
              else f"Portofoliul necesită {needed} numere.")
    return f"{scope} rămân {remaining} numere eligibile{exclusion}. {demand}"


def _range_exclusions(lot, scheme, number_range, normal_pool=(), needed=None):
    """Fixed main-urn exclusions shared by historical ranking and the next draw."""
    needed = scheme.n if needed is None else needed
    blocked = set(normal_pool)
    if number_range is None:
        _check_capacity(lot.name, lot.max_n, needed, blocked)
    else:
        low, high = number_range
        base = {n for n in range(1, lot.max_n + 1) if low <= n <= high}
        if error := main_pool_shortfall(scheme, len(base), len(base & blocked), number_range, needed=needed):
            raise ValueError(error)
        blocked.update(set(range(1, lot.max_n + 1)).difference(base))
    return tuple(sorted(blocked))


def _inverse_forecast(lot, engine, scheme, dynamic, normal_pool, normal_jokers, hit_target, number_range,
                      profiles=None, bonus_history=None, width=None, joker_slots=None):
    width = scheme.n if width is None else width
    slots = len(normal_jokers) if joker_slots is None else joker_slots
    normal = tuple(sorted(normal_pool))
    blocked = _range_exclusions(lot, scheme, number_range, normal, needed=width)
    excluded_jokers = tuple(sorted(normal_jokers))
    if lot.bench_key_urna2:
        _check_capacity("Urna 2 Joker", lot.geo.second.max_n, slots, excluded_jokers)
    forecast = _score_pool(
        lot, engine, scheme, dynamic, slots, excluded=blocked, width=width,
        excluded_jokers=excluded_jokers, hit_target=hit_target, profiles=profiles, bonus_history=bonus_history,
    )
    forecast.update(excluded_pool=list(normal), eligible_count=lot.max_n - len(blocked), inverse_range=number_range)
    if lot.bench_key_urna2:
        forecast.update(excluded_jokers=excluded_jokers, eligible_joker_count=lot.geo.second.max_n - len(excluded_jokers))
    return forecast


def _budget_forecast(plan, lot, requested_code, result, source, lookback, dynamic, joker_size, inverse, hit_target,
                     number_range, exclude_generated_pool=False, lr_rebench_entries=(), selection_policy=None,
                     paid_snapshot=None, *, current_recipe):
    from covering.lr_budget import played_joker_slots, scoring_width

    scheme = budget_plan_scheme(plan)
    width = scoring_width(plan)
    slots = played_joker_slots(plan, joker_size) if lot.geo.second else 0
    number_range = _number_range(number_range)
    if inverse and not exclude_generated_pool:
        low, high = number_range or (1, lot.max_n)
        size = max(0, min(high, lot.max_n) - max(1, low) + 1)
        if error := main_pool_shortfall(scheme, size, width, number_range, needed=width):
            raise ValueError(error)
    filename = source[0] if source else Path(lot.csv).name
    if selection_policy == ONLINE_TICKET_EXPERTS:
        if exclude_generated_pool:
            raise ValueError("Fixed Share necesită pool-ul direct calculat cu aceeași politică.")
        engine = _forecast_engine(lot, source, 0)
        played = online_ticket_forecast(
            lot, plan, scheme, engine.data, inverse=inverse, number_range=number_range,
            lookback=lookback, joker_size=joker_size, objective=plan["objective"],
            recipe=current_recipe(width, slots),
        )
        plan.clear()
        plan.update(played)
        forecast = plan["forecast"]
        forecast.update(filename=filename, history_hash=engine.audit["hash"],
                        history_sha256=engine.audit["history_sha256"])
        return forecast
    engine, bonus_history = None, None
    full_frame, full_matrix = None, None
    profiles = {}
    candidates = _rebench_candidates(
        () if exclude_generated_pool else lr_rebench_entries, lot, scheme, number_range,
        dynamic, lookback, hit_target, joker_size, plan, current_recipe,
    )
    if candidates:
        try:
            current = _forecast_engine(lot, source, 0)
        except (ValueError, OSError):
            # A completed job may still supply a playable direct pool without a local CSV.
            current = None
        if current is not None:
            for fingerprint, mode, urns in candidates:
                if fingerprint == current.audit["hash"]:
                    profiles.setdefault(mode, urns)
            if profiles:
                if lot.bench_key_urna2:
                    _, valid = valid_draw_matrix(current.data, ["joker"], draw_n=1, max_num=lot.geo.second.max_n)
                    bonus_history = current.data.loc[valid]
                    if 0 < lookback < 100:
                        bonus_history = bonus_history.tail(max(1, int(len(bonus_history) * (lookback / 100))))
                full_frame, full_matrix = current.data, current._draw_matrix
                engine = _apply_lookback(current, lookback)
    inverse_profiles = {key: (p, "members") for key, p in profiles.get(True, {}).items()}
    direct_profiles = {key: (p, "members") for key, p in profiles.get(False, {}).items()}
    if not direct_profiles and inverse_profiles:
        methods = set(list_methods())
        direct_profiles = {
            key: (p, "reference_members") for key, (p, _) in inverse_profiles.items()
            if _stored_members_valid(p.get("reference_members"), methods)
        }
    if profiles and result:
        # An inverse winner ranks the complement. Preserve an identical direct job when
        # this benchmark supplied no replacement recipe for the direct pool.
        generated_hash = (result[1].get("audit") or {}).get("hash")
        if direct_profiles or filename != result[0] or generated_hash != engine.audit["hash"]:
            result = None
    saved = result[1] if result else {}
    previous = _generated_pool(lot, saved) if result else None
    saved_lookback = saved.get("lookback", (saved.get("audit") or {}).get("lookback_pct"))
    same_lookback = saved_lookback is None or (float(saved_lookback) or 100) == (lookback or 100)
    if previous:
        size = len(previous["pool"] or ())
        code = previous["code"] or requested_code
        saved_mode = saved.get("dynamic_method", previous["dynamic"] if previous["selection"] else dynamic)
        same_settings = (
            same_lookback and saved_mode == dynamic
            and (not lot.bench_key_urna2 or len(previous["jokers"]) == slots)
        )
    else:
        code = requested_code
        size = resolve_lr_scheme(lot.geometry, code).n if code is not None else width
        same_settings = False

    # A dynamic winner is specific to the exact LR layout, even at equal width.
    same_scheme = str(code) == str(scheme.code) or (code is None and not dynamic)
    if exclude_generated_pool and (not inverse or previous is None or not size):
        raise ValueError("Excluderea pool-ului generat necesită un rezultat normal și modul invers.")
    # An email describes a completed job: its displayed original is the exclusion
    # even when the budget selects a different scoring scheme for the alternative.
    reuse = exclude_generated_pool or (same_settings and size == width and same_scheme)
    # A legacy dynamic winner may have been chosen on pools that allowed triples.
    saved_limit = saved.get("max_consecutive_run")
    if saved_limit is None:
        saved_limit = (saved.get("context") or {}).get("max_consecutive_run")
    if isinstance(saved_limit, dict):
        saved_limit = saved_limit.get("requested")
    reuse_main = exclude_generated_pool or (
        reuse and (not dynamic or saved_limit == LR_MAX_CONSECUTIVE_RUN)
        and longest_consecutive_run(_balls(previous["pool"], lot.max_n)) <= LR_MAX_CONSECUTIVE_RUN
    )
    restricted_direct = number_range is not None and not exclude_generated_pool
    if engine is None and (not reuse_main or inverse or restricted_direct):
        if result and filename != result[0]:
            raise ValueError("Lipsește istoricul folosit la generarea acestui pool.")
        expected_hash = (saved.get("audit") or {}).get("hash")
        engine = _forecast_engine(lot, source, 0, expected_hash)
        full_frame, full_matrix = engine.data, engine._draw_matrix
        engine = _apply_lookback(engine, lookback)
        if previous and not expected_hash:
            dates = history_dates(engine.data)
            if same_lookback and previous["rows"] and previous["rows"] != len(engine.data):
                raise ValueError("Numărul de extrageri diferă de istoricul pool-ului generat. Regenerați pool-ul.")
            if previous["date"]:
                date = history_dates(pd.DataFrame({"date": [previous["date"]]})).iloc[0]
                if dates is None or date != dates.iloc[-1]:
                    raise ValueError("Ultima extragere diferă de istoricul pool-ului generat. Regenerați pool-ul.")
            if source is None and not (previous["rows"] and previous["date"]):
                raise ValueError("Istoricul inițial al pool-ului generat este indisponibil. Regenerați pool-ul.")

    from loto_enterprise.benchmark.lr_budget_scoring import LIVE_BUDGET_REFERENCE, MIN_PORTFOLIO_DAYS, _MIN_TRAINING_ROWS

    active_reference = reuse_main and not restricted_direct
    if engine is None and active_reference and not exclude_generated_pool and filename == result[0]:
        # The ordinary budget action can perform its own paid comparison when
        # the archived input for an already generated display is available.
        expected_hash = (saved.get("audit") or {}).get("hash")
        try:
            current = _forecast_engine(lot, source, 0, expected_hash)
        except (ValueError, OSError):
            pass
        else:
            full_frame, full_matrix = current.data, current._draw_matrix
            engine = _apply_lookback(current, lookback)
    legacy_refs = inverse_profiles and any(
        profile.get("reference_policy") != LIVE_BUDGET_REFERENCE for profile, _ in inverse_profiles.values()
    )
    paid_available = (
        full_frame is not None and not exclude_generated_pool and not direct_profiles and not legacy_refs
        and (bool(inverse_profiles) or len(full_frame) >= _MIN_TRAINING_ROWS + MIN_PORTFOLIO_DAYS)
    )
    paid = None
    if paid_available:
        if number_range is not None:
            _range_exclusions(lot, scheme, number_range, needed=width)
        paid_inverse = inverse and not inverse_profiles
        paid = _paid_budget_forecast(
            plan, lot, scheme, full_frame, full_matrix, engine, limits=number_range, inverse=paid_inverse,
            dynamic=dynamic, lookback=lookback, joker_size=slots or joker_size, prepared=paid_snapshot,
            recipe=current_recipe(width, slots),
        )
        if paid is not None and (not inverse or paid_inverse):
            if size != width:
                paid.update(expanded_from=size, expanded_to_max=required_pool_size(plan) > width)
            paid["filename"] = filename
            return paid

    # A completed job supplies an external exclusion which could not be replayed causally.
    if paid is not None:
        forecast = paid
    elif active_reference:
        forecast = previous
        filename = result[0]
    else:
        blocked = _range_exclusions(lot, scheme, number_range, needed=width) if restricted_direct else ()
        forecast = _score_pool(lot, engine, scheme, dynamic, slots or joker_size, excluded=blocked,
                               hit_target=hit_target, profiles=direct_profiles, bonus_history=bonus_history,
                               width=width)
        if reuse and lot.bench_key_urna2:
            # Changes to the main urn preserve the compatible generated Joker choice.
            forecast.update(jokers=previous["jokers"], joker_selection=previous["joker_selection"])
        forecast["eligible_count"] = lot.max_n - len(blocked)

    pool = _balls(forecast["pool"], lot.max_n)
    jokers = _balls(forecast["jokers"], lot.geo.second.max_n) if lot.bench_key_urna2 else ()
    if lot.bench_key_urna2 and not jokers:
        raise ValueError("Pool-ul Urnei 2 Joker este indisponibil.")
    if inverse:
        mismatched = _mismatched_inverse_references(
            lot, engine, scheme, dynamic, inverse_profiles, direct_profiles, forecast,
        )
        direct_selection = forecast.get("selection"), forecast.get("joker_selection")
        direct_refinement = forecast.get("portfolio_refinement")
        forecast = _inverse_forecast(lot, engine, scheme, dynamic, pool, jokers, hit_target, number_range,
                                     profiles=None if mismatched else inverse_profiles, bonus_history=bonus_history,
                                     width=width, joker_slots=slots or len(jokers))
        forecast["direct_selection"], forecast["direct_joker_selection"] = direct_selection
        if direct_refinement:
            forecast["portfolio_refinement"] = direct_refinement
        if mismatched:
            forecast["profile_reference_mismatch"] = mismatched
        if mismatched or not inverse_profiles:
            forecast["portfolio_unmeasured"] = (
                "Referința directă disponibilă nu poate fi reconstituită înaintea fiecărei zile de test."
                if active_reference or direct_profiles else "Istoric insuficient pentru comparația pe bilete."
            )
    else:
        if not direct_profiles and paid is None:
            forecast["portfolio_unmeasured"] = (
                "Pool-ul provine dintr-o generare anterioară." if active_reference
                else "Istoric insuficient pentru comparația pe bilete."
            )
        forecast.update(pool=pool, jokers=jokers)
        forecast.setdefault("eligible_count", lot.max_n)
    forecast["history_hash"] = engine.audit.get("hash") if engine is not None else (saved.get("audit") or {}).get("hash")
    forecast["number_range"] = number_range
    forecast["max_consecutive_run"] = LR_MAX_CONSECUTIVE_RUN
    if size != width:
        forecast.update(expanded_from=size, expanded_to_max=required_pool_size(plan) > width)
    forecast.update(filename=filename, code=scheme.code, pool=sorted(forecast["pool"]), inverse=inverse)
    return forecast


def playable_plan_order(item):
    """Order playable tickets by exact probability, price and game identifier."""
    return (
        not item["tickets"], -Fraction(item["attained"], item["denominator"]),
        item["price_bani"], item["game"],
    )


def recommend_playable_games(
    budget_lei, objective, game_id=None, histories=None, *,
    pool_codes, generated=None, lookback=100, dynamic=True, joker_size=5, inverse=False, hit_target=None,
    inverse_range=None, number_range=None, exclude_generated_pool=False, lr_rebench_entries=(),
    selection_policy=None, paid_snapshot=None, paid_recipes=None, single_scheme=False, allow_portfolio=True,
    _replay_plan=None,
):
    """Build a budget plan under the chosen pool or paid-portfolio policy."""
    if selection_policy not in (None, ONLINE_TICKET_EXPERTS):
        raise ValueError(f"Politică de selecție LR necunoscută: {selection_policy!r}.")
    limits = number_range if number_range is not None or not inverse else inverse_range
    lr_rebench_entries = tuple(lr_rebench_entries or ())
    plan_options = {"single_scheme": True, "allow_portfolio": allow_portfolio} if single_scheme else {}
    if _replay_plan is None:
        plans = recommend_games(budget_lei, objective, game_id, **plan_options)
    else:
        # Walk-forward owns the catalog checks. Never mutate its positional template.
        recipe = (paid_recipes or {}).get(game_id)
        if (recipe is None or _replay_plan["game"] != game_id
                or _replay_plan["budget_bani"] != budget_in_bani(budget_lei)
                or _replay_plan["objective"] != objective
                or official_layout_options(_replay_plan.get("budget_mode")) != {
                    "single_scheme": single_scheme, "allow_portfolio": allow_portfolio,
                }
                or not recipe.matches(_replay_plan, recipe.width, recipe.slots)):
            raise ValueError("Planul LR nu corespunde parametrilor validării zilnice.")
        plans = [deepcopy(_replay_plan)]
    for plan in plans:
        lot = require_lottery(plan["game"], "RO")
        result = (generated or {}).get(lot.game_id)
        source = (histories or {}).get(lot.game_id)
        filename = result[0] if result else (source[0] if source else Path(lot.csv).name)
        # Calibration, profile validation and today's ticket share one paid
        # recipe even if the optimizer recovers concurrently in another request.
        recipes = {}
        supplied = (paid_recipes or {}).get(lot.game_id)
        if supplied is not None and supplied.matches(plan, supplied.width, supplied.slots):
            recipes[supplied.width, supplied.slots] = supplied

        def current_recipe(width, slots):
            if (width, slots) not in recipes:
                recipes[width, slots] = positional_recipe(plan, width, slots, solver=restrict_to_pool)
            return recipes[width, slots]

        try:
            forecast = _budget_forecast(
                plan, lot, pool_codes.get(lot.game_id), result, source,
                lookback, dynamic, joker_size, inverse, hit_target, limits, exclude_generated_pool, lr_rebench_entries,
                **({"selection_policy": selection_policy} if selection_policy else {}),
                **({"paid_snapshot": paid_snapshot[lot.game_id]} if paid_snapshot and lot.game_id in paid_snapshot else {}),
                current_recipe=current_recipe,
            )
            if selection_policy is None:
                pool, jokers = forecast["pool"], forecast["jokers"]
                pinned = recipes.get((len(pool), len(jokers)))
                if pinned is not None:
                    played = pinned.place(pool, jokers)
                    plan.clear()
                    plan.update(played)
                else:
                    restrict_to_pool(plan, objective, pool, jokers)
                if not plan["tickets"]:
                    plan["forecast_error"] = f"Niciun cod LR în buget pentru pool-ul de {len(pool)} numere."
            plan["portfolio_refinement"] = merge_refinements(plan, forecast)
            forecast["portfolio_refinement"] = plan["portfolio_refinement"]
            if plan["tickets"]:
                from loto_enterprise.core.lr_played_portfolio import evaluation_contract
                plan["forecast_pool"] = forecast["pool"]
                plan["evaluation"] = evaluation_contract(
                    plan, history_hash=forecast.get("history_hash"), inverse=inverse, number_range=limits,
                    dynamic=dynamic, lookback=lookback, hit_target=hit_target, policy=selection_policy)
            plan["forecast"] = forecast
        except (OSError, ValueError) as exc:
            logger.warning("Sugestie LR %s (%s): %s", lot.game_id, filename, exc)
            plan["forecast_error"] = f"{filename} · {exc}"
        except Exception:
            logger.exception("Sugestie LR pentru %s", lot.game_id)
            plan["forecast_error"] = f"{filename} · Calculul biletelor a eșuat."
        if "forecast" not in plan:
            plan.update(tickets=[], variants=0, price_bani=0, attained=0, upper=None, optimal=False)
    return sorted(plans, key=playable_plan_order)
