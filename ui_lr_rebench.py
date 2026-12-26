"""Lansarea și afișarea analizei Re-Bench pe baza aleasă pentru biletele LR."""
from __future__ import annotations

import asyncio
import hashlib
import threading
import json
import logging
import uuid
from concurrent.futures import CancelledError
from copy import deepcopy
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

from nicegui import run, ui

from covering.lr_pool_ranking import LR_MAX_CONSECUTIVE_RUN, LR_RESTRICTED_RANGE
from covering.lr_refinement_status import merge_refinements, refinement_complete
from loto_enterprise.core.ro_text import lei_text
from covering.lr_budget import CERTIFIED_PORTFOLIO_MODE, SINGLE_SCHEME_MODE, official_layout_options, recommend_games
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.benchmark.lr_hypotheses import benchmark_lr_hypotheses
from loto_enterprise.benchmark.lr_provenance import lr_semantics
from loto_enterprise.benchmark.methods import SHAPE_TRANSITION
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_range_analysis import compare_budget_ranges
from process_lock import file_lock
from runtime_paths import RUNTIME_ROOT
from ui_lr_portfolio import lr_layout_label
from ui_shared import atomic_write_json, report_restricted_range


logger = logging.getLogger(__name__)
_RESULT_PATH = RUNTIME_ROOT / ".nicegui" / "lr_rebench_latest.json"
_BUCHAREST = ZoneInfo("Europe/Bucharest")
_task = None
_active = None
_last = None
_loaded = False
_disk_stamp = None
_storage_lock = threading.RLock()
_notice = ""
_revision = 0
_PROFILE_SETTINGS = ("scheme", "inverse", "restricted", "dynamic", "lookback", "hit_target", "joker_size")


def lr_rebench_running() -> bool:
    """True pentru toate filele care folosesc această instanță a aplicației."""
    return _task is not None and not _task.done()


def lr_rebench_notice() -> str:
    return _notice


def lr_rebench_progress() -> tuple[str, float | None] | None:
    """Instantaneu pentru interfață. Fracția privește numai operația descrisă."""
    report = _active
    if report is None:
        return None
    if report["cancelled"]:
        if report.get("comparing"):
            return "Rularea se va opri după analiza bazei jocului curent.", None
        if report.get("cancel_after_game"):
            return "Rularea se va opri după jocul curent.", None
        return "Se oprește rularea.", None
    if len(report["entries"]) == report["total"]:
        return "Se salvează rezultatele Re-Bench.", None
    if not (current := report["current"]):
        return "Se pregătește rularea.", None
    index, game = current
    if report.get("auto_progress") is not None:
        done, total = report["auto_progress"]
        if done == total:
            return f"Auto · {game} · {done}/{total} combinații evaluate.", 1.0
        status = f"Auto · {game} · se evaluează combinația {done + 1} din {total}"
        if draws := report.get("auto_draw_progress"):
            processed, count = draws
            return f"{status} · {processed}/{count} extrageri.", (done + processed / count) / total
        return f"{status} · {done}/{total} combinații evaluate.", done / total
    operation = "Se compară bazele pentru" if report.get("comparing") else "Se evaluează metodele pentru"
    return f"{operation} {game} · jocul {index} din {report['total']}.", None


def _file_stamp():
    stat = _RESULT_PATH.stat()
    return _RESULT_PATH, stat.st_mtime_ns, stat.st_size, stat.st_ino


def _read_report():
    saved = json.loads(_RESULT_PATH.read_text(encoding="utf-8"))
    if (not isinstance(saved, dict) or saved.get("schema") != 1
            or not isinstance(saved.get("entries"), list) or type(saved.get("total")) is not int):
        raise ValueError("format de raport necunoscut")
    datetime.fromisoformat(saved.get("finished_at", ""))
    return saved


def _restore_report():
    global _loaded, _last, _notice, _disk_stamp
    with _storage_lock:
        try:
            stamp = _file_stamp()
            if _loaded and stamp == _disk_stamp:
                return
            saved = _read_report()
            saved["decision_history"] = _prior_history(saved)
            saved["decision_profiles"] = _restore_profiles(saved.get("decision_profiles"))
            _last, _loaded, _disk_stamp = saved, True, stamp
            _notice = ""
            _changed()
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            message = "Raportul anterior de Re-Bench pe baza aleasă nu poate fi citit."
            if _notice != message:
                logger.warning("[Re-Bench LR] Raportul local nu poate fi citit: %s", exc)
                _notice = message
                _changed()


def _valid_members(members):
    return isinstance(members, list) and bool(members) and all(
        isinstance(member, dict) and isinstance(member.get("method"), str) and member["method"]
        and type(weight := member.get("weight")) in (int, float) and isfinite(weight) and weight > 0
        for member in members
    )


def _compact_profile(entry, finished_at):
    if not isinstance(entry, dict) or not isinstance(entry.get("source"), str):
        return None
    result = entry.get("result")
    settings = entry.get("settings")
    if entry.get("error") or not isinstance(result, dict) or result.get("error"):
        return None
    if not refinement_complete(result):
        return None
    if result.get("max_consecutive_run") != LR_MAX_CONSECUTIVE_RUN:
        return None
    if not isinstance(result.get("semantics"), dict) or result["semantics"].get("version") != 1:
        return None
    if not isinstance(settings, dict) or not all(key in settings for key in _PROFILE_SETTINGS):
        return None
    if settings.get("budget_mode") != result.get("budget_mode") or result.get("budget_mode") not in (
            None, SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE):
        return None
    if (any(type(settings[key]) is not bool for key in ("inverse", "restricted", "dynamic"))
            or type(settings["lookback"]) not in (int, float)
            or type(settings["hit_target"]) is not int or type(settings["joker_size"]) is not int):
        return None
    if "auto_options" in settings and not isinstance(settings["auto_options"], dict):
        return None
    if "manual_fixed_share" in settings and type(settings["manual_fixed_share"]) is not bool:
        return None
    history_hash = result.get("history_hash")
    history_rows = result.get("history_rows")
    scheme = result.get("scheme_code")
    game = entry.get("game")
    if (not isinstance(history_hash, str) or not history_hash or type(history_rows) is not int or history_rows < 1
            or type(scheme) is not int or str(scheme) != str(settings["scheme"]) or result.get("game") != game):
        return None
    lot = require_lottery(game, "RO")
    urns = []
    by_urn = {
        urn["game_key"]: urn for urn in result.get("urns") or ()
        if isinstance(urn, dict) and isinstance(urn.get("game_key"), str)
    }
    for key in lot.bench_keys:
        urn = by_urn.get(key, {})
        decision = urn.get("decision")
        if urn.get("error") or not isinstance(decision, dict) or not _valid_members(decision.get("members")):
            return None
        if (type(decision.get("evaluated")) is not int or decision["evaluated"] < 1
                or not decision.get("folds") or decision.get("target") != urn.get("target")):
            return None
        if settings["inverse"]:
            from loto_enterprise.benchmark.lr_budget_scoring import LIVE_BUDGET_REFERENCE
            if (decision.get("reference_policy") != LIVE_BUDGET_REFERENCE
                    and (not settings["dynamic"] or key == lot.bench_key_urna2)
                    and not _valid_members(decision.get("reference_members"))):
                return None
        fields = ("game_key", "name", "pool_size", "target", "eligible_count", "decision")
        if not all(field in urn for field in fields):
            return None
        profile = {field: urn[field] for field in fields}
        for flag in ("fallback", "low_confidence"):
            if flag in decision or flag in urn:
                profile[flag] = decision.get(flag, urn.get(flag))
        urns.append(profile)
    captured_settings = {key: settings[key] for key in _PROFILE_SETTINGS}
    for key in ("budget_lei", "budget_mode", "objective", "auto_range_policy", "selection_policy", "auto_options",
                "auto_protocol", "auto_options_result", "manual_fixed_share", "restricted_range"):
        if key in settings:
            captured_settings[key] = settings[key]
    bounds = report_restricted_range(settings, result)
    if bounds is None:
        return None
    if "restricted_range" in result:
        captured_settings["restricted_range"] = list(bounds)
    captured_settings["scheme"] = scheme
    return {
        "game": game, "source": entry["source"], "settings": captured_settings, "finished_at": finished_at,
        "result": {
            "game": game, "scheme_code": scheme, "history_hash": history_hash, "history_rows": history_rows,
            "semantics": result["semantics"],
            **({"ticket_codes": result["ticket_codes"]} if "ticket_codes" in result else {}),
            **({"budget_mode": result["budget_mode"]} if "budget_mode" in result else {}),
            **({"restricted_range": result["restricted_range"]} if "restricted_range" in result else {}),
            **({"portfolio_refinement": result["portfolio_refinement"]} if "portfolio_refinement" in result else {}),
            "as_of": result.get("as_of"), "max_consecutive_run": LR_MAX_CONSECUTIVE_RUN, "urns": urns,
        },
    }


def _profile_key(entry):
    settings = entry["settings"]
    return (
        entry["source"], settings["scheme"], settings["inverse"], settings["restricted"], settings["dynamic"],
        settings["lookback"] or 100, settings["hit_target"], settings["joker_size"] if entry["game"] == "joker" else None,
        settings.get("budget_lei"), settings.get("budget_mode"), settings.get("objective"), settings.get("selection_policy"),
        settings.get("manual_fixed_share"), "auto_options_result" in settings,
        (settings.get("auto_options") or {}).get("depth"), (settings.get("auto_options") or {}).get("replay_policy"),
        report_restricted_range(settings, entry["result"]) if settings["restricted"] or "auto_options_result" in settings else None,
    )


def _restore_profiles(raw):
    profiles = {}
    for game, entries in raw.items() if isinstance(raw, dict) else ():
        if not isinstance(entries, list):
            continue
        current = []
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("game") != game:
                continue
            try:
                finished_at = entry["finished_at"]
                datetime.fromisoformat(finished_at)
                profile = _compact_profile(entry, finished_at)
            except (KeyError, ValueError, TypeError):
                continue
            if profile is not None:
                current.append(profile)
        if current:
            profiles[game] = current
    return profiles


def _saved_profiles(report):
    profiles = _restore_profiles(report.get("decision_profiles"))
    for entry in report.get("entries", ()):
        # Earlier compact profiles dropped the Auto comparison depth and protocol.
        # Recover them only from the full entry of that same persisted run.
        if not isinstance(entry, dict):
            continue
        settings = entry.get("settings")
        if not isinstance(settings, dict) or not isinstance(settings.get("auto_options"), dict):
            continue
        for stored in profiles.get(entry.get("game"), ()):
            if ("auto_options" not in stored["settings"] and stored["finished_at"] == report.get("finished_at")
                    and stored["source"] == entry.get("source")
                    and stored["settings"].get("auto_options_result") == settings.get("auto_options_result")):
                stored["settings"]["auto_options"] = settings["auto_options"]
                if "auto_protocol" in settings:
                    stored["settings"]["auto_protocol"] = settings["auto_protocol"]
    return profiles


def lr_rebench_decisions():
    """Întoarce deciziile complete păstrate pe joc și configurație, de la cele mai noi."""
    _restore_report()
    return deepcopy((_last or {}).get("decision_profiles", {}))


# Full single-scheme reports predating the protocol field recorded the comparison
# depth and replay policy. Their protocol is the one shipped with that report format.
_LEGACY_AUTO_PROTOCOL = "a7dc20c17dedba206fed6f62fffaed41dfeeac85409f0216f62361a345e80132"


def _auto_protocol():
    from loto_enterprise.benchmark.lr_provenance import _digest, _module_rules
    from loto_enterprise.core import draw_validation, history, lr_auto_choices, lr_walk_forward

    return _digest(_module_rules((lr_auto_choices, lr_walk_forward, history, draw_validation)))


def _valid_auto_receipt(chosen, training_rows, labels, validation_start):
    """Check the comparison on its actual historical days, including supplementary draws."""
    switches = ("inverse", "restricted", "fixed_share")
    counts = {"evaluated": len(labels), "days": len(set(labels)), "training_rows": training_rows}
    if any(type(chosen.get(key)) is not int or chosen[key] != value for key, value in counts.items()):
        return False
    if (not labels or chosen.get("first_date") != labels[0] or chosen.get("last_date") != labels[-1]
            or chosen.get("validation_start") != validation_start or labels[-1] >= validation_start):
        return False
    candidates = chosen.get("candidates")
    if (not isinstance(candidates, list) or len(candidates) != 8
            or any(type(chosen.get(key)) is not bool for key in switches)
            or type(chosen.get("hits")) is not int or "error" in chosen):
        return False
    seen = set()
    scores = {}
    for row in candidates:
        if not isinstance(row, dict) or any(type(row.get(key)) is not bool for key in switches):
            return False
        flags = tuple(row[key] for key in switches)
        if flags in seen:
            return False
        seen.add(flags)
        if "error" in row:
            if not isinstance(row["error"], str) or not row["error"].strip() or "hits" in row or "evaluated" in row:
                return False
            continue
        if (type(row.get("evaluated")) is not int or row["evaluated"] != len(labels)
                or type(row.get("hits")) is not int or not 0 <= row["hits"] <= len(labels)):
            return False
        scores[flags] = row["hits"]
    if not scores:
        return False
    # Equal hit counts prefer direct, full pool, then standard selection, in that order.
    winner = min(scores, key=lambda flags: (-scores[flags], flags))
    return winner == tuple(chosen[key] for key in switches) and chosen["hits"] == scores[winner]


def _matches_request(profile, options):
    from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS

    settings = profile["settings"]
    shared = ("scheme", "budget_lei", "budget_mode", "objective", "lookback", "dynamic", "hit_target")
    if profile["game"] == "joker" and settings["joker_size"] != options["joker_size"]:
        return False
    if any(settings.get(key) != options[key] for key in shared):
        return False
    chosen = settings.get("auto_options_result")
    if "auto_options" not in options:
        return (chosen is None and "auto_options" not in settings
                and settings.get("manual_fixed_share") == options.get("manual_fixed_share")
                and settings["inverse"] == options["inverse"] and settings["restricted"] == options["restricted"]
                and (not options["restricted"] or report_restricted_range(settings, profile["result"]) == LR_RESTRICTED_RANGE))
    if (not isinstance(chosen, dict) or settings.get("auto_options") != options["auto_options"]
            or settings.get("auto_protocol", _LEGACY_AUTO_PROTOCOL) != _auto_protocol()
            or report_restricted_range(settings, chosen) != LR_RESTRICTED_RANGE
            or report_restricted_range(settings, profile["result"]) != LR_RESTRICTED_RANGE):
        return False
    if any(type(chosen.get(key)) is not bool for key in ("inverse", "restricted", "fixed_share")):
        return False
    return (chosen["inverse"] == settings["inverse"] and chosen["restricted"] == settings["restricted"]
            and settings.get("selection_policy") == (ONLINE_TICKET_EXPERTS if chosen["fixed_share"] else None))


def reusable_lr_profiles(jobs):
    """Read durable decisions off the UI thread and check the generator's actual paid recipe and full history."""
    from covering.lr_pool_budget import positional_recipe
    from loto_enterprise.core.lr_budget_forecast import _forecast_engine, _rebench_candidates

    try:
        report = _read_report()
        if len(report["entries"]) != report["total"]:
            return {}
        saved = _saved_profiles(report)
        for entry in report["entries"]:
            game = entry["game"]
            if _compact_profile(entry, report["finished_at"]) not in saved.get(game, ()):
                saved.pop(game, None)
    except (OSError, TypeError, KeyError, ValueError):
        return {}

    reusable = {}
    for game, source, options in jobs:
        if source is None or options.get("auto_budget") or options.get("budget_mode") not in (
                SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE):
            continue
        try:
            matches = [p for p in saved.get(game, ()) if p["source"] == source[0] and _matches_request(p, options)]
            if not matches:
                continue
            lot = require_lottery(game, "RO")
            history_hash = _forecast_engine(lot, source, 0).audit["hash"]
            matches = [profile for profile in matches if profile["result"]["history_hash"] == history_hash]
            if matches and "auto_options" in options:
                from loto_enterprise.core.lr_auto_choices import _selection_history

                training, _, labels, validation_start = _selection_history(game, source, options["auto_options"]["depth"])
                matches = [profile for profile in matches if _valid_auto_receipt(
                    profile["settings"]["auto_options_result"], len(training[1]), labels, validation_start)]
            if not matches:
                continue
            from covering.lr_budget import played_joker_slots, scoring_width

            scheme = resolve_lr_scheme(lot.geometry, options["scheme"])
            layout, = recommend_games(options["budget_lei"], options["objective"], game, **official_layout_options(options["budget_mode"]))
            slots = played_joker_slots(layout, options["joker_size"]) if lot.geo.second else 0
            recipe = positional_recipe(layout, scoring_width(layout), slots)
            for profile in matches:
                settings = profile["settings"]
                if _rebench_candidates([profile], lot, scheme, LR_RESTRICTED_RANGE if settings["restricted"] else None,
                                       options["dynamic"], options["lookback"], options["hit_target"], options["joker_size"],
                                       layout, lambda width, slots: recipe):
                    reusable[game] = [profile]
                    break
        except (KeyError, OSError, TypeError, ValueError):
            logger.info("[Re-Bench LR] Profilul salvat pentru %s nu poate fi reutilizat.", game, exc_info=True)
    return reusable


def _decision_summary(entry, finished_at):
    if (not isinstance(entry, dict) or not isinstance(entry.get("settings"), dict)
            or not isinstance(entry.get("game"), str) or not isinstance(entry.get("result"), dict)):
        return None
    result = entry.get("result") or {}
    if not refinement_complete(result):
        return None
    urns = []
    for urn in result.get("urns", ()):
        if not isinstance(urn, dict):
            continue
        decision = urn.get("decision") or {}
        if not isinstance(decision, dict):
            continue
        members = decision.get("members") or []
        if members and not _valid_members(members):
            continue
        if not members and not urn.get("method"):
            continue
        urns.append({
            "urn": urn.get("name"), "method": urn.get("method") or " + ".join(m["method"] for m in members),
            "members": members, "reference_members": decision.get("reference_members") or [],
            "evaluated": decision.get("evaluated"), "folds": decision.get("folds") or urn.get("folds"),
            "target": decision.get("target", urn.get("target")), "fallback": decision.get("fallback", urn.get("fallback")),
            "low_confidence": decision.get("low_confidence", urn.get("low_confidence")),
        })
    if not urns:
        return None
    semantics = result.get("semantics")
    signature = hashlib.sha256(json.dumps(semantics, sort_keys=True).encode()).hexdigest() if semantics else None
    settings = entry["settings"]
    if report_restricted_range(settings, result) is None:
        return None
    if "restricted_range" in result:
        settings = {**settings, "restricted_range": result["restricted_range"]}
    return {"game": entry["game"], "source": entry.get("source"), "settings": settings,
            "finished_at": finished_at, "as_of": result.get("as_of"), "history_rows": result.get("history_rows"),
            "history_hash": result.get("history_hash"), "signature": signature,
            **({"ticket_codes": result["ticket_codes"]} if "ticket_codes" in result else {}),
            "max_consecutive_run": result.get("max_consecutive_run"), "urns": urns}


def _history_key(summary):
    # An unsigned legacy report may lack a fingerprint. Keep distinguishable legacy winners.
    data = summary.get("history_hash") or (summary.get("as_of"), summary.get("history_rows"),
                                            [u.get("method") for u in summary["urns"]])
    return json.dumps((summary["game"], summary.get("source"), summary["settings"], data,
                       summary.get("signature"), summary.get("max_consecutive_run")), sort_keys=True)


def _known_decisions(report):
    summaries = [s for s in report.get("decision_history") or () if isinstance(s, dict)
                 and isinstance(s.get("settings"), dict) and s.get("game") and s.get("urns") and s.get("finished_at")]
    profiles = report.get("decision_profiles")
    if isinstance(profiles, dict):
        for records in profiles.values():
            for record in records if isinstance(records, list) else ():
                if isinstance(record, dict) and record.get("finished_at"):
                    if item := _decision_summary(record, record["finished_at"]):
                        summaries.append(item)
    for entry in report.get("entries", ()):
        if item := _decision_summary(entry, report["finished_at"]):
            summaries.append(item)
    return summaries


def _finished_time(entry):
    stamp = datetime.fromisoformat(entry["finished_at"])
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=_BUCHAREST)).timestamp()


def _prior_history(latest, *earlier):
    current = {_history_key(s) for entry in latest.get("entries", ())
               if (s := _decision_summary(entry, latest["finished_at"]))}
    by_identity = {}
    for report in (*earlier, latest):
        for summary in _known_decisions(report):
            key = _history_key(summary)
            if key not in current and (key not in by_identity or _finished_time(summary) >= _finished_time(by_identity[key])):
                by_identity[key] = summary
    return sorted(by_identity.values(), key=_finished_time, reverse=True)


def _remember_profiles(finished, previous):
    profiles = _saved_profiles(previous)
    for entry in finished["entries"]:
        profile = _compact_profile(entry, finished["finished_at"])
        if profile is None:
            continue
        game = profile["game"]
        candidates = [profile, *profiles.get(game, ())]
        candidates.sort(key=_finished_time, reverse=True)
        unique = {}
        for candidate in candidates:
            unique.setdefault(_profile_key(candidate), candidate)
        profiles[game] = list(unique.values())
    return profiles


def _persist_report(finished):
    global _last, _loaded, _disk_stamp
    _RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _storage_lock, file_lock(_RESULT_PATH):
        try:
            previous = _read_report()
        except FileNotFoundError:
            previous = {}
        latest = previous if previous and _finished_time(previous) > _finished_time(finished) else finished
        merged = {**latest, "decision_profiles": _remember_profiles(finished, previous)}
        merged["decision_history"] = _prior_history(merged, previous, finished)
        atomic_write_json(_RESULT_PATH, merged)
        _last, _loaded, _disk_stamp = merged, True, _file_stamp()
        # A previous profile for the same game is still kept when this run fails.
        # Only decisions from these exact entries may start an automatic follow-up.
        if len(finished["entries"]) != finished["total"]:
            return {}
        accepted = {}
        for entry in finished["entries"]:
            game = entry["game"]
            profile = _compact_profile(entry, finished["finished_at"])
            if profile is not None and profile in merged["decision_profiles"].get(game, ()):
                accepted.setdefault(game, []).append(profile)
        return accepted


def _changed():
    global _revision
    _revision += 1


def cancel_lr_rebench() -> bool:
    """Cere oprirea rulării pe baza aleasă, fără a schimba raportul anterior."""
    if not lr_rebench_running() or _active is None or _active["cancelled"]:
        return False
    _active["cancelled"] = True
    report = _active
    def signal():
        try:
            atomic_write_json(report["cancel_path"], {"cancelled": True})
        except OSError as exc:
            logger.warning("[Re-Bench LR] Nu se poate semnala oprirea jocului curent: %s", exc)
            report["cancel_after_game"] = True
    report["cancel_write"] = asyncio.get_running_loop().run_in_executor(None, signal)
    _changed()
    return True


async def _run_games(jobs, report):
    global _active, _last, _notice
    cancel_path = report["cancel_path"]
    loop = asyncio.get_running_loop()
    decisions_saved = {}

    def progress(game_index, field, done, total):
        if (report is _active and not report["cancelled"] and report.get("auto_progress") is not None
                and report["current"][0] == game_index and total > 0):
            report[field] = (done, total)
            if field == "auto_progress":
                report["auto_draw_progress"] = None

    try:
        for index, (entry, history, auto_budget) in enumerate(jobs, start=1):
            if report["cancelled"]:
                break
            report["current"] = (index, entry["name"])
            auto_options = entry["settings"].get("auto_options")
            report["auto_progress"] = (0, 8) if auto_options is not None and history is not None else None
            report["auto_draw_progress"] = None
            report["comparing"] = bool(auto_budget and history is not None)
            _changed()
            outcome = {**entry, "settings": {**entry["settings"], "restricted_range": list(LR_RESTRICTED_RANGE)}}
            options = dict(entry["settings"])
            options.pop("auto_options", None)
            options.pop("manual_fixed_share", None)
            range_policy = options.pop("auto_range_policy", None)
            if history is None:
                outcome["error"] = "Istoricul jocului este indisponibil."
            else:
                try:
                    game = entry["game"]
                    if auto_options is not None:
                        from loto_enterprise.core.lr_auto_choices import select_lr_auto_choices
                        from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS

                        def step(done, total, game_index=index):
                            loop.call_soon_threadsafe(progress, game_index, "auto_progress", done, total)

                        def draw_step(done, total, game_index=index):
                            loop.call_soon_threadsafe(progress, game_index, "auto_draw_progress", done, total)

                        outcome["settings"]["auto_protocol"] = await asyncio.to_thread(_auto_protocol)
                        chosen = await run.io_bound(
                            select_lr_auto_choices, game, history, options, **auto_options,
                            cancel_path=cancel_path, progress_cb=step, draw_progress_cb=draw_step,
                        )
                        if report["cancelled"]:
                            break
                        if not chosen:
                            raise ValueError("Auto nu a putut compara combinațiile pentru acest joc.")
                        options.update(inverse=chosen["inverse"], restricted=chosen["restricted"])
                        outcome["settings"].update(options, auto_options_result=chosen)
                        if chosen["fixed_share"]:
                            outcome["settings"]["selection_policy"] = ONLINE_TICKET_EXPERTS
                        report["auto_progress"] = None
                        _changed()
                    elif auto_budget is not None:
                        budget, objective = auto_budget
                        comparison = await run.io_bound(
                            compare_budget_ranges, budget, objective, game, {game: history},
                            inverse=options["inverse"], dynamic=options["dynamic"],
                            lookback=options["lookback"], hit_target=options["hit_target"],
                            joker_size=options["joker_size"], pool_codes={game: options["scheme"]}, return_recipe=True,
                            budget_mode=options.get("budget_mode"),
                            **({"selection_policy": range_policy} if range_policy else {}),
                        )
                        if report["cancelled"]:
                            break
                        if comparison is None:
                            raise ValueError("Analiza bazelor nu a returnat un rezultat.")
                        options["restricted"] = comparison.get("recommended_range") is not None
                        outcome["settings"]["restricted"] = options["restricted"]
                        if "paid_recipe" in comparison:
                            options = {**options, "recipe": comparison["paid_recipe"]}
                        report["comparing"] = False
                        _changed()
                    result = await run.io_bound(
                        benchmark_lr_hypotheses, game, history, cancel_path=cancel_path, **options,
                    )
                    if result is None:
                        raise ValueError("Calculul nu a returnat un rezultat.")
                    if auto_budget is not None:
                        result["portfolio_refinement"] = merge_refinements(comparison, result)
                    outcome["result"] = result
                except (asyncio.CancelledError, CancelledError):
                    if report["cancelled"]:
                        break
                    raise
                except (OSError, ValueError) as exc:
                    outcome["error"] = str(exc)
                except Exception:
                    logger.exception("[Re-Bench LR] Eroare la %s", entry["game"])
                    outcome["error"] = "Calculul a eșuat. Vezi jurnalul aplicației."
            if report["cancelled"]:
                break
            report["entries"].append(outcome)
            _changed()
        if report["cancelled"]:
            _notice = "Rularea Re-Bench pe baza aleasă a fost anulată."
            return {}
        finished = {key: report[key] for key in ("schema", "entries", "total", "started_at")}
        finished["finished_at"] = datetime.now(_BUCHAREST).isoformat(timespec="microseconds")
        try:
            decisions_saved = await asyncio.to_thread(_persist_report, finished)
        except (OSError, ValueError, TypeError) as exc:
            previous = _last or {}
            _last = {**finished, "decision_profiles": _remember_profiles(finished, previous),
                     "decision_history": _prior_history(finished, previous)}
            logger.warning("[Re-Bench LR] Raportul local nu poate fi salvat: %s", exc)
            _notice = "Rezultatul este disponibil în această sesiune. Salvarea locală a eșuat."
    finally:
        try:
            if cancel_write := report.get("cancel_write"):
                await cancel_write
            await asyncio.to_thread(cancel_path.unlink, missing_ok=True)
        except OSError as exc:
            logger.warning("[Re-Bench LR] Marcajul de oprire nu poate fi șters: %s", exc)
        _active = None
        _changed()
    if report["cancelled"]:
        _notice = "Rularea Re-Bench pe baza aleasă a fost anulată."
        return {}
    return decisions_saved


async def run_lr_rebench(jobs, *, require_decisions=False, completed_profiles=None, allow_partial=False) -> bool:
    """Copiază deciziile salvate de rularea proprie, pentru toate jocurile sau numai cele evaluabile."""
    global _task, _active, _notice
    if lr_rebench_running():
        return False
    captured = []
    for game, history, settings in jobs:
        lot = require_lottery(game, "RO")
        if isinstance(history, tuple):
            source, frame = history
            history = (source, frame.copy(deep=True)) if frame is not None else None
        else:
            source = Path(lot.csv).name if history is None else "Istoric încărcat"
            if history is not None:
                history = (source, history.copy(deep=True))
        options = dict(settings)
        auto_budget = options.pop("auto_budget", None)
        options["scheme"] = getattr(options["scheme"], "code", options["scheme"])
        entry = {"game": game, "name": lot.name, "source": source, "settings": options}
        captured.append((entry, history, tuple(auto_budget) if auto_budget is not None else None))
    if not captured:
        return False
    _notice = ""
    _active = {
        "schema": 1, "entries": [], "total": len(captured),
        "started_at": datetime.now(_BUCHAREST).isoformat(timespec="seconds"),
        "current": None, "cancelled": False,
        "cancel_path": _RESULT_PATH.with_name(f".lr-rebench-{uuid.uuid4().hex}.cancel"),
    }
    _task = asyncio.create_task(_run_games(captured, _active), name="lr-rebench")
    _changed()
    decisions_saved = await asyncio.shield(_task)
    complete = sum(map(len, decisions_saved.values())) == len(captured)
    ready = bool(decisions_saved) and (allow_partial or complete)
    if ready and completed_profiles is not None:
        completed_profiles.update(deepcopy(decisions_saved))
    return ready if require_decisions or allow_partial else True


def _date_text(raw):
    if not raw:
        return "N/D"
    try:
        return date.fromisoformat(str(raw)[:10]).strftime("%d.%m.%Y")
    except ValueError:
        return str(raw)


def _decimal(value, places):
    return f"{value:.{places}f}".replace(".", ",") if value is not None else "—"


def _method_label(name):
    if name == SHAPE_TRANSITION:
        return "Tranziții între profiluri (în evaluare)"
    return name


def _portfolio_comparison(selection):
    """Show the actual measurements for the recipes, including research candidates."""
    objective = selection["objective"]
    columns = [
        {"name": "main", "label": "Metodă principală", "field": "main", "align": "left"},
    ]
    if any(row.get("joker") for row in selection["candidates"]):
        columns.append({"name": "joker", "label": "Metodă Joker", "field": "joker", "align": "left"})
    columns.extend([
        {"name": "hits", "label": "4+ pe variantă" if objective == "hit4" else "Orice premiu",
         "field": "hits", "sortable": True},
        {"name": "evaluated", "label": "Extrageri evaluate", "field": "evaluated"},
    ])
    rows = []
    for index, row in enumerate(selection["candidates"]):
        evaluated = row.get("objective_evaluated", row.get("n_eval") if objective == "hit4" else None)
        rows.append({
            "key": index, "main": _method_label(row["main"]), "joker": _method_label(row.get("joker")),
            "hits": row.get(objective, 0) if evaluated else None, "evaluated": evaluated,
        })
    with ui.expansion("Compară metodele pe variantele biletului").classes("w-full"):
        ui.table(columns=columns, rows=rows, row_key="key", pagination=10).props(
            'dense flat wrap-cells aria-label="Comparație pe variantele biletului"'
        ).classes("w-full min-w-0")


def lr_selection_flags(selection):
    """Older LR reports used one flag for fallback and low confidence."""
    decision = selection.get("decision") or {}
    fallback = decision.get("fallback", selection.get("fallback"))
    low = decision.get("low_confidence", selection.get("low_confidence"))
    if type(low) is not bool:
        low = None
        # These sources mark an actual substitution independently of Re-Bench.
        if (fallback is True and not selection.get("no_decision")
                and selection.get("source") not in ("paid_budget", "training_frequency")):
            fallback = None
    return fallback if type(fallback) is bool else None, low


def lr_selection_note(selection):
    fallback, low = lr_selection_flags(selection)
    if low is None and fallback is None:
        if selection.get("fallback") or (selection.get("decision") or {}).get("fallback"):
            return " · raport vechi, fără distincție între rezervă și încredere scăzută"
        return ""
    return (" · metodă de rezervă" if fallback else "") + (" · încredere scăzută" if low else "")


def _urn_report(urn):
    with ui.column().classes("w-full min-w-0 gap-1"):
        ui.label(urn["name"]).classes("text-subtitle2 text-weight-bold")
        target = urn["target"]
        threshold = "Top-1" if target == 1 else f"Prag {target}+ în pool"
        ui.label(
            f"{threshold} · Pool de {urn['pool_size']} · {urn['eligible_count']} numere eligibile"
        ).classes("text-caption")
        if error := urn.get("error"):
            ui.label(error).classes("text-warning").props('role="status"')
        if method := urn.get("method"):
            ui.label(f"Metoda selectată · {method}{lr_selection_note(urn)}").classes("text-body2")
        if folds := urn.get("folds"):
            ui.label("Ferestre de validare · " + ", ".join(f"{pct}%" for pct in folds)).classes("text-caption")
        if rows := urn.get("rows"):
            columns = [
                {"name": "method", "label": "Metodă", "field": "method", "align": "left"},
                {"name": "evaluated", "label": "Extrageri evaluate", "field": "evaluated"},
                {"name": "hit_rate", "label": "Rata la prag", "field": "hit_rate"},
                {"name": "avg_hits", "label": "Potriviri medii", "field": "avg_hits"},
            ]
            rates = [
                {
                    "method": _method_label(row["method"]), "evaluated": row["evaluated"],
                    "hit_rate": _decimal(100 * row["hit_rate"], 2) + "%",
                    "avg_hits": _decimal(row.get("avg_hits"), 3),
                }
                for row in rows
            ]
            ui.table(columns=columns, rows=rates, row_key="method", pagination=8).props(
                'dense flat wrap-cells aria-label="Metode evaluate în ' + urn["name"] + '"'
            ).classes("w-full min-w-0")
        if protocol := urn.get("protocol"):
            ui.label(protocol).classes("text-caption")


def _report_compatibility(entry, source_for):
    from loto_enterprise.core.lr_budget_forecast import _forecast_engine
    result, settings = entry["result"], entry["settings"]
    lot = require_lottery(entry["game"], "RO")
    if source_for is not None:
        current = _forecast_engine(lot, source_for(lot.game_id), 0)
        if result.get("history_hash") != current.audit["hash"]:
            return "Raport istoric. Extragerile disponibile s-au schimbat. Rulează din nou Re-Bench pentru istoricul actual."
    layout = None
    if settings.get("budget_lei") is not None:
        if settings.get("budget_mode") not in (SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE):
            return "Raport istoric cu plafon de cost. Reia Re-Bench pentru recomandarea de bilete LR."
        layout, = recommend_games(settings["budget_lei"], settings["objective"], lot.game_id, **official_layout_options(settings["budget_mode"]))
    signature = lr_semantics(lot, resolve_lr_scheme(lot.geometry, settings["scheme"]), settings["hit_target"], layout=layout)
    if result.get("semantics") != signature:
        return "Raport istoric. Regulile sau schema diferă. Rulează din nou Re-Bench pentru a folosi decizia."
    return ""


def _game_report(entry, source_for=None):
    settings = entry["settings"]
    mode = "Inversă" if settings["inverse"] else "Directă"
    bounds = report_restricted_range(settings, entry.get("result"))
    if bounds is None:
        ui.label(f"{entry['name']} · Intervalul din raportul Re-Bench este nevalid sau contradictoriu.").classes("text-warning")
        return
    scope = f"{bounds[0]}–{bounds[1]} inclusiv" if settings["restricted"] else "Baza completă"
    lookback = f"{settings['lookback']}%" if 0 < settings["lookback"] < 100 else "integral"
    with ui.card().props("flat bordered").classes("w-full min-w-0 gap-2"):
        ui.label(entry["name"]).classes("text-h6")
        if chosen := settings.get("auto_options_result"):
            policy = "Fixed Share activ" if chosen["fixed_share"] else "Fixed Share oprit"
            ui.label(f"Auto · {mode} · {scope} · {policy}").classes("text-weight-bold")
            ui.label(f"Selecție pe istoricul anterior validării: {chosen['hits']}/{chosen['evaluated']} "
                     f"extrageri cu obiectiv atins ({chosen['first_date']} – {chosen['last_date']}).").classes("text-caption")
        elif settings.get("auto_options"):
            ui.label("Auto · selecție indisponibilă pentru acest joc.").classes("text-warning")
        result = entry.get("result") or {}
        if not settings.get("auto_options") or chosen:
            ui.label(f"{lr_layout_label(settings, result)} · Metodă {mode.lower()} · {scope}").classes("text-body2")
        if result:
            notice = ui.label().classes("text-warning")
            if result.get("semantics"):
                async def verify():
                    try:
                        message = await run.io_bound(_report_compatibility, entry, source_for)
                    except (KeyError, OSError, TypeError, ValueError):
                        message = "Raport istoric. Compatibilitatea cu selecția actuală nu a putut fi verificată."
                    if not notice.is_deleted:
                        notice.set_text(message or "")
                        notice.set_visibility(bool(message))
                notice.set_visibility(False)
                ui.timer(.05, verify, once=True)
            else:
                notice.set_text("Raport istoric. Regulile nu au fost înregistrate. Rulează din nou Re-Bench pentru a folosi decizia.")
        if not refinement_complete(result):
            ui.label("Re-Bench provizoriu. Rafinarea biletelor a fost incompletă. Reia calculul pentru a folosi decizia.").classes("text-warning")
        if result and result.get("max_consecutive_run") != LR_MAX_CONSECUTIVE_RUN:
            ui.label("Raport anterior regulii de maximum două numere consecutive. "
                     "Rulează din nou Re-Bench pentru selecția actuală.").classes("text-warning")
        ui.label(f"{entry['source']} · Ultima extragere {_date_text(result.get('as_of'))} · Istoric {lookback}").classes(
            "text-caption"
        )
        if settings["inverse"]:
            selector = "dinamic" if settings["dynamic"] else "fix"
            ui.label(f"Selector {selector} pentru pool-ul direct din urna principală").classes("text-caption")
        if entry["game"] == "joker" and settings["inverse"]:
            ui.label(f"Pool direct din Urna 2 Joker · {settings['joker_size']} bile").classes("text-caption")
        if error := entry.get("error") or result.get("error"):
            ui.label(error).classes("text-warning").props('role="status"')
        if selection := result.get("portfolio"):
            if selection.get("error"):
                ui.label(selection["error"]).classes("text-warning")
            else:
                choice = " / ".join(n for n in selection["ticket_choice"] if n)
                ui.label(f"Selecție pe biletele LR jucate · {choice} · "
                         f"{selection['draws']} extrageri în {selection['days']} zile").classes("text-weight-bold")
                winning = next((c for c in selection["candidates"]
                                if [c["main"], c["joker"] or ""] == selection["ticket_choice"]), {})
                successes = winning.get(selection["objective"], 0)
                evaluated = winning.get("objective_evaluated", winning.get("n_eval", 0))
                ui.label(f"Obiectiv atins la {successes} extrageri din {evaluated} evaluate.").classes("text-caption")
                _portfolio_comparison(selection)
        for urn in result.get("urns", ()):
            _urn_report(urn)


def _historical_decision(summary):
    settings = summary["settings"]
    method = "Metoda inversă" if settings.get("inverse") else "Metoda normală"
    bounds = report_restricted_range(settings)
    if bounds is None:
        ui.label(f"{summary['game']} · Intervalul din decizia istorică este nevalid.").classes("text-warning")
        return
    scope = f"{bounds[0]}–{bounds[1]}" if settings.get("restricted") else "Baza completă"
    finished = datetime.fromisoformat(summary["finished_at"]).strftime("%d.%m.%Y, %H:%M")
    with ui.expansion(f"{finished} · {summary['game']} · {lr_layout_label(settings, summary)} · {method} · {scope}").classes("w-full"):
        ui.label(f"{summary['source']} · Ultima extragere {_date_text(summary.get('as_of'))}").classes("text-caption")
        if not summary.get("signature"):
            ui.label("Decizie istorică fără semnătura regulilor.").classes("text-warning")
        if settings.get("budget_lei") is not None:
            goal = "Orice premiu" if settings.get("objective") == "any_prize" else "4+ pe o variantă"
            ui.label(f"{lei_text(settings['budget_lei'])} · {goal}").classes("text-caption")
        for urn in summary["urns"]:
            details = ", ".join(f"{m['method']} ({100 * m['weight']:.1f}%)" for m in urn.get("members") or ())
            sample = f" · {urn['evaluated']} extrageri evaluate" if urn.get("evaluated") else ""
            ui.label(f"{urn.get('urn') or ''} · {details or urn.get('method')}{sample}"
                     f"{lr_selection_note(urn)}").classes("text-body2")


def lr_rebench_panel(source_for=None):
    """Redă progresul și ultimul raport, independent de rezultatele Re-Bench obișnuite."""
    panel = ui.column().classes("w-full min-w-0 gap-2").props('tabindex="-1"')
    seen = -1
    status_label = None

    def refresh():
        nonlocal seen, status_label
        if panel.is_deleted:
            return
        progress = lr_rebench_progress()
        if seen == _revision:
            if progress and status_label is not None and status_label.text != progress[0]:
                status_label.set_text(progress[0])
            return
        status_label = None
        seen = _revision
        panel.clear()
        report = _active or _last
        with panel:
            if report:
                ui.label("Rezultate Re-Bench pe baza aleasă").classes("text-h6 text-weight-bold")
                if progress:
                    status = progress[0]
                else:
                    finished = datetime.fromisoformat(report["finished_at"]).strftime("%d.%m.%Y, %H:%M")
                    status = f"Rulare încheiată la {finished} · Jocuri procesate {len(report['entries'])} din {report['total']}."
                status_label = ui.label(status).classes("text-body2").props('role="status" aria-live="polite"')
                if _active and not report["cancelled"]:
                    ui.button("Anulează Re-Bench pe baza aleasă", on_click=cancel_lr_rebench).props(
                        "outline no-caps color=warning"
                    )
                for entry in report["entries"]:
                    _game_report(entry, source_for)
                if history := (_last or {}).get("decision_history"):
                    with ui.expansion("Decizii din rulări anterioare").classes("w-full"):
                        for summary in history:
                            _historical_decision(summary)
            if _notice:
                ui.label(_notice).classes("text-warning").props('role="status"')
    refresh()
    async def check_disk():
        await asyncio.to_thread(_restore_report)
        refresh()
    ui.timer(0.75, check_disk)
    return panel
