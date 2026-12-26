"""Ciclul validării walk-forward LR și ultimul raport local."""
from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import CancelledError
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from nicegui import run

from covering.lr_budget import CERTIFIED_PORTFOLIO_MODE
from covering.lr_pool_ranking import LR_RESTRICTED_RANGE
from loto_enterprise.core.lr_played_portfolio import ticket_codes
from loto_enterprise.core.lr_validation_cache import ValidationReuse
from loto_enterprise.core.lr_validation_comparison import compare_validation_layouts
from loto_enterprise.core.lotteries import require_lottery
from runtime_paths import RUNTIME_ROOT
from ui_shared import atomic_write_json


logger = logging.getLogger(__name__)
_RESULT_PATH = RUNTIME_ROOT / ".nicegui" / "lr_walk_forward_latest.json"
_BUCHAREST = ZoneInfo("Europe/Bucharest")


@dataclass
class _RunState:
    active: dict | None = None
    latest: dict | None = None
    task: asyncio.Task | None = None
    cancel_path: Path | None = None
    notice: str = ""
    revision: int = 0
    loaded: bool = False
    saved: bool = False


_state = _RunState()


def _restore():
    if _state.loaded:
        return
    _state.loaded = True
    try:
        report = json.loads(_RESULT_PATH.read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict) or report.get("schema") != 1
            or not isinstance(report.get("entries"), list) or type(report.get("total")) is not int
        ):
            raise ValueError("format de raport necunoscut")
        datetime.fromisoformat(report["finished_at"])
        _state.latest = report
        _state.saved = True
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning("[WF LR] Raportul local nu poate fi citit: %s", exc)
        _state.notice = "Ultimul raport walk-forward LR nu poate fi citit."


def lr_walk_forward_snapshot(since=None, *, include_active_entries=True, include_previous=True):
    """Întoarce înregistrări detașate când revizia s-a schimbat.

    Panoul poate omite rezultatele intermediare și raportul deja afișat
    cât timp rulează o validare. La final primește întotdeauna ultimul raport.
    """
    _restore()
    if since == _state.revision:
        return None
    active, latest = _state.active, _state.latest
    if active is not None:
        if not include_active_entries:
            active = {key: value for key, value in active.items() if key != "entries"}
        if not include_previous:
            latest = None
    return _state.revision, deepcopy(active), deepcopy(latest), _state.notice


def lr_walk_forward_notice() -> str:
    return _state.notice


def lr_walk_forward_progress(active=None) -> tuple[str, float | None] | None:
    """Starea în memorie și fracția extragerilor parcurse pentru jocul curent."""
    report = _state.active if active is None else active
    if report is None:
        return None
    if report["cancelled"]:
        if report.get("cancel_after_game"):
            return "Validarea se va opri după jocul curent.", None
        return "Se oprește validarea.", None
    if report.get("saving"):
        return "Se salvează raportul de validare.", None
    if not report["current"]:
        return "Se pregătește validarea.", None
    index, name = report["current"]
    text = f"Se validează {name} · jocul {index} din {report['total']}"
    progress = report["progress"]
    if not progress or not progress["total"]:
        return text + ".", None
    done, total = progress["done"], progress["total"]
    units = "extragere" if total == 1 else "extrageri"
    return f"{text} · {done} din {total} {units}.", done / total


def lr_walk_forward_running() -> bool:
    return _state.task is not None and not _state.task.done()


def cancel_lr_walk_forward() -> bool:
    report = _state.active
    if not lr_walk_forward_running() or report is None or report["cancelled"] or report.get("saving"):
        return False
    report["cancelled"] = True
    try:
        atomic_write_json(_state.cancel_path, {"cancelled": True})
    except OSError as exc:
        report["cancel_after_game"] = True
        logger.warning("[WF LR] Nu se poate semnala oprirea jocului curent: %s", exc)
    _state.revision += 1
    return True


def _progress(report, index, done, total):
    if _state.active is not report or report["cancelled"] or report["current"][0] != index:
        return
    update = {"done": done, "total": total}
    if report["progress"] != update:
        report["progress"] = update
        _state.revision += 1


def _validated_games(finished):
    """Extrage dovezile utilizabile din raportul acestei rulări."""
    validated = {}
    for entry in finished["entries"]:
        result = entry.get("result") or {}
        summary = result.get("summary")
        draws = result.get("draws")
        refinement = result.get("portfolio_refinement") or {}
        if not isinstance(summary, dict) or not isinstance(draws, list) or not isinstance(refinement, dict):
            continue
        game, settings = entry["game"], entry["settings"]
        if (settings.get("restricted") is not False and "restricted_range" in settings
                and result.get("restricted_range") != settings["restricted_range"]):
            continue
        if (entry.get("error") or result.get("error") or refinement.get("complete") is not True
                or result.get("game") != game or result.get("scheme_code") != settings.get("scheme")
                or result.get("budget_mode") != settings.get("budget_mode")
                or result.get("objective") != settings.get("objective") or not result.get("history_hash")):
            continue
        training_rows = summary.get("training_rows")
        scored, evaluated, hits = (summary.get(key) for key in ("evaluated", "objective_evaluated", "objective_hits"))
        if (type(training_rows) is not int or training_rows < 1 or training_rows + len(draws) != result.get("history_rows")
                or summary.get("rows") != len(draws) or summary.get("provisional_draws") != 0
                or not all(type(value) is int for value in (scored, evaluated, hits))
                or evaluated < 1 or not (0 <= hits <= evaluated <= scored <= len(draws))):
            continue
        codes = None
        if settings.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
            played = [row for row in draws if isinstance(row, dict) and not row.get("error")]
            if len(played) != scored:
                continue
            try:
                codes = ticket_codes(played[0]["tickets"])
                if (result.get("ticket_codes", codes) != codes or not all(codes) or sum(map(len, codes)) < 2
                        or any(type(code) is not int for ticket in codes for code in ticket)
                        or any(ticket_codes(row["tickets"]) != codes
                               or row["paid_variants"] != result["variants"]
                               or row["price_bani"] != result["price_bani"] for row in played)):
                    continue
            except (TypeError, KeyError):
                continue
        # A failed draw or an unknown prize must not be counted as a miss for
        # just one of the two finalists. Offsets also disambiguate double draws.
        omitted = [i for i, d in enumerate(draws)
                   if not isinstance(d, dict) or d.get("error") or d.get("objective_hit") is None]
        validated[game] = {
            "game": game, "source": entry["source"], "settings": settings, "scheme_code": result["scheme_code"],
            "history_hash": result["history_hash"], "finished_at": entry.get("validated_at", finished["finished_at"]), "summary": summary,
            "price_bani": result.get("price_bani"), "variants": result.get("variants"),
            **({"omitted_indices": omitted} if evaluated < len(draws) else {}),
            **({"ticket_codes": codes} if codes is not None else {}),
        }
    return validated


async def _run_games(jobs, report, cancel_path):
    loop = asyncio.get_running_loop()
    previous_report = _state.latest if _state.saved else None
    previous_games = {
        e["game"]: e for e in (previous_report or {}).get("entries", [])
        if isinstance(e, dict) and isinstance(e.get("game"), str) and e.get("reuse_receipt")
    }
    reused = []
    try:
        for index, (entry, history) in enumerate(jobs, start=1):
            if report["cancelled"]:
                break
            report["current"] = (index, entry["name"])
            report["current_settings"] = entry["settings"]
            report["progress"] = None
            _state.revision += 1
            outcome = dict(entry)
            if history is None:
                outcome["error"] = "Istoricul jocului este indisponibil."
            else:
                def progress_cb(done, total, item=index):
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(_progress, report, item, done, total)

                try:
                    from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward

                    options = {k: v for k, v in entry["settings"].items() if k != "restricted_range"}
                    previous = previous_games.get(entry["game"])
                    if previous and previous.get("source") != entry["source"]:
                        previous = None
                    cache = ValidationReuse(entry["settings"], previous)
                    result = await run.io_bound(
                        validate_lr_walk_forward, entry["game"], history, **options,
                        cancel_path=cancel_path, progress_cb=progress_cb, report_cache=cache,
                    )
                    if not isinstance(result, dict):
                        raise ValueError("Validarea nu a returnat un rezultat.")
                    outcome["result"] = result
                    if cache.reused:
                        outcome["reuse_receipt"] = previous["reuse_receipt"]
                        outcome["validated_at"] = previous.get("validated_at", previous_report["finished_at"])
                        reused.append(entry["game"])
                    elif receipt := await asyncio.to_thread(cache.receipt, result):
                        outcome["reuse_receipt"] = receipt
                except (CancelledError, asyncio.CancelledError):
                    if report["cancelled"]:
                        break
                    raise
                except (OSError, ValueError) as exc:
                    outcome["error"] = str(exc)
                except Exception:
                    logger.exception("[WF LR] Eroare la %s", entry["game"])
                    outcome["error"] = "Validarea a eșuat. Vezi jurnalul aplicației."
            if report["cancelled"]:
                break
            report["entries"].append(outcome)
            _state.revision += 1
        if report["cancelled"]:
            _state.notice = "Validarea walk-forward LR a fost anulată."
            return {}
        if reused:
            _state.notice = "Validare walk-forward reutilizată pentru " + ", ".join(reused) + "."
            if len(reused) == len(jobs) == len(previous_report["entries"]) and reused == list(previous_games):
                return _validated_games(previous_report)
        finished = {key: report[key] for key in ("schema", "entries", "total", "started_at")}
        finished["finished_at"] = datetime.now(_BUCHAREST).isoformat(timespec="seconds")
        comparisons = await asyncio.to_thread(compare_validation_layouts, previous_report, finished)
        if report["cancelled"]:
            _state.notice = "Validarea walk-forward LR a fost anulată."
            return {}
        if comparisons:
            finished["layout_comparisons"] = comparisons
        _state.latest = finished
        _state.saved = False
        report["saving"] = True
        _state.revision += 1
        try:
            await asyncio.to_thread(atomic_write_json, _RESULT_PATH, finished)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("[WF LR] Raportul local nu poate fi salvat: %s", exc)
            _state.notice = "Raportul este disponibil în această sesiune. Salvarea locală a eșuat."
            return {}
        if report["cancelled"]:
            _state.notice = "Validarea walk-forward LR a fost anulată."
            return {}
        _state.saved = True
        return _validated_games(finished)
    finally:
        try:
            cancel_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("[WF LR] Marcajul de oprire nu poate fi șters: %s", exc)
        _state.cancel_path = None
        _state.active = None
        _state.revision += 1


async def run_lr_walk_forward(jobs, *, completed_results=None) -> bool:
    """Cu completed_results, confirmă numai jocurile evaluabile salvate de această rulare."""
    if lr_walk_forward_running():
        return False
    captured = []
    for game, history, options in jobs:
        lot = require_lottery(game, "RO")
        if isinstance(history, tuple):
            source, frame = history
            history = (source, frame.copy(deep=True)) if frame is not None else None
        elif history is None:
            source = Path(lot.csv).name
        else:
            source = "Istoric încărcat"
            history = (source, history.copy(deep=True))
        settings = deepcopy(options)
        settings["restricted_range"] = list(LR_RESTRICTED_RANGE)
        settings["scheme"] = getattr(settings["scheme"], "code", settings["scheme"])
        captured.append(({"game": game, "name": lot.name, "source": source, "settings": settings}, history))
    if not captured:
        return False
    _restore()
    _state.notice = ""
    _state.active = {
        "schema": 1, "total": len(captured), "entries": [], "settings": [entry for entry, _ in captured],
        "started_at": datetime.now(_BUCHAREST).isoformat(timespec="seconds"),
        "current": None, "current_settings": None, "progress": None, "cancelled": False,
    }
    _state.cancel_path = _RESULT_PATH.with_name(f".lr-walk-forward-{uuid4().hex}.cancel")
    _state.task = asyncio.create_task(_run_games(captured, _state.active, _state.cancel_path), name="lr-walk-forward")
    _state.revision += 1
    validated = await asyncio.shield(_state.task)
    if completed_results is not None:
        completed_results.update(deepcopy(validated))
        return bool(validated)
    return True
