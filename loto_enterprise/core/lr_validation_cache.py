"""Reuse one complete LR replay using its paid layout, inputs and evaluator identity."""

from copy import deepcopy
from dataclasses import dataclass
import logging
import platform
import sys

from loto_enterprise.benchmark.lr_provenance import _digest, _function_digest, _module_rules, lr_semantics


logger = logging.getLogger(__name__)


def _options(settings):
    return {"budget_mode": None, "selection_policy": None, "replay_policy": "fixed", **settings}


def _signature(settings, lot, scheme, engine, recipe):
    import pandas
    import loto_engine
    from loto_enterprise.core import draw_validation, history, lr_walk_forward, method_selector, score_validation
    from loto_enterprise.engine import scoring

    rules = lr_semantics(lot, scheme, settings["hit_target"])
    replay = _module_rules((lr_walk_forward, loto_engine, draw_validation, history,
                            method_selector, scoring, score_validation))
    loaded_validator = _function_digest(lr_walk_forward.validate_lr_walk_forward)
    runtime = (sys.version_info[:3], platform.system(), platform.machine(), pandas.__version__)
    # Prefix replay can consult a saved selector when there is too little training data.
    decisions = method_selector._load_config(engine._decision_config_path())
    return _digest((1, _options(settings), engine.audit["history_sha256"], tuple(engine.data.columns),
                    recipe.identity, recipe.source_layout, rules, replay, loaded_validator, runtime, decisions))


def _complete(result):
    summary = result.get("summary") or {}
    n = summary.get("rows", 0)
    return (not result.get("error") and type(n) is int and n > 0 and summary.get("objective_evaluated") == summary.get("evaluated") == n
            and n == len(result.get("draws", ())) and summary.get("fallback_draws") == 0
            and summary.get("low_confidence_draws", 0) == 0
            and summary.get("provisional_draws") == 0
            and (result.get("portfolio_refinement") or {}).get("complete") is True)


@dataclass
class ValidationReuse:
    """Held by one worker invocation. Only committed entries are offered for lookup."""

    settings: dict
    previous: dict | None
    signature: str | None = None
    reused: bool = False

    def lookup(self, lot, scheme, engine, recipe):
        if not recipe.complete:
            return None
        try:
            self.signature = _signature(self.settings, lot, scheme, engine, recipe)
            previous = self.previous or {}
            receipt = previous.get("reuse_receipt") or {}
            if receipt.get("request") != self.signature:
                return None
            result = previous["result"]
            if (not _complete(result) or receipt.get("result") != _digest(result)
                    or _options(previous["settings"]) != _options(self.settings)):
                return None
            self.reused = True
            return deepcopy(result)
        except (KeyError, AttributeError, OSError, TypeError, ValueError):
            logger.warning("[WF LR] Reutilizarea validării este indisponibilă.", exc_info=True)
            return None

    def receipt(self, result):
        if self.signature and _complete(result):
            return {"request": self.signature, "result": _digest(result)}
        return None
