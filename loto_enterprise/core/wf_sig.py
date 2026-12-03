"""Semnături pentru cache-ul walk-forward — pur stdlib (fără pandas).

Extrase din `walk_forward_adapter` ca să fie testabile fără pandas, într-un
mediu minimal, și ca serializarea ensemble-ului să aibă o singură
implementare.
"""

from __future__ import annotations


def ensemble_sig(ensemble) -> str:
    """Semnătură stabilă a ensemble-ului (listă {method,weight} sau dict).

    Greutatea intră prin `float(...).hex()`, nu `round(..., 4)` — la fel ca
    `_penalty_sig`: 0.30001 și 0.30004 nu au voie să dea aceeași cheie."""
    if not ensemble:
        return ""
    if isinstance(ensemble, dict):
        return ",".join(f"{k}:{float(v).hex()}" for k, v in sorted(ensemble.items()))
    if isinstance(ensemble, list):
        parts = []
        for item in ensemble:
            if isinstance(item, dict):
                parts.append(
                    f"{item.get('method')}:{float(item.get('weight', 0) or 0).hex()}"
                )
            else:
                parts.append(str(item))
        return ",".join(sorted(parts))
    return str(ensemble)


def lookback_pct(lookback_percent) -> int | str:
    """Full history for 0; preserve fractional percentages exactly in keys."""
    if not lookback_percent:
        return 100
    try:
        value = float(lookback_percent)
        return int(value) if value.is_integer() else value.hex()
    except (TypeError, ValueError):
        return 100


def method_cache_semantics(name) -> str:
    """Numerical revisions shared by method-specific cache namespaces."""
    revisions = {
        "hedge_experts_mixture": "|hedge-center1",
        "bayes_runlength_shrink": "|bayes-runlength-v1",
        "shape_transition_shrink": "|shape-transition-v1",
        "temporal_stacked_calibration": "|temporal-stack-v1",
    }
    return revisions.get(name, "")


def scorer_semantics(config: dict) -> str:
    """Invalidate only decisions using a scorer whose output semantics changed.

    Include nominal ensemble members as well as the fallback scorer. The
    second Joker urn calls this helper separately in the adapter.
    """
    names = {config.get("scorer")}
    ensemble = config.get("ensemble") or []
    if isinstance(ensemble, dict):
        names.update(ensemble)
    elif isinstance(ensemble, list):
        for item in ensemble:
            name = item.get("method") if isinstance(item, dict) else item
            if isinstance(name, str):
                names.add(name)
    suffix = "|dmd-svd-ties1" if "dmd_forecast" in names else ""
    if "interval_extrema_k16" in names:
        suffix += "|interval-days1"
    suffix += "".join(method_cache_semantics(name) for name in sorted(name for name in names if isinstance(name, str)))
    return suffix
