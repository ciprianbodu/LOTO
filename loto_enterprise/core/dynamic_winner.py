"""Choose the next Romanian LR main-urn scorer from completed forecast days.

The live single-origin API and batched walk-forward API implement the same
selection. Nothing is fitted on a target's date. Repeated draws on a date have
one pool per method, and count as distinct outcomes on that main-number pool.
"""

from __future__ import annotations

import logging
import hashlib
from collections import deque
from functools import lru_cache, partial

import numpy as np

from covering.probability import subset_hit_table
from loto_enterprise.benchmark.methods import (
    call_method,
    require_complete_catalog,
    score_frequency,
)
from loto_enterprise.core.dynamic_pools import ranked_pools
from loto_enterprise.core.dynamic_calibration import POLICY, POLICY_VERSION
from loto_enterprise.core.lotteries import ro_lottery_for_geometry
from loto_enterprise.core.score_validation import SCORE_VARIANCE_EPSILON

logger = logging.getLogger(__name__)

DYNAMIC_VERSION = ("dynamic-lr-v10-" + POLICY_VERSION + "-"
                   + hashlib.sha256(repr(POLICY).encode()).hexdigest()[:16])
TICKET_HIT_TARGET = 4
SPARSE_TIE_MAX_HITS = 2
WARMUP_DRAWS = 250
WINDOW_DAYS = 104
MIN_DAYS = 26
# Declaration order determines ties. Changing eligibility requires a new version.
CANDIDATES = (
    "frequency",
    "compact_multiscale_shrink",
    "compact_transition_prior",
    "compact_renewal_hazard",
    "markov_lag2",
)


def _method_rows(history, bounds, universe, reported, candidates, scorer):
    """Return candidate and random scores, and a fallback flag for each candidate."""
    registered = []
    unavailable = []
    for method in (*candidates, "random"):
        try:
            scores, _ = scorer(method, history, universe, history_cutoffs=bounds)
            row = np.array([scores[i] for i in range(1, universe + 1)], dtype=float)
            if len(scores) != universe or not np.isfinite(row).all() or np.any(row < 0):
                raise ValueError("scoruri incomplete, negative sau nefinite")
            # A flat frequency forecast still defines the canonical tie order.
            usable = method == "frequency" or np.ptp(row) > SCORE_VARIANCE_EPSILON
            if not usable:
                raise ValueError("scoruri plate")
        except Exception as exc:
            if method in ("frequency", "random"):
                raise  # never replace genuine reference scores in a comparison
            if method not in reported:
                logger.warning(
                    "Selecție dinamică: %s folosește frequency la %d rânduri (%s)",
                    method,
                    len(history),
                    exc,
                )
                reported.add(method)
            row, usable = registered[0], False
        registered.append(row)
        unavailable.append(not usable)
    return np.stack(registered), np.asarray(unavailable[:-1], dtype=bool)


def _score_rows(candidates, history, bounds, universe, reported):
    return _method_rows(history, bounds, universe, reported, candidates, call_method)


def best_paid_method(totals, thresholds, floor, pool_4plus=None):
    """Rank complete paid histories at or above an explicit 4+ reference.

    The caller supplies only selectable rows. The order of rows resolves a
    final tie consistently in single-origin and batched forecasts.
    """
    idx = thresholds.index(TICKET_HIT_TARGET)
    higher = tuple(thresholds.index(k) for k in (5, 6) if k in thresholds)
    eligible = [i for i in range(len(totals)) if totals[i, idx] >= floor]
    if not eligible:
        return None
    sparse = (pool_4plus is not None
              and 1 <= int(totals[:, idx].max()) <= SPARSE_TIE_MAX_HITS)
    return max(eligible, key=lambda i: (
        int(totals[i, higher[0]]) if higher else 0,
        int(totals[i, idx]),
        int(totals[i, higher[1]]) if len(higher) > 1 else 0,
        int(pool_4plus[i]) if sparse else 0,
        -i,
    ))


def five_start(matrix, bounds, scheme):
    """Earliest unseen origin for an approved full-range, single-code policy.

    Never apply a later fit to its own training rows, truncated lookbacks,
    other uploads or a corrected prefix. Both contenders used the same days.
    """
    model = POLICY.get(scheme.game)
    if not model or scheme.code not in model["hits"]:
        return None
    n = model["n"]
    if len(matrix) < n or len(bounds) < n or (len(bounds) > n and bounds[n] != n):
        return None
    baseline, candidate = model["hits"][scheme.code]
    if any(b < a for a, b in zip(baseline, candidate, strict=True)):
        return None
    digest = hashlib.sha256(np.asarray(matrix[:n], dtype="<i8").tobytes())
    digest.update(np.asarray(bounds[:n], dtype="<i8").tobytes())
    return n if digest.hexdigest() == model["sha256"] else None


def _winner(totals, days, thresholds, pool_4plus=None, *, prioritize_five=True):
    if days < MIN_DAYS:
        return 0, "insufficient_history"
    # Row zero is frequency. The last row is a non-selectable random control.
    # All rows summarize the same completed days, including supplementary draws.
    idx = thresholds.index(TICKET_HIT_TARGET)
    floor = max(int(totals[0, idx]), int(totals[-1, idx]) + 1)
    if not prioritize_five:
        # The incumbent maximizes 4+, then 5+ and 6+. Requiring its maximum
        # as the floor is exactly that rule, including the sparse pool tie.
        floor = max(floor, int(totals[:-1, idx].max()))
    best = best_paid_method(totals[:-1], thresholds, floor, pool_4plus)
    if best is None:
        return 0, "no_gain_over_random"
    return best, "winner"


def _counts(row, thresholds):
    return {str(t): int(n) for t, n in zip(thresholds, row, strict=True)}


@lru_cache(maxsize=16)
def _ticket_hit_counter(scheme):
    masks, _ = scheme._position_data
    best_hits = subset_hit_table(scheme.n, masks)[1]
    positions = 1 << np.arange(scheme.n)

    def count(matches):
        return best_hits[matches @ positions]

    return count


def dynamic_forecasts(
    matrix,
    cutoffs,
    scheme,
    origins,
    *,
    excluded_numbers=(),
    max_run=0,
    restrict_min=0,
    restrict_max=0,
    penalty_draws=0,
    penalty_factor=0.5,
    should_cancel=None,
):
    """Return {exclusive day boundary: (raw live scores, selection evidence)}.

    matrix contains 1-based main draw numbers. cutoffs[i] is the first row
    of i's date. origins are entire prior prefixes or the next live draw.
    A fixed exclusion restricts all candidates and the control on every evaluation
    day. The returned live scores use that same eligible set.
    The history passed in already respects the caller's scoring lookback.
    When cancelled, only fully prepared forecast origins are returned.
    """
    require_complete_catalog()
    return _forecast_origins(
        matrix,
        cutoffs,
        scheme,
        origins,
        candidates=CANDIDATES,
        select_winner=_winner,
        ticket_hits=_ticket_hit_counter(scheme),
        selection_metadata={
            "version": DYNAMIC_VERSION,
            "hit_scope": "ticket",
            "ticket_hit_target": TICKET_HIT_TARGET,
            "scheme_code": scheme.code,
            "pool_size": scheme.n,
            "candidate_methods": list(CANDIDATES),
            "control_method": "random",
        },
        excluded_numbers=excluded_numbers,
        max_run=max_run,
        restrict_min=restrict_min,
        restrict_max=restrict_max,
        penalty_draws=penalty_draws,
        penalty_factor=penalty_factor,
        should_cancel=should_cancel,
    )


def _forecast_origins(
    matrix,
    cutoffs,
    scheme,
    origins,
    *,
    candidates,
    select_winner,
    selection_metadata,
    ticket_hits=None,
    prepare_archived_scores=None,
    excluded_numbers=(),
    max_run=0,
    restrict_min=0,
    restrict_max=0,
    penalty_draws=0,
    penalty_factor=0.5,
    should_cancel=None,
):
    """Replay causal forecasts on the selected geometry."""
    lot = ro_lottery_for_geometry(scheme.game)
    if lot is None:
        raise ValueError("Selecția dinamică necesită o schemă oficială românească")
    universe = lot.max_n
    values = np.asarray(matrix)
    bounds = np.asarray(cutoffs)
    if (
        values.ndim != 2
        or values.shape[1] != lot.draw_n
        or bounds.shape != (len(values),)
        or (len(values) and bounds.dtype.kind not in "iu")
    ):
        raise ValueError("Istoricul și limitele zilelor trebuie să fie aliniate")
    requested = sorted(set(origins))
    if not requested or (should_cancel is not None and should_cancel()):
        return {}
    for start in requested:
        if (
            not isinstance(start, (int, np.integer))
            or not 0 <= start <= len(values)
            or (start < len(values) and bounds[start] != start)
        ):
            raise ValueError("Originea trebuie să fie înaintea primei extrageri din zi")
    end = int(requested[-1])
    values = values[:end]
    if (
        values.dtype.kind not in "iuf"
        or not np.all((values >= 1) & (values <= universe))
        or np.any(values != np.floor(values))
        or np.any(np.diff(np.sort(values, axis=1), axis=1) == 0)
    ):
        raise ValueError("Numere principale invalide în istoricul dinamic")
    matrix = np.ascontiguousarray(values, dtype=np.int64)
    bounds = bounds[:end].astype(np.int64, copy=False)
    indices = np.arange(end)
    all_starts = np.flatnonzero(bounds == indices)
    if end and (
        not len(all_starts)
        or all_starts[0] != 0
        or not np.array_equal(
            bounds, np.maximum.accumulate(np.where(bounds == indices, indices, 0))
        )
    ):
        raise ValueError("Limitele din istoric nu respectă ordinea zilelor")

    low = max(1, int(restrict_min or 1))
    high = min(universe, int(restrict_max)) if restrict_max > 0 else universe
    if high - low + 1 < lot.pick_n:
        low, high = 1, universe  # Same ignored invalid interval as the live engine.
    if high - low + 1 < scheme.n:
        raise ValueError(
            f"Cod {scheme.code} cere {scheme.n} numere în intervalul permis"
        )
    excluded = tuple(excluded_numbers)
    eligible = None
    if excluded:
        if any(
            isinstance(n, bool)
            or not isinstance(n, (int, np.integer))
            or not 1 <= n <= universe
            for n in excluded
        ):
            raise ValueError(f"Numerele excluse trebuie să fie întregi între 1 și {universe}.")
        blocked = set(map(int, excluded))
        if len(blocked) != len(excluded):
            raise ValueError("Lista numerelor excluse conține duplicate.")
        eligible = tuple(n for n in range(low, high + 1) if n not in blocked)
        if len(eligible) < scheme.n:
            raise ValueError(
                f"Cod {scheme.code} cere {scheme.n} numere, dar după excluderi rămân {len(eligible)}."
            )
        selection_metadata = {
            **selection_metadata, "excluded_numbers": sorted(blocked), "eligible_count": len(eligible),
        }
    maximum_hits = lot.draw_n if ticket_hits is None else lot.pick_n
    thresholds = tuple(range(4, maximum_hits + 1))
    days = all_starts[all_starts >= WARMUP_DRAWS]
    ends = np.r_[days[1:], end] if len(days) else np.empty(0, dtype=int)
    recorded = np.zeros(len(days), dtype=bool)
    for stop in np.searchsorted(days, requested):
        recorded[max(0, stop - WINDOW_DAYS) : stop] = True

    bank_size = len(candidates)
    totals = np.zeros((bank_size + 1, len(thresholds)), dtype=np.int64)
    pool_4plus_totals = np.zeros(bank_size + 1, dtype=np.int64)
    recent_days = deque()
    evaluation_days = np.flatnonzero(recorded)
    day_indices = dict(
        zip(days[evaluation_days].tolist(), evaluation_days.tolist(), strict=True)
    )
    wanted = set(requested)
    # The archived trajectory scorer needs a final sentinel for an unseen row.
    indicators = np.zeros((end + 1, universe), dtype=np.uint8)
    indicators[indices[:, None], matrix - 1] = 1
    score_rows = (
        prepare_archived_scores(indicators, universe)
        if prepare_archived_scores is not None and day_indices
        else partial(_score_rows, candidates)
    )
    results = {}
    reported = set()
    calibrated = None
    ticket_selector = select_winner is _winner and ticket_hits is not None
    if (ticket_selector and eligible is None and low == 1 and high == universe
            and max_run == 2 and not penalty_draws):
        calibrated = five_start(matrix, bounds, scheme)
    for start in sorted(wanted | day_indices.keys()):
        if should_cancel is not None and should_cancel():
            break
        previous_days = int(np.searchsorted(days, start))
        first = max(0, previous_days - WINDOW_DAYS)
        n_days = previous_days - first
        while recent_days and recent_days[0][0] < first:
            _, expired, expired_p4 = recent_days.popleft()
            totals -= expired
            pool_4plus_totals -= expired_p4
        scores = unavailable = None
        if start in day_indices or (start in wanted and n_days >= MIN_DAYS):
            scores, unavailable = score_rows(
                matrix[:start], bounds[:start], universe, reported
            )
        if start in wanted:
            use_five = calibrated is not None and start >= calibrated
            selected, reason = (
                select_winner(totals, n_days, thresholds, pool_4plus_totals, prioritize_five=use_five)
                if ticket_selector
                else select_winner(totals, n_days, thresholds)
            )
            chosen = selected
            if unavailable is not None and unavailable[selected] and selected != 0:
                chosen, reason = 0, "unusable_current_scores"
            if scores is None:
                forecast = score_frequency(matrix[:start], universe)
            else:
                forecast = dict(enumerate(scores[chosen].tolist(), start=1))
            if eligible is not None:
                forecast = {n: forecast[n] for n in eligible}
            details = {
                **selection_metadata,
                "method": candidates[chosen],
                "weights": {},
                "selected_method": candidates[selected],
                "reason": reason,
                "candidate_count": bank_size,
                "history_rows": int(start),
                "window_days": WINDOW_DAYS,
                "validation_days": n_days,
                "validation_draws": int(start - days[first]) if n_days else 0,
                "hits": _counts(totals[chosen], thresholds),
                "random_hits": _counts(totals[-1], thresholds),
            }
            if ticket_selector:
                details["priority"] = "5+" if use_five else "4+"
            results[int(start)] = (forecast, details)
        if start in day_indices:
            day = day_indices[start]
            pools = ranked_pools(
                scores,
                pool_size=scheme.n,
                universe=universe,
                min_ball=low,
                max_ball=high,
                max_run=max_run,
                past_draws=matrix[:start],
                penalty_draws=penalty_draws,
                penalty_factor=penalty_factor,
                eligible_numbers=eligible,
            )
            columns = pools.astype(np.intp) - 1
            daily = np.zeros_like(totals)
            daily_p4 = np.zeros_like(pool_4plus_totals)
            for draw in indicators[start : ends[day]]:
                matches = draw[columns]
                pool_hits = matches.sum(axis=1)
                hits = (
                    pool_hits
                    if ticket_hits is None
                    else ticket_hits(matches)
                )
                daily += hits[:, None] >= thresholds
                daily_p4 += pool_hits >= TICKET_HIT_TARGET
            recent_days.append((day, daily, daily_p4))
            totals += daily
            pool_4plus_totals += daily_p4
    return results


def choose_dynamic_winner(matrix, cutoffs, scheme, *, excluded_numbers=(), **settings):
    """Select after the latest completed draw date, including live and uploads."""
    end = len(matrix)
    return dynamic_forecasts(
        matrix, cutoffs, scheme, [end], excluded_numbers=excluded_numbers, **settings
    )[end]
