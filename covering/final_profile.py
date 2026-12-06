"""Eligibility of the last, exactly certified budget-wheel profile search.

Covers classical budget wheels (2..512 tickets) across registered 5- and 6-pick
geometries. Fixed-size official LR candidates and legacy pool-16 6/49 cache keys
up to 64 tickets remain untouched. The same predicate scopes the walk-forward
and worker cache revision.
"""
from __future__ import annotations

from math import comb

MAX_FINAL_PROFILE_TICKETS = 512


def final_profile_applies(v, pick, guarantee, max_variants=0, condition=None,
                          draw_n=None, max_num=None, method="hitcover") -> bool:
    """Whether the external generator can run the final profile search."""
    try:
        v, pick, guarantee = int(v), int(pick), int(guarantee)
        cap = int(max_variants or 0)
        draws = pick if draw_n is None else int(draw_n)
        universe = int(max_num or 0)
        cond = guarantee if condition is None else int(condition)
    except (TypeError, ValueError, OverflowError):
        return False
    max_v = 15 if (pick == 6 and cap <= 64) else 16
    valid_geometry = (
        (pick == 6 and draws == 6 and universe in (45, 49))
        or (pick == 5 and draws in (5, 6) and universe in (40, 45, 50))
    )
    if not (
        str(method or "").strip().lower() == "hitcover"
        and valid_geometry
        and pick < v <= max_v and 3 <= guarantee <= pick
        and cond == guarantee and 2 <= cap <= MAX_FINAL_PROFILE_TICKETS
    ):
        return False
    from covering.designs import complete_design_size
    from covering.lr_schemes import lr_candidates

    full = complete_design_size(v, pick, guarantee) if guarantee < pick else comb(v, pick)
    if full is not None and full <= cap:
        return False
    return not lr_candidates(v, pick, cap)
