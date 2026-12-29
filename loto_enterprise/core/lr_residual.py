"""Only completed days may update the regularized inclusion estimates."""
import numpy as np

from loto_enterprise.core.lr_joint_selection import JointSelection, covered, validation_result

RESIDUAL = "daily_residual"
LABEL = "Probabilități zilnice cu regularizare bayesiană"


def residual_orders(matrix, bounds, maximum, start):
    """Beta shrinkage and daily transition/co-occurrence residuals, no seeds."""
    x = np.asarray(matrix)
    cuts = np.asarray(bounds)
    if (x.ndim != 2 or x.dtype.kind not in 'iu' or not len(x) or cuts.shape != (len(x),)
            or cuts.dtype.kind not in "iu" or not 1 <= x.shape[1] < maximum
            or not 0 <= start <= len(x) or (start < len(x) and cuts[start] != start)
            or x.min() < 1 or x.max() > maximum or np.any(np.diff(np.sort(x, axis=1),axis=1)==0)):
        raise ValueError("Istoricul numerelor este nevalid.")
    starts = np.r_[np.flatnonzero(cuts == np.arange(len(cuts))), len(x)]
    if not np.array_equal(cuts, np.repeat(starts[:-1], np.diff(starts))):
        raise ValueError("Gruparea pe zile este nevalidă.")
    width = x.shape[1]
    obs = np.zeros((len(x), maximum))
    obs[np.arange(len(x))[:, None], x-1] = 1.
    rate = width/maximum
    # A quarter of a year, one year, and all history. Daily decay, one vote for each day.
    decay = np.array([.5**(1/26), .5**(1/104), 1.])
    weights = np.array([.20, .30, .50])
    counts = np.zeros((3,maximum))
    age = np.zeros(3)
    pairs = np.zeros((maximum, maximum))
    transition = np.zeros_like(pairs)
    previous = np.zeros(maximum)
    out = []
    anchor = 104.
    scale = rate*(1-rate)
    for i,left in enumerate(starts):
        end = starts[i+1] if left < len(x) else left+1
        if left >= start:
            p = (counts + rate*anchor)/(age[:,None] + anchor)
            odds = weights @ (np.log(p) - np.log1p(-p))
            # The diagonal and constant finite-population background cannot vote for pairs.
            cross = (previous@transition)/(scale*(age[1]+anchor)*width)
            z = (p[1]-rate)
            z -= z.mean()
            association = pairs@z / (scale*(age[1]+anchor))
            score = odds + .5*cross + .5*association
            rank = (np.argsort(-np.round(score,12), kind='stable')+1).tolist()
            out.extend(rank.copy() for _ in range(end-left))
        if left == len(x):
            break
        current = obs[left:end].mean(axis=0)
        centered = current-rate
        counts *= decay[:,None]
        counts += current
        age = age*decay+1.
        transition = transition*decay[1]+np.outer(previous,centered)
        residual = obs[left:end]-rate
        pairs = pairs*decay[1] + residual.T@residual/(end-left)
        np.fill_diagonal(pairs,0)
        previous = centered
    return out


def compare_residual(game, proof, options, rows_at):
    """Freeze a single layout by prior-day coverage. Never retry after a veto.

    The previously deployed ticket and the method frozen before the test
    are distinct baselines. Both must be protected, even if a refit scored
    more on the full replay. No control result participates in nomination.
    """
    if not options or "prefix_test" not in proof:
        return proof
    stop = proof["recent_start"]
    reference = proof["previous_validation"]
    total = proof["evaluated"]
    if not 0 < stop < total or len(reference["selected_series"]) != total - stop:
        raise ValueError("Perioade de control incompatibile.")
    counts = {}
    for key, series in options.items():
        if len(series) != total or min(series) < 0:
            raise ValueError("Rezultatul cronologic este incomplet.")
        rows = rows_at(key, stop)
        counts[key] = [covered(game, rows, k) for k in (4, 5)]
    # Simple is supplied first, so identical geometries have a stable order.
    key = max(counts, key=lambda k: tuple(reversed(counts[k])))
    values = list(map(int, options[key]))
    calibrated = dict(reference=reference["calibration"]["selected"], selected=key,
                      selected_counts=counts[key], evaluated=stop,
                      selected_hits=[sum(x >= k for x in values[:stop]) for k in (4, 5)])
    before, after = reference["selected_series"], values[stop:]
    check = validation_result(calibrated, before, after)
    check.update(previous_series=list(before), selected_series=after)
    race = JointSelection(game, proof["selected"], proof["selected_series"],
                          tuple(proof["selected_counts"]), proof["control_start"], stop)
    gain = check["accepted"] and check["after"][1] > check["before"][1]
    if gain:
        race.choose([(key, values)], lambda k: rows_at(k, -1))
    promoted = gain and race.selected == key
    test = dict(validation=check, promoted=promoted, qualified=gain, layouts=counts,
                hits=[sum(x >= k for x in values) for k in (4, 5)])
    out = dict(proof, residual_test=test)
    if promoted:
        # Preserve the existing chronological probes. The UI displays all
        # tested policies whether or not activation was allowed.
        out.update(race.evidence(), selected_series=values, reference_series=proof["selected_series"],
                   validation=check, proposed=key)
        out["residual_test"]["earlier_validation"] = proof["validation"]
    return out
