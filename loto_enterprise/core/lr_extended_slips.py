"""Apply a shortlist learned on older draws to the exact paid, mixed ticket."""
import hashlib
import json
from functools import lru_cache

import numpy as np

from loto_enterprise.core.lr_joint_selection import covered
from loto_enterprise.core.lr_slip_exchange import _placements, decode_exchange
from loto_enterprise.core.lr_simple_mix import encode_rows
from runtime_paths import PROJECT_ROOT


POLICY = PROJECT_ROOT / "decisions" / "lr_extended_slips.json"
MAX_PROPOSALS = 16


def history_id(matrix, bounds, stop):
    """Fingerprint both the draw order and the day boundaries of the training prefix."""
    draws = np.asarray(matrix[:stop], dtype="<i8")
    days = np.asarray(bounds[:stop], dtype="<i8")
    digest = hashlib.sha256(draws.tobytes())
    digest.update(days.tobytes())
    return digest.hexdigest()


@lru_cache(maxsize=2)
def _load(path, stamp, size):
    policy = json.loads(path.read_bytes())
    if policy["version"] != 2:
        raise ValueError("Versiune necunoscută pentru selecția extinsă.")
    return policy["games"]


def _hits(values):
    return [int(np.count_nonzero(values >= k)) for k in (4, 5)]


def _valid_counts(values, size):
    return (len(values) == 2 and all(type(x) is int for x in values)
            and 0 <= values[1] <= values[0] <= size)


def _windows(values, proof):
    return [_hits(values[i:]) for i in (0, proof["control_start"], proof["recent_start"])]


def _safe(previous, current):
    return all(x >= y for a, b in zip(previous, current, strict=True)
               for y, x in zip(a, b, strict=True))


def _proposal(choices, prefix):
    left, right, donor, rest, offset = decode_exchange(prefix)
    width = choices.book.zones
    if (rest or offset is None or min(left, offset) < 0 or left % width or offset % width
            or right - left != width or max(right, offset + width) > choices.n
            or donor not in choices.book._row_hits):
        raise ValueError("Schimbul extins nu corespunde unui bilet întreg.")
    return left // width, donor, slice(offset, offset + width)


def _assess(choices, proof, model, end):
    """Use actual paid rows, including duplicate vetoes, on the full current WFV."""
    key = proof["selected"]
    old = np.asarray(proof["selected_series"])
    history = model["before"]
    training = end - 250
    if not _valid_counts(history, training) or not 1 <= len(model["options"]) <= MAX_PROPOSALS:
        raise ValueError("Comparație extinsă incompletă.")
    old_windows = _windows(old, proof)
    if old_windows[0] != proof["selected_hits"] or len(old) != len(choices.draws):
        raise ValueError("Istoricul biletului inițial diferă de scorul salvat.")
    scores = np.empty((len(old), choices.n), dtype=np.uint8)
    codes = np.empty(scores.shape, dtype=np.int64)
    for i, draw in enumerate(choices.draws):
        rows = choices.rows(key, i)
        actual = set(draw)
        codes[i] = encode_rows(rows)
        scores[i] = [len(actual.intersection(row)) for row in rows]
    assess = _placements(codes, scores, choices.book.zones, old)
    options = []
    for exchange, trained in model["options"]:
        if (not _valid_counts(trained, training) or trained[0] < history[0]
                or trained[1] <= history[1]):
            raise ValueError("Schimbul propus nu respectă pragurile pe perioada de antrenare.")
        index, name, block = _proposal(choices, exchange)
        values = assess(choices.book._data[name][0][:, block],
                        choices.book._row_hits[name][:, block])[index]
        windows = _windows(values, proof)
        if _safe(old_windows, windows):
            rank = (trained[1]+windows[0][1], trained[0]+windows[0][0],
                    windows[0][1], windows[0][0])
            options.append((rank, exchange, trained, windows, values))

    info = dict(version=1, start=250, training=training, wfv=len(old),
                gap=int(choices.days[0])-end, training_before=history,
                tested=len(model["options"]), eligible=len(options), promoted=False,
                status="coverage" if options else "history")
    out = dict(proof, extended_slip=info)
    for _, exchange, trained, windows, values in sorted(options, key=lambda x:x[0], reverse=True):
        candidate = exchange + key
        destinations = [span.split("-")[0] for span in candidate.split("|")[:-1:2] if "@" in span]
        if len(destinations) > 3 or (len(destinations) == 3 and len(set(destinations)) != 3):
            continue
        rows = choices.rows(candidate)
        if len(set(rows)) != choices.n:
            raise ValueError("Schimbul extins a produs variante duplicate.")
        counts = [covered(choices.game, rows, k) for k in (4, 5)]
        if not _safe([proof["selected_counts"]], [counts]):
            continue
        if not np.array_equal(choices._refined(candidate), values):
            raise ValueError("Seria schimbului diferă de cea a variantelor plătite.")
        info.update(promoted=True, status="activated", exchange=exchange,
                    training_after=trained, windows=list(map(list, zip(old_windows, windows))),
                    before=[a+b for a,b in zip(history, old_windows[0])],
                    after=[a+b for a,b in zip(trained, windows[0])])
        out.update(reference=key, reference_series=proof["selected_series"],
                   previous_hits=proof["selected_hits"], previous_counts=proof["selected_counts"],
                   selected=candidate, selected_series=values.tolist(), proposed=candidate,
                   selected_hits=windows[0], selected_counts=counts)
        break
    return out


def compare_extended_slips(choices, proof):
    """A changed recipe or changed training data invalidates the historical fit."""
    if choices.game not in ("6/49", "5/40") or choices.extended_input is None:
        return proof
    try:
        stat = POLICY.stat()
    except FileNotFoundError:
        return proof
    game = _load(POLICY, stat.st_mtime_ns, stat.st_size).get(choices.game)
    if not game:
        return proof
    model = game["models"].get(str(choices.n))
    if not model or model["key"] != proof["selected"]:
        return proof
    matrix, bounds = choices.extended_input
    end = game["end"]
    # The exchange was filtered on the recent period as well. A truncated
    # history must never see decisions selected using later observations.
    fitted = game["fitted_rows"]
    if (not 250 < end < fitted <= len(matrix) or end > choices.days[0] or bounds[end] != end
            or history_id(matrix, bounds, fitted) != game["fitted_sha256"]):
        return proof
    control = model["control"]
    if not all(_valid_counts(v, control["rows"]) for v in (control["before"], control["after"])):
        raise ValueError("Rezultate de control nevalide pentru schimbul extins.")
    if not _safe([control["before"]], [control["after"]]):
        return dict(proof, extended_slip=dict(status="control", promoted=False, control=control))
    result = _assess(choices, proof, model, end)
    result["extended_slip"]["control"] = control
    return result
