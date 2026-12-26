"""Check the batch selector against physical row identities, including duplicate fallbacks."""
import numpy as np
import pytest

from covering.lr_repartition import repartition
from loto_enterprise.core.lr_simple_mix import (
    SlipReplays, blocks, decode_mix, mixed_rows, splice_rows, whole_cuts,
)


def add(book, name, codes, grades):
    hits = np.take_along_axis(grades, codes, axis=1)
    book.add(name, codes, hits, hits >= 3, np.zeros_like(hits, dtype=bool))


@pytest.mark.parametrize("zones,n", [(2, 39), (3, 70), (4, 83)])
def test_all_cuts_and_blocks_match_physical_rows(zones, n):
    # Reuse longer prefixes at a smaller budget. Arrange valid days, single
    # collisions and overlapping collision intervals on the very same date.
    width = n + zones
    names = ("balanced/a", "focused/b", "transversal/c")
    codes = {name: np.tile(np.arange(width) + i * width, (5, 1)) for i, name in enumerate(names)}
    a, b, c = codes.values()
    b[0, :3] = a[0, [0, zones, 2 * zones]]
    b[1, n - 2 * zones] = a[1, zones - 1]
    b[2, 0] = a[2, n + 1]
    c[2, 2 * zones] = b[2, 0]
    c[3, 0] = a[3, n - 1]
    c[4, -1] = b[4, 1]
    grades = np.zeros((len(a), 3 * width), dtype=np.uint8)
    grades[:, [0, n - 1, width + 1, 2 * width, 2 * width + n // 2]] = (3, 4, 5, 5, 4)
    book = SlipReplays(zones)
    for name in names:
        add(book, name, codes[name], grades)

    def actual(key, day):
        if "+" not in key:
            return tuple(codes[key][day, :n])
        first, second, cut = decode_mix(key)
        return mixed_rows(actual(first, day), actual(second, day)[:n-cut], cut)

    for exhaustive, stop in ((False, 3), (True, len(a))):
        cuts = range(zones, n, zones) if exhaustive else whole_cuts(n, zones)
        candidates = list(book.challenge(n, {"a", "b"}, stop=stop, exhaustive=exhaustive))
        assert [k for k, _ in candidates[:3]] == list(names)
        pairs = list(dict.fromkeys(k.split("@")[0] for k, _ in candidates[3:]))
        assert len(pairs) == 6
        assert [k for k, _ in candidates[3:]] == [f"{pair}@{cut}" for pair in pairs for cut in cuts]
        for key, series in candidates:
            expected = [max(grades[i, list(actual(key, i))]) for i in range(stop)]
            np.testing.assert_array_equal(series, expected)

        for base in (names[0], f"{names[0]}+{names[1]}@{2 * zones}"):
            plans = list(book.blocks_for(n, base, stop))
            assert [k for k, _ in plans] == [
                f"{lo}-{hi}|{name}|{base}" for name in names for lo, hi in blocks(n, zones)]
            for key, series in plans:
                span, name, _ = key.split("|")
                lo, hi = map(int, span.split("-"))
                expected = []
                for i in range(stop):
                    rows = splice_rows(actual(base, i), actual(name, i), lo, hi)
                    expected.append(max(grades[i, list(rows)]))
                np.testing.assert_array_equal(series, expected)


def test_shared_rows_are_local_to_a_day_and_rebuilt_after_replacement():
    book = SlipReplays(2)
    grades = np.zeros((2, 12), dtype=np.uint8)
    grades[:, [4, 8]] = 5
    add(book, "a", np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), grades)
    key = "a+b@2"
    for first, expected in ((4, 5), (0, 0), (8, 5)):
        add(book, "b", np.array([[first, 9, 10, 11], [0, 1, 2, 3]]), grades)
        np.testing.assert_array_equal(book.replay(4, key), [expected, 5])


def test_five_ball_clashes_preserve_swap_order_and_partial_slip():
    rows = ((1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12), (21, 23, 25, 27, 29, 31),
            (1, 3, 5, 7, 9, 13), (2, 4, 6, 8, 10, 14))
    assert repartition(rows, 3) == ((2, 4, 5, 7, 9, 11), (1, 3, 6, 8, 10, 12), *rows[2:])
    assert repartition(rows, 3, reverse=True) == (
        (1, 3, 7, 9, 11, 23), (2, 4, 8, 10, 12, 21), (5, 6, 25, 27, 29, 31),
        (2, 4, 5, 7, 9, 13), (1, 3, 6, 8, 10, 14))
