"""Independent replay of every ordered pair and every whole-slip boundary."""
from itertools import product

import numpy as np
import pytest

from loto_enterprise.core.lr_simple_mix import SlipReplays


def _add(book, key, codes, grades):
    hits = np.take_along_axis(grades, codes, axis=1)
    book.add(key, codes, hits, hits >= 3, np.zeros_like(hits, dtype=bool))


@pytest.mark.parametrize("zones,n", [(2, 1), (2, 18), (3, 37), (4, 97)])
def test_paid_pairs_match_ordered_physical_rows(zones, n):
    rng = np.random.default_rng(907)
    book = SlipReplays(zones)
    grades = rng.choice(7, size=(31, n * 9), p=[.3, .3, .2, .15, .04, .009, .001])
    records = {}
    for key in ("first", "second", "third", "fourth"):
        codes = np.stack([rng.choice(len(v), n, replace=False) for v in grades])
        records[key] = codes
        _add(book, key, codes, grades)

    # Every physical splice falls back if its prefix and suffix intersect.
    for stop, include, floor in product((None, 17), (None, {"second"}), ((0, 0), (12, 4))):
        expected = {}
        for first, a in records.items():
            if include is None or first in include:
                expected[first] = np.take_along_axis(grades, a, axis=1).max(axis=1)[:stop]
            for other, b in records.items():
                if first == other or (include is not None and not include.intersection((first, other))):
                    continue
                for cut in range(zones, n, zones):
                    values = []
                    for x, y, g in zip(a[:stop], b[:stop], grades[:stop]):
                        rows = np.concatenate((x[:cut], y[:n-cut]))
                        values.append(g[rows if len(set(rows)) == n else x].max())
                    if all(np.count_nonzero(np.array(values) >= t) >= floor[t-4] for t in (4, 5)):
                        expected[f"{first}+{other}@{cut}"] = values
        actual = list(book.paid_pairs(n, floor, stop, include=include))
        assert [k for k, _ in actual] == list(expected)
        for key, values in actual:
            np.testing.assert_array_equal(values, expected[key])


def test_overlap_cache_after_add_and_replace():
    book = SlipReplays(2)
    grades = np.zeros((2, 30), dtype=np.uint8)
    a = np.array([[8, 1, 5], [2, 4, 9]])
    b = np.array([[5, 1, 8], [1, 9, 6]])
    _add(book, "a", a, grades)
    _add(book, "b", b, grades)
    for name in ("c", "a"):
        day, left, right = book._overlap("b", "a")
        np.testing.assert_array_equal(day, [0, 0, 0, 1])
        np.testing.assert_array_equal(left, [1, 0, 2, 1])
        np.testing.assert_array_equal(right, [1, 2, 0, 2])
        _add(book, name, b + 10, grades)
    assert not book._overlap("a", "b")[0].size
    np.testing.assert_array_equal(book._overlap("c", "a")[0], [0, 0, 0, 1, 1, 1])
