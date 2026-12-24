import random

import pytest

from languageprop.core.dolgopolsky import lcs_length, levenshtein_distance
from languageprop.core.text_distance import BIT_LIMIT, lcs_length_fast, levenshtein_distance_fast

ALPHABET = [chr(code) for code in range(0x430, 0x450)]


def _word(length):
    return "".join(random.choice(ALPHABET) for _ in range(length))


@pytest.mark.parametrize(
    ("first", "second", "distance", "lcs"),
    [
        ("", "", 0, 0),
        ("", "город", 5, 0),
        ("город", "", 5, 0),
        ("город", "город", 0, 5),
        ("молоко", "молоток", 2, 5),
        ("слово", "солво", 2, 4),
        ("абв", "абг", 1, 2),
        ("Молоко", "молоток", 2, 5),
        ("a", "b", 1, 0),
    ],
)
def test_fast_distances_match_reference_examples(first, second, distance, lcs):
    assert levenshtein_distance_fast(first, second) == distance
    assert lcs_length_fast(first, second) == lcs


def test_fast_distances_match_reference_on_random_pairs():
    random.seed(20261213)

    for _ in range(3000):
        first = _word(random.randint(0, 12))
        second = _word(random.randint(0, 12))
        assert levenshtein_distance_fast(first, second) == levenshtein_distance(first, second)
        assert lcs_length_fast(first, second) == lcs_length(first, second)


def test_fast_distances_match_reference_on_two_letter_alphabet():
    random.seed(7)
    alphabet = ["а", "б"]

    for _ in range(2000):
        first = "".join(random.choice(alphabet) for _ in range(random.randint(0, 8)))
        second = "".join(random.choice(alphabet) for _ in range(random.randint(0, 8)))
        assert levenshtein_distance_fast(first, second) == levenshtein_distance(first, second)
        assert lcs_length_fast(first, second) == lcs_length(first, second)


def test_fast_distances_handle_long_strings_through_fallback():
    first = _word(BIT_LIMIT + 10)
    second = _word(BIT_LIMIT + 10)

    assert levenshtein_distance_fast(first, second) == levenshtein_distance(first, second)
    assert lcs_length_fast(first, second) == lcs_length(first, second)


def test_fast_distances_are_case_insensitive():
    assert levenshtein_distance_fast("МОЛОКО", "молоток") == levenshtein_distance("МОЛОКО", "молоток")
    assert lcs_length_fast("МОЛОКО", "молоток") == lcs_length("МОЛОКО", "молоток")
