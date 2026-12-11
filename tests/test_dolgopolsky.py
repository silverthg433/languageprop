import pytest

from dolgopolsky import (
    RUSSIAN_ALPHABET,
    common_letters_count,
    compute_ranking_sum,
    compute_similarity_metrics,
    lcs_length,
    letter_frequency_vector,
    levenshtein_distance,
    longest_common_substring_length,
    ratcliff_similarity,
    transform,
)


@pytest.mark.parametrize(
    ("word", "model", "expected"),
    [
        ("молоко", 0, "молоко"),
        ("молоко", 1, "MHRHKH"),
        ("молоко", 2, "MRK"),
        ("молоко", 3, "MR"),
        ("аеиоу", 1, "HHHHH"),
        ("бвгд", 2, "PPKT"),
        ("бвгд", 3, "PP"),
        ("", 1, ""),
        ("ъь", 1, ""),
        ("щ", 2, "S"),
    ],
)
def test_transform(word, model, expected):
    assert transform(word, model) == expected


def test_common_letters_count_is_case_insensitive():
    assert common_letters_count("Молоко", "молоток") == 6
    assert common_letters_count("", "слово") == 0


def test_string_metrics_reference_values():
    assert ratcliff_similarity("молоко", "молоток") == pytest.approx(0.9230769230769231)
    assert lcs_length("молоко", "молоток") == 5
    assert longest_common_substring_length("молоко", "молоток") == 4
    assert levenshtein_distance("молоко", "молоток") == 2


def test_similarity_metrics_reference_values():
    assert compute_similarity_metrics("молоко", "молоток", 0) == pytest.approx(
        (0.9230769230769231, 4)
    )
    assert compute_similarity_metrics("молоко", "молоток", 1) == pytest.approx(
        (0.6153846153846154, 4)
    )
    assert compute_similarity_metrics("молоко", "молоток", 2) == pytest.approx(
        (0.7142857142857143, 2)
    )
    assert compute_similarity_metrics("молоко", "молоток", 3) == pytest.approx((1.0, 0.0))
    assert compute_similarity_metrics("молоко", "молоток", 4) == pytest.approx((1.0, 0.0))
    assert compute_similarity_metrics("молоко", "молоток", 5) == pytest.approx(
        (0.03923107716947705, 0.0)
    )
    assert compute_similarity_metrics("молоко", "молоток", 99) == (0.0, 0.0)


def test_letter_frequency_vector():
    vector = letter_frequency_vector("ааб")
    assert len(vector) == len(RUSSIAN_ALPHABET)
    assert vector[RUSSIAN_ALPHABET.index("а")] == 2
    assert vector[RUSSIAN_ALPHABET.index("б")] == 1
    assert vector.sum() == 3


def test_letter_frequency_vector_custom_alphabet():
    vector = letter_frequency_vector("abca", alphabet=["a", "b", "c"])
    assert vector.tolist() == [2.0, 1.0, 1.0]


def test_compute_ranking_sum_reference_values():
    total, ro, lcs2, lev = compute_ranking_sum("молоко", "молоток", 1)
    assert total == pytest.approx(2.384615384615385)
    assert ro == pytest.approx(0.9230769230769231)
    assert lcs2 == pytest.approx(0.7692307692307693)
    assert lev == pytest.approx(0.6923076923076923)
    assert compute_ranking_sum("молоко", "молоток", 1) == pytest.approx(
        compute_ranking_sum("молоток", "молоко", 1)
    )
