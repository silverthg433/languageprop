"""Тесты эквивалентности пакетного поиска с подготовленным словарём (векторизованная версия).

Оптимизированный путь должен возвращать ровно тех же кандидатов, оценки, порядок
и статистику, что и исходный цикл Python в :mod:`languageprop.core.search_core`.
"""

import random

import pytest

from languageprop.constants import TransformModel
from languageprop.core.profiles import BURYAT_PROFILE, RUSSIAN_PROFILE, resolve_profiles
from languageprop.core.search_batch import (
    PreparedDictionary,
    candidate_indices,
    prepared_ro_filter,
    search_toponym,
)
from languageprop.core.search_core import fast_filter, multimetric_analysis, ro_filter
from languageprop.core.statistics_core import StatisticsAccumulator

RUSSIAN_ALPHABET = [chr(code) for code in range(0x430, 0x450)]


def _corpus(seed: int, size: int, alphabet=None) -> list[str]:
    alphabet = alphabet or RUSSIAN_ALPHABET
    generator = random.Random(seed)
    return ["".join(generator.choice(alphabet) for _ in range(generator.randint(3, 10))) for _ in range(size)]


def _reference(
    toponym: str,
    dictionary: list[str],
    *,
    transform_type: int = TransformModel.RAW,
    profile=None,
    ro_threshold: float = 0.7,
    min_word_length: int = 3,
    max_candidates: int = 10_000_000,
    top_n: int = 50,
    use_rating_filter: bool = False,
    rating_threshold: float = 2.0,
):
    layer1 = fast_filter(toponym, dictionary, min_word_length)
    layer2 = ro_filter(
        toponym,
        layer1,
        ro_threshold=ro_threshold,
        max_candidates=max_candidates,
        transform_type=transform_type,
        profile=profile,
    )
    return multimetric_analysis(
        toponym,
        layer2,
        top_n=top_n,
        transform_type=transform_type,
        use_rating_filter=use_rating_filter,
        rating_threshold=rating_threshold,
        profile=profile,
    )


def test_prepared_dictionary_preserves_words_and_order():
    words = ["Молоко", "молоко", "город", ""]

    prepared = PreparedDictionary.build(words, TransformModel.RAW)

    assert prepared.words == words
    assert prepared.raw_lower == ["молоко", "молоко", "город", ""]
    assert len(prepared) == 4


@pytest.mark.parametrize(
    "transform_type",
    [
        TransformModel.RAW,
        TransformModel.VOWELS_TO_H,
        TransformModel.CONSONANTS_ONLY,
        TransformModel.FIRST_TWO_CONSONANTS,
    ],
)
def test_layer1_candidates_match_fast_filter(transform_type):
    dictionary = _corpus(11, 400)
    prepared = PreparedDictionary.build(dictionary, transform_type)

    for toponym in _corpus(12, 15):
        expected = fast_filter(toponym, dictionary, min_word_length=3)
        indices = candidate_indices(toponym, prepared, min_word_length=3)
        assert [prepared.words[int(index)] for index in indices] == expected


@pytest.mark.parametrize(
    "transform_type",
    [
        TransformModel.RAW,
        TransformModel.VOWELS_TO_H,
        TransformModel.CONSONANTS_ONLY,
    ],
)
@pytest.mark.parametrize("ro_threshold", [0.0, 0.5, 0.7, 0.9, 1.0])
def test_layer2_matches_ro_filter(transform_type, ro_threshold):
    dictionary = _corpus(21, 400)
    prepared = PreparedDictionary.build(dictionary, transform_type)

    for toponym in _corpus(22, 10):
        layer1 = fast_filter(toponym, dictionary, min_word_length=3)
        expected = ro_filter(
            toponym,
            layer1,
            ro_threshold=ro_threshold,
            transform_type=transform_type,
        )
        indices = candidate_indices(toponym, prepared, min_word_length=3)
        actual = prepared_ro_filter(
            toponym,
            prepared,
            indices,
            ro_threshold=ro_threshold,
            transform_type=transform_type,
        )
        assert actual == expected


def test_layer2_matches_ro_filter_with_truncation():
    dictionary = _corpus(31, 500)
    prepared = PreparedDictionary.build(dictionary, TransformModel.VOWELS_TO_H)
    toponym = _corpus(32, 1)[0]

    layer1 = fast_filter(toponym, dictionary, min_word_length=3)
    for max_candidates in (1, 5, 17):
        expected = ro_filter(
            toponym,
            layer1,
            ro_threshold=0.0,
            max_candidates=max_candidates,
            transform_type=TransformModel.VOWELS_TO_H,
        )
        indices = candidate_indices(toponym, prepared, min_word_length=3)
        actual = prepared_ro_filter(
            toponym,
            prepared,
            indices,
            ro_threshold=0.0,
            max_candidates=max_candidates,
            transform_type=TransformModel.VOWELS_TO_H,
        )
        assert actual == expected


def test_layer2_keeps_dictionary_order_for_equal_scores():
    dictionary = ["абвг", "бвгд", "вгде"]
    prepared = PreparedDictionary.build(dictionary, TransformModel.RAW)
    toponym = "абвг"

    expected = ro_filter(toponym, dictionary, ro_threshold=0.0, transform_type=TransformModel.RAW)
    indices = candidate_indices(toponym, prepared)
    actual = prepared_ro_filter(toponym, prepared, indices, ro_threshold=0.0)

    assert [item["word"] for item in actual] == [item["word"] for item in expected]
    assert [item["ro"] for item in actual] == [item["ro"] for item in expected]
    assert actual == expected


@pytest.mark.parametrize(
    "transform_type",
    [
        TransformModel.RAW,
        TransformModel.VOWELS_TO_H,
        TransformModel.CONSONANTS_ONLY,
        TransformModel.FIRST_TWO_CONSONANTS,
    ],
)
@pytest.mark.parametrize("ro_threshold", [0.0, 0.7])
def test_full_pipeline_matches_reference(transform_type, ro_threshold):
    dictionary = _corpus(41, 300)
    prepared = PreparedDictionary.build(dictionary, transform_type)

    for toponym in _corpus(42, 8):
        expected = _reference(
            toponym,
            dictionary,
            transform_type=transform_type,
            ro_threshold=ro_threshold,
        )
        actual = search_toponym(
            toponym,
            prepared,
            ro_threshold=ro_threshold,
            transform_type=transform_type,
        )
        assert actual == expected


def test_full_pipeline_matches_reference_with_filters():
    dictionary = _corpus(51, 300)
    prepared = PreparedDictionary.build(dictionary, TransformModel.VOWELS_TO_H)

    for toponym in _corpus(52, 5):
        expected = _reference(
            toponym,
            dictionary,
            transform_type=TransformModel.VOWELS_TO_H,
            ro_threshold=0.4,
            top_n=5,
            use_rating_filter=True,
            rating_threshold=2.2,
        )
        actual = search_toponym(
            toponym,
            prepared,
            ro_threshold=0.4,
            transform_type=TransformModel.VOWELS_TO_H,
            top_n=5,
            use_rating_filter=True,
            rating_threshold=2.2,
        )
        assert actual == expected


def test_full_pipeline_matches_reference_with_profile():
    profile = resolve_profiles([RUSSIAN_PROFILE, BURYAT_PROFILE])
    dictionary = _corpus(61, 200)
    prepared = PreparedDictionary.build(dictionary, TransformModel.CONSONANTS_ONLY, profile)

    for toponym in _corpus(62, 5):
        expected = _reference(
            toponym,
            dictionary,
            transform_type=TransformModel.CONSONANTS_ONLY,
            profile=profile,
            ro_threshold=0.6,
        )
        actual = search_toponym(
            toponym,
            prepared,
            ro_threshold=0.6,
            transform_type=TransformModel.CONSONANTS_ONLY,
            profile=profile,
        )
        assert actual == expected


def test_pipeline_handles_empty_and_foreign_words():
    dictionary = ["", "a", "молоко", "Молоко", "moloko", "123", "ёж"]
    prepared = PreparedDictionary.build(dictionary, TransformModel.VOWELS_TO_H)

    for toponym in ("", "a", "молоко", "MOLOKO", "123"):
        expected = _reference(toponym, dictionary, transform_type=TransformModel.VOWELS_TO_H)
        actual = search_toponym(toponym, prepared, transform_type=TransformModel.VOWELS_TO_H)
        assert actual == expected


def test_statistics_accumulated_identically():
    dictionary = _corpus(71, 250)
    prepared = PreparedDictionary.build(dictionary, TransformModel.RAW)

    reference = StatisticsAccumulator()
    optimized = StatisticsAccumulator()
    for toponym in _corpus(72, 6):
        layer1 = fast_filter(toponym, dictionary, min_word_length=3)
        multimetric_analysis(
            toponym,
            ro_filter(toponym, layer1, ro_threshold=0.5, transform_type=TransformModel.RAW),
            transform_type=TransformModel.RAW,
            pair_observer=reference.add_pair,
        )
        search_toponym(
            toponym,
            prepared,
            ro_threshold=0.5,
            transform_type=TransformModel.RAW,
            pair_observer=optimized.add_pair,
        )

    assert optimized.total_pairs == reference.total_pairs
    assert optimized.summary_rows() == reference.summary_rows()
    assert optimized.rating_rows() == reference.rating_rows()
    assert optimized.levenshtein_rows() == reference.levenshtein_rows()
    assert optimized.root_rows() == reference.root_rows()
    assert optimized.per_toponym_rows() == reference.per_toponym_rows()


def test_cancellation_stops_the_pipeline():
    dictionary = _corpus(81, 200)
    prepared = PreparedDictionary.build(dictionary, TransformModel.RAW)

    class Cancelled:
        def __call__(self) -> bool:
            return True

    assert (
        search_toponym(
            _corpus(82, 1)[0],
            prepared,
            ro_threshold=0.0,
            should_cancel=Cancelled(),
        )
        == []
    )


def test_min_word_length_filters_dictionary():
    dictionary = ["аб", "абв", "абвг"]
    prepared = PreparedDictionary.build(dictionary, TransformModel.RAW)

    assert candidate_indices("аб", prepared, min_word_length=3).tolist() == [1, 2]
    assert candidate_indices("аб", prepared, min_word_length=1).tolist() == [0, 1, 2]
