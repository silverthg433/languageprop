import pytest

from languageprop.constants import TransformModel
from languageprop.core.dolgopolsky import levenshtein_distance, ratcliff_similarity
from languageprop.core.dolgopolsky import transform as dolgopolsky_transform
from languageprop.core.search_core import (
    compute_lcs2,
    compute_lev,
    exclude_similar_candidates,
    fast_filter,
    levenshtein_similarity,
    multimetric_analysis,
    ro_filter,
    transform_for_search,
    words_similar,
)


def test_transform_for_search_raw_lowercases():
    assert transform_for_search("Молоко", TransformModel.RAW) == "молоко"


def test_transform_for_search_uses_dolgopolsky_model():
    expected = dolgopolsky_transform("Молоко", TransformModel.CONSONANTS_ONLY).lower()

    assert transform_for_search("Молоко", TransformModel.CONSONANTS_ONLY) == expected


def test_fast_filter_requires_shared_letter_and_min_length():
    result = fast_filter(
        "молоко",
        ["молоток", "город", "слон", "удав", "мал"],
        min_word_length=3,
    )

    assert result == ["молоток", "город", "слон", "мал"]


def test_fast_filter_respects_min_length():
    assert fast_filter("молоко", ["мал", "молоток"], min_word_length=5) == ["молоток"]


def test_ro_filter_sorts_descending_and_sets_transform():
    result = ro_filter(
        "молоко",
        ["город", "молоток", "молоко"],
        ro_threshold=0.0,
        transform_type=TransformModel.RAW,
    )

    assert [item["word"] for item in result] == ["молоко", "молоток", "город"]
    assert result[0]["ro"] == pytest.approx(1.0)
    assert result[0]["transformed"] == "молоко"
    assert result[0]["ro"] >= result[1]["ro"] >= result[2]["ro"]


def test_ro_filter_threshold_and_limit():
    thresholded = ro_filter("молоко", ["молоток", "город"], ro_threshold=0.99)
    assert thresholded == []

    limited = ro_filter("молоко", ["молоко", "молоток"], ro_threshold=0.0, max_candidates=1)
    assert len(limited) == 1
    assert limited[0]["word"] == "молоко"


def test_compute_lcs2_and_lev():
    assert compute_lcs2("абв", "абг") == pytest.approx(4 / 6)
    assert compute_lev("абв", "абг") == pytest.approx(2 / 3)
    assert compute_lcs2("", "") == 0.0
    assert compute_lev("", "") == 1.0


def test_words_similar_identical_and_substring():
    assert words_similar("молоко", "молоко", 0.9)
    assert not words_similar("молоко", "молокоочко", 0.9)
    assert words_similar("молоко", "молоко", 0.99)


def test_words_similar_uses_ratcliff_for_unrelated_words():
    threshold = 0.9
    assert words_similar("молоко", "молоток", threshold) == (ratcliff_similarity("молоко", "молоток") > threshold)


def _scored(word, ro, transformed=None):
    return {"word": word, "ro": ro, "transformed": transformed or word.lower()}


def test_multimetric_analysis_rates_and_orders():
    toponym = "молоко"
    candidates = [_scored("молоток", 0.9), _scored("город", 0.1)]

    results = multimetric_analysis(toponym, candidates, top_n=10)

    assert [item["word"] for item in results] == ["молоток", "город"]
    first = results[0]
    assert first["rating"] == pytest.approx(first["ro"] + first["lcs2"] + first["lev"])
    assert first["length_ratio"] == pytest.approx(6 / 7)
    assert first["common_chars"] == 6
    assert "transformed" in first


def test_multimetric_analysis_top_n_and_rating_filter():
    candidates = [_scored("молоток", 0.9), _scored("молоко", 0.95)]

    assert len(multimetric_analysis("молоко", candidates, top_n=1)) == 1
    assert multimetric_analysis("молоко", candidates, use_rating_filter=True, rating_threshold=99.0) == []


def test_multimetric_analysis_progress_and_cancel():
    calls = []
    candidates = [_scored("молоко", 0.5) for _ in range(250)]

    multimetric_analysis(
        "молоко",
        candidates,
        top_n=250,
        progress_callback=lambda done, total: calls.append((done, total)),
    )

    assert calls == [(0, 250), (100, 250), (200, 250)]

    cancelled = multimetric_analysis("молоко", candidates, should_cancel=lambda: True)
    assert cancelled == []


def test_multimetric_analysis_observes_pairs_before_filters_and_top_n():
    seen = []
    candidates = [_scored("молоток", 0.9), _scored("молоко", 0.95), _scored("город", 0.1)]

    results = multimetric_analysis(
        "молоко",
        candidates,
        top_n=1,
        use_rating_filter=True,
        rating_threshold=2.0,
        pair_observer=lambda *pair: seen.append(pair),
    )

    assert len(results) == 1
    assert [pair[1] for pair in seen] == ["молоток", "молоко", "город"]
    assert seen[0][0] == "молоко"
    assert seen[0][2] == "молоко"
    assert seen[0][4] == pytest.approx(compute_lev("молоко", "молоток") + compute_lcs2("молоко", "молоток") + 0.9)
    assert seen[0][5] == levenshtein_distance("молоко", "молоток")


def test_levenshtein_similarity_returns_distance_once():
    assert levenshtein_similarity("молоко", "молоток") == pytest.approx((1 - 2 / 7, 2))
    assert levenshtein_similarity("", "") == (1.0, 0)
    assert levenshtein_similarity("СЛОВО", "солво") == pytest.approx((1 - 2 / 5, 2))


def test_exclude_similar_candidates_drops_near_duplicates():
    candidates = [
        _scored("молоко", 0.9, "молоко"),
        _scored("МОЛОКО", 0.8, "молоко"),
        _scored("город", 0.5, "город"),
    ]

    result = exclude_similar_candidates(candidates)

    assert [item["transformed"] for item in result] == ["молоко", "город"]
