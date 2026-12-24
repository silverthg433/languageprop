import pytest

from languageprop.constants import (
    NOISE_TYPES,
    SIMILARITY_METRICS,
    Metric,
    NoiseType,
    TransformModel,
    is_similarity_metric,
)


def test_transform_model_values_match_legacy_indices():
    assert [model.value for model in TransformModel] == [0, 1, 2, 3]
    assert TransformModel.RAW == 0
    assert TransformModel.VOWELS_TO_H == 1
    assert TransformModel.CONSONANTS_ONLY == 2
    assert TransformModel.FIRST_TWO_CONSONANTS == 3


def test_metric_values_match_legacy_indices():
    assert [metric.value for metric in Metric] == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("metric_type", [0, 1, 2])
def test_similarity_metrics_are_higher_is_better(metric_type):
    assert is_similarity_metric(metric_type)


@pytest.mark.parametrize("metric_type", [3, 4, 5, 99])
def test_distance_and_unknown_metrics_are_not_higher_is_better(metric_type):
    assert not is_similarity_metric(metric_type)


def test_similarity_metric_set():
    assert set(SIMILARITY_METRICS) == {Metric.RATCLIFF, Metric.LCS, Metric.LEVENSHTEIN}


def test_noise_types_match_legacy_strings():
    assert [noise.value for noise in NoiseType] == [
        "substitute",
        "delete",
        "insert",
        "transpose",
        "vowel_drop",
        "mixed",
        "phonetic_subs",
        "ocr_like",
    ]
    assert list(NOISE_TYPES) == list(NoiseType)


def test_noise_types_behave_like_strings():
    assert NoiseType.SUBSTITUTE == "substitute"
    assert f"{NoiseType.OCR_LIKE}_journal" == "ocr_like_journal"
