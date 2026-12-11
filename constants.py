"""Shared domain constants for the linguist assistant."""

from enum import IntEnum, StrEnum


class TransformModel(IntEnum):
    """Dolgopolsky transformation models (UI indices 0-3)."""

    RAW = 0
    VOWELS_TO_H = 1
    CONSONANTS_ONLY = 2
    FIRST_TWO_CONSONANTS = 3


class Metric(IntEnum):
    """Metric indices accepted by :func:`dolgopolsky.compute_similarity_metrics`.

    ``RATCLIFF``, ``LCS`` and ``LEVENSHTEIN`` return similarity scores where a
    higher value is better. ``MANHATTAN``, ``EUCLIDEAN`` and ``COSINE`` return
    distances where a lower value is better.
    """

    RATCLIFF = 0
    LCS = 1
    LEVENSHTEIN = 2
    MANHATTAN = 3
    EUCLIDEAN = 4
    COSINE = 5


class NoiseType(StrEnum):
    """Distortion types used by the verification suite."""

    SUBSTITUTE = "substitute"
    DELETE = "delete"
    INSERT = "insert"
    TRANSPOSE = "transpose"
    VOWEL_DROP = "vowel_drop"
    MIXED = "mixed"
    PHONETIC_SUBS = "phonetic_subs"
    OCR_LIKE = "ocr_like"


SIMILARITY_METRICS = frozenset({Metric.RATCLIFF, Metric.LCS, Metric.LEVENSHTEIN})
NOISE_TYPES = tuple(NoiseType)


def is_similarity_metric(metric_type: int) -> bool:
    """Return True when a higher metric value means a better match."""

    return metric_type < Metric.MANHATTAN
