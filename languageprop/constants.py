"""Общие константы предметной области помощника лингвиста."""

from enum import IntEnum, StrEnum


class TransformModel(IntEnum):
    """Модели преобразования Долгопольского (индексы интерфейса 0–3)."""

    RAW = 0
    VOWELS_TO_H = 1
    CONSONANTS_ONLY = 2
    FIRST_TWO_CONSONANTS = 3


class Metric(IntEnum):
    """Индексы метрик, которые принимает :func:`languageprop.core.dolgopolsky.compute_similarity_metrics`.

    ``RATCLIFF``, ``LCS`` и ``LEVENSHTEIN`` возвращают сходство: чем больше
    значение, тем лучше. ``MANHATTAN``, ``EUCLIDEAN`` и ``COSINE`` возвращают
    расстояния: чем меньше значение, тем лучше.
    """

    RATCLIFF = 0
    LCS = 1
    LEVENSHTEIN = 2
    MANHATTAN = 3
    EUCLIDEAN = 4
    COSINE = 5


class NoiseType(StrEnum):
    """Типы искажений для набора верификации."""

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
    """Возвращает True, если большее значение метрики означает лучшее совпадение."""

    return metric_type < Metric.MANHATTAN
