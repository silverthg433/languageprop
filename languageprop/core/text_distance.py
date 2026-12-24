"""Быстрые примитивы расстояний для поиска.

Бит-параллельные реализации ниже (алгоритм Майерса для Левенштейна и
бит-вектор в духе Крочмора для LCS) дают ровно те же целые числа, что и
эталонные функции динамического программирования в :mod:`languageprop.core.dolgopolsky`, но
выполняются за ``O(len(text))`` операций с большими целыми вместо
``O(len(a) * len(b))`` циклов Python. Они активно используются в третьем слое
поиска, где сравниваются миллионы пар коротких слов.

Обе функции приводят аргументы к нижнему регистру так же, как эталонные,
поэтому полностью их заменяют. Строки длиннее :data:`BIT_LIMIT` символов
передаются в эталонную реализацию, чтобы ограничить сдвиги больших целых.
"""

from __future__ import annotations

from languageprop.core.dolgopolsky import lcs_length, levenshtein_distance

#: Начиная с этой длины используется DP; реальные слова намного короче.
BIT_LIMIT = 512


def levenshtein_distance_fast(first: str, second: str) -> int:
    """Возвращает классическое расстояние Левенштейна (бит-вектор Майерса)."""

    first = (first or "").lower()
    second = (second or "").lower()
    if not first:
        return len(second)
    if not second:
        return len(first)

    if len(first) < len(second):
        first, second = second, first
    pattern_length = len(second)
    if pattern_length > BIT_LIMIT:
        return levenshtein_distance(first, second)

    matches: dict[str, int] = {}
    for index, char in enumerate(second):
        matches[char] = matches.get(char, 0) | (1 << index)

    full_mask = (1 << pattern_length) - 1
    positive = full_mask
    negative = 0
    score = pattern_length
    last_bit = 1 << (pattern_length - 1)

    for char in first:
        equal = matches.get(char, 0)
        combined = equal | negative
        high = (((equal & positive) + positive) ^ positive) | equal
        positive_shift = negative | (~(high | positive) & full_mask)
        negative_shift = positive & high
        if positive_shift & last_bit:
            score += 1
        elif negative_shift & last_bit:
            score -= 1
        positive_shift = ((positive_shift << 1) | 1) & full_mask
        negative_shift = (negative_shift << 1) & full_mask
        positive = negative_shift | (~(combined | positive_shift) & full_mask)
        negative = positive_shift & combined

    return score


def lcs_length_fast(first: str, second: str) -> int:
    """Возвращает длину наибольшей общей подпоследовательности (бит-вектор)."""

    first = (first or "").lower()
    second = (second or "").lower()
    if not first or not second:
        return 0
    if len(first) < len(second):
        first, second = second, first
    pattern_length = len(second)
    if pattern_length > BIT_LIMIT:
        return lcs_length(first, second)

    matches: dict[str, int] = {}
    for index, char in enumerate(second):
        matches[char] = matches.get(char, 0) | (1 << index)

    # Биты выше ``pattern_length`` накапливают длину LCS, поэтому результат —
    # popcount сдвинутого состояния.
    state = (1 << pattern_length) - 1
    for char in first:
        overlap = state & matches.get(char, 0)
        state = (state + overlap) | (state - overlap)

    return bin(state >> pattern_length).count("1")


__all__ = [
    "BIT_LIMIT",
    "lcs_length_fast",
    "levenshtein_distance_fast",
]
