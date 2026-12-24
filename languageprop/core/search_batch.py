"""Пакетный поиск с заранее подготовленным словарём (слои 1–2 на NumPy).

Поиск сравнивает каждый топоним со всем словарём, поэтому работа на пару
должна быть дешёвой: преобразование слова, нижний регистр и сбор множеств
символов раньше повторялись для каждого топонима. :class:`PreparedDictionary`
делает это один раз на пакет и хранит:

* исходные слова и их формы в нижнем регистре;
* преобразованные формы для текущей модели Долгопольского и профиля;
* матрицы частот символов и маски наличия букв для исходного и
  преобразованного алфавитов.

После этого слои 1–2 — несколько операций NumPy на топоним:

* слой 1 оставляет слова достаточной длины, имеющие хотя бы одну общую букву
  с топонимом в исходном виде;
* слой 2 считает сходство Ратклиффа как
  ``2 * sum(min(word_count, toponym_count)) / (len_word + len_toponym)``.

Оба правила математически совпадают с :func:`languageprop.core.search_core.fast_filter` и
:func:`languageprop.core.search_core.ro_filter`: счётчики целые, деление то же, поэтому оценки
совпадают бит в бит, а при равенстве сохраняется порядок словаря. Третий слой
без изменений берётся из :mod:`languageprop.core.search_core`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from languageprop.constants import TransformModel
from languageprop.core.profiles import PhonemeProfile, ResolvedProfile
from languageprop.core.search_core import (
    PairObserver,
    SearchResult,
    multimetric_analysis,
    transform_for_search,
)

#: Стандартное ограничение слоя 2; как в :func:`languageprop.core.search_core.ro_filter`.
DEFAULT_MAX_CANDIDATES = 10_000_000


def _alphabet(strings: Sequence[str]) -> tuple[str, ...]:
    characters: set[str] = set()
    for text in strings:
        characters.update(text)
    return tuple(sorted(characters))


def _count_matrix(strings: Sequence[str], index: dict[str, int]) -> np.ndarray:
    matrix = np.zeros((len(strings), len(index)), dtype=np.int32)
    for row, text in enumerate(strings):
        for char in text:
            column = index.get(char)
            if column is not None:
                matrix[row, column] += 1
    return matrix


def _count_vector(text: str, index: dict[str, int], size: int) -> np.ndarray:
    vector = np.zeros(size, dtype=np.int32)
    for char in text:
        column = index.get(char)
        if column is not None:
            vector[column] += 1
    return vector


@dataclass
class PreparedDictionary:
    """Данные словаря, переиспользуемые для всех топонимов одного пакета."""

    words: list[str]
    raw_lower: list[str]
    raw_lengths: np.ndarray
    raw_presence: np.ndarray
    raw_counts: np.ndarray
    raw_alphabet: tuple[str, ...]
    raw_index: dict[str, int]
    transformed: list[str]
    trans_lengths: np.ndarray
    trans_counts: np.ndarray
    trans_alphabet: tuple[str, ...]
    trans_index: dict[str, int]

    def __len__(self) -> int:
        return len(self.words)

    @classmethod
    def build(
        cls,
        words: Sequence[str],
        transform_type: int = TransformModel.RAW,
        profile: ResolvedProfile | PhonemeProfile | None = None,
    ) -> PreparedDictionary:
        """Преобразует, приводит к нижнему регистру и считает словарь один раз."""

        word_list = list(words)
        raw_lower = [word.lower() for word in word_list]
        transformed = [transform_for_search(word, transform_type, profile) for word in word_list]

        raw_alphabet = _alphabet(raw_lower)
        raw_index = {char: column for column, char in enumerate(raw_alphabet)}
        trans_alphabet = _alphabet(transformed)
        trans_index = {char: column for column, char in enumerate(trans_alphabet)}

        raw_counts = _count_matrix(raw_lower, raw_index)
        trans_counts = _count_matrix(transformed, trans_index)

        return cls(
            words=word_list,
            raw_lower=raw_lower,
            raw_lengths=np.array([len(word) for word in raw_lower], dtype=np.int64),
            raw_presence=raw_counts > 0,
            raw_counts=raw_counts,
            raw_alphabet=raw_alphabet,
            raw_index=raw_index,
            transformed=transformed,
            trans_lengths=np.array([len(word) for word in transformed], dtype=np.int64),
            trans_counts=trans_counts,
            trans_alphabet=trans_alphabet,
            trans_index=trans_index,
        )


def _presence_columns(text: str, index: dict[str, int]) -> list[int]:
    return sorted({index[char] for char in text if char in index})


def candidate_indices(
    toponym: str,
    prepared: PreparedDictionary,
    min_word_length: int = 3,
) -> np.ndarray:
    """Возвращает индексы кандидатов слоя 1 в порядке словаря."""

    columns = _presence_columns((toponym or "").lower(), prepared.raw_index)
    if not columns:
        return np.empty(0, dtype=np.int64)

    long_enough = prepared.raw_lengths >= min_word_length
    shares_letter = prepared.raw_presence[:, columns].any(axis=1)
    return np.flatnonzero(long_enough & shares_letter)


def prepared_ro_filter(
    toponym: str,
    prepared: PreparedDictionary,
    indices: np.ndarray,
    ro_threshold: float = 0.7,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    transform_type: int = TransformModel.RAW,
    profile: ResolvedProfile | PhonemeProfile | None = None,
) -> list[SearchResult]:
    """Векторизованный слой 2 с тем же результатом, что :func:`languageprop.core.search_core.ro_filter`."""

    if indices.size == 0:
        return []

    toponym_transformed = transform_for_search(toponym, transform_type, profile)
    top_counts = _count_vector(toponym_transformed, prepared.trans_index, len(prepared.trans_alphabet))

    # Столбцы, которых нет в топониме, всегда дают ``min(0, c) == 0``, поэтому
    # достаточно пересечь только значимые.
    columns = _presence_columns(toponym_transformed, prepared.trans_index)
    common = np.minimum(prepared.trans_counts[np.ix_(indices, columns)], top_counts[columns]).sum(axis=1)
    denominators = prepared.trans_lengths[indices] + len(toponym_transformed)
    scores = np.zeros(len(indices), dtype=np.float64)
    np.divide(2.0 * common, denominators, out=scores, where=denominators > 0)

    keep = scores >= ro_threshold
    if not keep.any():
        return []

    kept_indices = indices[keep]
    kept_scores = scores[keep]
    order = np.argsort(-kept_scores, kind="stable")[:max_candidates]

    return [
        {
            "word": prepared.words[int(kept_indices[position])],
            "ro": float(kept_scores[position]),
            "transformed": prepared.transformed[int(kept_indices[position])],
        }
        for position in order
    ]


def search_toponym(
    toponym: str,
    prepared: PreparedDictionary,
    *,
    ro_threshold: float = 0.7,
    min_word_length: int = 3,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    transform_type: int = TransformModel.RAW,
    profile: ResolvedProfile | PhonemeProfile | None = None,
    top_n: int = 50,
    use_rating_filter: bool = False,
    rating_threshold: float = 2.0,
    progress_callback: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    pair_observer: PairObserver | None = None,
) -> list[SearchResult]:
    """Запускает слои 1–3 для одного топонима по подготовленному словарю."""

    indices = candidate_indices(toponym, prepared, min_word_length)
    candidates = prepared_ro_filter(
        toponym,
        prepared,
        indices,
        ro_threshold=ro_threshold,
        max_candidates=max_candidates,
        transform_type=transform_type,
        profile=profile,
    )
    if not candidates:
        return []

    return multimetric_analysis(
        toponym,
        candidates,
        top_n=top_n,
        transform_type=transform_type,
        use_rating_filter=use_rating_filter,
        rating_threshold=rating_threshold,
        progress_callback=progress_callback,
        should_cancel=should_cancel,
        profile=profile,
        pair_observer=pair_observer,
    )


__all__: list[str] = [
    "DEFAULT_MAX_CANDIDATES",
    "PreparedDictionary",
    "candidate_indices",
    "prepared_ro_filter",
    "search_toponym",
]
