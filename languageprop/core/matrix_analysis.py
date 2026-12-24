"""Построение матриц сходства, сортировка и извлечение словаря.

Чистый код на NumPy для интерфейса; без Qt и pandas, поэтому тестируется
без GUI.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from languageprop.core.dolgopolsky import RUSSIAN_ALPHABET, compute_similarity_metrics


@dataclass(frozen=True)
class D3Metrics:
    """Метрики модели D3 (сравнение первых двух согласных)."""

    s_metric: float
    matches: int
    total_pairs: int


@dataclass(frozen=True)
class SortedMatrices:
    """Перестановки строк и столбцов и полученные из них матрицы."""

    row_indices: np.ndarray
    sorted_indices: np.ndarray
    sorted_matrix: np.ndarray
    sorted_extra_matrix: np.ndarray


@dataclass(frozen=True)
class MatrixStatistics:
    """Сводная статистика, показываемая на панели результатов."""

    avg_value: float
    avg_row_stat: float
    avg_col_stat: float
    var_matrix: float
    var_row: float
    var_col: float
    avg_col_sorted: np.ndarray
    row_values: np.ndarray
    col_values: np.ndarray


def build_similarity_matrices(
    list_a: Sequence[str],
    list_b: Sequence[str],
    metric_type: int,
    alphabet: Sequence[str] = RUSSIAN_ALPHABET,
) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает ``(coeff_matrix, extra_matrix)`` для всех пар слов A/B.

    В дополнительной матрице — второе значение каждой метрики (длина наибольшей
    общей подстроки, исходное расстояние Левенштейна или ноль для векторных метрик).
    """

    coeff_matrix = np.zeros((len(list_a), len(list_b)), dtype=float)
    extra_matrix = np.zeros((len(list_a), len(list_b)), dtype=float)
    for i, word_a in enumerate(list_a):
        for j, word_b in enumerate(list_b):
            coef, extra_val = compute_similarity_metrics(word_a, word_b, metric_type, alphabet)
            coeff_matrix[i, j] = coef
            extra_matrix[i, j] = extra_val
    return coeff_matrix, extra_matrix


def sort_matrices(matrix: np.ndarray, extra_matrix: np.ndarray, higher_better: bool) -> SortedMatrices:
    """Сортирует строки по лучшему значению, а столбцы — внутри каждой строки.

    Метрики сходства сортируются по убыванию, расстояния — по возрастанию.
    """

    if higher_better:
        row_indices = np.argsort(-np.max(matrix, axis=1))
        sorted_matrix = matrix[row_indices]
        sorted_indices = np.argsort(-sorted_matrix, axis=1)
    else:
        row_indices = np.argsort(np.min(matrix, axis=1))
        sorted_matrix = matrix[row_indices]
        sorted_indices = np.argsort(sorted_matrix, axis=1)

    sorted_matrix = np.take_along_axis(sorted_matrix, sorted_indices, axis=1)
    sorted_extra_matrix = np.take_along_axis(extra_matrix[row_indices], sorted_indices, axis=1)
    return SortedMatrices(
        row_indices=row_indices,
        sorted_indices=sorted_indices,
        sorted_matrix=sorted_matrix,
        sorted_extra_matrix=sorted_extra_matrix,
    )


def compute_matrix_statistics(matrix: np.ndarray, sorted_matrix: np.ndarray, higher_better: bool) -> MatrixStatistics:
    """Считает средние, дисперсии и средние по столбцам отсортированной матрицы."""

    avg_value = np.mean(matrix)
    row_vals = np.max(matrix, axis=1) if higher_better else np.min(matrix, axis=1)
    col_vals = np.max(matrix, axis=0) if higher_better else np.min(matrix, axis=0)
    return MatrixStatistics(
        avg_value=float(avg_value),
        avg_row_stat=float(np.mean(row_vals)),
        avg_col_stat=float(np.mean(col_vals)),
        var_matrix=float(np.var(matrix)),
        var_row=float(np.var(row_vals)),
        var_col=float(np.var(col_vals)),
        avg_col_sorted=np.mean(sorted_matrix, axis=0),
        row_values=row_vals,
        col_values=col_vals,
    )


def build_dictionary(
    words_a: Sequence[str],
    words_b: Sequence[str],
    sorted_matrix: np.ndarray,
    row_indices: np.ndarray,
    sorted_indices: np.ndarray,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Возвращает ``top_n`` лучших совпадений из B для каждого слова A."""

    dictionary: list[dict[str, Any]] = []
    for i in range(sorted_matrix.shape[0]):
        n = min(top_n, sorted_matrix.shape[1])
        for j in range(n):
            dictionary.append(
                {
                    "Слово A": words_a[row_indices[i]],
                    "Слово B": words_b[sorted_indices[i, j]],
                    "Значение": sorted_matrix[i, j],
                }
            )
    return dictionary


def compute_d3_metrics(transformed_a: Sequence[str], transformed_b: Sequence[str]) -> D3Metrics:
    """Сравнивает два преобразованных списка слов позиционно по точным совпадениям."""

    matches = sum(1 for word_a in transformed_a for word_b in transformed_b if word_a == word_b)
    total_pairs = len(transformed_a) * len(transformed_b)
    return D3Metrics(
        s_metric=matches / total_pairs if total_pairs > 0 else 0.0,
        matches=matches,
        total_pairs=total_pairs,
    )


__all__ = [
    "D3Metrics",
    "MatrixStatistics",
    "SortedMatrices",
    "build_dictionary",
    "build_similarity_matrices",
    "compute_d3_metrics",
    "compute_matrix_statistics",
    "sort_matrices",
]
