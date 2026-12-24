import numpy as np
import pytest

from languageprop.core.dolgopolsky import compute_similarity_metrics
from languageprop.core.matrix_analysis import (
    build_dictionary,
    build_similarity_matrices,
    compute_d3_metrics,
    compute_matrix_statistics,
    sort_matrices,
)


def test_build_similarity_matrices_matches_metric_function():
    list_a = ["молоко", "город"]
    list_b = ["молоток", "берег"]

    coeff, extra = build_similarity_matrices(list_a, list_b, metric_type=0)

    for i, word_a in enumerate(list_a):
        for j, word_b in enumerate(list_b):
            expected_coeff, expected_extra = compute_similarity_metrics(word_a, word_b, 0)
            assert coeff[i, j] == pytest.approx(expected_coeff)
            assert extra[i, j] == pytest.approx(expected_extra)


def test_build_similarity_matrices_distance_metric():
    coeff, extra = build_similarity_matrices(["молоко"], ["молоток"], metric_type=2)

    assert coeff.shape == (1, 1)
    assert extra.shape == (1, 1)
    assert extra[0, 0] > 0


def test_sort_matrices_similarity_descending():
    matrix = np.array([[0.1, 0.2], [0.9, 0.8]], dtype=float)
    extra = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=float)

    result = sort_matrices(matrix, extra, higher_better=True)

    assert result.row_indices.tolist() == [1, 0]
    assert result.sorted_matrix.tolist() == [[0.9, 0.8], [0.2, 0.1]]
    assert result.sorted_indices.tolist() == [[0, 1], [1, 0]]
    assert result.sorted_extra_matrix.tolist() == [[30.0, 40.0], [20.0, 10.0]]


def test_sort_matrices_distance_ascending():
    matrix = np.array([[3.0, 1.0], [2.0, 5.0]], dtype=float)
    extra = np.zeros_like(matrix)

    result = sort_matrices(matrix, extra, higher_better=False)

    assert result.row_indices.tolist() == [0, 1]
    assert result.sorted_matrix.tolist() == [[1.0, 3.0], [2.0, 5.0]]
    assert result.sorted_indices.tolist() == [[1, 0], [0, 1]]


def test_compute_matrix_statistics():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    sorted_matrix = matrix.copy()

    stats = compute_matrix_statistics(matrix, sorted_matrix, higher_better=True)

    assert stats.avg_value == pytest.approx(2.5)
    assert stats.avg_row_stat == pytest.approx(3.0)
    assert stats.avg_col_stat == pytest.approx(3.5)
    assert stats.var_matrix == pytest.approx(1.25)
    assert stats.var_row == pytest.approx(1.0)
    assert stats.var_col == pytest.approx(0.25)
    assert stats.avg_col_sorted.tolist() == pytest.approx([2.0, 3.0])


def test_build_dictionary_uses_top_n_and_permutations():
    words_a = ["a1", "a2"]
    words_b = ["b1", "b2", "b3"]
    sorted_matrix = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    row_indices = np.array([1, 0])
    sorted_indices = np.array([[2, 1, 0], [0, 1, 2]])

    dictionary = build_dictionary(words_a, words_b, sorted_matrix, row_indices, sorted_indices, top_n=2)

    assert len(dictionary) == 4
    assert dictionary[0] == {"Слово A": "a2", "Слово B": "b3", "Значение": 0.9}
    assert dictionary[1] == {"Слово A": "a2", "Слово B": "b2", "Значение": 0.8}
    assert dictionary[2] == {"Слово A": "a1", "Слово B": "b1", "Значение": 0.6}


def test_compute_d3_metrics_counts_exact_matches():
    result = compute_d3_metrics(["МЛ", "ГР"], ["МЛ", "ТК"])

    assert result.matches == 1
    assert result.total_pairs == 4
    assert result.s_metric == pytest.approx(0.25)


def test_compute_d3_metrics_with_empty_lists():
    result = compute_d3_metrics([], ["МЛ"])

    assert result.matches == 0
    assert result.total_pairs == 0
    assert result.s_metric == 0.0
