"""Загрузка списков слов и экспорт в Excel/Word.

Здесь нет Qt, поэтому модуль можно тестировать без GUI: интерфейс только
выбирает пути к файлам и показывает прогресс.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from languageprop.core.dolgopolsky import RUSSIAN_ALPHABET, compute_similarity_metrics
from languageprop.core.matrix_analysis import MatrixStatistics
from languageprop.core.statistics_core import StatisticsAccumulator

try:
    from docx import Document
except Exception:
    Document = None  # type: ignore[assignment]

TransformFn = Callable[[str, int], str]


def read_word_list_file(file_path: str) -> list[str]:
    """Читает первый столбец списка слов из ``.xlsx`` или CSV/TXT.

    CSV сначала декодируется как UTF-8, при ошибке используется cp1251.
    """

    if file_path.lower().endswith(".xlsx"):
        df = pd.read_excel(file_path, header=None)
        return df[0].dropna().tolist()
    try:
        df = pd.read_csv(file_path, header=None, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, header=None, encoding="cp1251")
    return df[0].dropna().tolist()


def read_token_table(file_path: str) -> pd.DataFrame:
    """Читает таблицу или список токенов через пробелы/запятые.

    Текстовые файлы разбиваются по пробелам, запятым, табуляции и точкам с запятой —
    как в прежней версии пакетного поиска.
    """

    lower = file_path.lower()
    if lower.endswith(".xlsx"):
        return pd.read_excel(file_path, header=None)
    if lower.endswith(".csv"):
        try:
            return pd.read_csv(file_path, header=None, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(file_path, header=None, encoding="cp1251")
    with open(file_path, encoding="utf-8") as handle:
        lines = handle.readlines()
    tokens: list[str] = []
    for line in lines:
        tokens.extend(token for token in re.split(r"[\s,\t;]+", line.strip()) if token)
    return pd.DataFrame(tokens)


def read_dictionary_file(file_path: str, with_translations: bool = False) -> tuple[list[str], dict[str, str]]:
    """Читает слова словаря и необязательные переводы из второго столбца.

    Повторы слов удаляются без учёта регистра: сохраняется первое написание,
    а переводы привязаны к слову в нижнем регистре.
    """

    df = read_token_table(file_path)
    words: list[str] = []
    translations: dict[str, str] = {}
    seen: set[str] = set()

    for _, row in df.iterrows():
        word = str(row[0]).strip() if pd.notna(row[0]) else ""
        if not word:
            continue
        key = word.lower()
        if key in seen:
            continue
        seen.add(key)
        words.append(word)
        translation = ""
        if with_translations and len(row) > 1 and pd.notna(row[1]):
            translation = str(row[1]).strip()
        translations[key] = translation

    return words, translations


def read_toponym_list_file(file_path: str) -> list[str]:
    """Читает топонимы, схлопывает внутренние пробелы и убирает пустые строки и повторы."""

    df = read_token_table(file_path)
    toponyms: list[str] = []
    seen: set[str] = set()

    for value in df[0].dropna().astype(str).tolist():
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        toponyms.append(cleaned)

    return toponyms


def build_matrix_dataframe(
    matrix: np.ndarray,
    index_labels: Sequence[str],
    column_labels: Sequence[str],
) -> pd.DataFrame:
    """Форматирует числовую матрицу как таблицу строк с шестью знаками после запятой."""

    matrix_data = [[f"{matrix[i, j]:.6f}" for j in range(matrix.shape[1])] for i in range(matrix.shape[0])]
    return pd.DataFrame(matrix_data, index=index_labels, columns=column_labels)


def build_dictionary_dataframe(
    words_a: Sequence[str],
    words_b: Sequence[str],
    sorted_matrix: np.ndarray,
    row_indices: np.ndarray,
    sorted_indices: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Строит плоскую таблицу словаря top-N для экспорта в Excel."""

    rows = []
    for i in range(sorted_matrix.shape[0]):
        row = [words_a[row_indices[i]]]
        num_entries = min(top_n, sorted_matrix.shape[1])
        for j in range(num_entries):
            match_word = words_b[sorted_indices[i, j]]
            value = sorted_matrix[i, j]
            row.extend([match_word, f"{value:.2f}"])
        rows.append(row)

    columns = ["Основное слово"]
    for j in range(1, top_n + 1):
        columns.extend([f"Слово{j}", f"Значение{j}"])
    return pd.DataFrame(rows, columns=columns)


def build_d3_dataframe(d3_metrics: Mapping[str, Any]) -> pd.DataFrame:
    """Форматирует метрики D3 (``S``, ``M``, ``N``) в таблицу из одной строки."""

    return pd.DataFrame(
        {
            "Метрика S": [d3_metrics["S"]],
            "Совпадающие пары (M)": [d3_metrics["M"]],
            "Общее количество пар (N)": [d3_metrics["N"]],
        }
    )


def build_complex_dictionary_dataframe(
    words_a: Sequence[str],
    words_b: Sequence[str],
    transform_fn: TransformFn,
    transform_type: int,
    primary_metric: int,
    alphabet: Sequence[str] = RUSSIAN_ALPHABET,
    top_n: int = 10,
) -> pd.DataFrame:
    """Считает многометрический словарь top-N для каждого слова списка A."""

    transformed_b_list = [(word_b, transform_fn(word_b, transform_type)) for word_b in words_b]

    complex_rows: list[dict[str, Any]] = []
    for word_a in words_a:
        transformed_a = transform_fn(word_a, transform_type)
        candidates = []
        for word_b, transformed_b in transformed_b_list:
            ro_coef, _ = compute_similarity_metrics(transformed_a, transformed_b, 0, alphabet)
            lcs_coef, _ = compute_similarity_metrics(transformed_a, transformed_b, 1, alphabet)
            _, lev_dist = compute_similarity_metrics(transformed_a, transformed_b, 2, alphabet)
            man_dist, _ = compute_similarity_metrics(word_a, word_b, 3, alphabet)
            euc_dist, _ = compute_similarity_metrics(word_a, word_b, 4, alphabet)
            cos_dist, _ = compute_similarity_metrics(word_a, word_b, 5, alphabet)

            metric_map = {
                0: ro_coef,
                1: lcs_coef,
                2: lev_dist,
                3: man_dist,
                4: euc_dist,
                5: cos_dist,
            }
            primary_val = metric_map.get(primary_metric, 0.0)
            candidates.append((word_b, ro_coef, lcs_coef, lev_dist, man_dist, euc_dist, cos_dist, primary_val))

        reverse_sort = primary_metric < 2
        candidates_sorted = sorted(candidates, key=lambda x: x[7], reverse=reverse_sort)
        for cand in candidates_sorted[:top_n]:
            complex_rows.append(
                {
                    "Слово A": word_a,
                    "Слово B": cand[0],
                    "RO": cand[1],
                    "LCS": cand[2],
                    "LEV": cand[3],
                    "MAN": cand[4],
                    "EUC": cand[5],
                    "COS": cand[6],
                }
            )

    columns = ["Слово A", "Слово B", "RO", "LCS", "LEV", "MAN", "EUC", "COS"]
    return pd.DataFrame(complex_rows, columns=columns)


def write_matrix_excel(
    file_path: str,
    matrix: np.ndarray,
    index_labels: Sequence[str],
    column_labels: Sequence[str],
    sheet_name: str,
) -> str:
    """Записывает матрицу в лист ``.xlsx``."""

    build_matrix_dataframe(matrix, index_labels, column_labels).to_excel(file_path, sheet_name=sheet_name)
    return file_path


def write_dictionary_excel(
    file_path: str,
    words_a: Sequence[str],
    words_b: Sequence[str],
    sorted_matrix: np.ndarray,
    row_indices: np.ndarray,
    sorted_indices: np.ndarray,
    top_n: int = 10,
) -> str:
    """Записывает словарь top-N в лист ``.xlsx``."""

    build_dictionary_dataframe(words_a, words_b, sorted_matrix, row_indices, sorted_indices, top_n).to_excel(
        file_path, sheet_name="Словарь", index=False
    )
    return file_path


def write_d3_excel(file_path: str, d3_metrics: Mapping[str, Any]) -> str:
    """Записывает метрики D3 в файл ``.xlsx``."""

    build_d3_dataframe(d3_metrics).to_excel(file_path, index=False)
    return file_path


def write_complex_dictionary_excel(
    file_path: str,
    words_a: Sequence[str],
    words_b: Sequence[str],
    transform_fn: TransformFn,
    transform_type: int,
    primary_metric: int,
    model_name: str,
    metric_name: str,
    alphabet: Sequence[str] = RUSSIAN_ALPHABET,
    top_n: int = 10,
    profile_name: str = "",
) -> str:
    """Записывает многометрический словарь и лист параметров."""

    df = build_complex_dictionary_dataframe(
        words_a,
        words_b,
        transform_fn,
        transform_type,
        primary_metric,
        alphabet,
        top_n,
    )
    param_names = ["Модель Долгопольского", "Метрика сравнения"]
    param_values: list[Any] = [model_name, metric_name]
    if profile_name:
        param_names.append("Профили классов")
        param_values.append(profile_name)

    with pd.ExcelWriter(file_path) as writer:
        df.to_excel(writer, sheet_name="Комплексный словарь", index=False)
        params = pd.DataFrame({"Параметр": param_names, "Значение": param_values})
        params.to_excel(writer, sheet_name="Параметры", index=False)
    return file_path


def _require_docx() -> None:
    if Document is None:
        raise RuntimeError("python-docx not installed (pip install python-docx)")


def export_d3_report_to_word(file_path: str, d3_metrics: Mapping[str, Any]) -> str:
    """Записывает краткий отчёт D3 в Word."""

    _require_docx()
    doc = Document()
    doc.add_heading("Результаты D₃", level=1)
    doc.add_paragraph(f"Метрика S: {d3_metrics['S']:.4f}")
    doc.add_paragraph(f"Совпадающие пары (M): {d3_metrics['M']}")
    doc.add_paragraph(f"Общее количество пар (N): {d3_metrics['N']}")
    doc.save(file_path)
    return file_path


def export_matrix_report_to_word(
    file_path: str,
    metric_name: str,
    matrix: np.ndarray,
    stats: MatrixStatistics,
    model_name: str = "",
    profile_name: str = "",
) -> str:
    """Записывает полный отчёт статистики матрицы в Word."""

    _require_docx()
    doc = Document()
    doc.add_heading("Статистика сравнения слов", level=1)
    if model_name:
        doc.add_paragraph(f"Модель преобразования: {model_name}")
    if profile_name:
        doc.add_paragraph(f"Профили классов: {profile_name}")
    doc.add_paragraph(f"Выбранная метрика: {metric_name}")

    doc.add_heading("Основная статистика", level=1)
    stats_table = doc.add_table(rows=1, cols=2)
    stats_table.style = "Table Grid"
    hdr_cells = stats_table.rows[0].cells
    hdr_cells[0].text = "Параметр"
    hdr_cells[1].text = "Значение"

    for param, value in [
        ("Среднее по всему полю", f"{stats.avg_value:.6f}"),
        ("Среднее по строкам", f"{stats.avg_row_stat:.6f}"),
        ("Среднее по столбцам", f"{stats.avg_col_stat:.6f}"),
        ("Дисперсия матрицы", f"{stats.var_matrix:.6f}"),
        ("Дисперсия по строкам", f"{stats.var_row:.6f}"),
        ("Дисперсия по столбцам", f"{stats.var_col:.6f}"),
    ]:
        row_cells = stats_table.add_row().cells
        row_cells[0].text = param
        row_cells[1].text = value

    doc.add_heading("Значения по строкам", level=2)
    row_table = doc.add_table(rows=1, cols=2)
    row_table.style = "Table Grid"
    hdr_cells = row_table.rows[0].cells
    hdr_cells[0].text = "Строка"
    hdr_cells[1].text = "Значение"
    for i, val in enumerate(stats.row_values):
        row_cells = row_table.add_row().cells
        row_cells[0].text = str(i + 1)
        row_cells[1].text = f"{val:.2f}"

    doc.add_heading("Значения по столбцам", level=2)
    col_table = doc.add_table(rows=1, cols=2)
    col_table.style = "Table Grid"
    hdr_cells = col_table.rows[0].cells
    hdr_cells[0].text = "Столбец"
    hdr_cells[1].text = "Значение"
    for i, val in enumerate(stats.col_values):
        row_cells = col_table.add_row().cells
        row_cells[0].text = str(i + 1)
        row_cells[1].text = f"{val:.2f}"

    doc.add_heading("Средние по столбцам (отсортированная матрица)", level=2)
    avg_cols_table = doc.add_table(rows=1, cols=2)
    avg_cols_table.style = "Table Grid"
    hdr_cells = avg_cols_table.rows[0].cells
    hdr_cells[0].text = "Столбец"
    hdr_cells[1].text = "Среднее значение"
    for i, val in enumerate(stats.avg_col_sorted):
        row_cells = avg_cols_table.add_row().cells
        row_cells[0].text = str(i + 1)
        row_cells[1].text = f"{val:.2f}"

    doc.save(file_path)
    return file_path


def build_statistics_dataframes(statistics: StatisticsAccumulator) -> dict[str, pd.DataFrame]:
    """Возвращает листы количественной статистики в виде словаря «имя → DataFrame»."""

    return {
        "Статистика P": pd.DataFrame(statistics.rating_rows()),
        "Статистика Lev": pd.DataFrame(statistics.levenshtein_rows()),
        "Корни": pd.DataFrame(statistics.root_rows()),
        "Статистика по топонимам": pd.DataFrame(statistics.per_toponym_rows()),
    }


__all__ = [
    "TransformFn",
    "build_complex_dictionary_dataframe",
    "build_d3_dataframe",
    "build_dictionary_dataframe",
    "build_matrix_dataframe",
    "build_statistics_dataframes",
    "export_d3_report_to_word",
    "export_matrix_report_to_word",
    "read_word_list_file",
    "write_complex_dictionary_excel",
    "write_d3_excel",
    "write_dictionary_excel",
    "write_matrix_excel",
]
