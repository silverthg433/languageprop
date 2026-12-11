import numpy as np
import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook

from io_utils import (
    build_complex_dictionary_dataframe,
    build_d3_dataframe,
    build_dictionary_dataframe,
    build_matrix_dataframe,
    export_d3_report_to_word,
    export_matrix_report_to_word,
    read_word_list_file,
    write_complex_dictionary_excel,
    write_d3_excel,
    write_dictionary_excel,
    write_matrix_excel,
)
from matrix_analysis import compute_matrix_statistics


def _write_csv(path, text, encoding):
    path.write_bytes(text.encode(encoding))
    return str(path)


def test_read_word_list_xlsx_uses_first_column_only(tmp_path):
    path = tmp_path / "words.xlsx"
    pd.DataFrame({0: ["молоко", None, "город"], 1: ["x", "y", "z"]}).to_excel(
        path, index=False, header=False
    )

    assert read_word_list_file(str(path)) == ["молоко", "город"]


def test_read_word_list_csv_utf8(tmp_path):
    path = _write_csv(tmp_path / "words.csv", "молоко\nгород\n", "utf-8")

    assert read_word_list_file(path) == ["молоко", "город"]


def test_read_word_list_csv_falls_back_to_cp1251(tmp_path):
    path = _write_csv(tmp_path / "words.csv", "молоко\nгород\n", "cp1251")

    assert read_word_list_file(path) == ["молоко", "город"]


def test_build_matrix_dataframe_formats_values():
    matrix = np.array([[0.1, 0.25], [1.0, 12.3456789]])

    df = build_matrix_dataframe(matrix, ["a", "b"], ["x", "y"])

    assert df.index.tolist() == ["a", "b"]
    assert df.columns.tolist() == ["x", "y"]
    assert df.iloc[0, 0] == "0.100000"
    assert df.iloc[1, 1] == "12.345679"


def test_build_dictionary_dataframe_layout():
    df = build_dictionary_dataframe(
        words_a=["a1", "a2"],
        words_b=["b1", "b2"],
        sorted_matrix=np.array([[0.9, 0.8], [0.7, 0.6]]),
        row_indices=np.array([1, 0]),
        sorted_indices=np.array([[0, 1], [1, 0]]),
        top_n=2,
    )

    assert df.columns.tolist() == ["Основное слово", "Слово1", "Значение1", "Слово2", "Значение2"]
    assert df.iloc[0].tolist() == ["a2", "b1", "0.90", "b2", "0.80"]
    assert df.iloc[1].tolist() == ["a1", "b2", "0.70", "b1", "0.60"]


def test_build_d3_dataframe():
    df = build_d3_dataframe({"S": 0.5, "M": 2, "N": 4})

    assert df.columns.tolist() == ["Метрика S", "Совпадающие пары (M)", "Общее количество пар (N)"]
    assert df.iloc[0].tolist() == [0.5, 2, 4]


def test_build_complex_dictionary_dataframe_uses_primary_metric_order():
    df = build_complex_dictionary_dataframe(
        words_a=["аб"],
        words_b=["аб", "вг"],
        transform_fn=lambda word, _transform_type: word.upper(),
        transform_type=3,
        primary_metric=0,
        top_n=1,
    )

    assert len(df) == 1
    assert df.iloc[0]["Слово A"] == "аб"
    assert df.iloc[0]["Слово B"] == "аб"
    assert df.iloc[0]["RO"] == pytest.approx(1.0)


def test_write_matrix_excel(tmp_path):
    path = tmp_path / "matrix.xlsx"
    matrix = np.array([[0.1, 0.2], [0.3, 0.4]])

    write_matrix_excel(str(path), matrix, ["a", "b"], ["x", "y"], sheet_name="Матрица")

    df = pd.read_excel(path, index_col=0)
    assert df.columns.tolist() == ["x", "y"]
    assert df.loc["a", "y"] == pytest.approx(0.2)


def test_write_dictionary_excel(tmp_path):
    path = tmp_path / "dictionary.xlsx"

    write_dictionary_excel(
        str(path),
        words_a=["a1"],
        words_b=["b1"],
        sorted_matrix=np.array([[0.9]]),
        row_indices=np.array([0]),
        sorted_indices=np.array([[0]]),
        top_n=1,
    )

    df = pd.read_excel(path)
    assert df.iloc[0].tolist()[:2] == ["a1", "b1"]
    assert df.iloc[0, 2] == pytest.approx(0.9)


def test_write_d3_excel(tmp_path):
    path = tmp_path / "d3.xlsx"

    write_d3_excel(str(path), {"S": 0.25, "M": 1, "N": 4})

    df = pd.read_excel(path)
    assert df.iloc[0].tolist() == [0.25, 1, 4]


def test_write_complex_dictionary_excel_sheets(tmp_path):
    path = tmp_path / "complex.xlsx"

    write_complex_dictionary_excel(
        str(path),
        words_a=["аб"],
        words_b=["аб"],
        transform_fn=lambda word, _transform_type: word,
        transform_type=1,
        primary_metric=0,
        model_name="D1",
        metric_name="Ratcliff",
        top_n=1,
    )

    workbook = load_workbook(path)
    assert workbook.sheetnames == ["Комплексный словарь", "Параметры"]
    params = pd.read_excel(path, sheet_name="Параметры")
    assert params["Значение"].tolist() == ["D1", "Ratcliff"]


def test_export_matrix_report_to_word(tmp_path):
    path = tmp_path / "report.docx"
    matrix = np.array([[0.5, 1.0], [1.0, 0.25]])
    stats = compute_matrix_statistics(matrix, matrix, higher_better=True)

    export_matrix_report_to_word(str(path), "Ratcliff", matrix, stats)

    document = Document(path)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Выбранная метрика: Ratcliff" in text
    assert "Основная статистика" in text
    assert len(document.tables) == 4


def test_export_d3_report_to_word(tmp_path):
    path = tmp_path / "d3.docx"

    export_d3_report_to_word(str(path), {"S": 0.25, "M": 1, "N": 4})

    document = Document(path)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Метрика S: 0.2500" in text
    assert "Совпадающие пары (M): 1" in text
    assert "Общее количество пар (N): 4" in text
