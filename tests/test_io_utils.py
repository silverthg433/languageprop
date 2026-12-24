import numpy as np
import pandas as pd
import pytest
from docx import Document
from openpyxl import load_workbook

from languageprop.core.matrix_analysis import compute_matrix_statistics
from languageprop.core.statistics_core import StatisticsAccumulator
from languageprop.data.io_utils import (
    build_complex_dictionary_dataframe,
    build_d3_dataframe,
    build_dictionary_dataframe,
    build_matrix_dataframe,
    build_statistics_dataframes,
    export_d3_report_to_word,
    export_matrix_report_to_word,
    read_dictionary_file,
    read_token_table,
    read_toponym_list_file,
    read_word_list_file,
    write_complex_dictionary_excel,
    write_d3_excel,
    write_dictionary_excel,
    write_matrix_excel,
)


def _write_csv(path, text, encoding):
    path.write_bytes(text.encode(encoding))
    return str(path)


def test_read_word_list_xlsx_uses_first_column_only(tmp_path):
    path = tmp_path / "words.xlsx"
    pd.DataFrame({0: ["молоко", None, "город"], 1: ["x", "y", "z"]}).to_excel(path, index=False, header=False)

    assert read_word_list_file(str(path)) == ["молоко", "город"]


def test_read_word_list_csv_utf8(tmp_path):
    path = _write_csv(tmp_path / "words.csv", "молоко\nгород\n", "utf-8")

    assert read_word_list_file(path) == ["молоко", "город"]


def test_read_word_list_csv_falls_back_to_cp1251(tmp_path):
    path = _write_csv(tmp_path / "words.csv", "молоко\nгород\n", "cp1251")

    assert read_word_list_file(path) == ["молоко", "город"]


def test_read_token_table_splits_text_on_separators(tmp_path):
    path = tmp_path / "tokens.txt"
    path.write_text("молоко, город; слон\tщука\n\nудав", encoding="utf-8")

    df = read_token_table(str(path))

    assert df[0].tolist() == ["молоко", "город", "слон", "щука", "удав"]


def test_read_token_table_reads_csv_with_cp1251_fallback(tmp_path):
    path = _write_csv(tmp_path / "tokens.csv", "молоко,перевод\nгород,город\n", "cp1251")

    df = read_token_table(path)

    assert df[0].tolist() == ["молоко", "город"]
    assert df[1].tolist() == ["перевод", "город"]


def test_read_dictionary_file_deduplicates_case_insensitively(tmp_path):
    path = tmp_path / "dict.txt"
    path.write_text("Молоко\nмолоко\nГород\nгород\n", encoding="utf-8")

    words, translations = read_dictionary_file(str(path))

    assert words == ["Молоко", "Город"]
    assert translations == {"молоко": "", "город": ""}


def test_read_dictionary_file_flattens_txt_to_one_column(tmp_path):
    path = tmp_path / "dict.txt"
    path.write_text("молоко,milk\nгород,city\n", encoding="utf-8")

    # Текст разбивается на токены, поэтому переводы через запятую тоже становятся словами.
    words, translations = read_dictionary_file(str(path), with_translations=True)

    assert words == ["молоко", "milk", "город", "city"]
    assert translations == {"молоко": "", "milk": "", "город": "", "city": ""}


def test_read_dictionary_file_xlsx_two_columns(tmp_path):
    path = tmp_path / "dict.xlsx"
    pd.DataFrame({0: ["молоко", "город", None], 1: ["milk", "city", "x"]}).to_excel(path, index=False, header=False)

    words, translations = read_dictionary_file(str(path), with_translations=True)

    assert words == ["молоко", "город"]
    assert translations == {"молоко": "milk", "город": "city"}


def test_read_dictionary_file_without_translations_ignores_second_column(tmp_path):
    path = tmp_path / "dict.xlsx"
    pd.DataFrame({0: ["молоко"], 1: ["milk"]}).to_excel(path, index=False, header=False)

    words, translations = read_dictionary_file(str(path))

    assert words == ["молоко"]
    assert translations == {"молоко": ""}


def test_read_toponym_list_file_normalizes_and_deduplicates(tmp_path):
    path = tmp_path / "toponyms.xlsx"
    pd.DataFrame({0: ["  Нов   город ", "нов город", "Москва", None]}).to_excel(path, index=False, header=False)

    assert read_toponym_list_file(str(path)) == ["Нов город", "Москва"]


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


def test_write_complex_dictionary_excel_includes_profile(tmp_path):
    path = tmp_path / "complex_profile.xlsx"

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
        profile_name="Русский + Якутский",
    )

    params = pd.read_excel(path, sheet_name="Параметры")
    assert params["Параметр"].tolist() == [
        "Модель Долгопольского",
        "Метрика сравнения",
        "Профили классов",
    ]
    assert params["Значение"].tolist() == ["D1", "Ratcliff", "Русский + Якутский"]


def test_build_statistics_dataframes_returns_sheet_rows():
    accumulator = StatisticsAccumulator()
    accumulator.add_pair("молоко", "молоток", "молоко", "молоток", 2.55)
    accumulator.add_pair("молоко", "молоко", "молоко", "молоко", 3.0)

    frames = build_statistics_dataframes(accumulator)

    assert list(frames) == ["Статистика P", "Статистика Lev", "Корни", "Статистика по топонимам"]
    rating = frames["Статистика P"]
    assert rating.loc[rating["Порог"] == "P = 3.0", "Пар всего"].item() == 1
    assert frames["Статистика по топонимам"]["Пар после RO-фильтра"].item() == 2
    assert len(frames["Корни"]) == 5


def test_export_matrix_report_to_word(tmp_path):
    path = tmp_path / "report.docx"
    matrix = np.array([[0.5, 1.0], [1.0, 0.25]])
    stats = compute_matrix_statistics(matrix, matrix, higher_better=True)

    export_matrix_report_to_word(
        str(path),
        "Ratcliff",
        matrix,
        stats,
        model_name="D1: Гласные и согласные",
        profile_name="Русский",
    )

    document = Document(path)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Выбранная метрика: Ratcliff" in text
    assert "Модель преобразования: D1: Гласные и согласные" in text
    assert "Профили классов: Русский" in text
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
