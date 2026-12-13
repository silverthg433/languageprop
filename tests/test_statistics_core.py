from dolgopolsky import levenshtein_distance
from statistics_core import (
    DEFAULT_PREFIX_LENGTHS,
    DEFAULT_RATING_THRESHOLDS,
    StatisticsAccumulator,
    common_prefix_length,
    damerau_levenshtein_distance,
)


def test_damerau_counts_transposition_as_one_edit():
    assert damerau_levenshtein_distance("слово", "солво") == 1
    assert levenshtein_distance("слово", "солво") == 2


def test_damerau_handles_empty_and_equal_strings():
    assert damerau_levenshtein_distance("", "") == 0
    assert damerau_levenshtein_distance("город", "город") == 0
    assert damerau_levenshtein_distance("", "город") == 5
    assert damerau_levenshtein_distance("город", "") == 5


def test_common_prefix_length_is_case_insensitive():
    assert common_prefix_length("Молоко", "молоток") == 4
    assert common_prefix_length("город", "огород") == 0
    assert common_prefix_length("", "город") == 0


def _accumulate(*pairs):
    accumulator = StatisticsAccumulator()
    for pair in pairs:
        accumulator.add_pair(*pair)
    return accumulator


def test_rating_thresholds_are_strictly_greater():
    accumulator = _accumulate(
        ("город", "горот", "город", "горот", 2.9),
        ("город", "город", "город", "город", 3.0),
    )

    rows = {row["Порог"]: row for row in accumulator.rating_rows()}

    assert rows["P = 3.0"]["Пар всего"] == 1
    assert rows["P > 2.9"]["Пар всего"] == 1
    assert rows["P > 2.8"]["Пар всего"] == 2
    assert rows["P > 1.5"]["Пар всего"] == 2
    assert rows["P > 2.9"]["Топонимов с совпадением"] == 1


def test_rating_rows_include_exact_interval_counts():
    accumulator = _accumulate(
        ("город", "город", "город", "город", 3.0),
        ("город", "горот", "город", "горот", 2.95),
        ("город", "горт", "город", "горт", 2.5),
    )

    rows = {row["Порог"]: row for row in accumulator.rating_rows()}

    assert rows["P = 3.0"]["Ровно в интервале"] == 1
    assert rows["P > 2.9"]["Ровно в интервале"] == 1
    assert rows["P > 2.8"]["Ровно в интервале"] == 0
    assert rows["P > 2.5"]["Ровно в интервале"] == 0
    assert rows["P > 2.4"]["Ровно в интервале"] == 1


def test_full_match_rating_is_only_three():
    accumulator = _accumulate(("город", "город", "город", "город", 2.999))

    assert accumulator.full_matches == 0
    assert accumulator.summary_rows()[3]["Значение"] == 0


def test_distance_buckets_group_long_distances():
    accumulator = _accumulate(
        ("город", "город", "город", "город", 3.0),
        ("город", "горот", "город", "горот", 2.4),
        ("молоко", "абвгде", "молоко", "абвгде", 0.1),
    )

    rows = {row["Расстояние"]: row for row in accumulator.levenshtein_rows()}

    assert rows["0 — полное совпадение"]["DL исходные"] == 1
    assert rows["1 — изменена или переставлена 1 буква"]["DL исходные"] == 1
    assert rows["2"]["DL исходные"] == 0
    assert rows["≥ 5"]["DL исходные"] == 1
    assert sum(row["DL исходные"] for row in accumulator.levenshtein_rows()) == 3


def test_distance_rows_divide_by_total_pairs():
    accumulator = _accumulate(("город", "город", "город", "город", 3.0))

    rows = accumulator.levenshtein_rows()

    assert rows[0]["Доля DL исходные"] == 1.0
    assert rows[0]["Доля DL преобразованные"] == 1.0


def test_untransformed_pair_is_classic_levenshtein_equal_to_damerau():
    accumulator = _accumulate(("молоко", "млоко", "молоко", "млоко", 2.0))

    rows = accumulator.levenshtein_rows()
    by_bucket = {row["Расстояние"]: row for row in rows}

    assert by_bucket["1 — изменена или переставлена 1 буква"]["DL исходные"] == 1
    assert by_bucket["1 — изменена или переставлена 1 буква"]["Классический исходные"] == 1


def test_root_rows_count_prefixes_and_exact_matches():
    accumulator = _accumulate(
        ("молоко", "молочный", "молоко", "молочный", 2.0),
        ("молоко", "молоко", "молоко", "молоко", 3.0),
        ("город", "огород", "город", "огород", 1.0),
    )

    rows = {row["Общий префикс"]: row for row in accumulator.root_rows()}

    assert rows["≥ 3"]["Пар"] == 2
    assert rows["≥ 4"]["Пар"] == 2
    assert rows["≥ 5"]["Пар"] == 1
    assert rows["Полное совпадение"]["Пар"] == 1
    assert rows["Полное совпадение"]["Уникальных слов"] == 1


def test_per_toponym_rows_report_best_and_minimum_distance():
    accumulator = _accumulate(
        ("молоко", "молочный", "молоко", "молочный", 2.1),
        ("молоко", "молоко", "молоко", "молоко", 3.0),
        ("город", "огород", "город", "огород", 1.4),
    )

    rows = {row["Топоним"]: row for row in accumulator.per_toponym_rows()}

    assert rows["молоко"]["Пар после RO-фильтра"] == 2
    assert rows["молоко"]["Лучший P"] == 3.0
    assert rows["молоко"]["Лучший кандидат"] == "молоко"
    assert rows["молоко"]["P = 3.0"] == 1
    assert rows["молоко"]["Мин. DL исходные"] == 0
    assert rows["город"]["P = 3.0"] == 0
    assert rows["город"]["Мин. DL исходные"] == 1


def test_merge_sums_counters():
    first = _accumulate(("молоко", "молоко", "молоко", "молоко", 3.0))
    second = _accumulate(
        ("молоко", "молочный", "молоко", "молочный", 2.4),
        ("город", "город", "город", "город", 3.0),
    )

    first.merge(second)

    assert first.total_pairs == 3
    assert first.full_matches == 2
    assert set(first.per_toponym) == {"молоко", "город"}
    assert first.per_toponym["молоко"].total_pairs == 2
    assert first.summary_rows()[0]["Значение"] == 3


def test_parameters_rows_explain_the_base():
    accumulator = StatisticsAccumulator()

    rows = {row["Параметр"]: row["Значение"] for row in accumulator.parameters_rows()}

    assert "RO-фильтра" in rows["База статистики"]
    assert "Damerau" in rows["Расстояния"]
    assert "условное" in rows["Корни"].lower()
    assert "Корни" in rows


def test_default_thresholds_descend_from_three():
    assert DEFAULT_RATING_THRESHOLDS[0] == 3.0
    assert DEFAULT_RATING_THRESHOLDS[-1] == 1.5
    assert list(DEFAULT_RATING_THRESHOLDS) == sorted(DEFAULT_RATING_THRESHOLDS, reverse=True)
    assert list(DEFAULT_PREFIX_LENGTHS) == [3, 4, 5, 6]


def test_empty_accumulator_produces_zero_rows():
    accumulator = StatisticsAccumulator()

    assert accumulator.total_pairs == 0
    assert accumulator.rating_rows()[0]["Пар всего"] == 0
    assert accumulator.levenshtein_rows()[0]["Доля DL исходные"] == 0.0
    assert accumulator.per_toponym_rows() == []
