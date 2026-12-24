"""Количественная статистика по парам «топоним — кандидат».

Модуль намеренно не зависит от Qt и pandas: он накапливает счётчики порогов
рейтинга, расстояний Левенштейна и условных совпадений корней, а затем
возвращает обычные словари. ``io_utils`` превращает эти строки в листы Excel.

Расстояния — классический Левенштейн, который используется в самом поиске
(соседние перестановки считаются за две правки), поэтому отчёт совпадает со
значениями ``LEV`` в интерфейсе.

Ожидаются пары, уже прошедшие фильтр RO, до обрезки top-N, «исключения похожих»
и фильтрации по рейтингу: счётчики описывают всё пространство кандидатов,
а не только показанные совпадения.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from languageprop.core.text_distance import levenshtein_distance_fast

#: Пороги рейтинга в накопительной таблице, от большего к меньшему.
DEFAULT_RATING_THRESHOLDS: tuple[float, ...] = (
    3.0,
    2.9,
    2.8,
    2.7,
    2.6,
    2.5,
    2.4,
    2.3,
    2.2,
    2.1,
    2.0,
    1.9,
    1.8,
    1.7,
    1.6,
    1.5,
)
DEFAULT_PREFIX_LENGTHS: tuple[int, ...] = (3, 4, 5, 6)
DEFAULT_MAX_DISTANCE_BUCKET = 5
EXAMPLES_PER_BUCKET = 3
RATING_MAX = 3.0
_FULL_MATCH_TOLERANCE = 1e-9


def common_prefix_length(first: str, second: str) -> int:
    """Возвращает число одинаковых начальных символов."""

    first = (first or "").lower()
    second = (second or "").lower()
    length = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        length += 1
    return length


def _append_text(bucket: list[str], text: str) -> None:
    if len(bucket) < EXAMPLES_PER_BUCKET:
        bucket.append(text)


def _append_pair_example(bucket: list[str], toponym: str, candidate: str, rating: float) -> None:
    """Добавляет форматированный пример, только если в корзине ещё есть место."""

    if len(bucket) < EXAMPLES_PER_BUCKET:
        bucket.append(f"{toponym} — {candidate} (P={rating:.2f})")


def _distance_bucket(distance: int, max_bucket: int) -> int:
    return distance if distance < max_bucket else max_bucket


def _is_full_match(rating: float) -> bool:
    return math.isclose(rating, RATING_MAX, abs_tol=_FULL_MATCH_TOLERANCE)


@dataclass
class _ToponymStats:
    """Per-toponym counters used by the "Статистика по топонимам" sheet."""

    transformed: str = ""
    total_pairs: int = 0
    best_rating: float = -math.inf
    best_candidate: str = ""
    full_matches: int = 0
    rating_counts: dict[float, int] = field(default_factory=dict)
    min_lev_raw: int | None = None
    min_lev_transformed: int | None = None
    root_hits: int = 0


class StatisticsAccumulator:
    """Накапливает счётчики порогов рейтинга, расстояний и корней."""

    def __init__(
        self,
        rating_thresholds: tuple[float, ...] = DEFAULT_RATING_THRESHOLDS,
        prefix_lengths: tuple[int, ...] = DEFAULT_PREFIX_LENGTHS,
        max_distance_bucket: int = DEFAULT_MAX_DISTANCE_BUCKET,
    ) -> None:
        self.rating_thresholds = tuple(sorted(rating_thresholds, reverse=True))
        self.prefix_lengths = tuple(sorted(prefix_lengths))
        self.max_distance_bucket = max(1, int(max_distance_bucket))

        self.total_pairs = 0
        self.toponyms: set[str] = set()
        self.unique_words: set[str] = set()

        self.full_matches = 0
        self.full_toponyms: set[str] = set()
        self.full_examples: list[str] = []

        # Пороги строго ниже максимума — накопительные «P > порог».
        self._strict_thresholds = tuple(t for t in self.rating_thresholds if t < RATING_MAX)
        self.rating_counts: dict[float, int] = dict.fromkeys(self._strict_thresholds, 0)
        self.rating_toponyms: dict[float, set[str]] = {threshold: set() for threshold in self._strict_thresholds}

        distance_keys = ("lev_raw", "lev_transformed")
        self.distance_counts: dict[str, dict[int, int]] = {
            key: dict.fromkeys(range(self.max_distance_bucket + 1), 0) for key in distance_keys
        }
        self.distance_examples: dict[str, dict[int, list[str]]] = {
            key: {bucket: [] for bucket in range(self.max_distance_bucket + 1)} for key in distance_keys
        }

        self.root_counts: dict[int, int] = dict.fromkeys(self.prefix_lengths, 0)
        self.root_unique: dict[int, set[str]] = {length: set() for length in self.prefix_lengths}
        self.root_examples: dict[int, list[str]] = {length: [] for length in self.prefix_lengths}
        self.exact_root_count = 0
        self.exact_root_unique: set[str] = set()
        self.exact_root_examples: list[str] = []

        self.per_toponym: dict[str, _ToponymStats] = {}

    # ------------------------------------------------------------------ добавление

    def add_pair(
        self,
        toponym: str,
        candidate: str,
        transformed_toponym: str,
        transformed_candidate: str,
        rating: float,
        lev_distance_transformed: int | None = None,
        lev_distance_raw: int | None = None,
    ) -> None:
        """Добавляет одну пару «топоним — кандидат» в счётчики.

        ``lev_distance_transformed`` и ``lev_distance_raw`` — классические расстояния
        Левенштейна, вычисленные кодом оценки вызывающей стороны. Если они не заданы,
        то вычисляются по строкам, чтобы вызывающий код без оценки по Левенштейну
        тоже давал согласованные числа. Сигнатура метода соответствует
        :data:`languageprop.core.search_core.PairObserver`, поэтому его можно передавать как
        ``pair_observer`` напрямую.
        """

        toponym = (toponym or "").strip()
        candidate = (candidate or "").strip()
        transformed_toponym = (transformed_toponym or "").lower()
        transformed_candidate = (transformed_candidate or "").lower()
        candidate_lower = candidate.lower()
        full_match = _is_full_match(rating)

        self.total_pairs += 1
        self.toponyms.add(toponym)
        self.unique_words.add(candidate_lower)

        if full_match:
            self.full_matches += 1
            self.full_toponyms.add(toponym)
            _append_pair_example(self.full_examples, toponym, candidate, rating)

        for threshold in self._strict_thresholds:
            if rating > threshold:
                self.rating_counts[threshold] += 1
                self.rating_toponyms[threshold].add(toponym)

        lev_raw = (
            lev_distance_raw
            if lev_distance_raw is not None
            else levenshtein_distance_fast(toponym.lower(), candidate_lower)
        )
        lev_transformed = (
            lev_distance_transformed
            if lev_distance_transformed is not None
            else levenshtein_distance_fast(transformed_toponym, transformed_candidate)
        )

        raw_bucket = _distance_bucket(int(lev_raw), self.max_distance_bucket)
        self.distance_counts["lev_raw"][raw_bucket] += 1
        _append_pair_example(self.distance_examples["lev_raw"][raw_bucket], toponym, candidate, rating)

        transformed_bucket = _distance_bucket(int(lev_transformed), self.max_distance_bucket)
        self.distance_counts["lev_transformed"][transformed_bucket] += 1
        _append_pair_example(self.distance_examples["lev_transformed"][transformed_bucket], toponym, candidate, rating)

        prefix = common_prefix_length(transformed_toponym, transformed_candidate)
        for length in self.prefix_lengths:
            if prefix >= length:
                self.root_counts[length] += 1
                self.root_unique[length].add(candidate_lower)
                _append_pair_example(self.root_examples[length], toponym, candidate, rating)
        if transformed_toponym == transformed_candidate:
            self.exact_root_count += 1
            self.exact_root_unique.add(candidate_lower)
            _append_pair_example(self.exact_root_examples, toponym, candidate, rating)

        stats = self.per_toponym.get(toponym)
        if stats is None:
            stats = _ToponymStats(
                transformed=transformed_toponym,
                rating_counts=dict.fromkeys(self._strict_thresholds, 0),
            )
            self.per_toponym[toponym] = stats
        stats.total_pairs += 1
        if rating > stats.best_rating:
            stats.best_rating = rating
            stats.best_candidate = candidate
        if full_match:
            stats.full_matches += 1
        for threshold in stats.rating_counts:
            if rating > threshold:
                stats.rating_counts[threshold] += 1
        stats.min_lev_raw = lev_raw if stats.min_lev_raw is None else min(stats.min_lev_raw, lev_raw)
        stats.min_lev_transformed = (
            lev_transformed if stats.min_lev_transformed is None else min(stats.min_lev_transformed, lev_transformed)
        )
        if self.prefix_lengths and prefix >= self.prefix_lengths[0]:
            stats.root_hits += 1

    def merge(self, other: StatisticsAccumulator) -> None:
        """Объединяет счётчики с другим накопителем (по одному обработчику на топоним)."""

        self.total_pairs += other.total_pairs
        self.toponyms |= other.toponyms
        self.unique_words |= other.unique_words
        self.full_matches += other.full_matches
        self.full_toponyms |= other.full_toponyms
        for example in other.full_examples:
            _append_text(self.full_examples, example)

        for threshold, count in other.rating_counts.items():
            if threshold in self.rating_counts:
                self.rating_counts[threshold] += count
                self.rating_toponyms[threshold] |= other.rating_toponyms.get(threshold, set())

        for key, buckets in other.distance_counts.items():
            if key not in self.distance_counts:
                continue
            for bucket, count in buckets.items():
                self.distance_counts[key][bucket] += count
        for key, example_buckets in other.distance_examples.items():
            if key not in self.distance_examples:
                continue
            for bucket, examples in example_buckets.items():
                for example in examples:
                    _append_text(self.distance_examples[key][bucket], example)

        for length, count in other.root_counts.items():
            if length in self.root_counts:
                self.root_counts[length] += count
                self.root_unique[length] |= other.root_unique.get(length, set())
                for example in other.root_examples.get(length, []):
                    _append_text(self.root_examples[length], example)
        self.exact_root_count += other.exact_root_count
        self.exact_root_unique |= other.exact_root_unique
        for example in other.exact_root_examples:
            _append_text(self.exact_root_examples, example)

        for name, source in other.per_toponym.items():
            target = self.per_toponym.get(name)
            if target is None:
                target = _ToponymStats(
                    transformed=source.transformed,
                    rating_counts=dict.fromkeys(self._strict_thresholds, 0),
                )
                self.per_toponym[name] = target
            target.total_pairs += source.total_pairs
            if source.best_rating > target.best_rating:
                target.best_rating = source.best_rating
                target.best_candidate = source.best_candidate
            target.full_matches += source.full_matches
            for threshold, count in source.rating_counts.items():
                if threshold in target.rating_counts:
                    target.rating_counts[threshold] += count
            if source.min_lev_raw is not None:
                target.min_lev_raw = (
                    source.min_lev_raw if target.min_lev_raw is None else min(target.min_lev_raw, source.min_lev_raw)
                )
            if source.min_lev_transformed is not None:
                target.min_lev_transformed = (
                    source.min_lev_transformed
                    if target.min_lev_transformed is None
                    else min(target.min_lev_transformed, source.min_lev_transformed)
                )
            target.root_hits += source.root_hits

    # ------------------------------------------------------------------ таблицы

    @property
    def share_denominator(self) -> int:
        return max(self.total_pairs, 1)

    def rating_rows(self) -> list[dict[str, Any]]:
        """Возвращает накопительную таблицу порогов рейтинга с точными корзинами."""

        rows: list[dict[str, Any]] = []
        previous_cumulative = 0
        for threshold in self.rating_thresholds:
            if _is_full_match(threshold):
                cumulative = self.full_matches
                toponyms = self.full_toponyms
                label = f"P = {RATING_MAX:.1f}"
            else:
                cumulative = self.rating_counts.get(threshold, 0)
                toponyms = self.rating_toponyms.get(threshold, set())
                label = f"P > {threshold:.1f}"
            exact = cumulative - previous_cumulative
            rows.append(
                {
                    "Порог": label,
                    "Пар всего": cumulative,
                    "Ровно в интервале": exact,
                    "Доля от всех пар": cumulative / self.share_denominator,
                    "Топонимов с совпадением": len(toponyms),
                }
            )
            previous_cumulative = cumulative
        return rows

    def levenshtein_rows(self) -> list[dict[str, Any]]:
        """Возвращает точные корзины классического расстояния Левенштейна."""

        rows: list[dict[str, Any]] = []
        for bucket in range(self.max_distance_bucket + 1):
            if bucket == 0:
                label = "0 — полное совпадение"
            elif bucket == 1:
                label = "1 — изменена 1 буква"
            elif bucket == self.max_distance_bucket:
                label = f"≥ {bucket}"
            else:
                label = str(bucket)
            raw = self.distance_counts["lev_raw"][bucket]
            transformed = self.distance_counts["lev_transformed"][bucket]
            rows.append(
                {
                    "Расстояние": label,
                    "Исходные": raw,
                    "Доля исходные": raw / self.share_denominator,
                    "Преобразованные": transformed,
                    "Доля преобразованные": transformed / self.share_denominator,
                    "Примеры": "; ".join(self.distance_examples["lev_raw"][bucket]),
                }
            )
        return rows

    def root_rows(self) -> list[dict[str, Any]]:
        """Возвращает строки условных совпадений корней по общим префиксам."""

        rows: list[dict[str, Any]] = []
        for length in self.prefix_lengths:
            count = self.root_counts[length]
            rows.append(
                {
                    "Общий префикс": f"≥ {length}",
                    "Пар": count,
                    "Доля от всех пар": count / self.share_denominator,
                    "Уникальных слов": len(self.root_unique[length]),
                    "Примеры": "; ".join(self.root_examples[length]),
                }
            )
        rows.append(
            {
                "Общий префикс": "Полное совпадение",
                "Пар": self.exact_root_count,
                "Доля от всех пар": self.exact_root_count / self.share_denominator,
                "Уникальных слов": len(self.exact_root_unique),
                "Примеры": "; ".join(self.exact_root_examples),
            }
        )
        return rows

    def per_toponym_rows(self) -> list[dict[str, Any]]:
        """Возвращает по одной строке на топоним с основными счётчиками."""

        rows: list[dict[str, Any]] = []
        root_length = self.prefix_lengths[0] if self.prefix_lengths else 3
        for name in sorted(self.per_toponym):
            stats = self.per_toponym[name]
            row: dict[str, Any] = {
                "Топоним": name,
                "Топоним преобразованный": stats.transformed,
                "Пар после RO-фильтра": stats.total_pairs,
                "Лучший P": stats.best_rating if stats.total_pairs else 0.0,
                "Лучший кандидат": stats.best_candidate,
                "P = 3.0": stats.full_matches,
            }
            for threshold in self._strict_thresholds:
                row[f"P > {threshold:.1f}"] = stats.rating_counts.get(threshold, 0)
            row["Мин. Lev исходные"] = stats.min_lev_raw
            row["Мин. Lev преобразованные"] = stats.min_lev_transformed
            row[f"Корни ≥{root_length}"] = stats.root_hits
            rows.append(row)
        return rows

    def summary_rows(self) -> list[dict[str, Any]]:
        """Return a short flat summary suitable for a "Статистика" sheet."""

        root_length = self.prefix_lengths[0] if self.prefix_lengths else 3
        return [
            {"Метрика": "Всего пар после RO-фильтра", "Значение": self.total_pairs},
            {"Метрика": "Топонимов в статистике", "Значение": len(self.toponyms)},
            {"Метрика": "Уникальных слов-кандидатов", "Значение": len(self.unique_words)},
            {"Метрика": "Полных совпадений P = 3.0", "Значение": self.full_matches},
            {
                "Метрика": "Доля полных совпадений",
                "Значение": self.full_matches / self.share_denominator,
            },
            {
                "Метрика": f"Пар с общим префиксом ≥{root_length}",
                "Значение": self.root_counts.get(root_length, 0),
            },
        ]

    def parameters_rows(self) -> list[dict[str, Any]]:
        """Return the explanation rows appended to the "Параметры" sheet."""

        strict = [f"{threshold:.1f}" for threshold in self._strict_thresholds]
        return [
            {
                "Параметр": "База статистики",
                "Значение": (
                    "Все пары «топоним–кандидат» после RO-фильтра, до обрезки top-N, "
                    "исключения похожих и фильтра по рейтингу"
                ),
            },
            {
                "Параметр": "Пороги рейтинга P",
                "Значение": f"P = 3.0 и P > {', '.join(strict)} (строки накопительные)",
            },
            {
                "Параметр": "Рейтинг P",
                "Значение": "P = RO + LCS2 + LEV преобразованных строк, максимум 3.0",
            },
            {
                "Параметр": "Расстояния",
                "Значение": (
                    "Классическое расстояние Левенштейна без перестановок: "
                    "перестановка соседних букв оценивается как 2 правки; "
                    f"бакет ≥{self.max_distance_bucket} объединяет более длинные расстояния"
                ),
            },
            {
                "Параметр": "Корни",
                "Значение": (
                    "Условное совпадение корня: общий префикс преобразованных форм "
                    f"≥ {', '.join(str(length) for length in self.prefix_lengths)} символов "
                    "и полное совпадение"
                ),
            },
        ]


__all__ = [
    "DEFAULT_MAX_DISTANCE_BUCKET",
    "DEFAULT_PREFIX_LENGTHS",
    "DEFAULT_RATING_THRESHOLDS",
    "RATING_MAX",
    "StatisticsAccumulator",
    "common_prefix_length",
]
