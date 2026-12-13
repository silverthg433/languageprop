"""Quantitative statistics over toponym/candidate search pairs.

The module is deliberately Qt-free and pandas-free: it accumulates counters for
rating thresholds, edit distances and conditional root matches, then returns
plain dictionaries. ``io_utils`` turns those rows into Excel sheets.

Pairs are expected to be the ones that already passed the RO filter, before
top-N truncation, "exclude similar" and rating filtering, so the counts describe
the whole candidate space instead of the displayed hits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from dolgopolsky import levenshtein_distance

#: Rating thresholds shown in the cumulative table, highest first.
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


def damerau_levenshtein_distance(first: str, second: str) -> int:
    """Return the optimal-string-alignment Damerau-Levenshtein distance.

    Adjacent transpositions count as one edit, which matches the wording
    "изменена или переставлена одна буква". Unlike a full Damerau-Levenshtein
    implementation, a substring is not edited twice, which is fine for word
    comparison and guarantees reproducible counts.
    """

    first = (first or "").lower()
    second = (second or "").lower()
    if first == second:
        return 0
    len_first = len(first)
    len_second = len(second)
    if len_first == 0:
        return len_second
    if len_second == 0:
        return len_first

    previous_previous = list(range(len_second + 1))
    previous = list(range(len_second + 1))
    for i in range(1, len_first + 1):
        current = [i] + [0] * len_second
        for j in range(1, len_second + 1):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
            if i > 1 and j > 1 and first[i - 1] == second[j - 2] and first[i - 2] == second[j - 1]:
                current[j] = min(current[j], previous_previous[j - 2] + 1)
        previous_previous, previous = previous, current
    return previous[len_second]


def common_prefix_length(first: str, second: str) -> int:
    """Return the number of identical leading characters."""

    first = (first or "").lower()
    second = (second or "").lower()
    length = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        length += 1
    return length


def _append_example(bucket: list[str], text: str) -> None:
    if len(bucket) < EXAMPLES_PER_BUCKET:
        bucket.append(text)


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
    min_dl_raw: int | None = None
    min_dl_transformed: int | None = None
    root_hits: int = 0


class StatisticsAccumulator:
    """Accumulate counts for rating thresholds, edit distances and roots."""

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

        # Thresholds strictly below the maximum are cumulative "P > threshold".
        self._strict_thresholds = tuple(t for t in self.rating_thresholds if t < RATING_MAX)
        self.rating_counts: dict[float, int] = dict.fromkeys(self._strict_thresholds, 0)
        self.rating_toponyms: dict[float, set[str]] = {threshold: set() for threshold in self._strict_thresholds}

        distance_keys = ("dl_raw", "dl_transformed", "lev_raw", "lev_transformed")
        self.distance_counts: dict[str, dict[int, int]] = {
            key: dict.fromkeys(range(self.max_distance_bucket + 1), 0) for key in distance_keys
        }
        self.distance_examples: dict[str, dict[int, list[str]]] = {
            key: {bucket: [] for bucket in range(self.max_distance_bucket + 1)} for key in ("dl_raw", "dl_transformed")
        }

        self.root_counts: dict[int, int] = dict.fromkeys(self.prefix_lengths, 0)
        self.root_unique: dict[int, set[str]] = {length: set() for length in self.prefix_lengths}
        self.root_examples: dict[int, list[str]] = {length: [] for length in self.prefix_lengths}
        self.exact_root_count = 0
        self.exact_root_unique: set[str] = set()
        self.exact_root_examples: list[str] = []

        self.per_toponym: dict[str, _ToponymStats] = {}

    # ------------------------------------------------------------------ adding

    def add_pair(
        self,
        toponym: str,
        candidate: str,
        transformed_toponym: str,
        transformed_candidate: str,
        rating: float,
        lev_distance_raw: int | None = None,
        lev_distance_transformed: int | None = None,
    ) -> None:
        """Add one toponym/candidate pair to the counters.

        ``lev_distance_raw`` and ``lev_distance_transformed`` are the classic
        Levenshtein distances as computed by the caller's scoring code. When
        omitted, they are derived from the transformed strings so that callers
        that do not score with Levenshtein still produce consistent numbers.
        """

        toponym = (toponym or "").strip()
        candidate = (candidate or "").strip()
        transformed_toponym = (transformed_toponym or "").lower()
        transformed_candidate = (transformed_candidate or "").lower()
        example = f"{toponym} — {candidate} (P={rating:.2f})"

        self.total_pairs += 1
        self.toponyms.add(toponym)
        self.unique_words.add(candidate.lower())

        if _is_full_match(rating):
            self.full_matches += 1
            self.full_toponyms.add(toponym)
            _append_example(self.full_examples, example)

        for threshold in self._strict_thresholds:
            if rating > threshold:
                self.rating_counts[threshold] += 1
                self.rating_toponyms[threshold].add(toponym)

        dl_raw = damerau_levenshtein_distance(toponym, candidate)
        dl_transformed = damerau_levenshtein_distance(transformed_toponym, transformed_candidate)
        lev_raw = (
            lev_distance_raw
            if lev_distance_raw is not None
            else levenshtein_distance(toponym.lower(), candidate.lower())
        )
        lev_transformed = (
            lev_distance_transformed
            if lev_distance_transformed is not None
            else levenshtein_distance(transformed_toponym, transformed_candidate)
        )

        distances = {
            "dl_raw": dl_raw,
            "dl_transformed": dl_transformed,
            "lev_raw": lev_raw,
            "lev_transformed": lev_transformed,
        }
        for key, distance in distances.items():
            bucket = _distance_bucket(int(distance), self.max_distance_bucket)
            self.distance_counts[key][bucket] += 1
        for key in ("dl_raw", "dl_transformed"):
            bucket = _distance_bucket(distances[key], self.max_distance_bucket)
            _append_example(self.distance_examples[key][bucket], example)

        prefix = common_prefix_length(transformed_toponym, transformed_candidate)
        for length in self.prefix_lengths:
            if prefix >= length:
                self.root_counts[length] += 1
                self.root_unique[length].add(candidate.lower())
                _append_example(self.root_examples[length], example)
        if transformed_toponym == transformed_candidate:
            self.exact_root_count += 1
            self.exact_root_unique.add(candidate.lower())
            _append_example(self.exact_root_examples, example)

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
        if _is_full_match(rating):
            stats.full_matches += 1
        for threshold in stats.rating_counts:
            if rating > threshold:
                stats.rating_counts[threshold] += 1
        stats.min_dl_raw = dl_raw if stats.min_dl_raw is None else min(stats.min_dl_raw, dl_raw)
        stats.min_dl_transformed = (
            dl_transformed if stats.min_dl_transformed is None else min(stats.min_dl_transformed, dl_transformed)
        )
        if self.prefix_lengths and prefix >= self.prefix_lengths[0]:
            stats.root_hits += 1

    def merge(self, other: StatisticsAccumulator) -> None:
        """Merge counters from another accumulator (one worker per toponym)."""

        self.total_pairs += other.total_pairs
        self.toponyms |= other.toponyms
        self.unique_words |= other.unique_words
        self.full_matches += other.full_matches
        self.full_toponyms |= other.full_toponyms
        for example in other.full_examples:
            _append_example(self.full_examples, example)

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
                    _append_example(self.distance_examples[key][bucket], example)

        for length, count in other.root_counts.items():
            if length in self.root_counts:
                self.root_counts[length] += count
                self.root_unique[length] |= other.root_unique.get(length, set())
                for example in other.root_examples.get(length, []):
                    _append_example(self.root_examples[length], example)
        self.exact_root_count += other.exact_root_count
        self.exact_root_unique |= other.exact_root_unique
        for example in other.exact_root_examples:
            _append_example(self.exact_root_examples, example)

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
            if source.min_dl_raw is not None:
                target.min_dl_raw = (
                    source.min_dl_raw if target.min_dl_raw is None else min(target.min_dl_raw, source.min_dl_raw)
                )
            if source.min_dl_transformed is not None:
                target.min_dl_transformed = (
                    source.min_dl_transformed
                    if target.min_dl_transformed is None
                    else min(target.min_dl_transformed, source.min_dl_transformed)
                )
            target.root_hits += source.root_hits

    # ------------------------------------------------------------------ tables

    @property
    def share_denominator(self) -> int:
        return max(self.total_pairs, 1)

    def rating_rows(self) -> list[dict[str, Any]]:
        """Return the cumulative rating-threshold table with exact buckets."""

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
        """Return exact distance buckets for Damerau and classic Levenshtein."""

        rows: list[dict[str, Any]] = []
        for bucket in range(self.max_distance_bucket + 1):
            if bucket == 0:
                label = "0 — полное совпадение"
            elif bucket == 1:
                label = "1 — изменена или переставлена 1 буква"
            elif bucket == self.max_distance_bucket:
                label = f"≥ {bucket}"
            else:
                label = str(bucket)
            dl_raw = self.distance_counts["dl_raw"][bucket]
            dl_transformed = self.distance_counts["dl_transformed"][bucket]
            rows.append(
                {
                    "Расстояние": label,
                    "DL исходные": dl_raw,
                    "Доля DL исходные": dl_raw / self.share_denominator,
                    "DL преобразованные": dl_transformed,
                    "Доля DL преобразованные": dl_transformed / self.share_denominator,
                    "Классический исходные": self.distance_counts["lev_raw"][bucket],
                    "Классический преобразованные": self.distance_counts["lev_transformed"][bucket],
                    "Примеры": "; ".join(self.distance_examples["dl_raw"][bucket]),
                }
            )
        return rows

    def root_rows(self) -> list[dict[str, Any]]:
        """Return conditional root-match rows based on common prefixes."""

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
        """Return one row per toponym with the key counters."""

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
            row["Мин. DL исходные"] = stats.min_dl_raw
            row["Мин. DL преобразованные"] = stats.min_dl_transformed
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
                    "DL — Damerau–Levenshtein (перестановка соседних букв = 1), "
                    f"классический Левенштейн — без перестановок; бакет ≥{self.max_distance_bucket} "
                    "объединяет более длинные расстояния"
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
    "damerau_levenshtein_distance",
]
