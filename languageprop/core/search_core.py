"""Чистый трёхслойный поиск топонимов.

Пакетный поиск выполняет эту логику в фоновом потоке; отсутствие Qt
позволяет напрямую тестировать правила фильтрации и ранжирования.
"""

from collections.abc import Callable, Sequence
from typing import Any

from languageprop.constants import TransformModel
from languageprop.core.dolgopolsky import common_letters_count, ratcliff_similarity
from languageprop.core.dolgopolsky import transform as dolgopolsky_transform
from languageprop.core.profiles import PhonemeProfile, ResolvedProfile
from languageprop.core.text_distance import lcs_length_fast, levenshtein_distance_fast

SearchResult = dict[str, Any]
PairObserver = Callable[[str, str, str, str, float, int], None]


def levenshtein_similarity(first: str, second: str) -> tuple[float, int]:
    """Возвращает ``(1 - d / max_len, d)`` для классического расстояния Левенштейна.

    Расстояние возвращается тоже, чтобы вызывающий код не считал его дважды
    (пакетный поиск передаёт его наблюдателю статистики).
    """

    first = (first or "").lower()
    second = (second or "").lower()
    distance = levenshtein_distance_fast(first, second)
    max_len = max(len(first), len(second))
    if max_len == 0:
        return 1.0, distance
    return 1.0 - distance / max_len, distance


def transform_for_search(
    word: str,
    transform_type: int,
    profile: ResolvedProfile | PhonemeProfile | None = None,
) -> str:
    """Применяет модель Долгопольского и приводит результат к нижнему регистру для сравнения."""

    if transform_type == TransformModel.RAW:
        return word.lower()
    return dolgopolsky_transform(word, transform_type, profile).lower()


def fast_filter(toponym: str, dictionary: Sequence[str], min_word_length: int = 3) -> list[str]:
    """Слой 1: оставляет слова с хотя бы одним общим символом с топонимом."""

    toponym_set = set(toponym.lower())
    candidates = []
    for word in dictionary:
        word_lower = word.lower()
        if len(word_lower) < min_word_length:
            continue
        if set(word_lower) & toponym_set:
            candidates.append(word)
    return candidates


def ro_filter(
    toponym: str,
    candidates: Sequence[str],
    ro_threshold: float = 0.7,
    max_candidates: int = 10_000_000,
    transform_type: int = TransformModel.RAW,
    profile: ResolvedProfile | PhonemeProfile | None = None,
) -> list[SearchResult]:
    """Слой 2: оставляет кандидатов, у которых сходство Ратклиффа выше порога."""

    toponym_transformed = transform_for_search(toponym, transform_type, profile)

    scored_candidates: list[SearchResult] = []
    for word in candidates:
        word_transformed = transform_for_search(word, transform_type, profile)
        ro = ratcliff_similarity(toponym_transformed, word_transformed)

        if ro >= ro_threshold:
            scored_candidates.append({"word": word, "ro": ro, "transformed": word_transformed})

    scored_candidates.sort(key=lambda x: x["ro"], reverse=True)
    return scored_candidates[:max_candidates]


def compute_lcs2(s1: str, s2: str) -> float:
    """Возвращает коэффициент LCS в стиле Дайса для третьего слоя."""

    s1 = (s1 or "").lower()
    s2 = (s2 or "").lower()
    lcs_len = lcs_length_fast(s1, s2)
    total = len(s1) + len(s2)
    if total == 0:
        return 0.0
    return 2.0 * lcs_len / total


def compute_lev(s1: str, s2: str) -> float:
    """Возвращает нормированное сходство по Левенштейну (1.0 — совпадение)."""

    return levenshtein_similarity(s1, s2)[0]


def words_similar(word1: str, word2: str, threshold: float) -> bool:
    """Возвращает True, если два слова считаются дублями при дедупликации."""

    if word1 == word2:
        return True

    if word1 in word2 or word2 in word1:
        return min(len(word1), len(word2)) / max(len(word1), len(word2), 1) > threshold

    return ratcliff_similarity(word1, word2) > threshold


def exclude_similar_candidates(
    candidates: Sequence[SearchResult], similarity_threshold: float = 0.9
) -> list[SearchResult]:
    """Убирает последующих кандидатов, почти совпадающих с более ранним."""

    unique_candidates: list[SearchResult] = []
    used_words: set[str] = set()

    for cand in candidates:
        word_lower = cand["transformed"].lower()

        is_similar = False
        for used_word in used_words:
            if words_similar(word_lower, used_word, similarity_threshold):
                is_similar = True
                break

        if not is_similar:
            unique_candidates.append(cand)
            used_words.add(word_lower)

    return unique_candidates


def multimetric_analysis(
    toponym: str,
    candidates: Sequence[SearchResult],
    top_n: int = 50,
    transform_type: int = TransformModel.RAW,
    use_rating_filter: bool = False,
    rating_threshold: float = 2.0,
    progress_callback: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    profile: ResolvedProfile | PhonemeProfile | None = None,
    pair_observer: PairObserver | None = None,
) -> list[SearchResult]:
    """Слой 3: оценивает кандидатов по RO + LCS + LEV и возвращает лучших.

    ``pair_observer`` получает каждую оценённую пару (до фильтра по рейтингу,
    удаления дублей и обрезки до top-N) вместе с классическим расстоянием
    Левенштейна, чтобы вызывающий код мог накопить количественную статистику
    по всему пространству кандидатов без пересчёта расстояний.
    """

    toponym_transformed = transform_for_search(toponym, transform_type, profile)
    total_cands = len(candidates)

    results: list[SearchResult] = []
    for i, cand in enumerate(candidates):
        if should_cancel is not None and should_cancel():
            break

        word_transformed = cand["transformed"]
        ro = cand["ro"]
        lcs2 = compute_lcs2(toponym_transformed, word_transformed)
        lev, lev_distance = levenshtein_similarity(toponym_transformed, word_transformed)
        rating = ro + lcs2 + lev

        if pair_observer is not None:
            pair_observer(toponym, cand["word"], toponym_transformed, word_transformed, rating, lev_distance)

        if use_rating_filter and rating < rating_threshold:
            continue

        length_ratio = min(len(toponym_transformed), len(word_transformed)) / max(
            len(toponym_transformed), len(word_transformed), 1
        )
        common_chars = common_letters_count(toponym_transformed, word_transformed)

        results.append(
            {
                "word": cand["word"],
                "ro": ro,
                "lcs2": lcs2,
                "lev": lev,
                "rating": rating,
                "length_ratio": length_ratio,
                "common_chars": common_chars,
                "transformed": word_transformed,
            }
        )

        if total_cands > 0 and i % 100 == 0 and progress_callback is not None:
            progress_callback(i, total_cands)

    results.sort(key=lambda x: x["rating"], reverse=True)
    return results[:top_n]


__all__ = [
    "PairObserver",
    "SearchResult",
    "compute_lcs2",
    "compute_lev",
    "exclude_similar_candidates",
    "fast_filter",
    "levenshtein_similarity",
    "multimetric_analysis",
    "ro_filter",
    "transform_for_search",
    "words_similar",
]
