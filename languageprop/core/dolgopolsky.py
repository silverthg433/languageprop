import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from languageprop.constants import Metric, TransformModel
from languageprop.core.profiles import (
    PhonemeProfile,
    ResolvedProfile,
    ensure_resolved,
)

CONSONANT_CLASSES = {
    "Р": ["П", "Б", "В", "Ф", "Ѳ"],
    "Т": ["Т", "Д"],
    "S": ["С", "З", "Ц", "Ч", "Ш", "Щ", "Ж", "Ѕ", "Һ"],
    "М": ["М"],
    "N": ["Н", "Ҥ", "Ӈ"],
    "R": ["Р", "Л"],
    "К": ["К", "Г", "Х", "Ҕ", "Ѯ", "Ѱ"],
    "Н": [
        "А",
        "Е",
        "Ё",
        "И",
        "О",
        "У",
        "Ы",
        "Э",
        "Ю",
        "Я",
        "Й",
        "Ө",
        "Ү",
        "Ѣ",
        "Ѧ",
        "Ѫ",
        "Ѭ",
        "Ѩ",
        "Ѥ",
        "Ѵ",
        "Ѡ",
        "І",
        "Ї",
    ],
}

OUTPUT_MAPPING = {"Р": "P", "Т": "T", "S": "S", "М": "M", "N": "N", "R": "R", "К": "K", "Н": "H"}

RUSSIAN_ALPHABET = [
    "а",
    "б",
    "в",
    "г",
    "д",
    "е",
    "ё",
    "ж",
    "з",
    "и",
    "й",
    "к",
    "л",
    "м",
    "н",
    "о",
    "п",
    "р",
    "с",
    "т",
    "у",
    "ф",
    "х",
    "ц",
    "ч",
    "ш",
    "щ",
    "ъ",
    "ы",
    "ь",
    "э",
    "ю",
    "я",
]

_RUSSIAN_ALPHABET_INDEX = {ch: idx for idx, ch in enumerate(RUSSIAN_ALPHABET)}


def transform(
    word: str,
    transform_type: int,
    profile: ResolvedProfile | PhonemeProfile | Sequence[PhonemeProfile] | None = None,
) -> str:
    """Преобразует слово по модели Долгопольского (см. :class:`TransformModel`).

    ``profile`` может быть разрешённым профилем, одним профилем,
    последовательностью профилей для объединения или ``None`` для встроенного
    русского профиля.
    """

    if not word or transform_type == TransformModel.RAW:
        return word

    resolved = ensure_resolved(profile)
    upper_word = word.upper()
    result: list[str] = []
    consonant_count = 0
    index = 0
    max_key_len = resolved.max_key_len

    while index < len(upper_word):
        matched_token: str | None = None
        matched_len = 0
        for size in range(min(max_key_len, len(upper_word) - index), 0, -1):
            sequence = upper_word[index : index + size]
            if sequence in resolved.consonants:
                matched_token = resolved.consonants[sequence]
                matched_len = size
                break
            if sequence in resolved.vowels:
                matched_token = resolved.vowel_token
                matched_len = size
                break

        if matched_token is None:
            index += 1
            continue

        if matched_token == resolved.vowel_token:
            if transform_type == TransformModel.VOWELS_TO_H:
                result.append(resolved.vowel_token)
        else:
            result.append(matched_token)
            consonant_count += 1
            if transform_type == TransformModel.FIRST_TWO_CONSONANTS and consonant_count == 2:
                return "".join(result)

        index += matched_len

    return "".join(result)


def common_letters_count(s1: str, s2: str) -> int:
    """Считает общие буквы двух строк с учётом кратности."""

    if not s1 or not s2:
        return 0
    ca = Counter(s1.lower())
    cb = Counter(s2.lower())
    return sum((ca & cb).values())


def ratcliff_similarity(word1: str, word2: str) -> float:
    """Возвращает сходство по Ратклиффу–Обершелпу на основе общих букв."""

    if not word1 or not word2:
        return 0.0
    total = len(word1) + len(word2)
    if total == 0:
        return 0.0
    return 2.0 * common_letters_count(word1, word2) / total


def lcs_length(a: str, b: str) -> int:
    """Возвращает длину наибольшей общей подпоследовательности."""

    a = (a or "").lower()
    b = (b or "").lower()
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = dp[i - 1][j] if dp[i - 1][j] >= dp[i][j - 1] else dp[i][j - 1]
    return dp[m][n]


def longest_common_substring_length(s1: str, s2: str) -> int:
    """Возвращает длину наибольшей общей подстроки."""

    s1 = (s1 or "").lower()
    s2 = (s2 or "").lower()
    m, n = len(s1), len(s2)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    longest = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
                if dp[i][j] > longest:
                    longest = dp[i][j]
            else:
                dp[i][j] = 0
    return longest


def longest_common_substring_info(s1: str, s2: str) -> tuple[int, int, int]:
    """Возвращает ``(start1, start2, length)`` наибольшей общей подстроки."""

    s1_lower = (s1 or "").lower()
    s2_lower = (s2 or "").lower()
    m, n = len(s1_lower), len(s2_lower)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    longest = 0
    end_index_s1 = 0
    end_index_s2 = 0
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1_lower[i - 1] == s2_lower[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
                if dp[i][j] > longest:
                    longest = dp[i][j]
                    end_index_s1 = i
                    end_index_s2 = j
            else:
                dp[i][j] = 0
    start_index_s1 = end_index_s1 - longest
    start_index_s2 = end_index_s2 - longest if longest > 0 else 0
    return start_index_s1, start_index_s2, longest


def longest_common_prefix(s1: str, s2: str) -> int:
    """Возвращает число общих начальных символов двух строк."""

    s1_lower = (s1 or "").lower()
    s2_lower = (s2 or "").lower()
    count = 0
    for ch1, ch2 in zip(s1_lower, s2_lower, strict=False):
        if ch1 == ch2:
            count += 1
        else:
            break
    return count


def levenshtein_distance(s1: str, s2: str) -> int:
    """Возвращает расстояние Левенштейна между строками."""

    s1 = (s1 or "").lower()
    s2 = (s2 or "").lower()
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ai = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == s2[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def letter_frequency_vector(word: str, alphabet: Sequence[str] = RUSSIAN_ALPHABET) -> np.ndarray:
    """Возвращает количества букв из ``alphabet``, входящих в ``word``."""

    word_lower = (word or "").lower()
    freq = np.zeros(len(alphabet), dtype=float)
    pos_map = _RUSSIAN_ALPHABET_INDEX if alphabet is RUSSIAN_ALPHABET else {ch: idx for idx, ch in enumerate(alphabet)}
    for ch in word_lower:
        idx = pos_map.get(ch)
        if idx is not None:
            freq[idx] += 1.0
    return freq


def compute_lcs_metric(word1: str, word2: str) -> tuple[float, int]:
    """Возвращает коэффициент сходства по LCS и длину LCS."""

    start1, start2, lcs_len = longest_common_substring_info(word1, word2)
    prefix1 = word1[:start1]
    prefix2 = word2[:start2]
    cp = longest_common_prefix(prefix1, prefix2)
    suffix1 = word1[start1 + lcs_len :]
    suffix2 = word2[start2 + lcs_len :]
    cs = longest_common_prefix(suffix1, suffix2)
    if (start1 == 0 and start2 + lcs_len == len(word2)) or (start2 == 0 and start1 + lcs_len == len(word1)):
        additional_common = 0
    elif start1 == 0 or start2 == 0:
        additional_common = cs
    elif start1 + lcs_len == len(word1) or start2 + lcs_len == len(word2):
        additional_common = cp
    else:
        additional_common = cp + cs
    common_total = lcs_len + additional_common
    total_len = len(word1) + len(word2)
    coef = (2.0 * common_total / total_len) if total_len > 0 else 0.0
    return coef, lcs_len


def compute_lev_metric(word1: str, word2: str) -> tuple[float, int]:
    """Возвращает нормированное сходство по Левенштейну и исходное расстояние."""

    dist = levenshtein_distance(word1, word2)
    max_len = max(len(word1), len(word2))
    coef = 1.0 - (dist / max_len) if max_len > 0 else 1.0
    return coef, dist


def compute_similarity_metrics(
    word1: str, word2: str, metric_type: int, alphabet: Sequence[str] = RUSSIAN_ALPHABET
) -> tuple[float, float]:
    """Выбирает метрику по индексу :class:`Metric`.

    Первый элемент кортежа — оценка, второй — вспомогательное значение
    (длина подстроки/LCS или исходное расстояние, в зависимости от метрики).
    """

    if metric_type == Metric.RATCLIFF:
        return ratcliff_similarity(word1, word2), longest_common_substring_length(word1, word2)
    if metric_type == Metric.LCS:
        return compute_lcs_metric(word1, word2)
    if metric_type == Metric.LEVENSHTEIN:
        return compute_lev_metric(word1, word2)
    if metric_type == Metric.MANHATTAN:
        vec1 = letter_frequency_vector(word1, alphabet)
        vec2 = letter_frequency_vector(word2, alphabet)
        return float(np.sum(np.abs(vec1 - vec2))), 0.0
    if metric_type == Metric.EUCLIDEAN:
        vec1 = letter_frequency_vector(word1, alphabet)
        vec2 = letter_frequency_vector(word2, alphabet)
        return float(np.linalg.norm(vec1 - vec2)), 0.0
    if metric_type == Metric.COSINE:
        vec1 = letter_frequency_vector(word1, alphabet)
        vec2 = letter_frequency_vector(word2, alphabet)
        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)
        if n1 == 0 or n2 == 0 or math.isclose(n1, 0.0) or math.isclose(n2, 0.0):
            return 1.0, 0.0
        cosine_sim = float(np.dot(vec1, vec2) / (n1 * n2))
        return 1.0 - cosine_sim, 0.0
    return 0.0, 0.0


def compute_ranking_sum(
    top: str,
    cand: str,
    model_index: int,
    profile: ResolvedProfile | PhonemeProfile | Sequence[PhonemeProfile] | None = None,
) -> tuple[float, float, float, float]:
    """Возвращает ``(SUM, RO, LCS2, LEV)`` для ранжирования топонимов."""

    t_top = transform(top, model_index, profile)
    t_cand = transform(cand, model_index, profile)
    denom = len(t_top) + len(t_cand)
    if denom <= 0:
        denom = 1
    k_ro = common_letters_count(t_top, t_cand)
    ro = 2.0 * k_ro / denom
    k_lcs = lcs_length(t_top, t_cand)
    lcs2 = 2.0 * k_lcs / denom
    k_lev = levenshtein_distance(t_top, t_cand)
    lev = 1.0 - 2.0 * k_lev / denom
    total_sum = ro + lcs2 + lev
    return total_sum, ro, lcs2, lev
