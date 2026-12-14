"""Fast edit-distance primitives used inside the search pipeline.

The bit-parallel implementations below (Myers for Levenshtein, the
Crochemore-style bit-vector for LCS) produce exactly the same integers as the
dynamic-programming reference functions in :mod:`dolgopolsky`, but run in
``O(len(text))`` big-integer operations instead of ``O(len(a) * len(b))`` Python
loops. They are heavily used by the third search layer, where millions of short
word pairs are compared.

Both functions lower-case their arguments exactly like the reference functions,
so they are drop-in replacements. Strings longer than :data:`BIT_LIMIT`
characters fall back to the reference implementation to keep big-integer shifts
bounded.
"""

from __future__ import annotations

from dolgopolsky import lcs_length, levenshtein_distance

#: Beyond this length the fallback DP is used (real words are far shorter).
BIT_LIMIT = 512


def levenshtein_distance_fast(first: str, second: str) -> int:
    """Return the classic Levenshtein distance (Myers bit-vector)."""

    first = (first or "").lower()
    second = (second or "").lower()
    if not first:
        return len(second)
    if not second:
        return len(first)

    if len(first) < len(second):
        first, second = second, first
    pattern_length = len(second)
    if pattern_length > BIT_LIMIT:
        return levenshtein_distance(first, second)

    matches: dict[str, int] = {}
    for index, char in enumerate(second):
        matches[char] = matches.get(char, 0) | (1 << index)

    full_mask = (1 << pattern_length) - 1
    positive = full_mask
    negative = 0
    score = pattern_length
    last_bit = 1 << (pattern_length - 1)

    for char in first:
        equal = matches.get(char, 0)
        combined = equal | negative
        high = (((equal & positive) + positive) ^ positive) | equal
        positive_shift = negative | (~(high | positive) & full_mask)
        negative_shift = positive & high
        if positive_shift & last_bit:
            score += 1
        elif negative_shift & last_bit:
            score -= 1
        positive_shift = ((positive_shift << 1) | 1) & full_mask
        negative_shift = (negative_shift << 1) & full_mask
        positive = negative_shift | (~(combined | positive_shift) & full_mask)
        negative = positive_shift & combined

    return score


def lcs_length_fast(first: str, second: str) -> int:
    """Return the longest common subsequence length (bit-vector)."""

    first = (first or "").lower()
    second = (second or "").lower()
    if not first or not second:
        return 0
    if len(first) < len(second):
        first, second = second, first
    pattern_length = len(second)
    if pattern_length > BIT_LIMIT:
        return lcs_length(first, second)

    matches: dict[str, int] = {}
    for index, char in enumerate(second):
        matches[char] = matches.get(char, 0) | (1 << index)

    # Bits above ``pattern_length`` accumulate the LCS length, so the result is
    # the popcount of the shifted state.
    state = (1 << pattern_length) - 1
    for char in first:
        overlap = state & matches.get(char, 0)
        state = (state + overlap) | (state - overlap)

    return bin(state >> pattern_length).count("1")


__all__ = [
    "BIT_LIMIT",
    "lcs_length_fast",
    "levenshtein_distance_fast",
]
