"""Расчёт AvgSUM-верификации без зависимости от Qt и pandas.

Интерфейс собирает входные данные, показывает прогресс и сохраняет отчёты;
здесь остаются только вычисления, поэтому модуль можно тестировать без GUI.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from languageprop.constants import NOISE_TYPES, NoiseType
from languageprop.core.dolgopolsky import compute_ranking_sum
from languageprop.core.profiles import PhonemeProfile, ResolvedProfile

Distorter = Callable[[list[str], str, int, int], list[str]]
ProgressCallback = Callable[[int, int, str], None]

DEFAULT_LEVELS = (0, 10, 20, 30, 40, 50)
DEFAULT_TRIALS = 5


@dataclass(frozen=True)
class AvgSumResult:
    """Результат одного прогона AvgSUM-верификации."""

    base_avg_sum: float
    summary_rows: list[dict]
    journal: dict[str, list[dict]]
    sum_per_trial: dict[str, list[dict]]


def compute_avg_sum(
    top: str,
    candidates: Sequence[str],
    model_index: int,
    profile: ResolvedProfile | PhonemeProfile | None = None,
) -> float:
    """Вычисляет среднюю ранговую сумму кандидатов относительно ``top``."""

    sums = [compute_ranking_sum(top, cand, model_index, profile)[0] for cand in candidates]
    return float(np.mean(sums)) if sums else 0.0


def run_avgsum_verification(
    top: str,
    candidates: Sequence[str],
    model_index: int,
    distorter: Distorter,
    noise_types: Iterable[str] | None = None,
    levels: Sequence[int] | None = None,
    trials: int = DEFAULT_TRIALS,
    progress_callback: ProgressCallback | None = None,
    profile: ResolvedProfile | PhonemeProfile | None = None,
) -> AvgSumResult:
    """Проверяет, как шум снижает среднюю ранговую сумму.

    ``distorter`` получает ``(candidates, noise, level, seed)`` и возвращает
    искажённую копию списка кандидатов. ``seed`` — номер испытания с нуля,
    поэтому искажения воспроизводимы между запусками.
    """

    noise_types = list(NOISE_TYPES) if noise_types is None else list(noise_types)
    levels = list(DEFAULT_LEVELS) if levels is None else list(levels)

    base_avg_sum = compute_avg_sum(top, candidates, model_index, profile)

    summary_rows: list[dict] = []
    journal: dict[str, list[dict]] = {}
    sum_per_trial: dict[str, list[dict]] = {}

    total_steps = len(noise_types) * len(levels) * trials
    step = 0

    for noise in noise_types:
        journal[noise] = []
        sum_per_trial[noise] = []
        for lvl in levels:
            avg_sums_this_level = []
            for trial in range(trials):
                step += 1
                if progress_callback is not None:
                    progress_callback(
                        step,
                        total_steps,
                        f"{noise} {lvl}% (trial {trial + 1}/{trials})",
                    )

                distorted = distorter(list(candidates), noise, lvl, trial)
                for pos, token in enumerate(distorted):
                    journal[noise].append(
                        {
                            "Level": int(lvl),
                            "Trial": int(trial + 1),
                            "Position": int(pos + 1),
                            "DistortedCandidate": token,
                        }
                    )

                sums_in_this_list = [compute_ranking_sum(top, cand, model_index, profile)[0] for cand in distorted]
                avg_sum_list = float(np.mean(sums_in_this_list)) if sums_in_this_list else 0.0
                avg_sums_this_level.append(avg_sum_list)

                sum_per_trial[noise].append(
                    {
                        "Level": int(lvl),
                        "Trial": int(trial + 1),
                        "AvgSUM_of_list": avg_sum_list,
                    }
                )

            avg_sum_noisy = float(np.mean(avg_sums_this_level)) if avg_sums_this_level else 0.0
            delta = float(base_avg_sum - avg_sum_noisy)
            rel_drop = float(delta / base_avg_sum) if base_avg_sum != 0 else 0.0

            summary_rows.append(
                {
                    "Noise": noise,
                    "Level": int(lvl),
                    "BaseAvgSUM": base_avg_sum,
                    "AvgSUM_noisy": avg_sum_noisy,
                    "Delta": delta,
                    "RelDrop": rel_drop,
                }
            )

    return AvgSumResult(
        base_avg_sum=base_avg_sum,
        summary_rows=summary_rows,
        journal=journal,
        sum_per_trial=sum_per_trial,
    )


__all__ = [
    "DEFAULT_LEVELS",
    "DEFAULT_TRIALS",
    "AvgSumResult",
    "Distorter",
    "NoiseType",
    "ProgressCallback",
    "compute_avg_sum",
    "run_avgsum_verification",
]
