import random
from types import SimpleNamespace

import numpy as np
import pytest

from languageprop.constants import Metric, NoiseType, TransformModel
from languageprop.core.dolgopolsky import ratcliff_similarity, transform
from languageprop.core.profiles import BURYAT_PROFILE, alphabet_for_transform, resolve_profiles
from languageprop.data.verification_extension import VerificationSuite


class _FakeApp:
    """Минимальная заглушка приложения для тестов матричной верификации."""

    transform_type = TransformModel.RAW
    metric_type = Metric.RATCLIFF

    def dolgopolsky_transform(self, word, transform_type):
        return transform(word, transform_type)

    def create_similarity_matrix(self, list1, list2):
        return np.array(
            [[ratcliff_similarity(word1, word2) for word2 in list2] for word1 in list1],
            dtype=float,
        )


class _ProfileApp(_FakeApp):
    """Заглушка приложения, у которой алфавит активного преобразования отличается от исходных букв."""

    transform_type = TransformModel.VOWELS_TO_H

    def __init__(self):
        self.profile_controller = SimpleNamespace(resolved=resolve_profiles([BURYAT_PROFILE]))

    def active_alphabet(self):
        return list(alphabet_for_transform(self.profile_controller.resolved, self.transform_type))


def test_noise_uses_source_letters_of_profile_not_transform_tokens():
    suite = VerificationSuite(app_reference=_ProfileApp())
    resolved = suite.app.profile_controller.resolved

    assert suite._noise_alphabet() == list(resolved.input_characters)
    assert "ө" in suite._noise_alphabet()
    assert "p" not in suite._noise_alphabet()
    assert {"ө", "ү"} <= suite._noise_vowels()


def test_seeded_distortions_are_reproducible():
    suite = VerificationSuite(app_reference=None)
    base = ["молоко", "город"]

    first = suite._generate_distorted_list(base, "substitute", 50, seed=1)
    second = suite._generate_distorted_list(base, "substitute", 50, seed=1)

    assert first == second


def test_generation_does_not_mutate_global_random_state():
    random.seed(12345)
    expected = random.random()

    random.seed(12345)
    suite = VerificationSuite(app_reference=None)
    suite._generate_distorted_list(["молоко"], "substitute", 50, seed=7)

    assert random.random() == expected


def test_ocr_like_changes_known_letters_at_full_level():
    suite = VerificationSuite(app_reference=None)

    distorted = suite._generate_distorted_list(["молоко"], "ocr_like", 100, seed=0)[0]

    assert distorted != "молоко"


@pytest.mark.parametrize("noise", list(NoiseType))
def test_every_noise_type_is_accepted(noise):
    suite = VerificationSuite(app_reference=None)

    distorted = suite._generate_distorted_list(["молоко"], noise, 50, seed=1)

    assert len(distorted) == 1
    assert distorted[0]


def test_run_verification_suite_structure_and_identity_at_zero_level():
    suite = VerificationSuite(app_reference=_FakeApp())

    results = suite.run_verification_suite(
        base_list=["молоко", "город", "молоток"],
        noise_types=[NoiseType.SUBSTITUTE],
        levels=[0, 50],
        trials=2,
        seed=1,
    )

    assert set(results) == {NoiseType.SUBSTITUTE}
    assert set(results[NoiseType.SUBSTITUTE]) == {0, 50}

    zero_level = results[NoiseType.SUBSTITUTE][0]
    assert zero_level["Top1"] == pytest.approx(1.0)
    assert 0.0 <= zero_level["MRR"] <= 1.0
    assert len(zero_level["examples"]) == 3
    assert set(zero_level) >= {"Top1", "Top5", "Top10", "MRR", "AvgRank", "AvgScore", "examples"}


def test_export_results_to_excel(tmp_path):
    suite = VerificationSuite(app_reference=_FakeApp())
    results = suite.run_verification_suite(
        base_list=["молоко", "город"],
        noise_types=[NoiseType.OCR_LIKE],
        levels=[0, 50],
        trials=1,
        seed=1,
    )

    path = tmp_path / "report.xlsx"
    suite.export_results_to_excel(results, str(path))

    assert path.is_file()
    assert path.stat().st_size > 0
