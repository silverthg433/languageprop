import pytest

from languageprop.core.dolgopolsky import compute_ranking_sum, compute_similarity_metrics, transform
from languageprop.core.profiles import (
    BUILTIN_PROFILES,
    BURYAT_PROFILE,
    EVENKI_PROFILE,
    OLD_RUSSIAN_PROFILE,
    RUSSIAN_PROFILE,
    YAKUT_PROFILE,
    ClassGroup,
    PhonemeProfile,
    ProfileConflict,
    alphabet_for_transform,
    profile_from_dict,
    profile_to_dict,
    profiles_from_json,
    profiles_to_json,
    resolve_profiles,
    validate_profile,
)


def test_builtin_profiles_are_available_in_order():
    assert [profile.name for profile in BUILTIN_PROFILES] == [
        "Русский",
        "Старорусский",
        "Бурятский",
        "Эвенкийский",
        "Якутский",
    ]


@pytest.mark.parametrize(
    ("word", "model", "profile", "expected"),
    [
        ("молоко", 1, RUSSIAN_PROFILE, "MHRHKH"),
        ("молоко", 2, RUSSIAN_PROFILE, "MRK"),
        ("молоко", 3, RUSSIAN_PROFILE, "MR"),
        ("хлѣбъ", 1, RUSSIAN_PROFILE, "KRP"),
        ("хлѣбъ", 1, OLD_RUSSIAN_PROFILE, "KRHP"),
        ("хлѣбъ", 2, OLD_RUSSIAN_PROFILE, "KRP"),
        ("һарын", 2, BURYAT_PROFILE, "KRN"),
        ("үдэр", 2, BURYAT_PROFILE, "TR"),
        ("ӈ", 2, EVENKI_PROFILE, "N"),
        ("һ", 2, EVENKI_PROFILE, "K"),
        ("дьиэ", 1, YAKUT_PROFILE, "THH"),
        ("дьиэ", 2, YAKUT_PROFILE, "T"),
        ("ньиэ", 2, YAKUT_PROFILE, "N"),
        ("ҥ", 2, YAKUT_PROFILE, "N"),
        ("һ", 2, YAKUT_PROFILE, "K"),
        ("ҕ", 2, YAKUT_PROFILE, "K"),
        ("", 2, YAKUT_PROFILE, ""),
    ],
)
def test_transform_with_profiles(word, model, profile, expected):
    assert transform(word, model, profile) == expected


def test_combined_profiles_merge_without_conflict_for_russian_and_yakut():
    resolved = resolve_profiles([RUSSIAN_PROFILE, YAKUT_PROFILE])

    assert resolved.names == ("Русский", "Якутский")
    assert resolved.conflicts == ()
    assert resolved.consonants["ДЬ"] == "T"
    assert resolved.consonants["НЬ"] == "N"
    assert resolved.consonants["Һ"] == "K"
    assert transform("дьиэ", 2, resolved) == "T"


def test_combined_old_russian_restores_historical_letters():
    resolved = resolve_profiles([RUSSIAN_PROFILE, OLD_RUSSIAN_PROFILE])

    assert resolved.conflicts == ()
    assert transform("хлѣбъ", 1, resolved) == "KRHP"


def test_conflict_keeps_first_profile_and_is_reported():
    first = PhonemeProfile("Первый", (ClassGroup("P", ("x",)),), ("a",))
    second = PhonemeProfile("Второй", (ClassGroup("T", ("x",)),), ("b",))

    resolved = resolve_profiles([first, second])

    assert resolved.consonants["X"] == "P"
    assert resolved.conflicts == (
        ProfileConflict(
            sequence="x",
            existing_token="P",
            incoming_token="T",
            existing_profile="Первый",
            incoming_profile="Второй",
        ),
    )


def test_override_reassigns_conflicting_letter():
    first = PhonemeProfile("Первый", (ClassGroup("P", ("x",)),), ("a",))
    second = PhonemeProfile("Второй", (ClassGroup("T", ("x",)),), ("b",))

    resolved = resolve_profiles([first, second], {"x": "T"})

    assert resolved.consonants["X"] == "T"
    assert resolved.overrides == {"x": "T"}


def test_resolve_profiles_rejects_empty_selection():
    with pytest.raises(ValueError, match="Выберите хотя бы один профиль"):
        resolve_profiles([])


def test_custom_profile_transform():
    custom = PhonemeProfile(
        "Тестовый",
        (ClassGroup("X", ("ц", "ч")), ClassGroup("Y", ("к",))),
        ("а", "о"),
    )
    resolved = resolve_profiles([custom])

    assert transform("цако", 2, resolved) == "XY"
    assert transform("цако", 1, resolved) == "XHYH"


def test_validate_profile_accepts_builtin_profiles():
    for profile in BUILTIN_PROFILES:
        assert validate_profile(profile) == []


def test_validate_profile_reports_common_errors():
    broken = PhonemeProfile(
        "Плохой",
        (
            ClassGroup("H", ("а",)),
            ClassGroup("P", ("б", "б")),
            ClassGroup("P", ("б",)),
        ),
        ("а",),
        builtin=False,
    )

    errors = validate_profile(broken)

    assert any("зарезервирован" in error for error in errors)
    assert any("повторяется" in error for error in errors)
    assert any("нескольких классах" in error for error in errors)
    assert any("одновременно гласная и согласная" in error for error in errors)


def test_validate_profile_requires_name_and_classes():
    errors = validate_profile(PhonemeProfile("", (), ()))

    assert "Укажите название профиля." in errors
    assert "Добавьте хотя бы один класс." in errors


def test_profile_serialisation_round_trip():
    custom = PhonemeProfile(
        "Мой профиль",
        (ClassGroup("P", ("п", "б")), ClassGroup("T", ("дь", "т"))),
        ("а", "ө"),
        builtin=False,
        description="Проверка",
    )

    restored = profile_from_dict(profile_to_dict(custom))

    assert restored == custom


def test_profiles_json_round_trip():
    custom = PhonemeProfile("Мой", (ClassGroup("P", ("п",)),), ("а",))
    raw = profiles_to_json([custom])

    restored = profiles_from_json(raw)

    assert restored == [custom]


def test_profiles_from_json_returns_empty_for_blank_value():
    assert profiles_from_json("") == []
    assert profiles_from_json(None) == []
    assert profiles_from_json([]) == []


def test_profiles_from_json_rejects_malformed_payload():
    with pytest.raises(ValueError, match="Некорректный JSON"):
        profiles_from_json("{not json")


def test_alphabet_for_transform_uses_tokens_for_reduced_models():
    assert alphabet_for_transform(RUSSIAN_PROFILE, 0) == tuple(sorted(set("абвгдеёжзийклмнопрстуфхцчшщыэюя")))
    assert alphabet_for_transform(RUSSIAN_PROFILE, 1) == ("p", "t", "s", "m", "n", "r", "k", "h")
    assert alphabet_for_transform(RUSSIAN_PROFILE, 2) == ("p", "t", "s", "m", "n", "r", "k")
    assert alphabet_for_transform(RUSSIAN_PROFILE, 3) == ("p", "t", "s", "m", "n", "r", "k")


def test_vector_metrics_use_reduced_model_tokens():
    alphabet = alphabet_for_transform(RUSSIAN_PROFILE, 1)

    same = compute_similarity_metrics("MRK", "MRK", 3, alphabet)
    different = compute_similarity_metrics("MRK", "PTK", 3, alphabet)

    assert same[0] == pytest.approx(0.0)
    assert different[0] > 0.0


def test_compute_ranking_sum_uses_profile():
    total, ro, lcs2, lev = compute_ranking_sum("һарын", "һарын", 2, BURYAT_PROFILE)

    assert (total, ro, lcs2, lev) == pytest.approx((3.0, 1.0, 1.0, 1.0))


def test_resolved_profile_max_key_len_accounts_for_digraphs():
    resolved = resolve_profiles([YAKUT_PROFILE])

    assert resolved.max_key_len == 2
