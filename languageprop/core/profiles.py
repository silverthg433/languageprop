"""Настраиваемые профили фонемных классов для преобразований Долгопольского.

Модуль намеренно не зависит от Qt, чтобы профили можно было разрешать,
проверять и сериализовать в тестах и фоновых потоках без GUI.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from languageprop.constants import TransformModel

VOWEL_TOKEN = "H"
DEFAULT_PROFILE_NAME = "Русский"
MAX_TOKEN_LENGTH = 1
MAX_SEQUENCE_LENGTH = 4


def normalize_sequence(value: str) -> str:
    """Возвращает последовательность в нижнем регистре без пробелов по краям."""

    return value.strip().lower()


def parse_letters(value: str | Iterable[str]) -> tuple[str, ...]:
    """Разбирает список букв или диграфов, разделённых запятыми или пробелами."""

    if isinstance(value, str):
        chunks = value.replace(";", ",").replace("\n", ",").split(",")
        items: list[str] = []
        for chunk in chunks:
            items.extend(chunk.split())
    else:
        items = [str(item) for item in value]

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        sequence = normalize_sequence(item)
        if sequence and sequence not in seen:
            seen.add(sequence)
            cleaned.append(sequence)
    return tuple(cleaned)


@dataclass(frozen=True)
class ClassGroup:
    """Один выходной класс: токен и входные последовательности, которые в него отображаются."""

    token: str
    letters: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "token", self.token.strip().upper())
        object.__setattr__(self, "letters", parse_letters(self.letters))


@dataclass(frozen=True)
class PhonemeProfile:
    """Именованный редактируемый набор согласных классов и гласных."""

    name: str
    classes: tuple[ClassGroup, ...]
    vowels: tuple[str, ...]
    builtin: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "vowels", parse_letters(self.vowels))

    def class_tokens(self) -> tuple[str, ...]:
        return tuple(group.token for group in self.classes)


@dataclass(frozen=True)
class ProfileConflict:
    """Последовательность, которую два профиля относят к разным классам."""

    sequence: str
    existing_token: str
    incoming_token: str
    existing_profile: str
    incoming_profile: str


@dataclass(frozen=True)
class ResolvedProfile:
    """Объединённое готовое отображение входных последовательностей в токены классов."""

    names: tuple[str, ...]
    consonants: Mapping[str, str]
    vowels: frozenset[str]
    vowel_token: str
    tokens: tuple[str, ...]
    input_characters: tuple[str, ...]
    vowel_characters: tuple[str, ...]
    conflicts: tuple[ProfileConflict, ...] = ()
    overrides: Mapping[str, str] = field(default_factory=dict)

    @property
    def max_key_len(self) -> int:
        keys = list(self.consonants) + list(self.vowels)
        return max((len(key) for key in keys), default=1)

    @property
    def consonant_tokens(self) -> tuple[str, ...]:
        return tuple(token for token in self.tokens if token != self.vowel_token)


def _make_profile(
    name: str,
    classes: Mapping[str, str],
    vowels: str,
    *,
    description: str = "",
) -> PhonemeProfile:
    groups = tuple(ClassGroup(token, parse_letters(letters)) for token, letters in classes.items())
    return PhonemeProfile(
        name=name,
        classes=groups,
        vowels=parse_letters(vowels),
        builtin=True,
        description=description,
    )


_BASE_CLASSES = {
    "P": "п б в ф",
    "T": "т д",
    "S": "с з ц ч ш щ ж",
    "M": "м",
    "N": "н",
    "R": "р л",
    "K": "к г х",
}
_BASE_VOWELS = "а е ё и о у ы э ю я й"

RUSSIAN_PROFILE = _make_profile(
    "Русский",
    _BASE_CLASSES,
    _BASE_VOWELS,
    description="Современный русский алфавит.",
)

OLD_RUSSIAN_PROFILE = _make_profile(
    "Старорусский",
    {
        "P": "п б в ф ѳ",
        "T": "т д",
        "S": "с з ц ч ш щ ж ѕ",
        "M": "м",
        "N": "н ҥ ӈ",
        "R": "р л",
        "K": "к г х ѯ ѱ",
    },
    "а е ё и о у ы э ю я й ѣ ѧ ѫ ѭ ѩ ѥ ѵ ѡ і ї",
    description="Русский алфавит с историческими буквами (ять, юсы, фита и др.).",
)

BURYAT_PROFILE = _make_profile(
    "Бурятский",
    {
        "P": "п б в ф",
        "T": "т д",
        "S": "с з ц ч ш щ ж",
        "M": "м",
        "N": "н",
        "R": "р л",
        "K": "к г х һ",
    },
    "а е ё и о ө у ү ы э ю я й",
    description="Бурятская кириллица: ө, ү, һ.",
)

EVENKI_PROFILE = _make_profile(
    "Эвенкийский",
    {
        "P": "п б в ф",
        "T": "т д",
        "S": "с з ц ч ш щ ж",
        "M": "м",
        "N": "н ӈ ҥ",
        "R": "р л",
        "K": "к г х һ",
    },
    _BASE_VOWELS,
    description="Эвенкийская кириллица: ӈ; ҥ и һ как региональные варианты.",
)

YAKUT_PROFILE = _make_profile(
    "Якутский",
    {
        "P": "п б в ф",
        "T": "т д дь",
        "S": "с з ц ч ш щ ж",
        "M": "м",
        "N": "н нь ҥ",
        "R": "р л",
        "K": "к г ҕ х һ",
    },
    "а е ё и о ө у ү ы э ю я й",
    description="Якутская кириллица: ҕ, ҥ, ө, ү, һ и диграфы дь, нь.",
)

BUILTIN_PROFILES: tuple[PhonemeProfile, ...] = (
    RUSSIAN_PROFILE,
    OLD_RUSSIAN_PROFILE,
    BURYAT_PROFILE,
    EVENKI_PROFILE,
    YAKUT_PROFILE,
)

_CONFLICT_MESSAGE = "Выберите хотя бы один профиль."


def validate_profile(profile: PhonemeProfile) -> list[str]:
    """Возвращает список понятных ошибок проверки профиля ``profile``."""

    errors: list[str] = []
    if not profile.name:
        errors.append("Укажите название профиля.")
    if len(profile.name) > 80:
        errors.append("Название профиля не должно быть длиннее 80 символов.")
    if not profile.classes:
        errors.append("Добавьте хотя бы один класс.")

    tokens: set[str] = set()
    sequences: set[str] = set()
    for group in profile.classes:
        if not group.token:
            errors.append("У класса должен быть токен.")
        elif len(group.token) > MAX_TOKEN_LENGTH:
            errors.append(f"Токен «{group.token}» слишком длинный: допустим один символ.")
        elif not group.token.isalnum():
            errors.append(f"Токен «{group.token}» должен состоять из букв или цифр.")
        elif group.token == VOWEL_TOKEN:
            errors.append(f"Токен {VOWEL_TOKEN} зарезервирован для гласных.")
        elif group.token in tokens:
            errors.append(f"Токен «{group.token}» повторяется.")
        tokens.add(group.token)

        if not group.letters:
            errors.append(f"В классе {group.token or '?'} нет букв.")
        for sequence in group.letters:
            if len(sequence) > MAX_SEQUENCE_LENGTH:
                errors.append(f"Последовательность «{sequence}» длиннее {MAX_SEQUENCE_LENGTH} символов.")
            if any(ch.isspace() for ch in sequence):
                errors.append(f"В последовательности «{sequence}» есть пробел.")
            if sequence in sequences:
                errors.append(f"Буква или диграф «{sequence}» встречается в нескольких классах.")
            sequences.add(sequence)

    for sequence in profile.vowels:
        if len(sequence) > MAX_SEQUENCE_LENGTH:
            errors.append(f"Гласная «{sequence}» длиннее {MAX_SEQUENCE_LENGTH} символов.")
        if any(ch.isspace() for ch in sequence):
            errors.append(f"В гласной «{sequence}» есть пробел.")
        if sequence in sequences:
            errors.append(f"«{sequence}» одновременно гласная и согласная.")

    return errors


def resolve_profiles(
    profiles: Sequence[PhonemeProfile],
    overrides: Mapping[str, str] | None = None,
) -> ResolvedProfile:
    """Объединяет профили по приоритету и возвращает разрешённое отображение.

    Побеждает первый профиль, заявивший последовательность. Конфликты
    запоминаются для показа в интерфейсе; ``overrides`` может переназначить
    последовательность на другой токен (для гласных используется ``H``).
    """

    if not profiles:
        raise ValueError(_CONFLICT_MESSAGE)

    consonants: dict[str, str] = {}
    vowels: set[str] = set()
    owners: dict[str, str] = {}
    order_tokens: list[str] = []
    conflicts: list[ProfileConflict] = []
    input_characters: set[str] = set()
    vowel_characters: set[str] = set()

    def claim(sequence: str, token: str, profile_name: str, is_vowel: bool) -> None:
        key = sequence.upper()
        input_characters.update(sequence.lower())
        if is_vowel:
            vowel_characters.update(sequence.lower())

        if key not in owners:
            owners[key] = profile_name
            if is_vowel:
                vowels.add(key)
            else:
                consonants[key] = token
                if token not in order_tokens:
                    order_tokens.append(token)
            return

        existing_token = VOWEL_TOKEN if key in vowels else consonants.get(key, "")
        if existing_token != token:
            conflicts.append(
                ProfileConflict(
                    sequence=sequence,
                    existing_token=existing_token,
                    incoming_token=token,
                    existing_profile=owners[key],
                    incoming_profile=profile_name,
                )
            )

    for profile in profiles:
        for group in profile.classes:
            for sequence in group.letters:
                claim(sequence, group.token, profile.name, is_vowel=False)
        for sequence in profile.vowels:
            claim(sequence, VOWEL_TOKEN, profile.name, is_vowel=True)

    normalized_overrides: dict[str, str] = {}
    for sequence, token in (overrides or {}).items():
        key = normalize_sequence(sequence).upper()
        if key not in owners:
            continue
        normalized_token = token.strip().upper()
        if not normalized_token:
            continue
        if normalized_token == VOWEL_TOKEN:
            vowels.add(key)
            consonants.pop(key, None)
        else:
            vowels.discard(key)
            consonants[key] = normalized_token
            if normalized_token not in order_tokens:
                order_tokens.append(normalized_token)
        normalized_overrides[normalize_sequence(sequence)] = normalized_token

    used_tokens = {token for token in consonants.values() if token != VOWEL_TOKEN}
    tokens = tuple(token for token in order_tokens if token in used_tokens) + (VOWEL_TOKEN,)

    return ResolvedProfile(
        names=tuple(profile.name for profile in profiles),
        consonants=dict(consonants),
        vowels=frozenset(vowels),
        vowel_token=VOWEL_TOKEN,
        tokens=tokens,
        input_characters=tuple(sorted(input_characters)),
        vowel_characters=tuple(sorted(vowel_characters)),
        conflicts=tuple(conflicts),
        overrides=normalized_overrides,
    )


DEFAULT_RESOLVED = resolve_profiles([RUSSIAN_PROFILE])


def ensure_resolved(
    profile: ResolvedProfile | PhonemeProfile | Sequence[PhonemeProfile] | None,
) -> ResolvedProfile:
    """Приводит любое допустимое представление профиля к ``ResolvedProfile``."""

    if profile is None:
        return DEFAULT_RESOLVED
    if isinstance(profile, ResolvedProfile):
        return profile
    if isinstance(profile, PhonemeProfile):
        return resolve_profiles([profile])
    return resolve_profiles(list(profile))


def alphabet_for_transform(
    profile: ResolvedProfile | PhonemeProfile | Sequence[PhonemeProfile] | None,
    transform_type: int,
) -> tuple[str, ...]:
    """Возвращает алфавит символов для векторных метрик."""

    resolved = ensure_resolved(profile)
    if transform_type == TransformModel.RAW:
        return resolved.input_characters
    if transform_type == TransformModel.VOWELS_TO_H:
        return tuple(token.lower() for token in resolved.tokens)
    return tuple(token.lower() for token in resolved.consonant_tokens)


def profile_to_dict(profile: PhonemeProfile) -> dict[str, Any]:
    """Сериализует профиль в словарь, пригодный для JSON."""

    return {
        "name": profile.name,
        "classes": [{"token": group.token, "letters": list(group.letters)} for group in profile.classes],
        "vowels": list(profile.vowels),
        "description": profile.description,
    }


def profile_from_dict(data: Mapping[str, Any]) -> PhonemeProfile:
    """Загружает пользовательский профиль из словаря, пригодного для JSON."""

    name = str(data.get("name", "")).strip()
    raw_classes = data.get("classes", [])
    if not isinstance(raw_classes, list):
        raise ValueError("Поле classes должно быть списком.")

    classes: list[ClassGroup] = []
    for raw_group in raw_classes:
        if not isinstance(raw_group, Mapping):
            raise ValueError("Каждый класс должен быть объектом.")
        token = str(raw_group.get("token", "")).strip()
        raw_letters = raw_group.get("letters", [])
        if isinstance(raw_letters, str):
            letters = parse_letters(raw_letters)
        elif isinstance(raw_letters, list):
            letters = parse_letters([str(item) for item in raw_letters])
        else:
            raise ValueError("Поле letters должно быть строкой или списком.")
        classes.append(ClassGroup(token=token, letters=letters))

    raw_vowels = data.get("vowels", [])
    if isinstance(raw_vowels, str):
        vowels = parse_letters(raw_vowels)
    elif isinstance(raw_vowels, list):
        vowels = parse_letters([str(item) for item in raw_vowels])
    else:
        raise ValueError("Поле vowels должно быть строкой или списком.")

    return PhonemeProfile(
        name=name,
        classes=tuple(classes),
        vowels=vowels,
        builtin=False,
        description=str(data.get("description", "")),
    )


def profiles_to_json(profiles: Iterable[PhonemeProfile]) -> str:
    """Сериализует пользовательские профили в строку JSON."""

    return json.dumps([profile_to_dict(profile) for profile in profiles], ensure_ascii=False, indent=2)


def profiles_from_json(raw: str | list[Any] | None) -> list[PhonemeProfile]:
    """Загружает пользовательские профили из строки JSON или уже декодированного списка."""

    if raw in (None, "", []):
        return []

    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON профилей: {exc}") from exc
    else:
        data = raw

    if not isinstance(data, list):
        raise ValueError("Список профилей должен быть массивом JSON.")

    profiles: list[PhonemeProfile] = []
    for item in data:
        if not isinstance(item, Mapping):
            raise ValueError("Каждый профиль должен быть объектом JSON.")
        profiles.append(profile_from_dict(item))
    return profiles


__all__ = [
    "BUILTIN_PROFILES",
    "BURYAT_PROFILE",
    "DEFAULT_PROFILE_NAME",
    "DEFAULT_RESOLVED",
    "EVENKI_PROFILE",
    "MAX_SEQUENCE_LENGTH",
    "MAX_TOKEN_LENGTH",
    "OLD_RUSSIAN_PROFILE",
    "RUSSIAN_PROFILE",
    "VOWEL_TOKEN",
    "YAKUT_PROFILE",
    "ClassGroup",
    "PhonemeProfile",
    "ProfileConflict",
    "ResolvedProfile",
    "alphabet_for_transform",
    "ensure_resolved",
    "normalize_sequence",
    "parse_letters",
    "profile_from_dict",
    "profile_to_dict",
    "profiles_from_json",
    "profiles_to_json",
    "resolve_profiles",
    "validate_profile",
]
