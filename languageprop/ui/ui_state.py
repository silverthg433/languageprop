"""Сохранение геометрии окон и настроек пользователя через QSettings."""

import os
from typing import Any

from PyQt5.QtCore import QByteArray, QSettings
from PyQt5.QtWidgets import QSplitter, QWidget

from languageprop.app_info import APP_ID as APPLICATION
from languageprop.app_info import APP_ORGANIZATION as ORGANIZATION


def app_settings() -> QSettings:
    """Возвращает общее хранилище настроек приложения в формате INI."""

    return QSettings(QSettings.IniFormat, QSettings.UserScope, ORGANIZATION, APPLICATION)


def _resolve(store: QSettings | None) -> QSettings:
    return store if store is not None else app_settings()


def _restore_byte_array(value: Any) -> QByteArray | None:
    if isinstance(value, QByteArray) and not value.isEmpty():
        return value
    return None


def restore_geometry(widget: QWidget, key: str, store: QSettings | None = None) -> bool:
    """Восстанавливает геометрию виджета, сохранённую в ``geometry/<key>``."""

    state = _restore_byte_array(_resolve(store).value(f"geometry/{key}"))
    if state is None:
        return False
    return widget.restoreGeometry(state)


def save_geometry(widget: QWidget, key: str, store: QSettings | None = None) -> None:
    """Сохраняет геометрию виджета в ``geometry/<key>``."""

    _resolve(store).setValue(f"geometry/{key}", widget.saveGeometry())


def restore_splitter(splitter: QSplitter, key: str, store: QSettings | None = None) -> bool:
    """Восстанавливает размеры разделителя, сохранённые в ``splitter/<key>``."""

    state = _restore_byte_array(_resolve(store).value(f"splitter/{key}"))
    if state is None:
        return False
    return splitter.restoreState(state)


def save_splitter(splitter: QSplitter, key: str, store: QSettings | None = None) -> None:
    """Сохраняет размеры разделителя в ``splitter/<key>``."""

    _resolve(store).setValue(f"splitter/{key}", splitter.saveState())


def get_value(key: str, default: Any = None, store: QSettings | None = None) -> Any:
    return _resolve(store).value(key, default)


def set_value(key: str, value: Any, store: QSettings | None = None) -> None:
    _resolve(store).setValue(key, value)


def get_int(key: str, default: int = 0, store: QSettings | None = None) -> int:
    """Читает целое число; при некорректном значении возвращает ``default``."""

    try:
        return int(get_value(key, default, store))
    except (TypeError, ValueError):
        return default


def get_float(key: str, default: float = 0.0, store: QSettings | None = None) -> float:
    """Читает число с плавающей точкой; при некорректном значении возвращает ``default``."""

    try:
        return float(get_value(key, default, store))
    except (TypeError, ValueError):
        return default


def get_bool(key: str, default: bool = False, store: QSettings | None = None) -> bool:
    """Читает логическое значение из QSettings, в том числе в текстовом виде."""

    value = get_value(key, default, store)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def get_last_directory(key: str, store: QSettings | None = None) -> str:
    """Возвращает последнюю папку, запомненную для роли файла."""

    return str(get_value(f"paths/{key}", "", store))


def set_last_directory(key: str, directory: str, store: QSettings | None = None) -> None:
    """Запоминает папку для роли файла."""

    if directory:
        set_value(f"paths/{key}", directory, store)


def remember_file(key: str, file_path: str, store: QSettings | None = None) -> None:
    """Запоминает папку выбранного файла."""

    set_last_directory(key, os.path.dirname(file_path), store)


def get_recent_files(key: str, store: QSettings | None = None) -> list[str]:
    """Возвращает недавние файлы для роли, начиная с самых новых."""

    raw = get_value(f"recent/{key}", [], store)
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw if item]
    return []


def add_recent_file(key: str, file_path: str, limit: int = 5, store: QSettings | None = None) -> list[str]:
    """Добавляет файл в список недавних для роли, перемещая его в начало."""

    if not file_path:
        return get_recent_files(key, store)

    path = os.path.abspath(file_path)
    normalized = os.path.normcase(path)
    items = [item for item in get_recent_files(key, store) if os.path.normcase(os.path.abspath(item)) != normalized]
    items.insert(0, path)
    items = items[: max(limit, 0)]
    set_value(f"recent/{key}", items, store)
    return items


__all__ = [
    "APPLICATION",
    "ORGANIZATION",
    "add_recent_file",
    "app_settings",
    "get_bool",
    "get_float",
    "get_int",
    "get_last_directory",
    "get_recent_files",
    "get_value",
    "remember_file",
    "restore_geometry",
    "restore_splitter",
    "save_geometry",
    "save_splitter",
    "set_last_directory",
    "set_value",
]
