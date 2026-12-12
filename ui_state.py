"""QSettings-backed persistence for window layout and user preferences."""

import os
from typing import Any

from PyQt5.QtCore import QByteArray, QSettings
from PyQt5.QtWidgets import QSplitter, QWidget

from app_info import APP_ID as APPLICATION
from app_info import APP_ORGANIZATION as ORGANIZATION


def app_settings() -> QSettings:
    """Return the application-wide INI settings store."""

    return QSettings(QSettings.IniFormat, QSettings.UserScope, ORGANIZATION, APPLICATION)


def _resolve(store: QSettings | None) -> QSettings:
    return store if store is not None else app_settings()


def _restore_byte_array(value: Any) -> QByteArray | None:
    if isinstance(value, QByteArray) and not value.isEmpty():
        return value
    return None


def restore_geometry(widget: QWidget, key: str, store: QSettings | None = None) -> bool:
    """Restore a widget geometry saved under ``geometry/<key>``."""

    state = _restore_byte_array(_resolve(store).value(f"geometry/{key}"))
    if state is None:
        return False
    return widget.restoreGeometry(state)


def save_geometry(widget: QWidget, key: str, store: QSettings | None = None) -> None:
    """Persist a widget geometry under ``geometry/<key>``."""

    _resolve(store).setValue(f"geometry/{key}", widget.saveGeometry())


def restore_splitter(splitter: QSplitter, key: str, store: QSettings | None = None) -> bool:
    """Restore splitter sizes saved under ``splitter/<key>``."""

    state = _restore_byte_array(_resolve(store).value(f"splitter/{key}"))
    if state is None:
        return False
    return splitter.restoreState(state)


def save_splitter(splitter: QSplitter, key: str, store: QSettings | None = None) -> None:
    """Persist splitter sizes under ``splitter/<key>``."""

    _resolve(store).setValue(f"splitter/{key}", splitter.saveState())


def get_value(key: str, default: Any = None, store: QSettings | None = None) -> Any:
    return _resolve(store).value(key, default)


def set_value(key: str, value: Any, store: QSettings | None = None) -> None:
    _resolve(store).setValue(key, value)


def get_int(key: str, default: int = 0, store: QSettings | None = None) -> int:
    """Read an integer, falling back to ``default`` for malformed values."""

    try:
        return int(get_value(key, default, store))
    except (TypeError, ValueError):
        return default


def get_float(key: str, default: float = 0.0, store: QSettings | None = None) -> float:
    """Read a float, falling back to ``default`` for malformed values."""

    try:
        return float(get_value(key, default, store))
    except (TypeError, ValueError):
        return default


def get_bool(key: str, default: bool = False, store: QSettings | None = None) -> bool:
    """Read a boolean from QSettings, accepting textual values."""

    value = get_value(key, default, store)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def get_last_directory(key: str, store: QSettings | None = None) -> str:
    """Return the last directory remembered for a file role."""

    return str(get_value(f"paths/{key}", "", store))


def set_last_directory(key: str, directory: str, store: QSettings | None = None) -> None:
    """Remember a directory for a file role."""

    if directory:
        set_value(f"paths/{key}", directory, store)


def remember_file(key: str, file_path: str, store: QSettings | None = None) -> None:
    """Remember the directory of a selected file."""

    set_last_directory(key, os.path.dirname(file_path), store)


def get_recent_files(key: str, store: QSettings | None = None) -> list[str]:
    """Return recently used files for a role, newest first."""

    raw = get_value(f"recent/{key}", [], store)
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw if item]
    return []


def add_recent_file(key: str, file_path: str, limit: int = 5, store: QSettings | None = None) -> list[str]:
    """Add a file to a role's recent list, moving it to the front."""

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
