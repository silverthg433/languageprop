import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

Qt = pytest.importorskip("PyQt5.QtCore")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

QSettings = Qt.QSettings
Qt_ = Qt.Qt
QLabel = QtWidgets.QLabel
QSplitter = QtWidgets.QSplitter
QWidget = QtWidgets.QWidget

from languageprop.ui.ui_state import (  # noqa: E402
    add_recent_file,
    get_bool,
    get_float,
    get_int,
    get_last_directory,
    get_recent_files,
    get_value,
    remember_file,
    restore_geometry,
    restore_splitter,
    save_geometry,
    save_splitter,
    set_last_directory,
    set_value,
)


@pytest.fixture(scope="module", autouse=True)
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def store(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)


def test_geometry_round_trip(store):
    original = QWidget()
    original.resize(640, 480)

    save_geometry(original, "main", store)

    restored = QWidget()
    assert restore_geometry(restored, "main", store)
    assert restored.size() == original.size()


def test_geometry_missing_key_returns_false(store):
    assert not restore_geometry(QWidget(), "missing", store)


def test_splitter_round_trip(store):
    original = QSplitter(Qt_.Horizontal)
    original.addWidget(QLabel("left"))
    original.addWidget(QLabel("right"))
    original.setSizes([120, 240])

    save_splitter(original, "main", store)

    restored = QSplitter(Qt_.Horizontal)
    restored.addWidget(QLabel("left"))
    restored.addWidget(QLabel("right"))
    assert restore_splitter(restored, "main", store)
    assert restored.sizes() == original.sizes()


def test_splitter_missing_key_returns_false(store):
    splitter = QSplitter(Qt_.Horizontal)
    assert not restore_splitter(splitter, "missing", store)


def test_value_helpers_round_trip(store):
    set_value("params/transform", 2, store)
    set_value("params/exclude", False, store)

    assert get_value("params/transform", 0, store) == 2
    assert get_value("params/exclude", True, store) is False
    assert get_value("params/missing", "fallback", store) == "fallback"


def test_typed_getters_fall_back_for_malformed_values(store):
    assert get_int("params/missing", 7, store) == 7
    assert get_float("params/missing", 0.5, store) == 0.5

    set_value("params/bad_int", "not-a-number", store)
    set_value("params/bad_float", "not-a-number", store)
    assert get_int("params/bad_int", 3, store) == 3
    assert get_float("params/bad_float", 1.5, store) == 1.5


def test_get_bool_accepts_textual_values(store):
    for key, value in {"a": "true", "b": "TRUE", "c": "yes", "d": "on", "e": 1}.items():
        set_value(f"bool/{key}", value, store)
        assert get_bool(f"bool/{key}", False, store) is True

    for key, value in {"a": "false", "b": "0", "c": "", "d": 0}.items():
        set_value(f"bool/false_{key}", value, store)
        assert get_bool(f"bool/false_{key}", True, store) is False

    assert get_bool("bool/missing", True, store) is True


def test_last_directory_helpers(store):
    set_last_directory("list_a", r"C:\data", store)
    assert get_last_directory("list_a", store) == r"C:\data"
    assert get_last_directory("list_b", store) == ""


def test_remember_file_stores_parent_directory(store):
    path = os.path.join("C:", "data", "words.xlsx")
    remember_file("dictionary", path, store)

    assert get_last_directory("dictionary", store) == os.path.dirname(path)


def test_recent_files_are_newest_first_without_duplicates(store, tmp_path):
    first = tmp_path / "first.xlsx"
    second = tmp_path / "second.xlsx"

    add_recent_file("list_a", str(first), store=store)
    add_recent_file("list_a", str(second), store=store)
    add_recent_file("list_a", str(first), store=store)

    recent = get_recent_files("list_a", store)
    assert [os.path.basename(path) for path in recent] == ["first.xlsx", "second.xlsx"]


def test_recent_files_honor_limit(store, tmp_path):
    for index in range(7):
        add_recent_file("list_a", str(tmp_path / f"{index}.xlsx"), limit=5, store=store)

    recent = get_recent_files("list_a", store)
    assert len(recent) == 5
    assert os.path.basename(recent[0]) == "6.xlsx"


def test_recent_files_normalize_single_stored_string(store):
    set_value("recent/list_b", r"C:\data\only.xlsx", store)

    assert get_recent_files("list_b", store) == [r"C:\data\only.xlsx"]
    assert get_recent_files("list_missing", store) == []
