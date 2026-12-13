"""Smoke tests for the Qt windows built with the offscreen platform plugin."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

import main  # noqa: E402
from app_info import APP_NAME, APP_VERSION  # noqa: E402
from linguist_searcher import BatchSearcherDialog  # noqa: E402
from profiles import ClassGroup, PhonemeProfile  # noqa: E402
from ui_profiles import ProfileState  # noqa: E402

QApplication = QtWidgets.QApplication
QScrollArea = QtWidgets.QScrollArea
QSplitter = QtWidgets.QSplitter
QWidget = QtWidgets.QWidget


@pytest.fixture(scope="module", autouse=True)
def isolated_settings(tmp_path_factory):
    settings_dir = tmp_path_factory.mktemp("settings")
    QtCore = pytest.importorskip("PyQt5.QtCore")
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(settings_dir))
    return settings_dir


@pytest.fixture(scope="module")
def app(isolated_settings):
    application = QApplication.instance() or QApplication([])
    application.setStyle("Fusion")
    application.setStyleSheet(main.APP_STYLESHEET)
    return application


def _first_scroll_area(widget):
    areas = widget.findChildren(QScrollArea)
    assert areas, "dialog content must be wrapped in a QScrollArea"
    return areas[0]


def test_main_window_builds(app):
    window = main.WordProcessingApp()
    try:
        assert window.objectName() == "appRoot"
        assert window.windowTitle() == "Помощник лингвиста"
        assert window.process_button.objectName() == "primaryButton"
        assert window.findChild(QSplitter) is not None
        assert window.load_button1.isEnabled()
        assert window.transform_combo.count() == 4
        assert window.metric_combo.count() == 6
        assert window.words_area1.acceptDrops()
        assert window.words_area2.acceptDrops()
        assert app.styleSheet() == main.APP_STYLESHEET
        assert window.menu_bar is not None
        assert window.profile_selector is not None
        assert "Русский" in window.profile_selector.summary_label.text()
        assert window.profiles_action.text() == "Профили классов…"
        assert window.load_a_action.shortcut().toString() == "Ctrl+O"
        assert window.load_b_action.shortcut().toString() == "Ctrl+Shift+O"
        assert window.process_action.shortcut().toString() == "F5"
        assert window.about_action.text() == "О программе"
    finally:
        window.close()


def test_toponym_dialog_is_scrollable(app):
    dialog = main.ToponymDialog()
    try:
        scroll = _first_scroll_area(dialog)
        assert scroll.widgetResizable()
        assert dialog.findChild(QWidget, "dialogContent") is not None
        assert dialog.compute_button.isEnabled()
        assert not dialog.export_button.isEnabled()
        assert dialog.profile_selector is not None

        dialog.resize(dialog.minimumSize())
        dialog.show()
        app.processEvents()
        assert dialog.isVisible()
    finally:
        dialog.close()


def test_batch_dialog_is_scrollable(app):
    dialog = BatchSearcherDialog()
    try:
        scroll = _first_scroll_area(dialog)
        assert scroll.widgetResizable()
        assert dialog.findChild(QWidget, "dialogContent") is not None
        assert not dialog.start_button.isEnabled()
        assert dialog.start_button.objectName() == "primaryButton"
        assert dialog.ro_threshold.value() == pytest.approx(0.7)
        assert dialog.dict_label.acceptDrops()
        assert dialog.toponyms_label.acceptDrops()
        assert dialog.profile_selector is not None

        dialog.resize(dialog.minimumSize())
        dialog.show()
        app.processEvents()
        assert dialog.isVisible()
    finally:
        dialog.close()


def test_run_self_test_writes_marker(tmp_path, monkeypatch):
    marker = tmp_path / "marker.txt"
    monkeypatch.setenv("LINGUIST_SELFTEST_MARKER", str(marker))

    assert main.run_self_test() == 0
    assert marker.read_text(encoding="utf-8") == "ok"


def test_info_dialog_renders_about_content(app):
    body = f"Версия {APP_VERSION}\n\nОписание приложения."
    dialog = main.InfoDialog("О программе", APP_NAME, body)
    try:
        assert dialog.windowTitle() == "О программе"
        assert dialog.heading_label.text() == APP_NAME
        assert dialog.body_label.text() == body
        assert dialog.close_button.text() == "Закрыть"
    finally:
        dialog.close()


def test_loading_list_updates_recent_menu(app, tmp_path):
    path = tmp_path / "words.csv"
    path.write_text("слово\n", encoding="utf-8")

    window = main.WordProcessingApp()
    try:
        window._load_word_list(str(path), 1)

        actions = window.recent_a_menu.actions()
        assert actions
        assert actions[0].text() == "words.csv"
        assert actions[0].toolTip() == os.path.abspath(str(path))
    finally:
        window.close()


def test_active_alphabet_follows_transform_model(app):
    window = main.WordProcessingApp()
    try:
        window.update_transform_type(2)

        alphabet = window.active_alphabet()
        assert "p" in alphabet
        assert "h" not in alphabet
        assert "а" not in alphabet
    finally:
        window.update_transform_type(0)
        window.close()


def test_main_window_transform_uses_active_profile(app):
    window = main.WordProcessingApp()
    custom = PhonemeProfile("Тест-окно", (ClassGroup("X", ("ц",)),), ("а",))
    try:
        window.profile_controller.apply(ProfileState(custom_profiles=(custom,), enabled=("Тест-окно",)))
        assert window.dolgopolsky_transform("ца", 2) == "X"
        assert "Тест-окно" in window.profile_selector.summary_label.text()
    finally:
        window.profile_controller.apply(ProfileState())
        window.close()
