"""Smoke-тесты окон Qt на offscreen-платформе."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

from languageprop.app_info import APP_NAME, APP_VERSION  # noqa: E402
from languageprop.core.profiles import ClassGroup, PhonemeProfile  # noqa: E402
from languageprop.core.search_batch import PreparedDictionary  # noqa: E402
from languageprop.core.statistics_core import StatisticsAccumulator  # noqa: E402
from languageprop.ui import main  # noqa: E402
from languageprop.ui.linguist_searcher import BatchSearcherDialog, SearchWorker  # noqa: E402
from languageprop.ui.ui_profiles import ProfileState  # noqa: E402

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


def test_toponym_export_writes_statistics_sheets(app, tmp_path, monkeypatch):
    from openpyxl import load_workbook

    dialog = main.ToponymDialog()
    try:
        dialog.toponym_input.setText("молоко")
        dialog.candidates_input.setPlainText("молоко\nмолоток\nгород")
        dialog.compute_ranking()
        assert "Количественная статистика" in dialog.result_area.toPlainText()

        target = tmp_path / "ranking.xlsx"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(target), "Excel Files (*.xlsx)")),
        )
        dialog.export_results()

        workbook = load_workbook(target)
        assert workbook.sheetnames == [
            "Ranking",
            "Параметры",
            "Статистика P",
            "Статистика Lev",
            "Корни",
            "Статистика по топонимам",
        ]
        params = workbook["Параметры"]
        values = [row[0].value for row in params.iter_rows(min_row=2)]
        assert "База статистики" in values
    finally:
        dialog.close()


def test_batch_export_writes_statistics_sheets(app, tmp_path, monkeypatch):
    from openpyxl import load_workbook

    dialog = BatchSearcherDialog()
    try:
        dialog.toponyms = ["молоко"]
        dialog.all_results = [
            {
                "toponym": "молоко",
                "toponym_transformed": "молоко",
                "results": [
                    {
                        "word": "молоток",
                        "transformed": "молоток",
                        "ro": 0.9,
                        "lcs2": 0.85,
                        "lev": 0.8,
                        "rating": 2.55,
                        "length_ratio": 1.0,
                        "common_chars": 6,
                    }
                ],
                "timestamp": "2026-12-13 12:00:00",
                "transform_type": 0,
            }
        ]
        dialog.all_statistics = StatisticsAccumulator()
        dialog.all_statistics.add_pair("молоко", "молоток", "молоко", "молоток", 2.55)
        dialog.all_statistics.add_pair("молоко", "молоко", "молоко", "молоко", 3.0)
        dialog.elapsed_time = 1.0

        target = tmp_path / "batch.xlsx"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(target), "Excel Files (*.xlsx)")),
        )
        monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *args, **kwargs: None))
        dialog.export_all_results()

        workbook = load_workbook(target)
        assert "Статистика P" in workbook.sheetnames
        assert "Статистика по топонимам" in workbook.sheetnames
        params = workbook["Параметры"]
        values = [row[0].value for row in params.iter_rows(min_row=2)]
        assert "База статистики" in values
    finally:
        dialog.close()


def _batch_params(**overrides):
    params = {
        "ro_threshold": 0.0,
        "min_word_length": 3,
        "transform_type": 0,
        "top_n": 5,
        "max_layer2_candidates": 100,
        "exclude_similar": False,
        "use_rating_filter": False,
        "rating_threshold": 2.0,
        "collect_stats": True,
        "profile": None,
    }
    params.update(overrides)
    return params


def test_search_worker_prepares_dictionary_and_collects_statistics(app):
    dictionary = ["молоко", "молоток", "город"]

    worker = SearchWorker("молоко", dictionary, _batch_params())
    captured = []
    worker.finished.connect(captured.append)
    worker.run()

    assert captured, "worker emitted no results"
    assert captured[0][0]["word"] == "молоко"
    assert worker.prepared is not None
    assert worker.statistics.total_pairs == len(dictionary)


def test_search_worker_reuses_prepared_dictionary_and_can_skip_statistics(app):
    dictionary = ["молоко", "молоток", "город"]
    prepared = PreparedDictionary.build(dictionary, 0)

    worker = SearchWorker("молоко", dictionary, _batch_params(collect_stats=False), prepared)
    captured = []
    worker.finished.connect(captured.append)
    worker.run()

    assert worker.prepared is prepared
    assert captured and captured[0][0]["word"] == "молоко"
    assert worker.statistics.total_pairs == 0


def test_batch_dialog_reuses_prepared_dictionary_for_same_model_and_profile(app):
    dialog = BatchSearcherDialog()
    try:
        prepared = PreparedDictionary.build(["молоко"], 0)

        assert dialog._cached_prepared(_batch_params()) is None

        dialog._prepared_cache = (0, None, prepared)

        assert dialog._cached_prepared(_batch_params()) is prepared
        assert dialog._cached_prepared(_batch_params(transform_type=1)) is None
        assert dialog._cached_prepared(_batch_params(profile=object())) is None
    finally:
        dialog.close()
