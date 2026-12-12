"""Smoke tests for the Qt windows built with the offscreen platform plugin."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

import main  # noqa: E402
from linguist_searcher import BatchSearcherDialog  # noqa: E402

QApplication = QtWidgets.QApplication
QScrollArea = QtWidgets.QScrollArea
QSplitter = QtWidgets.QSplitter
QWidget = QtWidgets.QWidget


@pytest.fixture(scope="module")
def app():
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
        assert app.styleSheet() == main.APP_STYLESHEET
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

        dialog.resize(dialog.minimumSize())
        dialog.show()
        app.processEvents()
        assert dialog.isVisible()
    finally:
        dialog.close()
