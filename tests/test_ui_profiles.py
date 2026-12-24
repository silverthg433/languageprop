import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PyQt5.QtCore")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

QApplication = QtWidgets.QApplication
QSettings = QtCore.QSettings
Qt = QtCore.Qt

from languageprop.core.profiles import BUILTIN_PROFILES, ClassGroup, PhonemeProfile  # noqa: E402
from languageprop.ui.ui_profiles import (  # noqa: E402
    ProfileController,
    ProfileEditorDialog,
    ProfileManagerDialog,
    ProfileSelector,
    ProfileState,
    load_profile_state,
    save_profile_state,
)


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def store(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)


def test_default_state_uses_russian_profile(store):
    state = load_profile_state(store)

    assert state.enabled == ("Русский",)
    assert state.summary() == "Русский"
    assert state.resolved().names == ("Русский",)


def test_state_round_trip_with_custom_profile(store):
    custom = PhonemeProfile("Тест", (ClassGroup("P", ("п",)),), ("а",))
    save_profile_state(
        ProfileState(custom_profiles=(custom,), enabled=("Тест",), order=("Тест", "Русский")),
        store,
    )

    loaded = load_profile_state(store)

    assert loaded.custom_profiles == (custom,)
    assert loaded.enabled == ("Тест",)
    assert loaded.order[:2] == ("Тест", "Русский")
    assert loaded.resolved().consonants["П"] == "P"


def test_state_falls_back_when_enabled_profile_is_unknown(store):
    save_profile_state(ProfileState(enabled=("Неизвестный",)), store)

    state = load_profile_state(store)

    assert state.enabled == ("Русский",)


def test_state_ignores_broken_custom_json(store):
    store.setValue("profiles/custom", "{broken")
    store.sync()

    state = load_profile_state(store)

    assert state.custom_profiles == ()
    assert state.enabled == ("Русский",)


def test_controller_rejects_empty_selection(store):
    controller = ProfileController(store)

    with pytest.raises(ValueError, match="Выберите хотя бы один профиль"):
        controller.apply(ProfileState(enabled=()))


def test_controller_persists_applied_selection(store):
    controller = ProfileController(store)
    custom = PhonemeProfile("Мой", (ClassGroup("X", ("ц",)),), ("а",))

    controller.apply(ProfileState(custom_profiles=(custom,), enabled=("Мой",), order=("Мой", "Русский")))

    assert controller.summary == "Мой"
    assert controller.resolved.consonants["Ц"] == "X"
    assert load_profile_state(store).enabled == ("Мой",)


def test_manager_dialog_lists_builtin_profiles(app):
    dialog = ProfileManagerDialog(ProfileState())
    try:
        assert dialog.profile_list.count() == len(BUILTIN_PROFILES)
        assert "Русский" in dialog.class_view.toPlainText()
        assert "D1" in dialog.preview_result.text()
        assert "Русский" in dialog.result_state().enabled
    finally:
        dialog.close()


def test_manager_dialog_reports_empty_selection_status(app):
    dialog = ProfileManagerDialog(ProfileState())
    try:
        for index in range(dialog.profile_list.count()):
            dialog.profile_list.item(index).setCheckState(Qt.Unchecked)

        assert dialog._enabled_profiles() == []
        assert "Выберите хотя бы один профиль" in dialog.class_view.toPlainText()
    finally:
        dialog.close()


def test_editor_dialog_validates_empty_profile(app):
    dialog = ProfileEditorDialog(existing_names={"Русский"})
    try:
        assert dialog.class_table.rowCount() == 4
        assert not dialog.buttons.button(dialog.buttons.Save).isEnabled()
        assert "Укажите название профиля" in dialog.error_label.text()
    finally:
        dialog.close()


def test_editor_dialog_accepts_filled_profile(app):
    dialog = ProfileEditorDialog(existing_names={"Русский"})
    try:
        dialog.name_input.setText("Свой")
        dialog.class_table.item(0, 1).setText("п б")
        dialog.class_table.item(1, 1).setText("т д")
        dialog.class_table.item(2, 1).setText("с з")
        dialog.class_table.item(3, 1).setText("к г")
        dialog.vowels_input.setText("а о")

        assert dialog.buttons.button(dialog.buttons.Save).isEnabled()
        assert "D2" in dialog.preview_label.text()
    finally:
        dialog.close()


def test_selector_shows_active_profiles(app, store):
    controller = ProfileController(store)
    selector = ProfileSelector(controller)
    try:
        assert "Русский" in selector.summary_label.text()
    finally:
        selector.close()
