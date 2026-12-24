"""Виджеты Qt для выбора, редактирования и сохранения профилей фонемных классов."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from html import escape
from typing import Any

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from languageprop.core.dolgopolsky import transform
from languageprop.core.profiles import (
    BUILTIN_PROFILES,
    DEFAULT_PROFILE_NAME,
    ClassGroup,
    PhonemeProfile,
    ResolvedProfile,
    parse_letters,
    profiles_from_json,
    profiles_to_json,
    resolve_profiles,
    validate_profile,
)
from languageprop.ui.ui_state import get_value, set_value

logger = logging.getLogger(__name__)

PROFILE_NONE_MESSAGE = "Выберите хотя бы один профиль."


@dataclass
class ProfileState:
    """Сохраняемая конфигурация профилей приложения."""

    custom_profiles: tuple[PhonemeProfile, ...] = ()
    enabled: tuple[str, ...] = (DEFAULT_PROFILE_NAME,)
    order: tuple[str, ...] = ()
    overrides: dict[str, str] = field(default_factory=dict)

    def all_profiles(self) -> list[PhonemeProfile]:
        by_name = {profile.name: profile for profile in (*BUILTIN_PROFILES, *self.custom_profiles)}
        ordered: list[PhonemeProfile] = []
        for name in self.order:
            profile = by_name.pop(name, None)
            if profile is not None:
                ordered.append(profile)
        ordered.extend(by_name.values())
        return ordered

    def enabled_profiles(self) -> list[PhonemeProfile]:
        enabled = set(self.enabled)
        return [profile for profile in self.all_profiles() if profile.name in enabled]

    def resolved(self) -> ResolvedProfile:
        return resolve_profiles(self.enabled_profiles(), self.overrides)

    def summary(self) -> str:
        names = [profile.name for profile in self.enabled_profiles()]
        return ", ".join(names) if names else "не выбраны"

    def normalized(self) -> ProfileState:
        profiles = self.all_profiles()
        names = [profile.name for profile in profiles]
        order: list[str] = []
        for name in self.order:
            if name in names and name not in order:
                order.append(name)
        for name in names:
            if name not in order:
                order.append(name)
        enabled = tuple(name for name in order if name in set(self.enabled))
        return ProfileState(
            custom_profiles=tuple(self.custom_profiles),
            enabled=enabled,
            order=tuple(order),
            overrides=dict(self.overrides),
        )


def _as_name_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        value = raw.strip()
        if not value:
            return []
        if value.startswith("["):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, list):
                return [str(item) for item in decoded if str(item)]
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw if str(item)]
    return []


def load_profile_state(store=None) -> ProfileState:
    """Загружает профили, выбор и переопределения из ``QSettings``."""

    raw_custom = get_value("profiles/custom", "", store)
    try:
        custom = profiles_from_json(raw_custom)
    except ValueError as exc:
        logger.warning("Ignoring broken custom profiles: %s", exc)
        custom = []

    builtin_names = {profile.name for profile in BUILTIN_PROFILES}
    deduped: list[PhonemeProfile] = []
    seen: set[str] = set()
    for profile in custom:
        if profile.name in builtin_names or profile.name in seen:
            continue
        seen.add(profile.name)
        deduped.append(profile)

    order = _as_name_list(get_value("profiles/order", [], store))
    enabled = _as_name_list(get_value("profiles/enabled", [], store))

    raw_overrides = get_value("profiles/overrides", "", store)
    overrides: dict[str, str] = {}
    if isinstance(raw_overrides, str) and raw_overrides.strip():
        try:
            decoded = json.loads(raw_overrides)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            overrides = {str(key): str(value) for key, value in decoded.items()}

    state = ProfileState(
        custom_profiles=tuple(deduped),
        enabled=tuple(enabled),
        order=tuple(order),
        overrides=overrides,
    ).normalized()

    known = {profile.name for profile in state.all_profiles()}
    if not state.enabled or not any(name in known for name in state.enabled):
        state = ProfileState(
            custom_profiles=state.custom_profiles,
            enabled=(DEFAULT_PROFILE_NAME,),
            order=state.order,
            overrides=state.overrides,
        ).normalized()
    return state


def save_profile_state(state: ProfileState, store=None) -> None:
    """Сохраняет конфигурацию профилей в ``QSettings``."""

    state = state.normalized()
    set_value("profiles/custom", profiles_to_json(state.custom_profiles), store)
    set_value("profiles/enabled", list(state.enabled), store)
    set_value("profiles/order", list(state.order), store)
    set_value("profiles/overrides", json.dumps(state.overrides, ensure_ascii=False), store)


class ProfileController(QObject):
    """Общий источник истины для текущей конфигурации профилей."""

    changed = pyqtSignal()

    def __init__(self, store=None, parent=None):
        super().__init__(parent)
        self._store = store
        self._state = load_profile_state(store)
        self._resolved: ResolvedProfile | None = None

    @property
    def state(self) -> ProfileState:
        return self._state

    @property
    def resolved(self) -> ResolvedProfile:
        if self._resolved is None:
            self._resolved = self._state.resolved()
        return self._resolved

    @property
    def summary(self) -> str:
        return self._state.summary()

    def apply(self, state: ProfileState) -> None:
        normalized = state.normalized()
        if not normalized.enabled:
            raise ValueError(PROFILE_NONE_MESSAGE)
        self._state = normalized
        self._resolved = None
        save_profile_state(normalized, self._store)
        self.changed.emit()


class ProfileSelector(QWidget):
    """Компактная сводка профиля с кнопкой открытия менеджера."""

    def __init__(self, controller: ProfileController | None = None, parent=None):
        super().__init__(parent)
        self.controller = controller or ProfileController(parent=self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.summary_label = QLabel()
        self.summary_label.setObjectName("profileSummary")
        self.summary_label.setMinimumWidth(220)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.summary_label, 1)

        self.configure_button = QPushButton("Настроить…")
        self.configure_button.setToolTip("Включить, отключить или отредактировать профили классов")
        self.configure_button.clicked.connect(self.open_manager)
        layout.addWidget(self.configure_button)

        self.controller.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        summary = self.controller.summary
        self.summary_label.setText(f"Профили: {summary}")
        self.summary_label.setToolTip(summary)

    def open_manager(self) -> None:
        dialog = ProfileManagerDialog(self.controller.state, self)
        if dialog.exec_() == QDialog.Accepted:
            try:
                self.controller.apply(dialog.result_state())
            except ValueError:
                QMessageBox.warning(self, "Профили классов", PROFILE_NONE_MESSAGE)


class ProfileManagerDialog(QDialog):
    """Список профилей с флажками, содержимым классов и предпросмотром."""

    def __init__(self, state: ProfileState, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Профили классов")
        self.resize(1040, 720)
        self.setMinimumSize(860, 560)

        self._custom = list(state.custom_profiles)
        self._enabled = set(state.enabled)
        self._order = list(state.order)
        self._overrides = dict(state.overrides)
        self._result: ProfileState | None = None
        self._updating = False

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title = QLabel("Профили классов")
        title.setObjectName("appTitle")
        layout.addWidget(title)

        hint = QLabel(
            "Отметьте профили, которые нужно использовать. Содержимое классов и "
            "предпросмотр обновляются сразу; порядок списка задаёт приоритет при конфликтах."
        )
        hint.setWordWrap(True)
        hint.setObjectName("appSubtitle")
        layout.addWidget(hint)

        columns = QHBoxLayout()
        columns.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(6)
        left.addWidget(QLabel("Профили:"))
        self.profile_list = QListWidget()
        self.profile_list.setObjectName("profileList")
        self.profile_list.itemChanged.connect(self._on_item_changed)
        self.profile_list.currentRowChanged.connect(self._update_buttons)
        left.addWidget(self.profile_list, 1)

        reorder = QHBoxLayout()
        self.up_button = QPushButton("Вверх")
        self.up_button.clicked.connect(lambda: self._move_profile(-1))
        self.down_button = QPushButton("Вниз")
        self.down_button.clicked.connect(lambda: self._move_profile(1))
        reorder.addWidget(self.up_button)
        reorder.addWidget(self.down_button)
        left.addLayout(reorder)

        custom_buttons = QGridLayout()
        self.new_button = QPushButton("Новый профиль…")
        self.new_button.clicked.connect(self._new_profile)
        self.duplicate_button = QPushButton("Дублировать")
        self.duplicate_button.clicked.connect(self._duplicate_profile)
        self.edit_button = QPushButton("Редактировать…")
        self.edit_button.clicked.connect(self._edit_profile)
        self.delete_button = QPushButton("Удалить")
        self.delete_button.clicked.connect(self._delete_profile)
        custom_buttons.addWidget(self.new_button, 0, 0)
        custom_buttons.addWidget(self.duplicate_button, 0, 1)
        custom_buttons.addWidget(self.edit_button, 1, 0)
        custom_buttons.addWidget(self.delete_button, 1, 1)
        left.addLayout(custom_buttons)

        io_buttons = QHBoxLayout()
        self.import_button = QPushButton("Импорт…")
        self.import_button.clicked.connect(self._import_profiles)
        self.export_button = QPushButton("Экспорт…")
        self.export_button.clicked.connect(self._export_profiles)
        io_buttons.addWidget(self.import_button)
        io_buttons.addWidget(self.export_button)
        left.addLayout(io_buttons)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(QLabel("Содержимое классов:"))
        self.class_view = QTextBrowser()
        self.class_view.setObjectName("profileClassView")
        self.class_view.setOpenExternalLinks(False)
        right.addWidget(self.class_view, 1)

        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("Предпросмотр:"))
        self.preview_input = QLineEdit("молоко")
        self.preview_input.setPlaceholderText("Введите слово")
        self.preview_input.textChanged.connect(self._refresh_preview)
        preview_row.addWidget(self.preview_input, 1)
        right.addLayout(preview_row)

        self.preview_result = QLabel()
        self.preview_result.setObjectName("profilePreview")
        self.preview_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.preview_result.setWordWrap(True)
        right.addWidget(self.preview_result)

        columns.addLayout(left, 2)
        columns.addLayout(right, 3)
        layout.addLayout(columns, 1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Применить")
        self.buttons.button(QDialogButtonBox.Cancel).setText("Отмена")
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.setLayout(layout)
        self._refresh_profile_list()
        self._refresh_preview()

    # -- список профилей ----------------------------------------------

    def _all_profiles(self) -> list[PhonemeProfile]:
        return ProfileState(
            custom_profiles=tuple(self._custom),
            enabled=tuple(self._enabled),
            order=tuple(self._order),
            overrides=self._overrides,
        ).all_profiles()

    def _refresh_profile_list(self) -> None:
        selected = self._selected_name()
        self._updating = True
        self.profile_list.clear()
        for profile in self._all_profiles():
            suffix = "  · встроенный" if profile.builtin else "  · свой"
            item = QListWidgetItem(f"{profile.name}{suffix}")
            item.setData(Qt.UserRole, profile.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if profile.name in self._enabled else Qt.Unchecked)
            self.profile_list.addItem(item)
            if profile.name == selected:
                self.profile_list.setCurrentItem(item)
        self._updating = False
        if self.profile_list.currentRow() < 0 and self.profile_list.count():
            self.profile_list.setCurrentRow(0)
        self._order = [profile.name for profile in self._all_profiles()]
        self._update_buttons()

    def _selected_name(self) -> str | None:
        item = self.profile_list.currentItem()
        return str(item.data(Qt.UserRole)) if item is not None else None

    def _selected_profile(self) -> PhonemeProfile | None:
        name = self._selected_name()
        if name is None:
            return None
        for profile in self._all_profiles():
            if profile.name == name:
                return profile
        return None

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._updating:
            return
        name = str(item.data(Qt.UserRole))
        if item.checkState() == Qt.Checked:
            self._enabled.add(name)
        else:
            self._enabled.discard(name)
        self._refresh_preview()

    def _update_buttons(self) -> None:
        profile = self._selected_profile()
        is_custom = profile is not None and not profile.builtin
        self.up_button.setEnabled(self.profile_list.currentRow() > 0)
        self.down_button.setEnabled(0 <= self.profile_list.currentRow() < self.profile_list.count() - 1)
        self.edit_button.setEnabled(is_custom)
        self.delete_button.setEnabled(is_custom)

    def _move_profile(self, delta: int) -> None:
        row = self.profile_list.currentRow()
        target = row + delta
        if row < 0 or not (0 <= target < self.profile_list.count()):
            return
        item = self.profile_list.takeItem(row)
        self.profile_list.insertItem(target, item)
        self.profile_list.setCurrentRow(target)
        self._order = [
            str(self.profile_list.item(index).data(Qt.UserRole)) for index in range(self.profile_list.count())
        ]
        self._refresh_preview()

    # -- действия с пользовательским профилем ------------------------

    def _existing_names(self, exclude: str | None = None) -> set[str]:
        names = {profile.name.lower() for profile in (*BUILTIN_PROFILES, *self._custom)}
        if exclude:
            names.discard(exclude.lower())
        return names

    def _new_profile(self) -> None:
        dialog = ProfileEditorDialog(existing_names=self._existing_names(), parent=self)
        if dialog.exec_() != QDialog.Accepted or dialog.profile is None:
            return
        profile = dialog.profile
        self._custom.append(profile)
        self._enabled.add(profile.name)
        self._order.append(profile.name)
        self._refresh_profile_list()
        self._refresh_preview()

    def _duplicate_profile(self) -> None:
        profile = self._selected_profile()
        if profile is None:
            return
        existing = self._existing_names()
        name = _unique_name(f"{profile.name} (копия)", existing)
        copy = PhonemeProfile(
            name=name,
            classes=profile.classes,
            vowels=profile.vowels,
            builtin=False,
            description=profile.description,
        )
        dialog = ProfileEditorDialog(profile=copy, existing_names=existing, parent=self)
        if dialog.exec_() != QDialog.Accepted or dialog.profile is None:
            return
        new_profile = dialog.profile
        self._custom.append(new_profile)
        self._enabled.add(new_profile.name)
        self._order.append(new_profile.name)
        self._refresh_profile_list()
        self._refresh_preview()

    def _edit_profile(self) -> None:
        profile = self._selected_profile()
        if profile is None or profile.builtin:
            return
        dialog = ProfileEditorDialog(
            profile=profile,
            existing_names=self._existing_names(exclude=profile.name),
            parent=self,
        )
        if dialog.exec_() != QDialog.Accepted or dialog.profile is None:
            return
        updated = dialog.profile
        for index, current in enumerate(self._custom):
            if current.name == profile.name:
                self._custom[index] = updated
                break
        if profile.name != updated.name:
            self._enabled.discard(profile.name)
            self._enabled.add(updated.name)
            self._overrides = {}
            self._order = [updated.name if name == profile.name else name for name in self._order]
        self._refresh_profile_list()
        self._refresh_preview()

    def _delete_profile(self) -> None:
        profile = self._selected_profile()
        if profile is None or profile.builtin:
            return
        answer = QMessageBox.question(
            self,
            "Удалить профиль",
            f"Удалить профиль «{profile.name}»?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._custom = [current for current in self._custom if current.name != profile.name]
        self._enabled.discard(profile.name)
        self._order = [name for name in self._order if name != profile.name]
        self._refresh_profile_list()
        self._refresh_preview()

    def _import_profiles(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Импорт профилей",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if not file_path:
            return
        try:
            with open(file_path, encoding="utf-8") as handle:
                imported = profiles_from_json(handle.read())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Импорт профилей", f"Не удалось прочитать файл:\n{exc}")
            return

        existing = self._existing_names()
        added = 0
        for profile in imported:
            errors = validate_profile(profile)
            if errors:
                continue
            name = profile.name
            if name.lower() in existing:
                name = _unique_name(name, existing)
            copied = PhonemeProfile(
                name=name,
                classes=profile.classes,
                vowels=profile.vowels,
                builtin=False,
                description=profile.description,
            )
            self._custom.append(copied)
            self._enabled.add(name)
            self._order.append(name)
            existing.add(name.lower())
            added += 1

        if not added:
            QMessageBox.warning(
                self,
                "Импорт профилей",
                "В файле не найдено корректных профилей с уникальными названиями.",
            )
        else:
            self._refresh_profile_list()
            self._refresh_preview()

    def _export_profiles(self) -> None:
        if not self._custom:
            QMessageBox.information(self, "Экспорт профилей", "Нет пользовательских профилей для экспорта.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт профилей",
            "profiles.json",
            "JSON Files (*.json)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".json"):
            file_path += ".json"
        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write(profiles_to_json(self._custom))
        except OSError as exc:
            QMessageBox.critical(self, "Экспорт профилей", f"Не удалось сохранить файл:\n{exc}")

    # -- содержимое и предпросмотр -----------------------------------

    def _refresh_preview(self) -> None:
        selected = self._enabled_profiles()
        if not selected:
            self.class_view.setHtml(f'<p style="color:#b00020;font-weight:600">{escape(PROFILE_NONE_MESSAGE)}</p>')
            self.preview_result.setText("—")
            return

        resolved = resolve_profiles(selected, self._overrides)
        parts: list[str] = []
        for profile in selected:
            parts.append(f"<h3>{escape(profile.name)}</h3>")
            if profile.description:
                parts.append(f'<p style="color:#52606d">{escape(profile.description)}</p>')
            parts.append("<p>")
            for group in profile.classes:
                parts.append(f"<b>{escape(group.token)}</b>: {escape(' '.join(group.letters))}<br>")
            parts.append(f"<b>{escape(resolved.vowel_token)}</b>: {escape(' '.join(profile.vowels))}</p>")

        parts.append("<h3>Итоговый набор</h3><p>")
        by_token: dict[str, list[str]] = {}
        for sequence, token in resolved.consonants.items():
            by_token.setdefault(token, []).append(sequence.lower())
        for sequence in sorted(resolved.vowels):
            by_token.setdefault(resolved.vowel_token, []).append(sequence.lower())
        for token in resolved.tokens:
            letters = sorted(by_token.get(token, []))
            parts.append(f"<b>{escape(token)}</b>: {escape(' '.join(letters))}<br>")

        if resolved.conflicts:
            parts.append('</p><h3 style="color:#b00020">Конфликты</h3><ul>')
            for conflict in resolved.conflicts:
                parts.append(
                    "<li>"
                    f"«{escape(conflict.sequence)}»: "
                    f"{escape(conflict.existing_profile)} → {escape(conflict.existing_token)}, "
                    f"{escape(conflict.incoming_profile)} → {escape(conflict.incoming_token)}"
                    "</li>"
                )
            parts.append("</ul><p>")
        else:
            parts.append("</p>")

        self.class_view.setHtml("".join(parts))

        word = self.preview_input.text().strip()
        if not word:
            self.preview_result.setText("—")
            return
        outputs = [transform(word, model, resolved) for model in range(4)]
        self.preview_result.setText("   ".join(f"D{index}: {value or '∅'}" for index, value in enumerate(outputs)))

    def _enabled_profiles(self) -> list[PhonemeProfile]:
        enabled = set(self._enabled)
        return [profile for profile in self._all_profiles() if profile.name in enabled]

    # -- результат ----------------------------------------------------

    def _apply(self) -> None:
        enabled = tuple(profile.name for profile in self._enabled_profiles())
        if not enabled:
            QMessageBox.warning(self, "Профили классов", PROFILE_NONE_MESSAGE)
            return
        self._result = ProfileState(
            custom_profiles=tuple(self._custom),
            enabled=enabled,
            order=tuple(self._order),
            overrides=dict(self._overrides),
        ).normalized()
        self.accept()

    def result_state(self) -> ProfileState:
        if self._result is not None:
            return self._result
        return ProfileState(
            custom_profiles=tuple(self._custom),
            enabled=tuple(self._enabled),
            order=tuple(self._order),
            overrides=dict(self._overrides),
        ).normalized()


class ProfileEditorDialog(QDialog):
    """Редактор одного пользовательского профиля."""

    def __init__(
        self,
        profile: PhonemeProfile | None = None,
        existing_names: set[str] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Профиль классов")
        self.resize(720, 620)
        self.setMinimumSize(600, 480)
        self._existing_names = existing_names or set()
        self._original_name = profile.name if profile is not None else None
        self._updating = False
        self.profile: PhonemeProfile | None = None

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title = QLabel("Профиль классов")
        title.setObjectName("appTitle")
        layout.addWidget(title)

        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.addWidget(QLabel("Название:"), 0, 0)
        self.name_input = QLineEdit(profile.name if profile is not None else "")
        self.name_input.textChanged.connect(self._refresh_preview)
        form.addWidget(self.name_input, 0, 1)
        layout.addLayout(form)

        layout.addWidget(QLabel("Классы (токен и буквы или диграфы через пробел):"))
        self.class_table = QTableWidget(0, 2)
        self.class_table.setHorizontalHeaderLabels(["Класс", "Буквы"])
        self.class_table.horizontalHeader().setStretchLastSection(True)
        self.class_table.verticalHeader().setVisible(False)
        self.class_table.itemChanged.connect(self._refresh_preview)
        layout.addWidget(self.class_table, 1)

        table_buttons = QHBoxLayout()
        self.add_row_button = QPushButton("Добавить класс")
        self.add_row_button.clicked.connect(self._add_row)
        self.remove_row_button = QPushButton("Удалить класс")
        self.remove_row_button.clicked.connect(self._remove_row)
        table_buttons.addWidget(self.add_row_button)
        table_buttons.addWidget(self.remove_row_button)
        table_buttons.addStretch()
        layout.addLayout(table_buttons)

        vowels_form = QGridLayout()
        vowels_form.setHorizontalSpacing(10)
        vowels_form.setVerticalSpacing(8)
        vowels_form.addWidget(QLabel("Гласные:"), 0, 0)
        self.vowels_input = QLineEdit(" ".join(profile.vowels) if profile is not None else "")
        self.vowels_input.textChanged.connect(self._refresh_preview)
        vowels_form.addWidget(self.vowels_input, 0, 1)
        layout.addLayout(vowels_form)

        preview_form = QGridLayout()
        preview_form.setHorizontalSpacing(10)
        preview_form.setVerticalSpacing(8)
        preview_form.addWidget(QLabel("Предпросмотр:"), 0, 0)
        self.preview_input = QLineEdit("молоко")
        self.preview_input.textChanged.connect(self._refresh_preview)
        preview_form.addWidget(self.preview_input, 0, 1)
        layout.addLayout(preview_form)

        self.preview_label = QLabel()
        self.preview_label.setObjectName("profilePreview")
        self.preview_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.preview_label.setWordWrap(True)
        layout.addWidget(self.preview_label)

        self.error_label = QLabel()
        self.error_label.setObjectName("profileError")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Save).setText("Сохранить")
        self.buttons.button(QDialogButtonBox.Cancel).setText("Отмена")
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.setLayout(layout)

        if profile is not None:
            for group in profile.classes:
                self._add_row(group.token, " ".join(group.letters))
        else:
            self._add_row("P", "")
            self._add_row("T", "")
            self._add_row("S", "")
            self._add_row("K", "")
        self._refresh_preview()

    def _add_row(self, token: str = "", letters: str = "") -> None:
        self._updating = True
        row = self.class_table.rowCount()
        self.class_table.insertRow(row)
        self.class_table.setItem(row, 0, QTableWidgetItem(token))
        self.class_table.setItem(row, 1, QTableWidgetItem(letters))
        self._updating = False
        self._refresh_preview()

    def _remove_row(self) -> None:
        row = self.class_table.currentRow()
        if row >= 0:
            self.class_table.removeRow(row)
            self._refresh_preview()

    def _collect(self) -> PhonemeProfile:
        classes: list[ClassGroup] = []
        for row in range(self.class_table.rowCount()):
            token_item = self.class_table.item(row, 0)
            letters_item = self.class_table.item(row, 1)
            token = token_item.text() if token_item is not None else ""
            letters = letters_item.text() if letters_item is not None else ""
            classes.append(ClassGroup(token=token, letters=parse_letters(letters)))
        return PhonemeProfile(
            name=self.name_input.text(),
            classes=tuple(classes),
            vowels=parse_letters(self.vowels_input.text()),
            builtin=False,
        )

    def _validation_errors(self, profile: PhonemeProfile) -> list[str]:
        errors = validate_profile(profile)
        name = profile.name.strip().lower()
        if name and name in self._existing_names and name != (self._original_name or "").lower():
            errors.append("Профиль с таким названием уже существует.")
        return errors

    def _refresh_preview(self) -> None:
        if self._updating:
            return
        profile = self._collect()
        errors = self._validation_errors(profile)
        if errors:
            self.error_label.setText("\n".join(f"• {error}" for error in errors))
            self.preview_label.setText("—")
            self.buttons.button(QDialogButtonBox.Save).setEnabled(False)
            return

        self.error_label.setText("")
        self.buttons.button(QDialogButtonBox.Save).setEnabled(True)
        word = self.preview_input.text().strip()
        if not word:
            self.preview_label.setText("—")
            return
        resolved = resolve_profiles([profile])
        outputs = [transform(word, model, resolved) for model in range(4)]
        self.preview_label.setText("   ".join(f"D{index}: {value or '∅'}" for index, value in enumerate(outputs)))

    def _save(self) -> None:
        profile = self._collect()
        errors = self._validation_errors(profile)
        if errors:
            self.error_label.setText("\n".join(f"• {error}" for error in errors))
            return
        self.profile = profile
        self.accept()


def _unique_name(base: str, existing: set[str]) -> str:
    name = base
    index = 2
    while name.lower() in existing:
        name = f"{base} {index}"
        index += 1
    return name


__all__ = [
    "PROFILE_NONE_MESSAGE",
    "ProfileController",
    "ProfileEditorDialog",
    "ProfileManagerDialog",
    "ProfileSelector",
    "ProfileState",
    "load_profile_state",
    "save_profile_state",
]
