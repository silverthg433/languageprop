import logging
import os
import time

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from languageprop.core.dolgopolsky import transform as dolgopolsky_transform
from languageprop.core.search_batch import (
    PreparedDictionary,
    candidate_indices,
    prepared_ro_filter,
)
from languageprop.core.search_core import exclude_similar_candidates, multimetric_analysis
from languageprop.core.statistics_core import StatisticsAccumulator
from languageprop.data.io_utils import (
    build_statistics_dataframes,
    read_dictionary_file,
    read_toponym_list_file,
)
from languageprop.ui.ui_icons import PRIMARY_COLOR, chart_icon, folder_icon, play_icon, save_icon
from languageprop.ui.ui_profiles import ProfileController, ProfileSelector
from languageprop.ui.ui_state import (
    get_bool,
    get_float,
    get_int,
    get_last_directory,
    remember_file,
    restore_geometry,
    restore_splitter,
    save_geometry,
    save_splitter,
    set_value,
)
from languageprop.ui.ui_widgets import FileDropLabel

logger = logging.getLogger(__name__)


class SearchWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    finished = pyqtSignal(list)

    def __init__(self, toponym, dictionary, params, prepared=None):
        super().__init__()
        self.toponym = toponym
        self.dictionary = dictionary
        self.params = params
        self.prepared = prepared
        self.cancelled = False
        # Здесь учитывается каждая оценённая пара — до обрезки top-N.
        self.statistics = StatisticsAccumulator()

    def _prepared(self):
        """Возвращает подготовленный словарь, строя его один раз за пакет."""

        if self.prepared is None:
            self.status.emit("Подготовка словаря...")
            self.prepared = PreparedDictionary.build(
                self.dictionary,
                self.params.get("transform_type", 0),
                self.params.get("profile"),
            )
        return self.prepared

    def run(self):
        try:
            prepared = self._prepared()

            self.status.emit("Слой 1: Быстрая фильтрация...")
            indices = candidate_indices(
                self.toponym,
                prepared,
                self.params.get("min_word_length", 3),
            )
            self.progress.emit(20)

            if self.cancelled:
                return

            self.status.emit("Слой 2: Фильтрация по метрике RO...")
            candidates_layer2 = prepared_ro_filter(
                self.toponym,
                prepared,
                indices,
                ro_threshold=self.params.get("ro_threshold", 0.7),
                max_candidates=self.params.get("max_layer2_candidates", 10000000),
                transform_type=self.params.get("transform_type", 0),
                profile=self.params.get("profile"),
            )
            self.progress.emit(60)

            if self.cancelled:
                return

            self.status.emit("Слой 3: Мультиметрический анализ...")
            final_results = multimetric_analysis(
                self.toponym,
                candidates_layer2,
                top_n=self.params.get("top_n", 50),
                transform_type=self.params.get("transform_type", 0),
                use_rating_filter=self.params.get("use_rating_filter", False),
                rating_threshold=self.params.get("rating_threshold", 2.0),
                progress_callback=lambda i, total: self.progress.emit(60 + int(30 * i / total)),
                should_cancel=lambda: self.cancelled,
                profile=self.params.get("profile"),
                pair_observer=self.statistics.add_pair if self.params.get("collect_stats", True) else None,
            )
            self.progress.emit(90)

            if self.params.get("exclude_similar", True):
                self.status.emit("Исключение похожих кандидатов...")
                final_results = exclude_similar_candidates(final_results)

            if self.params.get("use_rating_filter", False):
                rating_threshold = self.params.get("rating_threshold", 2.0)
                final_results = [r for r in final_results if r["rating"] >= rating_threshold]
                self.status.emit(f"Фильтрация по рейтингу ≥ {rating_threshold}...")

            self.progress.emit(100)
            self.finished.emit(final_results)

        except Exception:
            logger.exception("Search worker failed")
            self.finished.emit([])

    def cancel(self):
        self.cancelled = True


class BatchSearcherDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        parent_controller = getattr(parent, "profile_controller", None)
        self.profile_controller = parent_controller if parent_controller is not None else ProfileController(parent=self)
        self.dictionary = []
        self.translations = {}
        self.toponyms = []
        self.all_results = []
        self.all_statistics = StatisticsAccumulator()
        self.batch_workers = []
        self._prepared_cache: tuple[int, object, PreparedDictionary] | None = None
        self.current_search_index = 0
        self.dictionary_loaded = False
        self.toponyms_loaded = False
        self.start_time = None
        self.elapsed_time = 0
        self.timer = None
        self.is_paused = False
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Пакетный поиск лингвиста-историка")
        self.resize(1200, 800)
        self.setMinimumSize(960, 680)

        layout = QVBoxLayout()
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        data_group = QGroupBox("Данные")
        data_layout = QVBoxLayout()

        dict_layout = QHBoxLayout()
        dict_layout.addWidget(QLabel("Словарь:"))
        self.dict_label = FileDropLabel(self.load_dictionary_from_path, "Не загружен")
        self.dict_label.setToolTip("Перетащите файл словаря сюда")
        self.dict_label.setStyleSheet("color: #d64545; font-weight: bold;")
        dict_layout.addWidget(self.dict_label)
        dict_layout.addStretch()

        self.load_dict_button = QPushButton(folder_icon(), "Загрузить словарь")
        self.load_dict_button.clicked.connect(self.load_dictionary)
        dict_layout.addWidget(self.load_dict_button)

        self.dict_info_button = QPushButton("ℹ")
        self.dict_info_button.setToolTip("Информация о словаре")
        self.dict_info_button.setFixedWidth(30)
        self.dict_info_button.clicked.connect(self.show_dict_info)
        dict_layout.addWidget(self.dict_info_button)

        data_layout.addLayout(dict_layout)

        self.translation_check = QCheckBox("Словарь с переводами (второй столбец)")
        self.translation_check.setToolTip("Если отмечено, будет загружен второй столбец как переводы")
        self.translation_check.setChecked(False)
        data_layout.addWidget(self.translation_check)

        toponyms_layout = QHBoxLayout()
        toponyms_layout.addWidget(QLabel("Список топонимов:"))
        self.toponyms_label = FileDropLabel(self.load_toponyms_from_path, "Не загружен")
        self.toponyms_label.setToolTip("Перетащите файл со списком топонимов сюда")
        self.toponyms_label.setStyleSheet("color: #d64545; font-weight: bold;")
        toponyms_layout.addWidget(self.toponyms_label)
        toponyms_layout.addStretch()

        self.load_toponyms_button = QPushButton(folder_icon(), "Загрузить список")
        self.load_toponyms_button.clicked.connect(self.load_toponyms)
        toponyms_layout.addWidget(self.load_toponyms_button)

        self.toponyms_info_button = QPushButton("ℹ")
        self.toponyms_info_button.setToolTip("Информация о топонимах")
        self.toponyms_info_button.setFixedWidth(30)
        self.toponyms_info_button.clicked.connect(self.show_toponyms_info)
        toponyms_layout.addWidget(self.toponyms_info_button)

        data_layout.addLayout(toponyms_layout)

        quick_setup_layout = QHBoxLayout()
        quick_setup_layout.addWidget(QLabel("Быстрая настройка:"))

        self.quick_setup_combo = QComboBox()
        self.quick_setup_combo.addItems(
            [
                "Стандартный поиск (RO ≥ 0.7)",
                "Широкий поиск (RO ≥ 0.5)",
                "Строгий поиск (RO ≥ 0.8)",
                "Только точные совпадения",
            ]
        )
        self.quick_setup_combo.currentIndexChanged.connect(self.apply_quick_setup)
        quick_setup_layout.addWidget(self.quick_setup_combo)

        data_layout.addLayout(quick_setup_layout)
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)

        params_group = QGroupBox("Параметры поиска")
        params_layout = QGridLayout()

        params_layout.addWidget(QLabel("Порог RO:"), 0, 0)
        self.ro_threshold = QDoubleSpinBox()
        self.ro_threshold.setRange(0.0, 1.0)
        self.ro_threshold.setSingleStep(0.05)
        self.ro_threshold.setValue(0.7)
        params_layout.addWidget(self.ro_threshold, 0, 1)

        params_layout.addWidget(QLabel("Результатов на топоним:"), 1, 0)
        self.top_n_spin = QSpinBox()
        self.top_n_spin.setRange(1, 200)
        self.top_n_spin.setValue(20)
        params_layout.addWidget(self.top_n_spin, 1, 1)

        params_layout.addWidget(QLabel("Модель:"), 2, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(
            [
                "D0: Без преобразований",
                "D1: Гласные -> H (Долгопольский)",
                "D2: Только согласные",
                "D3: Первые две согласные",
            ]
        )
        params_layout.addWidget(self.model_combo, 2, 1)

        params_layout.addWidget(QLabel("Мин. длина слова:"), 0, 2)
        self.min_word_length = QSpinBox()
        self.min_word_length.setRange(1, 20)
        self.min_word_length.setValue(3)
        params_layout.addWidget(self.min_word_length, 0, 3)

        params_layout.addWidget(QLabel("Макс. кандидатов:"), 1, 2)
        self.max_candidates = QSpinBox()
        self.max_candidates.setRange(100, 5000)
        self.max_candidates.setValue(1000)
        params_layout.addWidget(self.max_candidates, 1, 3)

        self.exclude_similar_check = QCheckBox("Исключать похожие кандидаты")
        self.exclude_similar_check.setChecked(True)
        params_layout.addWidget(self.exclude_similar_check, 2, 2, 1, 2)

        params_layout.addWidget(QLabel("Фильтр по рейтингу:"), 3, 0)
        self.use_rating_filter_check = QCheckBox("Использовать фильтр")
        self.use_rating_filter_check.setChecked(False)
        params_layout.addWidget(self.use_rating_filter_check, 3, 1)

        self.collect_stats_check = QCheckBox("Собирать количественную статистику")
        self.collect_stats_check.setChecked(True)
        self.collect_stats_check.setToolTip(
            "Считать расстояния и совпадения по всем парам после RO-фильтра. "
            "Отключите, чтобы ускорить очень большие прогоны (отчёт без статистики)."
        )
        params_layout.addWidget(self.collect_stats_check, 3, 2, 1, 2)

        params_layout.addWidget(QLabel("Порог рейтинга:"), 4, 0)
        self.rating_threshold = QDoubleSpinBox()
        self.rating_threshold.setRange(0.0, 5.0)
        self.rating_threshold.setSingleStep(0.1)
        self.rating_threshold.setValue(2.0)
        params_layout.addWidget(self.rating_threshold, 4, 1)

        params_layout.addWidget(QLabel("Профили классов:"), 5, 0)
        self.profile_selector = ProfileSelector(self.profile_controller)
        params_layout.addWidget(self.profile_selector, 5, 1, 1, 3)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        button_group = QGroupBox("Управление")
        button_layout = QGridLayout()
        button_layout.setSpacing(8)

        self.start_button = QPushButton(play_icon(PRIMARY_COLOR), "Начать пакетный поиск")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setToolTip("F5 / Ctrl+Enter")
        self.start_button.clicked.connect(self.start_batch_search)
        self.start_button.setEnabled(False)
        button_layout.addWidget(self.start_button, 0, 0)

        self.pause_button = QPushButton("Пауза")
        self.pause_button.clicked.connect(self.toggle_pause)
        self.pause_button.setEnabled(False)
        button_layout.addWidget(self.pause_button, 0, 1)

        self.stop_button = QPushButton("Остановить")
        self.stop_button.clicked.connect(self.stop_batch_search)
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.stop_button, 0, 2)

        self.export_button = QPushButton(save_icon(), "Экспорт всех результатов")
        self.export_button.clicked.connect(self.export_all_results)
        self.export_button.setEnabled(False)
        button_layout.addWidget(self.export_button, 1, 0)

        self.view_button = QPushButton(chart_icon(), "Просмотр результатов")
        self.view_button.clicked.connect(self.view_results)
        self.view_button.setEnabled(False)
        button_layout.addWidget(self.view_button, 1, 1)
        button_layout.setColumnStretch(2, 1)

        button_group.setLayout(button_layout)
        layout.addWidget(button_group)

        progress_group = QGroupBox("Прогресс выполнения")
        progress_layout = QVBoxLayout()

        self.overall_progress = QProgressBar()
        self.overall_progress.setMinimum(0)
        self.overall_progress.setMaximum(100)
        progress_layout.addWidget(QLabel("Общий прогресс:"))
        progress_layout.addWidget(self.overall_progress)

        self.current_progress = QProgressBar()
        self.current_progress.setMinimum(0)
        self.current_progress.setMaximum(100)
        progress_layout.addWidget(QLabel("Текущий топоним:"))
        progress_layout.addWidget(self.current_progress)

        self.status_label = QLabel("Готов к работе")
        progress_layout.addWidget(self.status_label)

        self.time_label = QLabel("Затраченное время: 00:00:00")
        progress_layout.addWidget(self.time_label)

        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)

        self.vertical_splitter = QSplitter(Qt.Vertical)

        log_group = QGroupBox("Лог выполнения")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)

        log_buttons = QHBoxLayout()
        self.clear_log_button = QPushButton("Очистить лог")
        self.clear_log_button.clicked.connect(self.clear_log)
        log_buttons.addWidget(self.clear_log_button)

        self.save_log_button = QPushButton(save_icon(), "Сохранить лог")
        self.save_log_button.clicked.connect(self.save_log)
        log_buttons.addStretch()
        log_buttons.addWidget(self.save_log_button)

        log_layout.addLayout(log_buttons)
        log_group.setLayout(log_layout)

        stats_group = QGroupBox("Статистика")
        stats_layout = QVBoxLayout()
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(150)
        stats_layout.addWidget(self.stats_text)
        stats_group.setLayout(stats_layout)

        self.vertical_splitter.addWidget(log_group)
        self.vertical_splitter.addWidget(stats_group)
        self.vertical_splitter.setSizes([400, 150])
        self.vertical_splitter.setMinimumHeight(280)

        layout.addWidget(self.vertical_splitter)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        content = QWidget()
        content.setObjectName("dialogContent")
        content.setLayout(layout)
        scroll.setWidget(content)

        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setLayout(outer)

        restore_geometry(self, "batch")
        restore_splitter(self.vertical_splitter, "batch")
        self._restore_settings()
        self._shortcuts = [
            QShortcut(QKeySequence("F5"), self, activated=self.start_batch_search),
            QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.start_batch_search),
        ]

    def _restore_settings(self) -> None:
        self.quick_setup_combo.blockSignals(True)
        self.quick_setup_combo.setCurrentIndex(get_int("batch/quick_setup", 0))
        self.quick_setup_combo.blockSignals(False)

        self.ro_threshold.setValue(get_float("batch/ro_threshold", 0.7))
        self.top_n_spin.setValue(get_int("batch/top_n", 20))
        self.model_combo.setCurrentIndex(get_int("batch/model", 0))
        self.min_word_length.setValue(get_int("batch/min_word_length", 3))
        self.max_candidates.setValue(get_int("batch/max_candidates", 1000))
        self.exclude_similar_check.setChecked(get_bool("batch/exclude_similar", True))
        self.use_rating_filter_check.setChecked(get_bool("batch/use_rating_filter", False))
        self.rating_threshold.setValue(get_float("batch/rating_threshold", 2.0))
        self.collect_stats_check.setChecked(get_bool("batch/collect_stats", True))

    def _save_settings(self) -> None:
        set_value("batch/quick_setup", self.quick_setup_combo.currentIndex())
        set_value("batch/ro_threshold", self.ro_threshold.value())
        set_value("batch/top_n", self.top_n_spin.value())
        set_value("batch/model", self.model_combo.currentIndex())
        set_value("batch/min_word_length", self.min_word_length.value())
        set_value("batch/max_candidates", self.max_candidates.value())
        set_value("batch/exclude_similar", self.exclude_similar_check.isChecked())
        set_value("batch/use_rating_filter", self.use_rating_filter_check.isChecked())
        set_value("batch/rating_threshold", self.rating_threshold.value())
        set_value("batch/collect_stats", self.collect_stats_check.isChecked())

    def closeEvent(self, event):
        save_geometry(self, "batch")
        save_splitter(self.vertical_splitter, "batch")
        self._save_settings()
        super().closeEvent(event)

    def load_dictionary(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Загрузить словарь",
            get_last_directory("batch_dictionary"),
            "Excel Files (*.xlsx);;CSV Files (*.csv);;Text Files (*.txt)",
        )
        if not file_path:
            return
        remember_file("batch_dictionary", file_path)
        self.load_dictionary_from_path(file_path)

    def load_dictionary_from_path(self, file_path: str):
        try:
            self.log_text.append(f"Загрузка словаря из: {file_path}")
            has_translations = self.translation_check.isChecked()
            self.log_text.append(
                "Режим: загрузка слов с переводами (два столбца)"
                if has_translations
                else "Режим: загрузка только слов (один столбец)"
            )

            self.dictionary, self.translations = read_dictionary_file(file_path, has_translations)
            # Подготовленный словарь зависит от загруженных слов.
            self._prepared_cache = None

            self.dictionary_loaded = True
            self.dict_label.setText(f"Загружено: {len(self.dictionary)} слов")
            self.dict_label.setStyleSheet("color: #2f9e44; font-weight: bold;")
            self.log_text.append(f"✓ Словарь загружен. Уникальных слов: {len(self.dictionary)}")

            translation_count = sum(1 for t in self.translations.values() if t)
            if translation_count > 0:
                self.log_text.append(f"✓ Найдено переводов: {translation_count}")
            elif has_translations:
                self.log_text.append("⚠ Переводы не найдены (второй столбец пуст или отсутствует)")

            self.update_start_button_state()
            self.show_dictionary_stats()

        except Exception as e:
            self.log_text.append(f"✗ Ошибка загрузки словаря: {str(e)}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить словарь:\n{str(e)}")

    def show_dictionary_stats(self):
        if not self.dictionary:
            return

        total_words = len(self.dictionary)
        translation_count = sum(1 for t in self.translations.values() if t)
        word_lengths = [len(word) for word in self.dictionary]
        avg_length = np.mean(word_lengths)
        min_length = min(word_lengths)
        max_length = max(word_lengths)
        unique_chars = set("".join(self.dictionary).lower())
        examples = ", ".join(self.dictionary[:2])

        stats = f"""
        Статистика словаря:
        • Всего слов: {total_words}
        • Слов с переводами: {translation_count}
        • Длина слова: мин={min_length}, средн={avg_length:.1f}, макс={max_length}
        • Уникальных символов: {len(unique_chars)}
        • Примеры: {examples}, ...
        """
        self.stats_text.setPlainText(stats.strip())

    def show_dict_info(self):
        if not self.dictionary:
            QMessageBox.information(self, "Информация", "Словарь не загружен.")
            return

        info_text = (
            f"Информация о словаре:\n\n"
            f"Количество слов: {len(self.dictionary)}\n"
            f"Слов с переводами: {sum(1 for t in self.translations.values() if t)}\n\n"
            f"Примеры слов с переводами (первые 5):"
        )

        count = 0
        for word in self.dictionary[:20]:
            translation = self.translations.get(word.lower(), "")
            if translation:
                info_text += f"\n{count + 1}. {word} → {translation}"
                count += 1
            if count >= 5:
                break

        if count == 0:
            info_text += "\n(переводы отсутствуют)"

        QMessageBox.information(self, "Информация о словаре", info_text.strip())

    def load_toponyms(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Загрузить список топонимов",
            get_last_directory("batch_toponyms"),
            "Excel Files (*.xlsx);;CSV Files (*.csv);;Text Files (*.txt)",
        )
        if not file_path:
            return
        remember_file("batch_toponyms", file_path)
        self.load_toponyms_from_path(file_path)

    def load_toponyms_from_path(self, file_path: str):
        try:
            self.log_text.append(f"Загрузка топонимов из: {file_path}")
            self.toponyms = read_toponym_list_file(file_path)
            self.toponyms_loaded = True

            self.toponyms_label.setText(f"Загружено: {len(self.toponyms)} топонимов")
            self.toponyms_label.setStyleSheet("color: #2f9e44; font-weight: bold;")
            self.log_text.append(f"✓ Топонимы загружены. Уникальных: {len(self.toponyms)}")
            self.update_start_button_state()
            self.show_toponyms_stats()

        except Exception as e:
            self.log_text.append(f"✗ Ошибка загрузки топонимов: {str(e)}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить топонимы:\n{str(e)}")

    def show_toponyms_stats(self):
        if not self.toponyms:
            return

        total_toponyms = len(self.toponyms)
        toponym_lengths = [len(t) for t in self.toponyms]
        avg_length = np.mean(toponym_lengths)
        min_length = min(toponym_lengths)
        max_length = max(toponym_lengths)

        stats = f"""
        Статистика топонимов:
        • Всего топонимов: {total_toponyms}
        • Длина: мин={min_length}, средн={avg_length:.1f}, макс={max_length}
        • Первые 5: {", ".join(self.toponyms[:5])}
        """

        current_stats = self.stats_text.toPlainText()
        if "Статистика словаря:" in current_stats:
            self.stats_text.setPlainText(current_stats + "\n\n" + stats.strip())
        else:
            self.stats_text.setPlainText(stats.strip())

    def show_toponyms_info(self):
        if not self.toponyms:
            QMessageBox.information(self, "Информация", "Список топонимов не загружен.")
            return

        info_text = (
            f"Информация о топонимах:\n\n"
            f"Количество топонимов: {len(self.toponyms)}\n\n"
            f"Первые 20 топонимов:\n" + "\n".join(f"{i + 1}. {toponym}" for i, toponym in enumerate(self.toponyms[:20]))
        )
        if len(self.toponyms) > 20:
            info_text += f"\n\n... и еще {len(self.toponyms) - 20} топонимов"

        QMessageBox.information(self, "Информация о топонимах", info_text.strip())

    def apply_quick_setup(self, index):
        setups = [
            {"ro": 0.7, "top_n": 20, "model": 0},
            {"ro": 0.5, "top_n": 30, "model": 0},
            {"ro": 0.8, "top_n": 10, "model": 0},
            {"ro": 0.9, "top_n": 5, "model": 1},
        ]
        if 0 <= index < len(setups):
            setup = setups[index]
            self.ro_threshold.setValue(setup["ro"])
            self.top_n_spin.setValue(setup["top_n"])
            self.model_combo.setCurrentIndex(setup["model"])
            self.log_text.append(f"Применена настройка: {self.quick_setup_combo.currentText()}")

    def update_start_button_state(self):
        ready = bool(self.dictionary) and bool(self.toponyms)
        self.start_button.setEnabled(ready)
        if ready:
            self.log_text.append("✓ Готов к поиску: загружены и словарь, и топонимы")

    def start_batch_search(self):
        if not self.dictionary or not self.toponyms:
            self.log_text.append("✗ Ошибка: не загружены данные")
            return

        self.all_results = []
        # ``None`` отключает листы статистики, когда пользователь их выключил.
        self.all_statistics = StatisticsAccumulator() if self.collect_stats_check.isChecked() else None
        self.batch_workers = []
        self.current_search_index = 0

        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.view_button.setEnabled(False)

        self.overall_progress.setMaximum(len(self.toponyms))
        self.overall_progress.setValue(0)
        self.current_progress.setValue(0)

        self.start_time = time.time()
        self.elapsed_time = 0
        self.is_paused = False
        self.start_timer()

        self.log_text.append("=" * 50)
        self.log_text.append("  Начало пакетного поиска")
        self.log_text.append(f"• Топонимов для обработки: {len(self.toponyms)}")
        self.log_text.append(f"• Словарь: {len(self.dictionary)} слов")
        self.log_text.append(
            f"• Параметры: RO ≥ {self.ro_threshold.value()}, результатов на топоним: {self.top_n_spin.value()}"
        )
        if self.use_rating_filter_check.isChecked():
            self.log_text.append(f"• Фильтр по рейтингу: ≥ {self.rating_threshold.value()}")
        self.log_text.append("=" * 50)

        self.start_next_search()

    def _cached_prepared(self, params):
        """Возвращает подготовленный словарь, если он соответствует текущей модели и профилю."""

        cache = self._prepared_cache
        if cache is None:
            return None
        transform_type, profile, prepared = cache
        if transform_type == params.get("transform_type") and profile is params.get("profile"):
            return prepared
        return None

    def start_next_search(self):
        if self.current_search_index >= len(self.toponyms):
            self.finish_batch_search()
            return

        if self.is_paused:
            return

        current_toponym = self.toponyms[self.current_search_index]
        self.status_label.setText(
            f"Обработка топонима {self.current_search_index + 1}/{len(self.toponyms)}: '{current_toponym}'"
        )

        params = {
            "ro_threshold": self.ro_threshold.value(),
            "min_word_length": self.min_word_length.value(),
            "transform_type": self.model_combo.currentIndex(),
            "top_n": self.top_n_spin.value(),
            "max_layer2_candidates": self.max_candidates.value(),
            "exclude_similar": self.exclude_similar_check.isChecked(),
            "use_rating_filter": self.use_rating_filter_check.isChecked(),
            "rating_threshold": self.rating_threshold.value(),
            "collect_stats": self.collect_stats_check.isChecked(),
            "profile": self.profile_controller.resolved,
        }

        worker = SearchWorker(current_toponym, self.dictionary, params, self._cached_prepared(params))
        worker.progress.connect(self.update_current_progress)
        worker.status.connect(self.update_current_status)
        worker.finished.connect(self.on_single_search_finished)

        self.batch_workers.append(worker)
        worker.start()
        self.log_text.append(f"▶ Начало поиска для: '{current_toponym}'")

    def update_current_progress(self, value):
        self.current_progress.setValue(value)

    def update_current_status(self, message):
        if 0 <= self.current_search_index < len(self.toponyms):
            top = self.toponyms[self.current_search_index]
            self.status_label.setText(f"[{self.current_search_index + 1}/{len(self.toponyms)}] '{top}' — {message}")

    def on_single_search_finished(self, results):
        current_toponym = self.toponyms[self.current_search_index]
        transform_type = self.model_combo.currentIndex()
        toponym_transformed = dolgopolsky_transform(current_toponym, transform_type, self.profile_controller.resolved)

        worker = self.sender()
        worker_statistics = getattr(worker, "statistics", None)
        if worker_statistics is not None and self.all_statistics is not None:
            self.all_statistics.merge(worker_statistics)

        # Переиспользуем словарь, подготовленный воркером, для следующих топонимов.
        prepared = getattr(worker, "prepared", None)
        worker_params = getattr(worker, "params", {}) or {}
        if prepared is not None and self._cached_prepared(worker_params) is None:
            self._prepared_cache = (
                worker_params.get("transform_type", 0),
                worker_params.get("profile"),
                prepared,
            )

        self.all_results.append(
            {
                "toponym": current_toponym,
                "toponym_transformed": toponym_transformed,
                "results": results,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "transform_type": transform_type,
            }
        )

        self.overall_progress.setValue(self.current_search_index + 1)

        found_count = len(results)
        if found_count > 0:
            best_match = results[0]["word"]
            best_rating = results[0]["rating"]
            self.log_text.append(
                f"✓ Завершено: '{current_toponym}' → найдено {found_count} кандидатов "
                f"(лучший: {best_match}, рейтинг: {best_rating:.3f})"
            )
        else:
            self.log_text.append(f"⚠ Завершено: '{current_toponym}' → кандидатов не найдено")

        self.current_search_index += 1

        if not self.is_paused:
            self.start_next_search()

    def toggle_pause(self):
        self.is_paused = not self.is_paused

        if self.is_paused:
            self.pause_button.setText("▶ Продолжить")
            self.status_label.setText(f"Поиск приостановлен (топоним {self.current_search_index + 1})")
            self.log_text.append("⏸ Поиск приостановлен")
            self.stop_timer()
        else:
            self.pause_button.setText("Пауза")
            self.status_label.setText("Поиск продолжается...")
            self.log_text.append("▶ Поиск продолжен")
            self.start_timer()
            self.start_next_search()

    def stop_batch_search(self):
        for worker in self.batch_workers:
            if worker.isRunning():
                worker.cancel()
                worker.wait()

        self.stop_timer()

        self.start_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(len(self.all_results) > 0)
        self.view_button.setEnabled(len(self.all_results) > 0)

        completed = len(self.all_results)
        total = len(self.toponyms)

        self.status_label.setText(f"Поиск остановлен. Завершено: {completed}/{total}")
        self.log_text.append(f"Поиск остановлен. Завершено: {completed}/{total} топонимов")
        self.show_final_stats()

    def finish_batch_search(self):
        self.stop_timer()

        self.start_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.export_button.setEnabled(True)
        self.view_button.setEnabled(True)

        self.status_label.setText(f"Поиск завершен! Обработано: {len(self.toponyms)} топонимов")

        self.log_text.append("=" * 50)
        self.log_text.append("   Пакетный поиск завершен!")
        self.log_text.append(f"• Обработано топонимов: {len(self.toponyms)}")
        self.log_text.append(f"• Найдено кандидатов всего: {self.get_total_candidates()}")
        self.log_text.append(f"• Затраченное время: {self.format_time(self.elapsed_time)}")
        if self.use_rating_filter_check.isChecked():
            self.log_text.append(f"• Использовался фильтр по рейтингу: ≥ {self.rating_threshold.value()}")
        self.log_text.append("=" * 50)

        self.show_final_stats()

    def show_final_stats(self):
        total_toponyms = len(self.toponyms)
        processed = len(self.all_results)
        total_candidates = self.get_total_candidates()
        toponyms_with_results = sum(1 for r in self.all_results if r["results"])
        toponyms_without_results = processed - toponyms_with_results

        best_matches = []
        for result in self.all_results[:5]:
            if result["results"]:
                best_matches.append(
                    f"{result['toponym']} → {result['results'][0]['word']} (рейтинг: {result['results'][0]['rating']:.3f})"
                )

        stats = f"""
          Итоговая статистика:

        Обработано топонимов: {processed}/{total_toponyms}
        Топонимов с результатами: {toponyms_with_results}
        Топонимов без результатов: {toponyms_without_results}
        Всего кандидатов: {total_candidates}
        Среднее кандидатов на топоним: {total_candidates / max(processed, 1):.1f}
        Затраченное время: {self.format_time(self.elapsed_time)}
        """
        if self.use_rating_filter_check.isChecked():
            stats += f"\nФильтр по рейтингу: ≥ {self.rating_threshold.value()}"

        stats += "\n\nПримеры лучших совпадений:\n" + "\n".join(f"• {match}" for match in best_matches)
        if self.all_statistics is not None:
            stats += (
                "\n\nКоличественная статистика (все пары после RO-фильтра):\n"
                f"• Пар: {self.all_statistics.total_pairs}\n"
                f"• Полных совпадений P = 3.0: {self.all_statistics.full_matches}\n"
                f"• Уникальных слов-кандидатов: {len(self.all_statistics.unique_words)}"
            )
        self.stats_text.setPlainText(stats.strip())

    def get_total_candidates(self):
        return sum(len(result["results"]) for result in self.all_results)

    def start_timer(self):
        if self.timer is None:
            self.timer = self.startTimer(1000)

    def stop_timer(self):
        if self.timer is not None:
            self.killTimer(self.timer)
            self.timer = None

    def timerEvent(self, event):
        if not self.is_paused and self.start_time is not None:
            self.elapsed_time = time.time() - self.start_time
            self.time_label.setText(f"Затраченное время: {self.format_time(self.elapsed_time)}")

    def format_time(self, seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def export_all_results(self):
        if not self.all_results:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт всех результатов", get_last_directory("batch_export"), "Excel Files (*.xlsx)"
        )
        if not file_path:
            return
        remember_file("batch_export", file_path)

        try:
            all_data = []
            for batch_result in self.all_results:
                toponym = batch_result["toponym"]
                for i, result in enumerate(batch_result["results"]):
                    translation = self.translations.get(result["word"].lower(), "")
                    all_data.append(
                        {
                            "Топоним": toponym,
                            "Топоним_преобразованный": batch_result["toponym_transformed"],
                            "Ранг": i + 1,
                            "Слово": result["word"],
                            "Слово_преобразованное": result["transformed"],
                            "Перевод": translation,
                            "RO": result["ro"],
                            "LCS2": result["lcs2"],
                            "LEV": result["lev"],
                            "Рейтинг": result["rating"],
                            "Соотношение_длин": result["length_ratio"],
                            "Общих_букв": result["common_chars"],
                        }
                    )

            df = pd.DataFrame(all_data)

            params_df = pd.DataFrame(
                {
                    "Параметр": [
                        "Порог RO",
                        "Результатов на топоним",
                        "Модель",
                        "Мин. длина слова",
                        "Макс. кандидатов",
                        "Исключать похожие",
                        "Фильтр по рейтингу",
                        "Порог рейтинга",
                        "Профили классов",
                        "Количественная статистика",
                    ],
                    "Значение": [
                        self.ro_threshold.value(),
                        self.top_n_spin.value(),
                        self.model_combo.currentText(),
                        self.min_word_length.value(),
                        self.max_candidates.value(),
                        "Да" if self.exclude_similar_check.isChecked() else "Нет",
                        "Да" if self.use_rating_filter_check.isChecked() else "Нет",
                        self.rating_threshold.value() if self.use_rating_filter_check.isChecked() else "Не применялся",
                        self.profile_controller.summary,
                        "Да" if self.all_statistics is not None else "Нет",
                    ],
                }
            )
            if self.all_statistics is not None:
                parameters = pd.DataFrame(self.all_statistics.parameters_rows())
                params_df = pd.concat([params_df, parameters], ignore_index=True)

            stats_df = pd.DataFrame(
                {
                    "Метрика": [
                        "Всего топонимов",
                        "Обработано топонимов",
                        "Топонимов с результатами",
                        "Всего кандидатов",
                        "Среднее кандидатов на топоним",
                        "Затраченное время",
                    ],
                    "Значение": [
                        len(self.toponyms),
                        len(self.all_results),
                        sum(1 for r in self.all_results if r["results"]),
                        len(all_data),
                        len(all_data) / max(len(self.all_results), 1),
                        self.format_time(self.elapsed_time),
                    ],
                }
            )

            with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="Результаты", index=False)
                params_df.to_excel(writer, sheet_name="Параметры", index=False)
                stats_df.to_excel(writer, sheet_name="Статистика", index=False)
                if self.all_statistics is not None:
                    for sheet_name, frame in build_statistics_dataframes(self.all_statistics).items():
                        frame.to_excel(writer, sheet_name=sheet_name, index=False)

                summary_data = []
                for batch_result in self.all_results:
                    summary_data.append(
                        {
                            "Топоним": batch_result["toponym"],
                            "Найдено_кандидатов": len(batch_result["results"]),
                            "Лучший_кандидат": batch_result["results"][0]["word"] if batch_result["results"] else "—",
                            "Рейтинг_лучшего": batch_result["results"][0]["rating"] if batch_result["results"] else 0,
                        }
                    )

                if summary_data:
                    pd.DataFrame(summary_data).to_excel(writer, sheet_name="Сводка", index=False)

            self.log_text.append(f"✓ Результаты экспортированы в: {file_path}")
            QMessageBox.information(
                self,
                "Успех",
                f"Все результаты успешно экспортированы!\n\n"
                f"Файл: {file_path}\n"
                f"Записей: {len(all_data)}\n"
                f"Топонимов: {len(self.all_results)}\n"
                f"Пар в количественной статистике: {self.all_statistics.total_pairs if self.all_statistics else 0}",
            )

        except Exception as e:
            self.log_text.append(f"✗ Ошибка экспорта: {str(e)}")
            QMessageBox.critical(self, "Ошибка", f"Не удалось экспортировать результаты:\n{str(e)}")

    def view_results(self):
        if not self.all_results:
            QMessageBox.warning(self, "Нет данных", "Нет результатов для просмотра.")
            return

        try:
            view_dialog = QDialog(self)
            view_dialog.setWindowTitle("Просмотр результатов пакетного поиска")
            view_dialog.resize(1200, 800)
            view_dialog.setAttribute(Qt.WA_DeleteOnClose)

            layout = QVBoxLayout()

            transform_type = self.all_results[0].get("transform_type", 0) if self.all_results else 0
            model_names = {
                0: "D0: без преобразований",
                1: "D1: гласные → H",
                2: "D2: только согласные",
                3: "D3: первые две согласные",
            }
            model_label = QLabel(f"Модель Долгопольского: {model_names.get(transform_type, 'неизвестно')}")
            model_label.setStyleSheet("font-weight: bold; color: #33415c;")

            top_panel = QHBoxLayout()
            top_panel.addWidget(model_label)
            top_panel.addSpacing(20)
            top_panel.addWidget(QLabel("Выберите топоним:"))

            toponym_combo = QComboBox()
            toponym_combo.addItem("Все топонимы (все результаты)", -1)
            for i, batch_result in enumerate(self.all_results):
                toponym_combo.addItem(
                    f"{i + 1}. {batch_result['toponym']} ({len(batch_result['results'])} кандидатов)", i
                )
            top_panel.addWidget(toponym_combo)

            search_input = QLineEdit()
            search_input.setPlaceholderText("Введите текст для поиска по словам и переводам...")
            top_panel.addWidget(search_input)
            view_dialog._search_shortcut = QShortcut(
                QKeySequence("Ctrl+F"), view_dialog, activated=search_input.setFocus
            )

            clear_search_button = QPushButton("Очистить поиск")
            top_panel.addWidget(clear_search_button)

            top_panel.addStretch()
            layout.addLayout(top_panel)

            filter_info_label = QLabel("")
            filter_info_label.setStyleSheet("color: #3b6fd4; font-style: italic;")
            layout.addWidget(filter_info_label)

            results_table = QTableWidget()
            layout.addWidget(results_table)

            bottom_panel = QHBoxLayout()
            results_info_label = QLabel("")
            bottom_panel.addWidget(results_info_label)
            bottom_panel.addStretch()

            export_current_button = QPushButton("Экспорт текущих результатов")
            bottom_panel.addWidget(export_current_button)

            close_button = QPushButton("Закрыть")
            bottom_panel.addWidget(close_button)

            layout.addLayout(bottom_panel)
            view_dialog.setLayout(layout)

            search_filter = ""
            showing_all_results = False
            current_filtered_results = []

            def get_combined_results():
                combined_results = []
                for batch_result in self.all_results:
                    toponym = batch_result["toponym"]
                    toponym_transformed = batch_result["toponym_transformed"]
                    for i, result in enumerate(batch_result["results"]):
                        item = result.copy()
                        item["toponym"] = toponym
                        item["toponym_transformed"] = toponym_transformed
                        item["original_rank"] = i + 1
                        combined_results.append(item)
                combined_results.sort(key=lambda x: x["rating"], reverse=True)
                return combined_results

            def update_filtered_results():
                nonlocal search_filter, showing_all_results, current_filtered_results

                data_index = toponym_combo.currentData()
                if data_index == -1:
                    showing_all_results = True
                    all_results = get_combined_results()
                else:
                    showing_all_results = False
                    if data_index is None or data_index >= len(self.all_results):
                        return
                    all_results = self.all_results[data_index]["results"]

                if search_filter:
                    filtered = []
                    for result in all_results:
                        word_match = search_filter in result["word"].lower()
                        translation = self.translations.get(result["word"].lower(), "")
                        translation_match = search_filter in translation.lower() if translation else False
                        transformed_match = search_filter in result.get("transformed", "").lower()
                        toponym_match = (
                            (
                                search_filter in result.get("toponym", "").lower()
                                or search_filter in result.get("toponym_transformed", "").lower()
                            )
                            if showing_all_results
                            else False
                        )

                        if word_match or translation_match or transformed_match or toponym_match:
                            filtered.append(result)

                    current_filtered_results = filtered
                    filter_text = (
                        f"Найдено {len(filtered)} из {len(all_results)} результатов по запросу: '{search_filter}'"
                    )
                    if showing_all_results:
                        filter_text += " (режим: Все топонимы)"
                    filter_info_label.setText(filter_text)
                    filter_info_label.setStyleSheet("color: #2f9e44; font-style: italic;")
                else:
                    current_filtered_results = all_results
                    if showing_all_results:
                        filter_text = (
                            f"Все результаты ({len(all_results)} записей из {len(self.all_results)} топонимов)"
                        )
                    else:
                        filter_text = "Все результаты"
                    filter_info_label.setText(filter_text)
                    filter_info_label.setStyleSheet("color: #3b6fd4; font-style: italic;")

                update_results_table()

            def update_results_table():
                nonlocal showing_all_results, current_filtered_results

                if showing_all_results:
                    results_table.setColumnCount(12)
                    results_table.setHorizontalHeaderLabels(
                        [
                            "Топоним (исходный)",
                            "Топоним (преобразованный)",
                            "Ранг",
                            "Слово (исходный)",
                            "Слово (преобразованный)",
                            "Перевод",
                            "RO",
                            "LCS2",
                            "LEV",
                            "Рейтинг",
                            "Соотношение длин",
                            "Общих букв",
                        ]
                    )
                else:
                    results_table.setColumnCount(10)
                    results_table.setHorizontalHeaderLabels(
                        [
                            "Ранг",
                            "Слово (исходный)",
                            "Слово (преобразованный)",
                            "Перевод",
                            "RO",
                            "LCS2",
                            "LEV",
                            "Рейтинг",
                            "Соотношение длин",
                            "Общих букв",
                        ]
                    )

                results_table.setRowCount(len(current_filtered_results))
                header = results_table.horizontalHeader()
                if showing_all_results:
                    header.setSectionResizeMode(0, QHeaderView.Stretch)
                    header.setSectionResizeMode(3, QHeaderView.Stretch)
                    header.setSectionResizeMode(5, QHeaderView.Stretch)
                else:
                    header.setSectionResizeMode(1, QHeaderView.Stretch)
                    header.setSectionResizeMode(3, QHeaderView.Stretch)

                for i, result in enumerate(current_filtered_results):
                    translation = self.translations.get(result["word"].lower(), "")
                    if showing_all_results:
                        toponym_item = QTableWidgetItem(result["toponym"])
                        toponym_tr_item = QTableWidgetItem(result.get("toponym_transformed", ""))
                        word_item = QTableWidgetItem(result["word"])
                        word_tr_item = QTableWidgetItem(result.get("transformed", ""))
                        trans_item = QTableWidgetItem(translation)

                        if search_filter:
                            if search_filter in result["toponym"].lower():
                                toponym_item.setBackground(Qt.yellow)
                            if search_filter in result.get("toponym_transformed", "").lower():
                                toponym_tr_item.setBackground(Qt.yellow)
                            if search_filter in result["word"].lower():
                                word_item.setBackground(Qt.yellow)
                            if search_filter in result.get("transformed", "").lower():
                                word_tr_item.setBackground(Qt.yellow)
                            if translation and search_filter in translation.lower():
                                trans_item.setBackground(Qt.yellow)

                        results_table.setItem(i, 0, toponym_item)
                        results_table.setItem(i, 1, toponym_tr_item)
                        results_table.setItem(i, 2, QTableWidgetItem(str(i + 1)))
                        results_table.setItem(i, 3, word_item)
                        results_table.setItem(i, 4, word_tr_item)
                        results_table.setItem(i, 5, trans_item)
                        results_table.setItem(i, 6, QTableWidgetItem(f"{result['ro']:.3f}"))
                        results_table.setItem(i, 7, QTableWidgetItem(f"{result['lcs2']:.3f}"))
                        results_table.setItem(i, 8, QTableWidgetItem(f"{result['lev']:.3f}"))
                        results_table.setItem(i, 9, QTableWidgetItem(f"{result['rating']:.3f}"))
                        results_table.setItem(i, 10, QTableWidgetItem(f"{result['length_ratio']:.2f}"))
                        results_table.setItem(i, 11, QTableWidgetItem(str(result["common_chars"])))
                    else:
                        word_item = QTableWidgetItem(result["word"])
                        word_tr_item = QTableWidgetItem(result.get("transformed", ""))
                        trans_item = QTableWidgetItem(translation)

                        if search_filter:
                            if search_filter in result["word"].lower():
                                word_item.setBackground(Qt.yellow)
                            if search_filter in result.get("transformed", "").lower():
                                word_tr_item.setBackground(Qt.yellow)
                            if translation and search_filter in translation.lower():
                                trans_item.setBackground(Qt.yellow)

                        results_table.setItem(i, 0, QTableWidgetItem(str(result.get("original_rank", i + 1))))
                        results_table.setItem(i, 1, word_item)
                        results_table.setItem(i, 2, word_tr_item)
                        results_table.setItem(i, 3, trans_item)
                        results_table.setItem(i, 4, QTableWidgetItem(f"{result['ro']:.3f}"))
                        results_table.setItem(i, 5, QTableWidgetItem(f"{result['lcs2']:.3f}"))
                        results_table.setItem(i, 6, QTableWidgetItem(f"{result['lev']:.3f}"))
                        results_table.setItem(i, 7, QTableWidgetItem(f"{result['rating']:.3f}"))
                        results_table.setItem(i, 8, QTableWidgetItem(f"{result['length_ratio']:.2f}"))
                        results_table.setItem(i, 9, QTableWidgetItem(str(result["common_chars"])))

                total = len(current_filtered_results)
                if showing_all_results:
                    if search_filter:
                        results_info_label.setText(
                            f"Показано: {total} результатов из {self.get_total_candidates()}. "
                            f"Топонимов: {len(self.all_results)}. Поиск: '{search_filter}'"
                        )
                    else:
                        results_info_label.setText(
                            f"Все результаты: {total} записей из {len(self.all_results)} топонимов"
                        )
                else:
                    data_index = toponym_combo.currentData()
                    if data_index is not None and data_index >= 0:
                        original_total = len(self.all_results[data_index]["results"])
                        if search_filter:
                            results_info_label.setText(
                                f"Показано: {total} из {original_total} результатов. Поиск: '{search_filter}'"
                            )
                        else:
                            results_info_label.setText(f"Всего результатов: {total}")

            def update_results_view():
                nonlocal search_filter
                search_input.clear()
                search_filter = ""
                data_index = toponym_combo.currentData()
                if data_index == -1:
                    filter_info_label.setText("Все результаты (режим: все топонимы)")
                elif data_index is not None and 0 <= data_index < len(self.all_results):
                    batch_result = self.all_results[data_index]
                    filter_info_label.setText(
                        f"Топоним: {batch_result['toponym']}  "
                        f"(Преобразованный топоним: {batch_result['toponym_transformed']})"
                    )
                update_filtered_results()

            def on_search_changed(text):
                nonlocal search_filter
                search_filter = text.lower().strip()
                update_filtered_results()

            def clear_search():
                nonlocal search_filter
                search_input.clear()
                search_filter = ""
                update_filtered_results()

            def export_current_results():
                if not current_filtered_results:
                    QMessageBox.warning(view_dialog, "Нет данных", "Нет результатов для экспорта.")
                    return

                data_index = toponym_combo.currentData()
                if data_index == -1:
                    default_filename = "все_результаты.xlsx"
                    dialog_title = "Экспорт всех результатов"
                else:
                    if data_index is None or data_index >= len(self.all_results):
                        return
                    toponym = self.all_results[data_index]["toponym"]
                    default_filename = f"результаты_{toponym}.xlsx"
                    dialog_title = f"Экспорт результатов для '{toponym}'"

                file_path, _ = QFileDialog.getSaveFileName(
                    view_dialog,
                    dialog_title,
                    os.path.join(get_last_directory("batch_export"), default_filename),
                    "Excel Files (*.xlsx)",
                )
                if not file_path:
                    return
                remember_file("batch_export", file_path)

                try:
                    export_data = []
                    for i, result in enumerate(current_filtered_results):
                        translation = self.translations.get(result["word"].lower(), "")
                        row_data = {
                            "Общий_ранг": i + 1,
                            "Топоним (исходный)": result.get("toponym", ""),
                            "Топоним (D1)": result.get("toponym_transformed", ""),
                            "Ранг_в_топониме": result.get("original_rank", ""),
                            "Слово (кандидат)": result["word"],
                            "D1 (кандидат)": result.get("transformed", ""),
                            "Перевод": translation,
                            "RO": result["ro"],
                            "LCS2": result["lcs2"],
                            "LEV": result["lev"],
                            "Рейтинг": result["rating"],
                            "Соотношение_длин": result["length_ratio"],
                            "Общих_букв": result["common_chars"],
                        }
                        export_data.append(row_data)

                    df = pd.DataFrame(export_data)
                    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                        df.to_excel(writer, sheet_name="Результаты", index=False)
                        info_data = [
                            {
                                "Параметр": "Режим просмотра",
                                "Значение": "Все топонимы" if showing_all_results else "Один топоним",
                            }
                        ]
                        if search_filter:
                            info_data.append({"Параметр": "Поисковый запрос", "Значение": search_filter})
                        pd.DataFrame(info_data).to_excel(writer, sheet_name="Параметры", index=False)

                    QMessageBox.information(
                        view_dialog,
                        "Успех",
                        f"Результаты успешно экспортированы:\n{file_path}\n"
                        f"Записей: {len(current_filtered_results)}\n"
                        f"Режим: {'Все топонимы' if showing_all_results else 'Один топоним'}",
                    )
                except Exception as e:
                    QMessageBox.critical(view_dialog, "Ошибка", f"Не удалось экспортировать:\n{str(e)}")

            toponym_combo.currentIndexChanged.connect(lambda: update_results_view())
            search_input.textChanged.connect(on_search_changed)
            clear_search_button.clicked.connect(clear_search)
            export_current_button.clicked.connect(export_current_results)
            close_button.clicked.connect(view_dialog.accept)

            toponym_combo.setCurrentIndex(0)
            update_results_view()
            view_dialog.exec_()

        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть просмотр результатов:\n{str(e)}")
            logger.exception("Не удалось открыть просмотр результатов")

    def clear_log(self):
        self.log_text.clear()
        self.log_text.append("Лог очищен.")

    def save_log(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить лог", get_last_directory("batch_log"), "Text Files (*.txt)"
        )
        if not file_path:
            return
        remember_file("batch_log", file_path)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.log_text.toPlainText())
            self.log_text.append(f"✓ Лог сохранен в: {file_path}")
        except Exception as e:
            self.log_text.append(f"✗ Ошибка сохранения лога: {str(e)}")
