import pandas as pd
import numpy as np
from collections import Counter
import re
import sys
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
    QTextEdit, QLabel, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QProgressDialog, QGroupBox, QRadioButton, QButtonGroup,
    QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QMessageBox, QProgressBar, QGridLayout, QLineEdit
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from dolgopolsky import transform as dolgopolsky_transform
import time


class SearchWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    finished = pyqtSignal(list)

    def __init__(self, toponym, dictionary, params):
        super().__init__()
        self.toponym = toponym
        self.dictionary = dictionary
        self.params = params
        self.cancelled = False

    def run(self):
        try:
            self.status.emit("Слой 1: Быстрая фильтрация...")
            candidates_layer1 = self._fast_filter_layer()
            self.progress.emit(20)

            if self.cancelled:
                return

            self.status.emit("Слой 2: Фильтрация по метрике RO...")
            candidates_layer2 = self._ro_filter_layer(candidates_layer1)
            self.progress.emit(60)

            if self.cancelled:
                return

            self.status.emit("Слой 3: Мультиметрический анализ...")
            final_results = self._multimetric_analysis_layer(candidates_layer2)
            self.progress.emit(90)

            if self.params.get('exclude_similar', True):
                self.status.emit("Исключение похожих кандидатов...")
                final_results = self._exclude_similar_candidates(final_results)

            if self.params.get('use_rating_filter', False):
                rating_threshold = self.params.get('rating_threshold', 2.0)
                final_results = [r for r in final_results if r['rating'] >= rating_threshold]
                self.status.emit(f"Фильтрация по рейтингу ≥ {rating_threshold}...")

            self.progress.emit(100)
            self.finished.emit(final_results)

        except Exception as e:
            print(f"Error in search worker: {e}")
            self.finished.emit([])

    def cancel(self):
        self.cancelled = True

    def _fast_filter_layer(self):
        toponym_lower = self.toponym.lower()
        toponym_set = set(toponym_lower)

        candidates = []
        min_length = self.params.get('min_word_length', 3)

        for word in self.dictionary:
            word_lower = word.lower()

            if len(word_lower) < min_length:
                continue

            if len(set(word_lower) & toponym_set) > 0:
                candidates.append(word)

        return candidates

    def _ro_filter_layer(self, candidates):
        threshold = self.params.get('ro_threshold', 0.7)
        max_candidates = self.params.get('max_layer2_candidates', 10000000)
        transform_type = self.params.get('transform_type', 0)

        scored_candidates = []
        toponym_transformed = self._transform_word(self.toponym, transform_type)

        for word in candidates:
            word_transformed = self._transform_word(word, transform_type)
            ro = self._compute_ro(toponym_transformed, word_transformed)

            if ro >= threshold:
                scored_candidates.append({
                    'word': word,
                    'ro': ro,
                    'transformed': word_transformed
                })

        scored_candidates.sort(key=lambda x: x['ro'], reverse=True)
        return scored_candidates[:max_candidates]

    def _multimetric_analysis_layer(self, candidates):
        top_n = self.params.get('top_n', 50)
        transform_type = self.params.get('transform_type', 0)
        use_rating_filter = self.params.get('use_rating_filter', False)
        rating_threshold = self.params.get('rating_threshold', 2.0)

        toponym_transformed = self._transform_word(self.toponym, transform_type)

        results = []
        for i, cand in enumerate(candidates):
            if self.cancelled:
                break

            word_transformed = cand['transformed']

            ro = cand['ro']
            lcs2 = self._compute_lcs2(toponym_transformed, word_transformed)
            lev = self._compute_lev(toponym_transformed, word_transformed)

            rating = ro + lcs2 + lev

            if use_rating_filter and rating < rating_threshold:
                continue

            length_ratio = min(len(toponym_transformed), len(word_transformed)) / \
                           max(len(toponym_transformed), len(word_transformed), 1)

            common_chars = self._common_letters_count(toponym_transformed, word_transformed)

            results.append({
                'word': cand['word'],
                'ro': ro,
                'lcs2': lcs2,
                'lev': lev,
                'rating': rating,
                'length_ratio': length_ratio,
                'common_chars': common_chars,
                'transformed': word_transformed
            })

            if i % 100 == 0:
                self.progress.emit(60 + int(30 * i / len(candidates)))

        results.sort(key=lambda x: x['rating'], reverse=True)
        return results[:top_n]

    def _exclude_similar_candidates(self, candidates):
        similarity_threshold = 0.9
        unique_candidates = []
        used_words = set()

        for cand in candidates:
            word_lower = cand['transformed'].lower()

            is_similar = False
            for used_word in used_words:
                if self._words_similar(word_lower, used_word, similarity_threshold):
                    is_similar = True
                    break

            if not is_similar:
                unique_candidates.append(cand)
                used_words.add(word_lower)

        return unique_candidates

    def _words_similar(self, word1, word2, threshold):
        if word1 == word2:
            return True

        if word1 in word2 or word2 in word1:
            return min(len(word1), len(word2)) / max(len(word1), len(word2), 1) > threshold

        ro = self._compute_ro(word1, word2)
        return ro > threshold

    def _transform_word(self, word, transform_type):
        if transform_type == 0:
            return word.lower()
        else:
            return dolgopolsky_transform(word, transform_type).lower()

    def _common_letters_count(self, s1, s2):
        ca = Counter(s1.lower())
        cb = Counter(s2.lower())
        inter = ca & cb
        return sum(inter.values())

    def _compute_ro(self, s1, s2):
        s1 = s1.lower()
        s2 = s2.lower()
        common = self._common_letters_count(s1, s2)
        total = len(s1) + len(s2)
        if total == 0:
            return 0.0
        return 2.0 * common / total

    def _lcs_length(self, a, b):
        a = a.lower();
        b = b.lower()
        m, n = len(a), len(b)
        if m == 0 or n == 0:
            return 0
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = dp[i - 1][j] if dp[i - 1][j] >= dp[i][j - 1] else dp[i][j - 1]
        return dp[m][n]

    def _compute_lcs2(self, s1, s2):
        lcs_len = self._lcs_length(s1, s2)
        total = len(s1) + len(s2)
        if total == 0:
            return 0.0
        return 2.0 * lcs_len / total

    def _levenshtein_distance(self, s1, s2):
        s1 = s1.lower();
        s2 = s2.lower()
        m, n = len(s1), len(s2)
        if m == 0:
            return n
        if n == 0:
            return m
        prev = list(range(n + 1))
        for i in range(1, m + 1):
            cur = [i] + [0] * n
            ai = s1[i - 1]
            for j in range(1, n + 1):
                cost = 0 if ai == s2[j - 1] else 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            prev = cur
        return prev[n]

    def _compute_lev(self, s1, s2):
        dist = self._levenshtein_distance(s1, s2)
        max_len = max(len(s1), len(s2))
        if max_len == 0:
            return 1.0
        return 1.0 - dist / max_len


class BatchSearcherDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.dictionary = []
        self.translations = {}
        self.toponyms = []
        self.all_results = []
        self.batch_workers = []
        self.current_search_index = 0
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Пакетный поиск лингвиста-историка")
        self.setMinimumSize(1200, 800)

        layout = QVBoxLayout()

        data_group = QGroupBox("Данные")
        data_layout = QVBoxLayout()

        dict_layout = QHBoxLayout()
        dict_layout.addWidget(QLabel("Словарь:"))
        self.dict_label = QLabel("Не загружен")
        self.dict_label.setStyleSheet("color: red;")
        dict_layout.addWidget(self.dict_label)
        dict_layout.addStretch()

        self.load_dict_button = QPushButton("Загрузить словарь")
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
        self.toponyms_label = QLabel("Не загружен")
        self.toponyms_label.setStyleSheet("color: red;")
        toponyms_layout.addWidget(self.toponyms_label)
        toponyms_layout.addStretch()

        self.load_toponyms_button = QPushButton("Загрузить список")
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
        self.quick_setup_combo.addItems([
            "Стандартный поиск (RO ≥ 0.7)",
            "Широкий поиск (RO ≥ 0.5)",
            "Строгий поиск (RO ≥ 0.8)",
            "Только точные совпадения"
        ])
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
        self.model_combo.addItems(["D0: Без преобразований", "D1: Гласные->H (долгополский)"])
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

        # Фильтр по рейтингу
        params_layout.addWidget(QLabel("Фильтр по рейтингу:"), 3, 0)
        self.use_rating_filter_check = QCheckBox("Использовать фильтр")
        self.use_rating_filter_check.setChecked(False)
        params_layout.addWidget(self.use_rating_filter_check, 3, 1)

        params_layout.addWidget(QLabel("Порог рейтинга:"), 4, 0)
        self.rating_threshold = QDoubleSpinBox()
        self.rating_threshold.setRange(0.0, 5.0)
        self.rating_threshold.setSingleStep(0.1)
        self.rating_threshold.setValue(2.0)
        params_layout.addWidget(self.rating_threshold, 4, 1)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        button_group = QGroupBox("Управление")
        button_layout = QHBoxLayout()

        self.start_button = QPushButton("▶ Начать пакетный поиск")
        self.start_button.clicked.connect(self.start_batch_search)
        self.start_button.setEnabled(False)
        button_layout.addWidget(self.start_button)

        self.pause_button = QPushButton("Пауза")
        self.pause_button.clicked.connect(self.toggle_pause)
        self.pause_button.setEnabled(False)
        button_layout.addWidget(self.pause_button)

        self.stop_button = QPushButton("Остановить")
        self.stop_button.clicked.connect(self.stop_batch_search)
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.stop_button)

        self.export_button = QPushButton("Экспорт всех результатов")
        self.export_button.clicked.connect(self.export_all_results)
        self.export_button.setEnabled(False)
        button_layout.addWidget(self.export_button)

        self.view_button = QPushButton("Просмотр результатов")
        self.view_button.clicked.connect(self.view_results)
        self.view_button.setEnabled(False)
        button_layout.addWidget(self.view_button)

        button_group.setLayout(button_layout)
        layout.addWidget(button_group)

        # Прогресс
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

        splitter = QSplitter(Qt.Vertical)

        log_group = QGroupBox("Лог выполнения")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)

        log_buttons = QHBoxLayout()
        self.clear_log_button = QPushButton("Очистить лог")
        self.clear_log_button.clicked.connect(self.clear_log)
        log_buttons.addWidget(self.clear_log_button)

        self.save_log_button = QPushButton("Сохранить лог")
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

        splitter.addWidget(log_group)
        splitter.addWidget(stats_group)
        splitter.setSizes([400, 150])

        layout.addWidget(splitter)
        self.setLayout(layout)

        self.start_time = None
        self.elapsed_time = 0
        self.timer = None
        self.is_paused = False

    def load_dictionary(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить словарь", "",
            "Excel Files (*.xlsx);;CSV Files (*.csv);;Text Files (*.txt)"
        )

        if not file_path:
            return

        try:
            self.log_text.append(f"Загрузка словаря из: {file_path}")
            has_translations = self.translation_check.isChecked()

            if has_translations:
                self.log_text.append("Режим: загрузка слов с переводами (два столбца)")
            else:
                self.log_text.append("Режим: загрузка только слов (один столбец)")

            if file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path, header=None)
            elif file_path.endswith('.csv'):
                try:
                    df = pd.read_csv(file_path, header=None, encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, header=None, encoding='cp1251')
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                words = []
                for line in lines:
                    line_words = re.split(r'[\s,\t;]+', line.strip())
                    words.extend([w for w in line_words if w])
                df = pd.DataFrame(words)

            self.dictionary = []
            self.translations = {}

            seen = set()
            for index, row in df.iterrows():
                word = str(row[0]).strip()
                if word:
                    word_lower = word.lower()
                    if word_lower not in seen:
                        seen.add(word_lower)
                        self.dictionary.append(word)

                        if has_translations and len(row) > 1:
                            translation = str(row[1]).strip()
                        else:
                            translation = ""
                        self.translations[word_lower] = translation

            self.dictionary_loaded = True

            self.dict_label.setText(f"Загружено: {len(self.dictionary)} слов")
            self.dict_label.setStyleSheet("color: green;")

            self.log_text.append(f"✓ Словарь загружен. Уникальных слов: {len(self.dictionary)}")

            translation_count = sum(1 for t in self.translations.values() if t)
            if translation_count > 0:
                self.log_text.append(f"✓ Найдено переводов: {translation_count}")
            elif has_translations:
                self.log_text.append(f"⚠ Переводы не найдены (второй столбец пуст или отсутствует)")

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

        all_chars = ''.join(self.dictionary).lower()
        unique_chars = set(all_chars)

        stats = f"""
        Статистика словаря:
        • Всего слов: {total_words}
        • Слов с переводами: {translation_count}
        • Длина слова: мин={min_length}, средн={avg_length:.1f}, макс={max_length}
        • Уникальных символов: {len(unique_chars)}
        • Примеры: {self.dictionary[0]}, {self.dictionary[1] if len(self.dictionary) > 1 else ''}, ...
        """

        self.stats_text.setPlainText(stats.strip())

    def show_dict_info(self):
        if not self.dictionary:
            QMessageBox.information(self, "Информация", "Словарь не загружен.")
            return

        info_text = f"""
        Информация о словаре:

        Количество слов: {len(self.dictionary)}
        Слов с переводами: {sum(1 for t in self.translations.values() if t)}

        Примеры слов с переводами (первые 5):
        """

        count = 0
        for word in self.dictionary[:10]:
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
            self, "Загрузить список топонимов", "",
            "Excel Files (*.xlsx);;CSV Files (*.csv);;Text Files (*.txt)"
        )

        if not file_path:
            return

        try:
            self.log_text.append(f"Загрузка топонимов из: {file_path}")

            if file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path, header=None)
            elif file_path.endswith('.csv'):
                try:
                    df = pd.read_csv(file_path, header=None, encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, header=None, encoding='cp1251')
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                words = []
                for line in lines:
                    line_words = re.split(r'[\s,\t;]+', line.strip())
                    words.extend([w for w in line_words if w])
                df = pd.DataFrame(words)

            self.toponyms = df[0].dropna().astype(str).tolist()

            cleaned_toponyms = []
            for toponym in self.toponyms:
                cleaned = toponym.strip()
                if cleaned:
                    cleaned = ' '.join(cleaned.split())
                    cleaned_toponyms.append(cleaned)

            unique_toponyms = []
            seen = set()
            for toponym in cleaned_toponyms:
                toponym_lower = toponym.lower()
                if toponym_lower not in seen:
                    seen.add(toponym_lower)
                    unique_toponyms.append(toponym)

            self.toponyms = unique_toponyms
            self.toponyms_loaded = True

            self.toponyms_label.setText(f"Загружено: {len(self.toponyms)} топонимов")
            self.toponyms_label.setStyleSheet("color: green;")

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
        • Первые 5: {', '.join(self.toponyms[:5])}
        """

        current_stats = self.stats_text.toPlainText()
        if "Статистика словаря:" in current_stats:
            current_stats += "\n\n" + stats.strip()
            self.stats_text.setPlainText(current_stats)

    def show_toponyms_info(self):
        if not self.toponyms:
            QMessageBox.information(self, "Информация", "Список топонимов не загружен.")
            return

        info_text = f"""
        Информация о топонимах:

        Количество топонимов: {len(self.toponyms)}

        Первые 20 топонимов:
        {chr(10).join(f'{i + 1}. {toponym}' for i, toponym in enumerate(self.toponyms[:20]))}
        """

        if len(self.toponyms) > 20:
            info_text += f"\n\n... и еще {len(self.toponyms) - 20} топонимов"

        QMessageBox.information(self, "Информация о топонимах", info_text.strip())

    def apply_quick_setup(self, index):
        setups = [
            {"ro": 0.7, "top_n": 20, "model": 0},
            {"ro": 0.5, "top_n": 30, "model": 0},
            {"ro": 0.8, "top_n": 10, "model": 0},
            {"ro": 0.9, "top_n": 5, "model": 1}
        ]

        if index < len(setups):
            setup = setups[index]
            self.ro_threshold.setValue(setup["ro"])
            self.top_n_spin.setValue(setup["top_n"])
            self.model_combo.setCurrentIndex(setup["model"])

            self.log_text.append(f"Применена настройка: {self.quick_setup_combo.currentText()}")

    def update_start_button_state(self):
        has_dict = len(self.dictionary) > 0
        has_toponyms = len(self.toponyms) > 0

        self.start_button.setEnabled(has_dict and has_toponyms)

        if has_dict and has_toponyms:
            self.log_text.append("✓ Готов к поиску: загружены и словарь, и топонимы")

    def start_batch_search(self):
        if not self.dictionary or not self.toponyms:
            self.log_text.append("✗ Ошибка: не загружены данные")
            return

        self.all_results = []
        self.batch_workers = []
        self.current_search_index = 0

        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.view_button.setEnabled(False)

        self.overall_progress.setMaximum(len(self.toponyms))
        self.overall_progress.setValue(0)

        self.start_time = time.time()
        self.elapsed_time = 0
        self.is_paused = False
        self.start_timer()

        self.log_text.append("=" * 50)
        self.log_text.append(f"  Начало пакетного поиска")
        self.log_text.append(f"• Топонимов для обработки: {len(self.toponyms)}")
        self.log_text.append(f"• Словарь: {len(self.dictionary)} слов")
        self.log_text.append(f"• Параметры: RO ≥ {self.ro_threshold.value()}, "
                             f"результатов на топоним: {self.top_n_spin.value()}")

        if self.use_rating_filter_check.isChecked():
            self.log_text.append(f"• Фильтр по рейтингу: ≥ {self.rating_threshold.value()}")

        self.log_text.append("=" * 50)

        self.start_next_search()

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
            'ro_threshold': self.ro_threshold.value(),
            'min_word_length': self.min_word_length.value(),
            'transform_type': self.model_combo.currentIndex(),
            'top_n': self.top_n_spin.value(),
            'max_layer2_candidates': self.max_candidates.value(),
            'exclude_similar': self.exclude_similar_check.isChecked(),
            'use_rating_filter': self.use_rating_filter_check.isChecked(),
            'rating_threshold': self.rating_threshold.value()
        }

        worker = SearchWorker(current_toponym, self.dictionary, params)
        worker.progress.connect(self.update_current_progress)
        worker.status.connect(self.update_current_status)
        worker.finished.connect(self.on_single_search_finished)

        self.batch_workers.append(worker)
        worker.start()

        self.log_text.append(f"▶ Начало поиска для: '{current_toponym}'")

    def update_current_progress(self, value):
        self.current_progress.setValue(value)

    def update_current_status(self, message):
        pass

    def on_single_search_finished(self, results):
        current_toponym = self.toponyms[self.current_search_index]
        transform_type = self.model_combo.currentIndex()
        toponym_transformed = dolgopolsky_transform(current_toponym, transform_type)

        self.all_results.append({
            'toponym': current_toponym,
            'toponym_transformed': toponym_transformed,
            'results': results,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'transform_type': transform_type
        })

        self.overall_progress.setValue(self.current_search_index + 1)

        found_count = len(results)
        if found_count > 0:
            best_match = results[0]['word'] if results else "нет"
            best_rating = results[0]['rating'] if results else 0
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
            self.pause_button.setText("⏸ Пауза")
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
        toponyms_with_results = sum(1 for r in self.all_results if r['results'])
        toponyms_without_results = processed - toponyms_with_results

        best_matches = []
        for result in self.all_results[:5]:
            if result['results']:
                best_matches.append(
                    f"{result['toponym']} → {result['results'][0]['word']} (рейтинг: {result['results'][0]['rating']:.3f})")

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

        stats += f"""

        Примеры лучших совпадений:
        {chr(10).join(f'• {match}' for match in best_matches)}
        """

        self.stats_text.setPlainText(stats.strip())

    def get_total_candidates(self):
        return sum(len(result['results']) for result in self.all_results)

    def start_timer(self):
        if self.timer is None:
            self.timer = self.startTimer(1000)

    def stop_timer(self):
        if self.timer is not None:
            self.killTimer(self.timer)
            self.timer = None

    def timerEvent(self, event):
        if not self.is_paused:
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
            self, "Экспорт всех результатов", "", "Excel Files (*.xlsx)"
        )

        if not file_path:
            return

        try:
            all_data = []

            for batch_result in self.all_results:
                toponym = batch_result['toponym']
                timestamp = batch_result['timestamp']

                for i, result in enumerate(batch_result['results']):
                    translation = self.translations.get(result['word'].lower(), "")

                    row = {
                        'Топоним': toponym,
                        'Топоним_преобразованный': batch_result['toponym_transformed'],
                        'Ранг': i + 1,
                        'Слово': result['word'],
                        'Слово_преобразованное': result['transformed'],
                        'Перевод': translation,
                        'RO': result['ro'],
                        'LCS2': result['lcs2'],
                        'LEV': result['lev'],
                        'Рейтинг': result['rating'],
                        'Соотношение_длин': result['length_ratio'],
                        'Общих_букв': result['common_chars'],
                    }
                    all_data.append(row)

            df = pd.DataFrame(all_data)

            params_df = pd.DataFrame({
                'Параметр': [
                    'Порог RO', 'Результатов на топоним', 'Модель',
                    'Мин. длина слова', 'Макс. кандидатов', 'Исключать похожие',
                    'Фильтр по рейтингу', 'Порог рейтинга'
                ],
                'Значение': [
                    self.ro_threshold.value(),
                    self.top_n_spin.value(),
                    self.model_combo.currentText(),
                    self.min_word_length.value(),
                    self.max_candidates.value(),
                    'Да' if self.exclude_similar_check.isChecked() else 'Нет',
                    'Да' if self.use_rating_filter_check.isChecked() else 'Нет',
                    self.rating_threshold.value() if self.use_rating_filter_check.isChecked() else 'Не применялся'
                ]
            })

            stats_data = {
                'Метрика': [
                    'Всего топонимов', 'Обработано топонимов',
                    'Топонимов с результатами', 'Всего кандидатов',
                    'Среднее кандидатов на топоним', 'Затраченное время'
                ],
                'Значение': [
                    len(self.toponyms),
                    len(self.all_results),
                    sum(1 for r in self.all_results if r['results']),
                    len(all_data),
                    len(all_data) / max(len(self.all_results), 1),
                    self.format_time(self.elapsed_time)
                ]
            }
            stats_df = pd.DataFrame(stats_data)

            with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Результаты', index=False)
                params_df.to_excel(writer, sheet_name='Параметры', index=False)
                stats_df.to_excel(writer, sheet_name='Статистика', index=False)

                summary_data = []
                for batch_result in self.all_results:
                    toponym = batch_result['toponym']
                    count = len(batch_result['results'])
                    best_word = batch_result['results'][0]['word'] if batch_result['results'] else '—'
                    best_rating = batch_result['results'][0]['rating'] if batch_result['results'] else 0

                    summary_data.append({
                        'Топоним': toponym,
                        'Найдено_кандидатов': count,
                        'Лучший_кандидат': best_word,
                        'Рейтинг_лучшего': best_rating
                    })

                if summary_data:
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Сводка', index=False)

            self.log_text.append(f"✓ Результаты экспортированы в: {file_path}")

            QMessageBox.information(
                self, "Успех",
                f"Все результаты успешно экспортированы!\n\n"
                f"Файл: {file_path}\n"
                f"Записей: {len(all_data)}\n"
                f"Топонимов: {len(self.all_results)}"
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
            view_dialog.setMinimumSize(1200, 800)
            view_dialog.setAttribute(Qt.WA_DeleteOnClose)

            # !!! ВАЖНО: сначала создаём layout
            layout = QVBoxLayout()
            # Теперь layout определён, можно его использовать

            # --- Информация о модели Долгопольского ---
            if self.all_results:
                transform_type = self.all_results[0].get('transform_type', 0)
            else:
                transform_type = 0

            model_names = {
                0: "D0: без преобразований",
                1: "D1: гласные → H",
                2: "D2: только согласные",
                3: "D3: первые две согласные"
            }
            model_text = f"Модель Долгопольского: {model_names.get(transform_type, 'неизвестно')}"
            model_label = QLabel(model_text)
            model_label.setStyleSheet("font-weight: bold; color: #2c3e50;")

            top_panel = QHBoxLayout()
            top_panel.addWidget(model_label)
            top_panel.addSpacing(20)
            top_panel.addWidget(QLabel("Выберите топоним:"))

            toponym_combo = QComboBox()
            toponym_combo.addItem("Все топонимы (все результаты)", -1)

            for i, batch_result in enumerate(self.all_results):
                toponym = batch_result['toponym']
                count = len(batch_result['results'])
                toponym_combo.addItem(f"{i + 1}. {toponym} ({count} кандидатов)", i)

            top_panel.addWidget(toponym_combo)

            # search_layout = QHBoxLayout()
            # search_layout.addWidget(QLabel("Поиск по словам:"))

            search_input = QLineEdit()
            search_input.setPlaceholderText("Введите текст для поиска по словам и переводам...")
            top_panel.addWidget(search_input)

            clear_search_button = QPushButton("Очистить поиск")
            top_panel.addWidget(clear_search_button)

            top_panel.addStretch()

            layout.addLayout(top_panel)

            filter_info_label = QLabel("")
            filter_info_label.setStyleSheet("color: blue; font-style: italic;")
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
                    toponym = batch_result['toponym']
                    toponym_transformed = batch_result['toponym_transformed']
                    results = batch_result['results']
                    for i, result in enumerate(results):
                        combined_result = result.copy()
                        combined_result['toponym'] = toponym
                        combined_result['toponym_transformed'] = toponym_transformed
                        combined_result['original_rank'] = i + 1
                        combined_results.append(combined_result)
                combined_results.sort(key=lambda x: x['rating'], reverse=True)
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
                    batch_result = self.all_results[data_index]
                    all_results = batch_result['results']

                if search_filter:
                    filtered = []
                    for result in all_results:
                        word_match = search_filter in result['word'].lower()

                        translation = self.translations.get(result['word'].lower(), "")
                        translation_match = search_filter in translation.lower() if translation else False

                        transformed_match = search_filter in result.get('transformed', '').lower()

                        if showing_all_results:
                            toponym_match = search_filter in result.get('toponym', '').lower()
                        else:
                            toponym_match = False

                        if word_match or translation_match or transformed_match or toponym_match:
                            filtered.append(result)

                    current_filtered_results = filtered
                    filter_text = f"Найдено {len(filtered)} из {len(all_results)} результатов по запросу: '{search_filter}'"
                    if showing_all_results:
                        filter_text += " (режим: Все топонимы)"
                    filter_info_label.setText(filter_text)
                    filter_info_label.setStyleSheet("color: green; font-style: italic;")
                else:
                    current_filtered_results = all_results
                    if showing_all_results:
                        filter_text = f"Все результаты ({len(all_results)} записей из {len(self.all_results)} топонимов)"
                    else:
                        filter_text = "Все результаты"
                    filter_info_label.setText(filter_text)
                    filter_info_label.setStyleSheet("color: blue; font-style: italic;")

                update_results_table()

            def update_results_table():
                nonlocal showing_all_results, current_filtered_results

                if showing_all_results:
                    results_table.setColumnCount(12)
                    results_table.setHorizontalHeaderLabels([
                        "Топоним (исходный)", "Топоним (преобразованный)", "Ранг",
                        "Слово (исходный)", "Слово (преобразованный)", "Перевод",
                        "RO", "LCS2", "LEV", "Рейтинг",
                        "Соотношение длин", "Общих букв"
                    ])
                else:
                    results_table.setColumnCount(
                        10)
                    results_table.setHorizontalHeaderLabels([
                        "Ранг", "Слово (исходный)", "Слово (преобразованный)", "Перевод",
                        "RO", "LCS2", "LEV", "Рейтинг",
                        "Соотношение длин", "Общих букв"
                    ])

                results_table.setRowCount(len(current_filtered_results))

                header = results_table.horizontalHeader()
                if showing_all_results:
                    header.setSectionResizeMode(0, QHeaderView.Stretch)
                    header.setSectionResizeMode(2, QHeaderView.Stretch)
                    header.setSectionResizeMode(3, QHeaderView.Stretch)
                else:
                    header.setSectionResizeMode(1, QHeaderView.Stretch)
                    header.setSectionResizeMode(2, QHeaderView.Stretch)

                for i, result in enumerate(current_filtered_results):
                    translation = self.translations.get(result['word'].lower(), "")
                    if showing_all_results:
                        toponym_item = QTableWidgetItem(result['toponym'])
                        toponym_d1_item = QTableWidgetItem(result.get('toponym_transformed', ''))
                        word_item = QTableWidgetItem(result['word'])
                        word_d1_item = QTableWidgetItem(result.get('transformed', ''))
                        trans_item = QTableWidgetItem(translation)

                        if search_filter:
                            if search_filter in result['toponym'].lower():
                                toponym_item.setBackground(Qt.yellow)
                            if search_filter in result.get('toponym_transformed', '').lower():
                                toponym_d1_item.setBackground(Qt.yellow)
                            if search_filter in result['word'].lower():
                                word_item.setBackground(Qt.yellow)
                            if search_filter in result.get('transformed', '').lower():
                                word_d1_item.setBackground(Qt.yellow)
                            if translation and search_filter in translation.lower():
                                trans_item.setBackground(Qt.yellow)

                        results_table.setItem(i, 0, toponym_item)
                        results_table.setItem(i, 1, toponym_d1_item)
                        results_table.setItem(i, 2, QTableWidgetItem(str(i + 1)))  # общий ранг
                        results_table.setItem(i, 3, word_item)
                        results_table.setItem(i, 4, word_d1_item)
                        results_table.setItem(i, 5, trans_item)
                        results_table.setItem(i, 6, QTableWidgetItem(f"{result['ro']:.3f}"))
                        results_table.setItem(i, 7, QTableWidgetItem(f"{result['lcs2']:.3f}"))
                        results_table.setItem(i, 8, QTableWidgetItem(f"{result['lev']:.3f}"))
                        results_table.setItem(i, 9, QTableWidgetItem(f"{result['rating']:.3f}"))
                        results_table.setItem(i, 10, QTableWidgetItem(f"{result['length_ratio']:.2f}"))
                        results_table.setItem(i, 11, QTableWidgetItem(str(result['common_chars'])))
                    else:
                        word_item = QTableWidgetItem(result['word'])
                        word_d1_item = QTableWidgetItem(result.get('transformed', ''))
                        trans_item = QTableWidgetItem(translation)
                        results_table.setItem(i, 0, QTableWidgetItem(str(result.get('original_rank', i + 1))))
                        results_table.setItem(i, 1, word_item)
                        results_table.setItem(i, 2, word_d1_item)
                        results_table.setItem(i, 3, trans_item)
                        results_table.setItem(i, 4, QTableWidgetItem(f"{result['ro']:.3f}"))
                        results_table.setItem(i, 5, QTableWidgetItem(f"{result['lcs2']:.3f}"))
                        results_table.setItem(i, 6, QTableWidgetItem(f"{result['lev']:.3f}"))
                        results_table.setItem(i, 7, QTableWidgetItem(f"{result['rating']:.3f}"))
                        results_table.setItem(i, 8, QTableWidgetItem(f"{result['length_ratio']:.2f}"))
                        results_table.setItem(i, 9, QTableWidgetItem(str(result['common_chars'])))

                    if search_filter:
                        if search_filter in result['word'].lower():
                            if showing_all_results:
                                results_table.item(i, 2).setBackground(Qt.yellow)
                            else:
                                results_table.item(i, 1).setBackground(Qt.yellow)

                        if translation and search_filter in translation.lower():
                            if showing_all_results:
                                results_table.item(i, 3).setBackground(Qt.yellow)
                            else:
                                results_table.item(i, 2).setBackground(Qt.yellow)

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
                        original_total = len(self.all_results[data_index]['results'])

                        if search_filter:
                            results_info_label.setText(
                                f"Показано: {total} из {original_total} результатов. "
                                f"Поиск: '{search_filter}'"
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
                else:
                    batch_result = self.all_results[data_index]
                    filter_info_label.setText(
                        f"Топоним: {batch_result['toponym']}  (Преобразованный топоним: {batch_result['toponym_transformed']})"
                    )
                update_filtered_results()

            def on_search_changed(text):
                nonlocal search_filter
                search_filter = text.lower().strip()
                update_filtered_results()

            def clear_search():
                search_input.clear()
                search_filter = ""
                update_filtered_results()

            def export_current_results():
                if not current_filtered_results:
                    QMessageBox.warning(view_dialog, "Нет данных", "Нет результатов для экспорта.")
                    return

                data_index = toponym_combo.currentData()

                if data_index == -1:  # "Все топонимы"
                    default_filename = "все_результаты.xlsx"
                    dialog_title = "Экспорт всех результатов"
                else:
                    if data_index is None or data_index >= len(self.all_results):
                        return
                    batch_result = self.all_results[data_index]
                    toponym = batch_result['toponym']
                    default_filename = f"результаты_{toponym}.xlsx"
                    dialog_title = f"Экспорт результатов для '{toponym}'"

                file_path, _ = QFileDialog.getSaveFileName(
                    view_dialog, dialog_title,
                    default_filename, "Excel Files (*.xlsx)"
                )

                if not file_path:
                    return

                try:
                    export_data = []
                    for i, result in enumerate(current_filtered_results):
                        translation = self.translations.get(result['word'].lower(), "")

                        row_data = {
                            'Общий_ранг': i + 1,
                            'Топоним (исходный)': result.get('toponym', ''),
                            'Топоним (D1)': result.get('toponym_transformed', ''),
                            'Ранг_в_топониме': result.get('original_rank', ''),
                            'Слово (кандидат)': result['word'],
                            'D1 (кандидат)': result.get('transformed', ''),
                            'Перевод': translation,
                            'RO': result['ro'],
                            'LCS2': result['lcs2'],
                            'LEV': result['lev'],
                            'Рейтинг': result['rating'],
                            'Соотношение_длин': result['length_ratio'],
                            'Общих_букв': result['common_chars']
                        }

                        if showing_all_results:
                            row_data['Топоним'] = result.get('toponym', '')
                            row_data['Ранг_в_топониме'] = result.get('original_rank', '')

                        export_data.append(row_data)

                    df = pd.DataFrame(export_data)

                    if showing_all_results:
                        cols = ['Общий_ранг',
                                'Топоним (исходный)',
                                'Топоним (D1)',
                                'Ранг_в_топониме',
                                'Слово (кандидат)',
                                'D1 (кандидат)',
                                'Перевод',
                                'RO',
                                'LCS2',
                                'LEV',
                                'Рейтинг',
                                'Соотношение_длин',
                                'Общих_букв']
                        cols = [col for col in cols if col in df.columns]
                        df = df[cols]

                    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                        df.to_excel(writer, sheet_name='Результаты', index=False)

                        info_data = []
                        info_data.append({'Параметр': 'Режим просмотра',
                                          'Значение': 'Все топонимы' if showing_all_results else 'Один топоним'})
                        if search_filter:
                            info_data.append({'Параметр': 'Поисковый запрос', 'Значение': search_filter})

                        if info_data:
                            info_df = pd.DataFrame(info_data)
                            info_df.to_excel(writer, sheet_name='Параметры', index=False)

                    QMessageBox.information(
                        view_dialog, "Успех",
                        f"Результаты успешно экспортированы:\n{file_path}\n"
                        f"Записей: {len(current_filtered_results)}\n"
                        f"Режим: {'Все топонимы' if showing_all_results else 'Один топоним'}"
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
            print(f"Ошибка в view_results: {e}")
            import traceback
            traceback.print_exc()

    def clear_log(self):
        self.log_text.clear()
        self.log_text.append("Лог очищен.")

    def save_log(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить лог", "", "Text Files (*.txt)"
        )

        if not file_path:
            return

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(self.log_text.toPlainText())

            self.log_text.append(f"✓ Лог сохранен в: {file_path}")

        except Exception as e:
            self.log_text.append(f"✗ Ошибка сохранения лога: {str(e)}")
