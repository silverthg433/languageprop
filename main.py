import contextlib
import datetime
import logging
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from constants import NOISE_TYPES, Metric, TransformModel, is_similarity_metric
from dolgopolsky import (
    RUSSIAN_ALPHABET,
    compute_ranking_sum,
    compute_similarity_metrics,
)
from dolgopolsky import transform as dolgopolsky_transform
from linguist_searcher import BatchSearcherDialog
from verification_extension import VerificationSuite

logger = logging.getLogger(__name__)

APP_STYLESHEET = """
QWidget {
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    font-weight: bold;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #f6f8fa;
    border: 1px solid #c8d1dc;
    border-radius: 5px;
    padding: 6px 12px;
}
QPushButton:hover {
    background-color: #eef2f6;
}
QPushButton:disabled {
    color: #9aa5b1;
    background-color: #f3f4f6;
}
QTextEdit, QLineEdit, QComboBox {
    border: 1px solid #c8d1dc;
    border-radius: 4px;
    padding: 4px 6px;
    background-color: #ffffff;
}
"""


def _read_word_list_file(file_path: str):
    if file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path, header=None)
        return df[0].dropna().tolist()
    try:
        df = pd.read_csv(file_path, header=None, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, header=None, encoding='cp1251')
    return df[0].dropna().tolist()


class ToponymDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle("Калькулятор лингвиста")
        self.resize(920, 700)
        self.setMinimumSize(760, 560)

        layout = QVBoxLayout()

        grid = QGridLayout()
        grid.addWidget(QLabel("Топоним (ввод вручную):"), 0, 0)
        self.toponym_input = QLineEdit()
        grid.addWidget(self.toponym_input, 0, 1)

        grid.addWidget(QLabel("Кандидаты (по одному на строку):"), 1, 0)
        self.candidates_input = QTextEdit()
        self.candidates_input.setPlaceholderText("Введите список кандидатов, по одному на строку")
        grid.addWidget(self.candidates_input, 1, 1)

        grid.addWidget(QLabel("Модель преобразования:"), 2, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "D0: Без преобразований",
            "D1: Гласные -> H (Долгопольский)",
            "D2: Только согласные",
            "D3: Первые две согласные"
        ])
        grid.addWidget(self.model_combo, 2, 1)

        layout.addLayout(grid)

        btn_layout = QHBoxLayout()
        self.compute_button = QPushButton("Вычислить ранжирование")
        self.compute_button.clicked.connect(self.compute_ranking)
        btn_layout.addWidget(self.compute_button)

        self.export_button = QPushButton("Экспорт ранжирования в Excel")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        btn_layout.addWidget(self.export_button)

        self.verify_button = QPushButton("▶ Верификация")
        self.verify_button.setToolTip("Генерация искажённых наборов и усреднение AvgSUM по кандидатам")
        self.verify_button.clicked.connect(self.run_verification_from_dialog)
        btn_layout.addWidget(self.verify_button)

        layout.addLayout(btn_layout)

        layout.addWidget(QLabel("Результат (ранжирование):"))
        self.result_area = QTextEdit()
        self.result_area.setReadOnly(True)
        layout.addWidget(self.result_area)

        layout.addWidget(QLabel("Результаты верификации:"))
        self.verif_area = QTextEdit()
        self.verif_area.setReadOnly(True)
        self.verif_area.setMinimumHeight(220)
        layout.addWidget(self.verif_area)

        self.setLayout(layout)

        self.last_results = None
        self._last_verif_results = None

    def _compute_sum_for_candidate(self, top, cand, model_index):
        return compute_ranking_sum(top, cand, model_index)

    def compute_ranking(self):
        top = self.toponym_input.text().strip()
        if not top:
            self.result_area.setText("Ошибка: введите топоним.")
            return
        cand_text = self.candidates_input.toPlainText().strip()
        if not cand_text:
            self.result_area.setText("Ошибка: введите кандидатов.")
            return
        candidates = [line.strip() for line in cand_text.splitlines() if line.strip()]
        if not candidates:
            self.result_area.setText("Ошибка: список кандидатов пуст.")
            return

        model_index = self.model_combo.currentIndex()
        rows = []
        for cand in candidates:
            total_sum, ro, lcs2, lev = self._compute_sum_for_candidate(top, cand, model_index)
            rows.append({'candidate': cand, 'SUM': total_sum, 'RO': ro, 'LCS2': lcs2, 'LEV': lev})

        results_sorted = sorted(rows, key=lambda x: (x['SUM'], x['RO']), reverse=True)
        self.last_results = results_sorted
        self.export_button.setEnabled(len(results_sorted) > 0)

        out_lines = [
            f"Топоним: {top}",
            f"Модель: D{model_index}",
            "",
            f"{'#':>2} {'Кандидат':<30}  {'RO':>6} {'LCS2':>6} {'LEV':>6} {'SUM':>7}",
            '-' * 80
        ]
        for i, r in enumerate(results_sorted, start=1):
            out_lines.append(
                f"{i:2d}. {r['candidate']:<28} {r['RO']:6.3f} {r['LCS2']:6.3f} {r['LEV']:6.3f} {r['SUM']:7.3f}"
            )
        self.result_area.setText("\n".join(out_lines))

    def export_results(self):
        if not self.last_results:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт ранжирования в Excel", "", "Excel Files (*.xlsx)"
        )
        if not file_path:
            return
        if not file_path.lower().endswith('.xlsx'):
            file_path += '.xlsx'
        try:
            df = pd.DataFrame(self.last_results)
            df.to_excel(file_path, sheet_name='Ranking', index=False)
            self.result_area.append(f"\nРанжирование сохранено в {file_path}")
            self.export_button.setEnabled(False)
        except Exception as e:
            self.result_area.append(f"\nОшибка при экспорте: {e}")

    def run_verification_from_dialog(self):
        top = self.toponym_input.text().strip()
        if not top:
            self.verif_area.setText("Ошибка: введите топоним для верификации.")
            return
        cand_text = self.candidates_input.toPlainText().strip()
        if not cand_text:
            self.verif_area.setText("Ошибка: введите кандидатов для верификации.")
            return
        original_candidates = [line.strip() for line in cand_text.splitlines() if line.strip()]
        if not original_candidates:
            self.verif_area.setText("Ошибка: список кандидатов пуст.")
            return

        if not (self.parent and hasattr(self.parent, 'verif') and hasattr(self.parent.verif, '_generate_distorted_list')):
            self.verif_area.setText("Ошибка: в проекте отсутствует VerificationSuite.")
            return

        model_index = self.model_combo.currentIndex()
        noise_types = list(NOISE_TYPES)
        levels = [0, 10, 20, 30, 40, 50]
        trials = 5
        verif = self.parent.verif

        base_sums = [self._compute_sum_for_candidate(top, cand, model_index)[0] for cand in original_candidates]
        base_avg_sum = float(np.mean(base_sums)) if base_sums else 0.0

        summary_rows = []
        journal_for_export = {}
        sum_per_trial = {}

        total_steps = len(noise_types) * len(levels) * trials
        step = 0

        progress = None
        if hasattr(self.parent, 'create_progress_dialog'):
            progress = self.parent.create_progress_dialog("Верификация", "Выполняется...")

        for noise in noise_types:
            journal_for_export[noise] = []
            sum_per_trial[noise] = []
            for lvl in levels:
                avg_sums_this_level = []
                for t in range(trials):
                    step += 1
                    if progress:
                        progress.setValue(int(100 * step / total_steps))
                        progress.setLabelText(f"{noise} {lvl}% (trial {t + 1}/{trials})")
                        QApplication.processEvents()

                    distorted = verif._generate_distorted_list(original_candidates, noise, lvl, seed=t)
                    for pos, token in enumerate(distorted):
                        journal_for_export[noise].append({
                            'Level': int(lvl),
                            'Trial': int(t + 1),
                            'Position': int(pos + 1),
                            'DistortedCandidate': token
                        })

                    sums_in_this_list = [
                        self._compute_sum_for_candidate(top, cand, model_index)[0] for cand in distorted
                    ]
                    avg_sum_list = float(np.mean(sums_in_this_list)) if sums_in_this_list else 0.0
                    avg_sums_this_level.append(avg_sum_list)

                    sum_per_trial[noise].append({
                        'Level': int(lvl),
                        'Trial': int(t + 1),
                        'AvgSUM_of_list': avg_sum_list
                    })

                avg_sum_noisy = float(np.mean(avg_sums_this_level)) if avg_sums_this_level else 0.0
                delta = float(base_avg_sum - avg_sum_noisy)
                rel_drop = float(delta / base_avg_sum) if base_avg_sum != 0 else 0.0

                summary_rows.append({
                    'Noise': noise,
                    'Level': int(lvl),
                    'BaseAvgSUM': base_avg_sum,
                    'AvgSUM_noisy': avg_sum_noisy,
                    'Delta': delta,
                    'RelDrop': rel_drop
                })

        if progress:
            progress.setValue(100)
            progress.close()

        df_summary = pd.DataFrame(summary_rows)
        self._last_verif_results = {
            'BaseAvgSUM': base_avg_sum,
            'summary': df_summary,
            'journal': journal_for_export,
            'sum_per_trial': sum_per_trial
        }

        out_lines = [
            f"BaseAvgSUM (среднее SUM по исходному списку) = {base_avg_sum:.6f}",
            "Сводка (Noise / Level / AvgSUM_noisy / Delta / RelDrop):"
        ]
        for _, r in df_summary.iterrows():
            out_lines.append(
                f"{r['Noise']:<14} {int(r['Level']):>3}% | "
                f"AvgSUM={r['AvgSUM_noisy']:.6f}  Delta={r['Delta']:.6f}  RelDrop={r['RelDrop']:.3%}"
            )
        self.verif_area.setText("\n".join(out_lines))

        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        default_xlsx = f"verification_avgsum_{ts}.xlsx"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить отчёт верификации", default_xlsx, "Excel Files (*.xlsx)"
        )
        if not save_path:
            self.verif_area.append("\nСохранение в Excel и построение графиков пропущены.")
            return
        if not save_path.lower().endswith('.xlsx'):
            save_path += '.xlsx'

        try:
            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                df_summary.to_excel(writer, sheet_name='Summary', index=False)

                for noise, rows in journal_for_export.items():
                    if rows:
                        sheet_name = f"{noise}_journal"[:31]
                        base = sheet_name
                        idx = 1
                        while sheet_name in writer.sheets:
                            sheet_name = (base[:28] + f"_{idx}") if len(base) > 28 else f"{base}_{idx}"
                            idx += 1
                        pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_name, index=False)

                for noise, rows in sum_per_trial.items():
                    if rows:
                        sheet_name = f"{noise}_trial_sums"[:31]
                        base = sheet_name
                        idx = 1
                        while sheet_name in writer.sheets:
                            sheet_name = (base[:28] + f"_{idx}") if len(base) > 28 else f"{base}_{idx}"
                            idx += 1
                        pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_name, index=False)

            base_dir = os.path.dirname(os.path.abspath(save_path))
            plots_dir = os.path.join(base_dir, f"verification_plots_{ts}")
            os.makedirs(plots_dir, exist_ok=True)

            pivot = df_summary.pivot_table(index='Level', columns='Noise', values='AvgSUM_noisy')

            plt.figure(figsize=(8, 5))
            for noise in pivot.columns:
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker='o', label=noise)
            plt.hlines(base_avg_sum, xmin=min(pivot.index), xmax=max(pivot.index), linestyles='--', label='BaseAvgSUM')
            plt.title("AvgSUM (по списку) vs Noise Level — все шумы")
            plt.xlabel("Noise level (%)")
            plt.ylabel("AvgSUM")
            plt.xticks(sorted(pivot.index))
            plt.grid(True)
            plt.legend(loc='best', fontsize='small')
            combined_png = os.path.join(plots_dir, "avgsum_all_noises.png")
            plt.tight_layout()
            plt.savefig(combined_png)
            plt.close()

            noise_pngs = {}
            for noise in pivot.columns:
                plt.figure(figsize=(6, 4))
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker='o')
                plt.hlines(base_avg_sum, xmin=min(pivot.index), xmax=max(pivot.index), linestyles='--')
                plt.title(f"AvgSUM vs Level — {noise}")
                plt.xlabel("Noise level (%)")
                plt.ylabel("AvgSUM")
                plt.xticks(sorted(pivot.index))
                plt.grid(True)
                png_file = os.path.join(plots_dir, f"avgsum_{noise}.png")
                plt.tight_layout()
                plt.savefig(png_file)
                plt.close()
                noise_pngs[noise] = png_file

            delta_pivot = df_summary.pivot_table(index='Level', columns='Noise', values='Delta')
            delta_pngs = {}
            plt.figure(figsize=(8, 5))
            for noise in delta_pivot.columns:
                series = delta_pivot[noise].reindex(sorted(delta_pivot.index))
                plt.plot(series.index, series.values, marker='o', label=noise)
            plt.title("Delta (BaseAvgSUM - AvgSUM_noisy) — all noises")
            plt.xlabel("Noise level (%)")
            plt.ylabel("Delta")
            plt.xticks(sorted(delta_pivot.index))
            plt.grid(True)
            plt.legend(loc='best', fontsize='small')
            delta_combined_png = os.path.join(plots_dir, "delta_all_noises.png")
            plt.tight_layout()
            plt.savefig(delta_combined_png)
            plt.close()

            for noise in delta_pivot.columns:
                plt.figure(figsize=(6, 4))
                series = delta_pivot[noise].reindex(sorted(delta_pivot.index))
                plt.plot(series.index, series.values, marker='o')
                plt.title(f"Delta vs Level — {noise}")
                plt.xlabel("Noise level (%)")
                plt.ylabel("Delta")
                plt.xticks(sorted(delta_pivot.index))
                plt.grid(True)
                png_file = os.path.join(plots_dir, f"delta_{noise}.png")
                plt.tight_layout()
                plt.savefig(png_file)
                plt.close()
                delta_pngs[noise] = png_file

            wb = load_workbook(save_path)
            charts_name = 'Charts' if 'Charts' not in wb.sheetnames else f"Charts_{ts}"
            ws = wb.create_sheet(title=charts_name)

            def insert_image(target_ws, img_path, cell):
                with contextlib.suppress(Exception):
                    target_ws.add_image(XLImage(img_path), cell)

            insert_image(ws, combined_png, 'A1')
            insert_image(ws, delta_combined_png, 'A25')

            for noise, png_path in noise_pngs.items():
                sheet_nm = f"{noise}_chart"[:31]
                unique = sheet_nm
                idxn = 1
                while unique in wb.sheetnames:
                    unique = f"{sheet_nm}_{idxn}" if len(sheet_nm) <= 27 else (sheet_nm[:27] + f"_{idxn}")
                    idxn += 1
                wsn = wb.create_sheet(title=unique)
                insert_image(wsn, png_path, 'A1')
                if noise in delta_pngs:
                    insert_image(wsn, delta_pngs[noise], 'A25')

            wb.save(save_path)

            self.verif_area.append(f"\nАвто-экспорт: {save_path}")
            self.verif_area.append(f"PNG графики сохранены в: {plots_dir}")

        except Exception as e:
            self.verif_area.append(f"\nОшибка при экспорте/построении графиков: {e}")


class WordProcessingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.words_set1 = []
        self.words_set2 = []
        self.last_matrix = None
        self.extra_matrix = None
        self.sorted_matrix = None
        self.sorted_extra_matrix = None
        self.row_indices = []
        self.dictionary = []
        self.history_metrics = []
        self.history_max = []
        self.repl_counts = []
        self.original_set1 = []
        self.original_set2 = []
        self.sorted_indices = None

        self.model_descriptions = {
            0: "D0: Без преобразований (сравнение без учета регистра)",
            1: "D1: Гласные и согласные (гласные заменяются на H)",
            2: "D2: Только согласные (гласные удаляются)",
            3: "D3: Первые две согласные"
        }

        self.transform_type = TransformModel.RAW
        self.metric_type = Metric.RATCLIFF
        self.d3_metrics = {}
        self.russian_alphabet = RUSSIAN_ALPHABET
        self.initUI()

    def initUI(self):
        self.verif = VerificationSuite(self)
        self.setWindowTitle("Помощник лингвиста")
        self.resize(1500, 820)
        self.setMinimumSize(1100, 680)
        main_layout = QVBoxLayout()

        data_buttons_layout = QHBoxLayout()
        self.load_button1 = QPushButton("Загрузить список A")
        self.load_button1.clicked.connect(self.load_list1)
        data_buttons_layout.addWidget(self.load_button1)

        self.load_button2 = QPushButton("Загрузить список B")
        self.load_button2.clicked.connect(self.load_list2)
        data_buttons_layout.addWidget(self.load_button2)

        self.toponym_button = QPushButton("Калькулятор лингвиста")
        self.toponym_button.clicked.connect(self.open_toponym_dialog)
        data_buttons_layout.addWidget(self.toponym_button)

        self.batch_searcher_button = QPushButton("Пакетный поиск")
        self.batch_searcher_button.clicked.connect(self.open_batch_searcher_dialog)
        data_buttons_layout.addWidget(self.batch_searcher_button)

        self.process_button = QPushButton("Обработать слова")
        self.process_button.clicked.connect(self.process_words)
        self.process_button.setMinimumHeight(38)
        data_buttons_layout.addWidget(self.process_button)

        main_layout.addLayout(data_buttons_layout)

        model_group = QHBoxLayout()
        model_group.addWidget(QLabel("Модель преобразования:"))
        self.transform_combo = QComboBox()
        self.transform_combo.addItems([
            "D0: Без преобразований",
            "D1: Гласные и согласные",
            "D2: Только согласные",
            "D3: Первые две согласные"
        ])
        self.transform_combo.currentIndexChanged.connect(self.update_transform_type)
        model_group.addWidget(self.transform_combo)

        model_group.addWidget(QLabel("Метрика сравнения:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems([
            "Ratcliff Similarity",
            "Longest Common Substring",
            "Levenshtein Distance",
            "Manhattan Distance",
            "Euclidean Distance",
            "Cosine Distance"
        ])
        self.metric_combo.currentIndexChanged.connect(self.update_metric_type)
        model_group.addWidget(self.metric_combo)

        model_group.addStretch()
        main_layout.addLayout(model_group)

        export_group = QHBoxLayout()
        export_group.addWidget(QLabel("Экспорт результатов:"))

        self.export_button = QPushButton("Матрица")
        self.export_button.clicked.connect(self.export_to_excel)
        self.export_button.setEnabled(False)
        export_group.addWidget(self.export_button)

        self.export_sorted_matrix_button = QPushButton("Отсорт. матрица")
        self.export_sorted_matrix_button.clicked.connect(self.export_sorted_matrix_to_excel)
        self.export_sorted_matrix_button.setEnabled(False)
        export_group.addWidget(self.export_sorted_matrix_button)

        self.export_dict_button = QPushButton("Словарь")
        self.export_dict_button.clicked.connect(self.export_dictionary_to_excel)
        self.export_dict_button.setEnabled(False)
        export_group.addWidget(self.export_dict_button)

        self.export_word_button = QPushButton("Отчет в Word")
        self.export_word_button.clicked.connect(self.export_to_word)
        self.export_word_button.setEnabled(False)
        export_group.addWidget(self.export_word_button)

        self.export_complex_dict_button = QPushButton("Комплексный словарь")
        self.export_complex_dict_button.clicked.connect(self.export_complex_dictionary_to_excel)
        self.export_complex_dict_button.setEnabled(False)
        export_group.addWidget(self.export_complex_dict_button)

        main_layout.addLayout(export_group)

        analysis_group = QHBoxLayout()
        analysis_group.addWidget(QLabel("Визуализация:"))

        self.graph_button = QPushButton("График средних")
        self.graph_button.clicked.connect(self.plot_averages_graph)
        self.graph_button.setEnabled(False)
        analysis_group.addWidget(self.graph_button)

        self.dict_graph_button = QPushButton("График словаря")
        self.dict_graph_button.clicked.connect(self.plot_dictionary_averages_graph)
        self.dict_graph_button.setEnabled(False)
        analysis_group.addWidget(self.dict_graph_button)

        self.plot_history_button = QPushButton("График замещения")
        self.plot_history_button.clicked.connect(self.plot_replacement_history)
        self.plot_history_button.setEnabled(False)
        analysis_group.addWidget(self.plot_history_button)

        analysis_group.addStretch()

        analysis_group.addWidget(QLabel("Анализ замещения:"))
        self.n_input = QLineEdit()
        self.n_input.setPlaceholderText("Шаг N")
        self.n_input.setMaximumWidth(80)
        analysis_group.addWidget(self.n_input)

        self.replace_button = QPushButton("Запустить")
        self.replace_button.clicked.connect(self.run_replacement_test)
        analysis_group.addWidget(self.replace_button)

        self.chk_avg = QCheckBox("Среднее по матрице")
        self.chk_avg.setChecked(True)
        analysis_group.addWidget(self.chk_avg)

        self.chk_max = QCheckBox("Среднее от максимумов")
        self.chk_max.setChecked(True)
        analysis_group.addWidget(self.chk_max)

        main_layout.addLayout(analysis_group)

        splitter = QSplitter(Qt.Horizontal)
        self.words_area1 = QTextEdit()
        self.words_area1.setReadOnly(True)
        splitter.addWidget(self.create_labeled_area("Список A", self.words_area1))

        self.words_area2 = QTextEdit()
        self.words_area2.setReadOnly(True)
        splitter.addWidget(self.create_labeled_area("Список B", self.words_area2))

        self.matrix_area = QTextEdit()
        self.matrix_area.setReadOnly(True)
        splitter.addWidget(self.create_labeled_area("Результаты сравнения", self.matrix_area))

        self.dictionary_area = QTextEdit()
        self.dictionary_area.setReadOnly(True)
        splitter.addWidget(self.create_labeled_area("Словарь соответствий", self.dictionary_area))

        main_layout.addWidget(splitter)
        self.setLayout(main_layout)

    def create_labeled_area(self, label_text, text_edit):
        area_layout = QVBoxLayout()
        label = QLabel(label_text)
        label.setStyleSheet("font-weight: bold;")
        area_layout.addWidget(label)
        area_layout.addWidget(text_edit)
        container = QWidget()
        container.setLayout(area_layout)
        return container

    def open_toponym_dialog(self):
        ToponymDialog(self).exec_()

    def open_batch_searcher_dialog(self):
        BatchSearcherDialog(self).exec_()

    def create_progress_dialog(self, title, label_text):
        progress = QProgressDialog(label_text, None, 0, 100, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setValue(0)
        progress.setAutoClose(True)
        progress.setAutoReset(True)
        progress.show()
        QApplication.processEvents()
        return progress

    def load_list1(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить список A", "", "Excel Files (*.xlsx);;CSV Files (*.csv)"
        )
        if not file_path:
            return
        try:
            progress = self.create_progress_dialog("Загрузка списка A", "Начало загрузки списка A...")
            self.words_set1 = _read_word_list_file(file_path)
            numbered_words = [f"{i + 1}. {word}" for i, word in enumerate(self.words_set1)]
            self.words_area1.setText("\n".join(numbered_words))
            progress.setValue(100)
            progress.close()
            self.enable_buttons_if_ready()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить список A:\n{e}")

    def load_list2(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить список B", "", "Excel Files (*.xlsx);;CSV Files (*.csv)"
        )
        if not file_path:
            return
        try:
            progress = self.create_progress_dialog("Загрузка списка B", "Начало загрузки списка B...")
            self.words_set2 = _read_word_list_file(file_path)
            numbered_words = [f"{i + 1}. {word}" for i, word in enumerate(self.words_set2)]
            self.words_area2.setText("\n".join(numbered_words))
            progress.setValue(100)
            progress.close()
            self.enable_buttons_if_ready()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить список B:\n{e}")

    def enable_buttons_if_ready(self):
        ready = bool(self.words_set1) and bool(self.words_set2)
        self.process_button.setEnabled(ready)
        self.transform_combo.setEnabled(ready)
        self.metric_combo.setEnabled(ready)
        self.export_complex_dict_button.setEnabled(ready)
        self.replace_button.setEnabled(ready)
        self.plot_history_button.setEnabled(ready)

    def update_transform_type(self, index):
        self.transform_type = index

    def update_metric_type(self, index):
        self.metric_type = index

    def process_words(self):
        if not self.words_set1 or not self.words_set2:
            self.matrix_area.setText("Пожалуйста, загрузите оба списка.")
            return

        progress = self.create_progress_dialog("Обработка слов", "Обработка слов...")
        progress.setValue(10)

        if self.transform_type == TransformModel.FIRST_TWO_CONSONANTS:
            progress.setLabelText("Преобразование слов по модели D3...")
            transformed_set1 = [self.dolgopolsky_transform(word, transform_type=TransformModel.FIRST_TWO_CONSONANTS) for word in self.words_set1]
            transformed_set2 = [self.dolgopolsky_transform(word, transform_type=TransformModel.FIRST_TWO_CONSONANTS) for word in self.words_set2]
            progress.setValue(40)
            progress.setLabelText("Сравнение слов по модели D3...")
            matches = sum(1 for c1 in transformed_set1 for c2 in transformed_set2 if c1 == c2)
            total_pairs = len(self.words_set1) * len(self.words_set2)
            s_metric = matches / total_pairs if total_pairs > 0 else 0.0
            self.d3_metrics = {'S': s_metric, 'M': matches, 'N': total_pairs}
            self.matrix_area.setText(
                f"Метрика S для D₃: {s_metric:.4f}\n"
                f"Совпадающие пары (M): {matches}\n"
                f"Общее количество пар (N): {total_pairs}"
            )
            self.dictionary_area.clear()
            progress.setValue(100)
            progress.close()
            self.enable_all_buttons()
            return

        progress.setLabelText(f"Преобразование слов по модели {self.model_descriptions[self.transform_type]}...")
        transformed_set1 = [self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in self.words_set1]
        transformed_set2 = [self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in self.words_set2]
        progress.setValue(30)
        progress.setLabelText("Вычисление матрицы сходства/расстояний...")

        self.last_matrix = self.create_similarity_matrix(transformed_set1, transformed_set2)
        progress.setValue(50)
        progress.setLabelText("Сортировка матрицы и построение словаря...")

        if not is_similarity_metric(self.metric_type):
            self.row_indices = np.argsort(np.min(self.last_matrix, axis=1))
            self.sorted_matrix = self.last_matrix[self.row_indices]
            self.sorted_indices = np.argsort(self.sorted_matrix, axis=1)
        else:
            self.row_indices = np.argsort(-np.max(self.last_matrix, axis=1))
            self.sorted_matrix = self.last_matrix[self.row_indices]
            self.sorted_indices = np.argsort(-self.sorted_matrix, axis=1)

        self.sorted_matrix = np.take_along_axis(self.sorted_matrix, self.sorted_indices, axis=1)
        self.sorted_extra_matrix = np.take_along_axis(
            self.extra_matrix[self.row_indices], self.sorted_indices, axis=1
        )

        avg_value = np.mean(self.last_matrix)
        row_vals = np.max(self.last_matrix, axis=1) if is_similarity_metric(self.metric_type) else np.min(self.last_matrix, axis=1)
        col_vals = np.max(self.last_matrix, axis=0) if is_similarity_metric(self.metric_type) else np.min(self.last_matrix, axis=0)
        avg_row_stat = np.mean(row_vals)
        avg_col_stat = np.mean(col_vals)
        var_matrix = np.var(self.last_matrix)
        var_row = np.var(row_vals)
        var_col = np.var(col_vals)
        avg_col_sorted = np.mean(self.sorted_matrix, axis=0)
        avg_col_sorted_text = "\n".join(
            f"Столбец {i + 1}: {value:.2f}" for i, value in enumerate(avg_col_sorted)
        )

        metric_name = self.metric_combo.currentText()
        results_text = (
            f"Метрика: {metric_name}\n"
            f"Среднее по всему полю: {avg_value:.6f}\n"
            f"Среднее по строкам: {avg_row_stat:.6f}\n"
            f"Среднее по столбцам: {avg_col_stat:.6f}\n"
            f"Дисперсия матрицы: {var_matrix:.6f}\n"
            f"Дисперсия по строкам: {var_row:.6f}\n"
            f"Дисперсия по столбцам: {var_col:.6f}\n"
            f"Средние по столбцам (отсортированная):\n{avg_col_sorted_text}"
        )
        self.matrix_area.setText(results_text)

        self.dictionary = []
        top_n = 10
        for i in range(self.sorted_matrix.shape[0]):
            n = min(top_n, self.sorted_matrix.shape[1])
            for j in range(n):
                self.dictionary.append({
                    "Слово A": self.words_set1[self.row_indices[i]],
                    "Слово B": self.words_set2[self.sorted_indices[i, j]],
                    "Значение": self.sorted_matrix[i, j]
                })

        self.dictionary_area.setText("\n".join(
            f"{entry['Слово A']} - {entry['Слово B']}: {entry['Значение']:.6f}" for entry in self.dictionary
        ))
        progress.setValue(100)
        progress.close()
        self.enable_all_buttons()

    def enable_all_buttons(self):
        is_d3 = self.transform_type == TransformModel.FIRST_TWO_CONSONANTS
        self.export_button.setEnabled(True)
        self.export_word_button.setEnabled(True)
        self.export_sorted_matrix_button.setEnabled(not is_d3)
        self.export_dict_button.setEnabled(not is_d3)
        self.graph_button.setEnabled(not is_d3)
        self.dict_graph_button.setEnabled(not is_d3)
        self.export_complex_dict_button.setEnabled(not is_d3)

    def create_similarity_matrix(self, list1, list2):
        coeff_matrix = np.zeros((len(list1), len(list2)), dtype=float)
        extra_matrix = np.zeros((len(list1), len(list2)), dtype=float)
        for i, word1 in enumerate(list1):
            for j, word2 in enumerate(list2):
                coef, extra_val = self.compute_similarity_metrics(word1, word2)
                coeff_matrix[i, j] = coef
                extra_matrix[i, j] = extra_val
        self.extra_matrix = extra_matrix
        return coeff_matrix

    def compute_similarity_metrics(self, word1, word2):
        return compute_similarity_metrics(word1, word2, self.metric_type, self.russian_alphabet)

    def dolgopolsky_transform(self, word, transform_type):
        return dolgopolsky_transform(word, transform_type)

    def export_to_excel(self):
        if self.transform_type == TransformModel.FIRST_TWO_CONSONANTS:
            if not self.d3_metrics:
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт результатов D₃", "", "Excel Files (*.xlsx)")
            if not file_path:
                return
            progress = self.create_progress_dialog("Экспорт в Excel", "Экспорт в Excel...")
            df = pd.DataFrame({
                "Метрика S": [self.d3_metrics['S']],
                "Совпадающие пары (M)": [self.d3_metrics['M']],
                "Общее количество пар (N)": [self.d3_metrics['N']]
            })
            df.to_excel(file_path, index=False)
            progress.setValue(100)
            progress.close()
            return

        if self.last_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт матрицы в Excel", "", "Excel Files (*.xlsx)")
        if not file_path:
            return
        progress = self.create_progress_dialog("Экспорт в Excel", "Экспорт в Excel...")
        index_labels = [f"{word}:{self.dolgopolsky_transform(word, self.transform_type)}" for word in self.words_set1]
        column_labels = [f"{word}:{self.dolgopolsky_transform(word, self.transform_type)}" for word in self.words_set2]
        matrix_data = [
            [f"{self.last_matrix[i, j]:.6f}" for j in range(self.last_matrix.shape[1])]
            for i in range(self.last_matrix.shape[0])
        ]
        df = pd.DataFrame(matrix_data, index=index_labels, columns=column_labels)
        df.to_excel(file_path, sheet_name="Матрица")
        progress.setValue(100)
        progress.close()

    def export_sorted_matrix_to_excel(self):
        if self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт отсортированной матрицы в Excel", "", "Excel Files (*.xlsx)"
        )
        if not file_path:
            return
        progress = self.create_progress_dialog(
            "Экспорт отсортированной матрицы", "Экспорт отсортированной матрицы в Excel..."
        )
        index_labels = [
            f"{self.words_set1[i]}:{self.dolgopolsky_transform(self.words_set1[i], self.transform_type)}"
            for i in self.row_indices
        ]
        column_labels = [f"Столбец {j + 1}" for j in range(self.sorted_matrix.shape[1])]
        sorted_data = [
            [f"{self.sorted_matrix[i, j]:.6f}" for j in range(self.sorted_matrix.shape[1])]
            for i in range(self.sorted_matrix.shape[0])
        ]
        sorted_df = pd.DataFrame(sorted_data, index=index_labels, columns=column_labels)
        sorted_df.to_excel(file_path, sheet_name="Отсортированная матрица")
        progress.setValue(100)
        progress.close()

    def export_dictionary_to_excel(self):
        if self.last_matrix is None or self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта словаря. Пожалуйста, обработайте слова.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт словаря в Excel", "", "Excel Files (*.xlsx)")
        if not file_path:
            return
        progress = self.create_progress_dialog("Экспорт словаря", "Экспорт словаря в Excel...")
        top_n = 10
        rows = []
        for i in range(self.sorted_matrix.shape[0]):
            row = [self.words_set1[self.row_indices[i]]]
            num_entries = min(top_n, self.sorted_matrix.shape[1])
            for j in range(num_entries):
                match_word = self.words_set2[self.sorted_indices[i, j]]
                value = self.sorted_matrix[i, j]
                row.extend([match_word, f"{value:.2f}"])
            rows.append(row)

        columns = ["Основное слово"]
        for j in range(1, top_n + 1):
            columns.extend([f"Слово{j}", f"Значение{j}"])

        pd.DataFrame(rows, columns=columns).to_excel(file_path, sheet_name="Словарь", index=False)
        progress.setValue(100)
        progress.close()

    def export_to_word(self):
        if self.transform_type == TransformModel.FIRST_TWO_CONSONANTS:
            if not self.d3_metrics:
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт в Word", "", "Word Files (*.docx)")
            if not file_path:
                return
            progress = self.create_progress_dialog("Экспорт в Word", "Экспорт в Word...")
            doc = Document()
            doc.add_heading('Результаты D₃', level=1)
            doc.add_paragraph(f"Метрика S: {self.d3_metrics['S']:.4f}")
            doc.add_paragraph(f"Совпадающие пары (M): {self.d3_metrics['M']}")
            doc.add_paragraph(f"Общее количество пар (N): {self.d3_metrics['N']}")
            doc.save(file_path)
            progress.setValue(100)
            progress.close()
            return

        if self.last_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт в Word", "", "Word Files (*.docx)")
        if not file_path:
            return

        progress = self.create_progress_dialog("Экспорт в Word", "Экспорт в Word...")
        doc = Document()
        doc.add_heading('Статистика сравнения слов', level=1)
        doc.add_paragraph(f"Выбранная метрика: {self.metric_combo.currentText()}")

        avg_value = np.mean(self.last_matrix)
        row_vals = np.max(self.last_matrix, axis=1) if is_similarity_metric(self.metric_type) else np.min(self.last_matrix, axis=1)
        col_vals = np.max(self.last_matrix, axis=0) if is_similarity_metric(self.metric_type) else np.min(self.last_matrix, axis=0)
        avg_row = np.mean(row_vals)
        avg_col = np.mean(col_vals)
        var_matrix = np.var(self.last_matrix)
        var_row = np.var(row_vals)
        var_col = np.var(col_vals)
        avg_col_sorted = np.mean(self.sorted_matrix, axis=0)

        doc.add_heading('Основная статистика', level=1)
        stats_table = doc.add_table(rows=1, cols=2)
        stats_table.style = 'Table Grid'
        hdr_cells = stats_table.rows[0].cells
        hdr_cells[0].text = 'Параметр'
        hdr_cells[1].text = 'Значение'

        for param, value in [
            ("Среднее по всему полю", f"{avg_value:.6f}"),
            ("Среднее по строкам", f"{avg_row:.6f}"),
            ("Среднее по столбцам", f"{avg_col:.6f}"),
            ("Дисперсия матрицы", f"{var_matrix:.6f}"),
            ("Дисперсия по строкам", f"{var_row:.6f}"),
            ("Дисперсия по столбцам", f"{var_col:.6f}")
        ]:
            row_cells = stats_table.add_row().cells
            row_cells[0].text = param
            row_cells[1].text = value

        doc.add_heading('Значения по строкам', level=2)
        row_table = doc.add_table(rows=1, cols=2)
        row_table.style = 'Table Grid'
        hdr_cells = row_table.rows[0].cells
        hdr_cells[0].text = 'Строка'
        hdr_cells[1].text = 'Значение'
        for i, val in enumerate(row_vals):
            row_cells = row_table.add_row().cells
            row_cells[0].text = str(i + 1)
            row_cells[1].text = f"{val:.2f}"

        doc.add_heading('Значения по столбцам', level=2)
        col_table = doc.add_table(rows=1, cols=2)
        col_table.style = 'Table Grid'
        hdr_cells = col_table.rows[0].cells
        hdr_cells[0].text = 'Столбец'
        hdr_cells[1].text = 'Значение'
        for i, val in enumerate(col_vals):
            row_cells = col_table.add_row().cells
            row_cells[0].text = str(i + 1)
            row_cells[1].text = f"{val:.2f}"

        doc.add_heading('Средние по столбцам (отсортированная матрица)', level=2)
        avg_cols_table = doc.add_table(rows=1, cols=2)
        avg_cols_table.style = 'Table Grid'
        hdr_cells = avg_cols_table.rows[0].cells
        hdr_cells[0].text = 'Столбец'
        hdr_cells[1].text = 'Среднее значение'
        for i, val in enumerate(avg_col_sorted):
            row_cells = avg_cols_table.add_row().cells
            row_cells[0].text = str(i + 1)
            row_cells[1].text = f"{val:.2f}"

        doc.save(file_path)
        progress.setValue(100)
        progress.close()

    def plot_averages_graph(self):
        if self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для построения графика. Пожалуйста, обработайте слова.")
            return
        progress = self.create_progress_dialog("Построение графика", "Построение графика...")
        col_means = np.mean(self.sorted_matrix, axis=0)
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(col_means) + 1), col_means, marker="o")
        plt.title("Средние значения по столбцам отсортированной матрицы")
        plt.xlabel("Номер столбца")
        plt.ylabel("Значение")
        plt.grid(True)
        plt.show()
        progress.setValue(100)
        progress.close()

    def plot_dictionary_averages_graph(self):
        if self.last_matrix is None:
            self.matrix_area.setText("Нет данных для построения графика. Пожалуйста, обработайте слова.")
            return

        total_rows = self.last_matrix.shape[0]
        if total_rows == 0:
            self.matrix_area.setText("Нет данных для построения графика. Пожалуйста, обработайте слова.")
            return

        max_n = min(2500, total_rows)
        if max_n <= 50:
            n_values = list(range(1, max_n + 1))
        else:
            n_values = list(range(50, max_n + 1, 50))
            if n_values[-1] != max_n:
                n_values.append(max_n)

        avg_field_list = []
        avg_row_stat_list = []

        for n in n_values:
            matrix_subset = self.last_matrix[:n, :]
            avg_field_list.append(np.mean(matrix_subset))
            row_vals = np.max(matrix_subset, axis=1) if is_similarity_metric(self.metric_type) else np.min(matrix_subset, axis=1)
            avg_row_stat_list.append(np.mean(row_vals))

        plt.figure(figsize=(10, 6))
        plt.plot(n_values, avg_field_list, marker="o", label="Среднее по всему полю")
        plt.plot(n_values, avg_row_stat_list, marker="o", linestyle="--", label="Среднее по строкам")
        plt.xlabel("Размер словаря N")
        plt.ylabel("Значение")
        plt.title("Зависимость средних значений от размера словаря")
        plt.grid(True)
        plt.legend()
        plt.show()

    def export_complex_dictionary_to_excel(self):
        if not self.words_set1 or not self.words_set2:
            self.dictionary_area.setText("Нет данных для экспорта комплексного словаря.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт комплексного словаря в Excel", "", "Excel Files (*.xlsx)"
        )
        if not file_path:
            return

        progress = self.create_progress_dialog("Экспорт комплексного словаря", "Вычисление комплексного словаря...")
        primary_metric = self.metric_type
        complex_dict = []
        top_n = 10

        transformed_b_list = [
            (word_b, self.dolgopolsky_transform(word_b, self.transform_type))
            for word_b in self.words_set2
        ]

        for word_a in self.words_set1:
            transformed_a = self.dolgopolsky_transform(word_a, self.transform_type)
            candidates = []
            for word_b, transformed_b in transformed_b_list:
                ro_coef, _ = compute_similarity_metrics(transformed_a, transformed_b, 0, self.russian_alphabet)
                lcs_coef, _ = compute_similarity_metrics(transformed_a, transformed_b, 1, self.russian_alphabet)
                _, lev_dist = compute_similarity_metrics(transformed_a, transformed_b, 2, self.russian_alphabet)
                man_dist, _ = compute_similarity_metrics(word_a, word_b, 3, self.russian_alphabet)
                euc_dist, _ = compute_similarity_metrics(word_a, word_b, 4, self.russian_alphabet)
                cos_dist, _ = compute_similarity_metrics(word_a, word_b, 5, self.russian_alphabet)

                metric_map = {
                    0: ro_coef,
                    1: lcs_coef,
                    2: lev_dist,
                    3: man_dist,
                    4: euc_dist,
                    5: cos_dist
                }
                primary_val = metric_map.get(primary_metric, 0.0)
                candidates.append((word_b, ro_coef, lcs_coef, lev_dist, man_dist, euc_dist, cos_dist, primary_val))

            reverse_sort = primary_metric < 2
            candidates_sorted = sorted(candidates, key=lambda x: x[7], reverse=reverse_sort)
            for cand in candidates_sorted[:top_n]:
                complex_dict.append({
                    "Слово A": word_a,
                    "Слово B": cand[0],
                    "RO": cand[1],
                    "LCS": cand[2],
                    "LEV": cand[3],
                    "MAN": cand[4],
                    "EUC": cand[5],
                    "COS": cand[6]
                })

        columns = ["Слово A", "Слово B", "RO", "LCS", "LEV", "MAN", "EUC", "COS"]
        df = pd.DataFrame(complex_dict, columns=columns)

        with pd.ExcelWriter(file_path) as writer:
            df.to_excel(writer, sheet_name="Комплексный словарь", index=False)
            params = pd.DataFrame({
                "Параметр": ["Модель Долгопольского", "Метрика сравнения"],
                "Значение": [self.model_descriptions[self.transform_type], self.metric_combo.currentText()]
            })
            params.to_excel(writer, sheet_name="Параметры", index=False)

        progress.setValue(100)
        progress.close()

    def run_replacement_test(self):
        try:
            step_n = int(self.n_input.text())
            if step_n <= 0:
                raise ValueError
        except ValueError:
            self.matrix_area.setText("Ошибка: введите положительное целое число для шага.")
            return

        if not self.words_set1 or not self.words_set2:
            self.matrix_area.setText("Загрузите оба списка перед запуском.")
            return

        orig_a = self.words_set1.copy()
        orig_b = self.words_set2.copy()
        self.original_set1 = orig_a
        self.original_set2 = orig_b
        self.history_metrics = []
        self.history_max = []

        max_repl = min(len(orig_a), len(orig_b))
        repl_counts = list(range(0, max_repl + 1, step_n))
        if not repl_counts or repl_counts[-1] != max_repl:
            repl_counts.append(max_repl)
        self.repl_counts = repl_counts

        progress = QProgressDialog("Вычисление…", None, 0, max(len(repl_counts) - 1, 1), self)
        progress.setWindowTitle("Замещение")
        progress.setWindowModality(Qt.WindowModal)
        progress.setValue(0)
        progress.show()

        for idx, repl in enumerate(repl_counts):
            list_a = orig_a.copy()
            list_b = orig_b.copy()
            list_b[:repl] = list_a[:repl]

            trans_a = [self.dolgopolsky_transform(w, self.transform_type) for w in list_a]
            trans_b = [self.dolgopolsky_transform(w, self.transform_type) for w in list_b]
            mat = self.create_similarity_matrix(trans_a, trans_b)

            avg_val = float(np.mean(mat)) if mat.size else 0.0
            self.history_metrics.append(avg_val)

            if mat.size:
                row_vals = np.max(mat, axis=1) if is_similarity_metric(self.metric_type) else np.min(mat, axis=1)
                avg_stat = float(np.mean(row_vals))
            else:
                avg_stat = 0.0
            self.history_max.append(avg_stat)

            progress.setValue(idx)
            QApplication.processEvents()

        progress.close()
        self.words_set1, self.words_set2 = orig_a, orig_b
        self.update_interface()

    def update_interface(self):
        self.words_area1.setText("\n".join(f"{i + 1}. {w}" for i, w in enumerate(self.words_set1)))
        self.words_area2.setText("\n".join(f"{i + 1}. {w}" for i, w in enumerate(self.words_set2)))

    def plot_replacement_history(self):
        if not self.history_metrics:
            self.matrix_area.setText("Нет данных для построения графика. Сначала выполните замещение.")
            return

        if not self.repl_counts:
            self.matrix_area.setText("Ошибка: данные замещения не найдены.")
            return

        try:
            fig = plt.figure(figsize=(10, 6))
            plotted = False

            if self.chk_avg.isChecked() and self.history_metrics:
                plt.plot(
                    self.repl_counts, self.history_metrics,
                    marker='o', linestyle='-', linewidth=2, label='Среднее по матрице'
                )
                plotted = True

            if self.chk_max.isChecked() and self.history_max:
                plt.plot(
                    self.repl_counts, self.history_max,
                    marker='s', linestyle='--', linewidth=2, label='Среднее от максимумов'
                )
                plotted = True

            if not plotted:
                self.matrix_area.setText("Выберите хотя бы одну метрику для построения.")
                plt.close(fig)
                return

            plt.xlabel("Количество замен", fontsize=12)
            plt.ylabel("Значение метрики", fontsize=12)
            plt.title("Зависимость метрик от количества замен", fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.draw()
            plt.show(block=False)
            plt.pause(0.01)

            if not hasattr(self, '_active_figures'):
                self._active_figures = []
            self._active_figures.append(fig)

            self.matrix_area.append("\nГрафик замещения построен!")

        except Exception as e:
            self.matrix_area.setText(f"Ошибка при построении графика замещения: {str(e)}")
            logger.exception("Ошибка при построении графика замещения")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    ex = WordProcessingApp()
    ex.show()
    sys.exit(app.exec_())
