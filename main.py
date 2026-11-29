import os
import sys
import tempfile

import pandas as pd
import numpy as np
import datetime
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QTextEdit, QSplitter, QLabel, QComboBox, QProgressDialog, QSpinBox, QLineEdit, QCheckBox, QDialog,
    QGridLayout
)
from PyQt5.QtCore import Qt
import matplotlib.pyplot as plt
from docx import Document
from verification_extension import VerificationSuite
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

from linguist_searcher import BatchSearcherDialog
from dolgopolsky import transform as dolgopolsky_transform

class ToponymDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle("Калькулятор лингвиста")
        self.setMinimumSize(900, 680)
        layout = QVBoxLayout()

        grid = QGridLayout()
        grid.addWidget(QLabel("Топоним (ввод вручную):"), 0, 0)
        self.toponym_input = QLineEdit()
        grid.addWidget(self.toponym_input, 0, 1)

        grid.addWidget(QLabel("Кандидаты (по одному на строку):"), 1, 0)
        self.candidates_input = QTextEdit()
        self.candidates_input.setPlaceholderText("Введите список кандидатов, по одному на строку")
        grid.addWidget(self.candidates_input, 1, 1)

        grid.addWidget(QLabel("Модель (D0 / D1):"), 2, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["D0: Без преобразований", "D1: Гласные->H (долгополский)"])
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
        self.verify_button.setToolTip("Генерация 5 искажённых наборов, усреднение AvgSUM по всем кандидатам")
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

    def _common_letters_count(self, s1, s2):
        from collections import Counter
        ca = Counter(s1.lower())
        cb = Counter(s2.lower())
        inter = ca & cb
        return sum(inter.values())

    def _lcs_length(self, a, b):
        a = a.lower(); b = b.lower()
        m, n = len(a), len(b)
        if m == 0 or n == 0:
            return 0
        dp = [[0] * (n+1) for _ in range(m+1)]
        for i in range(1, m+1):
            for j in range(1, n+1):
                if a[i-1] == b[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = dp[i-1][j] if dp[i-1][j] >= dp[i][j-1] else dp[i][j-1]
        return dp[m][n]

    def _levenshtein_distance(self, s1, s2):
        s1 = s1.lower(); s2 = s2.lower()
        m, n = len(s1), len(s2)
        if m == 0:
            return n
        if n == 0:
            return m
        prev = list(range(n+1))
        for i in range(1, m+1):
            cur = [i] + [0]*n
            ai = s1[i-1]
            for j in range(1, n+1):
                cost = 0 if ai == s2[j-1] else 1
                cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + cost)
            prev = cur
        return prev[n]

    def _transform_if_needed(self, word, model_index):
        if self.parent and hasattr(self.parent, 'dolgopolsky_transform'):
            try:
                return self.parent.dolgopolsky_transform(word, transform_type=model_index)
            except Exception:
                return word
        return word

    def _compute_sum_for_candidate(self, top, cand, model_index):
        t_top = self._transform_if_needed(top, model_index)
        t_cand = self._transform_if_needed(cand, model_index)
        m1 = len(t_top); m2 = len(t_cand)
        denom = (m1 + m2) if (m1 + m2) > 0 else 1
        K_ro = self._common_letters_count(t_top, t_cand)
        RO = 2.0 * K_ro / denom
        K_lcs = self._lcs_length(t_top, t_cand)
        LCS2 = 2.0 * K_lcs / denom
        K_lev = self._levenshtein_distance(t_top, t_cand)
        LEV = 1.0 - 2.0 * K_lev / denom
        SUM = RO + LCS2 + LEV
        return SUM, RO, LCS2, LEV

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
            SUM, RO, LCS2, LEV = self._compute_sum_for_candidate(top, cand, model_index)
            rows.append({'candidate': cand, 'SUM': SUM, 'RO': RO, 'LCS2': LCS2, 'LEV': LEV})
        results_sorted = sorted(rows, key=lambda x: (x['SUM'], x['RO']), reverse=True)
        self.last_results = results_sorted
        self.export_button.setEnabled(len(results_sorted) > 0)

        out_lines = []
        out_lines.append(f"Топоним: {top}")
        out_lines.append(f"Модель: {'D0' if model_index==0 else 'D1'}")
        out_lines.append("")
        out_lines.append(f"{'#':>2} {'Кандидат':<30}  {'RO':>6} {'LCS2':>6} {'LEV':>6} {'SUM':>7}")
        out_lines.append('-'*80)
        for i, r in enumerate(results_sorted, start=1):
            out_lines.append(f"{i:2d}. {r['candidate']:<28} {r['RO']:6.3f} {r['LCS2']:6.3f} {r['LEV']:6.3f} {r['SUM']:7.3f}")
        self.result_area.setText("\n".join(out_lines))

    def export_results(self):
        if not self.last_results:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт ранжирования в Excel", "", "Excel Files (*.xlsx)")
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

        model_index = self.model_combo.currentIndex()

        noise_types = ['substitute', 'delete', 'insert', 'transpose', 'vowel_drop', 'mixed', 'phonetic_subs', 'ocr_like']
        levels = [0, 10, 20, 30, 40, 50]
        trials = 5

        if not (self.parent and hasattr(self.parent, 'verif') and hasattr(self.parent.verif, '_generate_distorted_list')):
            self.verif_area.setText("Ошибка: в проекте отсутствует VerificationSuite (verif._generate_distorted_list).")
            return
        verif = self.parent.verif

        base_sums = []
        for cand in original_candidates:
            SUM, RO, LCS2, LEV = self._compute_sum_for_candidate(top, cand, model_index)
            base_sums.append(SUM)
        BaseAvgSUM = float(np.mean(base_sums)) if base_sums else 0.0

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
                        progress.setLabelText(f"{noise} {lvl}% (trial {t+1}/{trials})")
                        QApplication.processEvents()

                    try:
                        distorted = verif._generate_distorted_list(original_candidates, noise, lvl, seed=t)
                    except TypeError:
                        distorted = verif._generate_distorted_list(original_candidates, noise, lvl)

                    for pos, token in enumerate(distorted):
                        journal_for_export[noise].append({
                            'Level': int(lvl),
                            'Trial': int(t+1),
                            'Position': int(pos+1),
                            'DistortedCandidate': token
                        })

                    sums_in_this_list = []
                    for cand in distorted:
                        SUM, RO, LCS2, LEV = self._compute_sum_for_candidate(top, cand, model_index)
                        sums_in_this_list.append(SUM)
                    avg_sum_list = float(np.mean(sums_in_this_list)) if sums_in_this_list else 0.0
                    avg_sums_this_level.append(avg_sum_list)

                    sum_per_trial[noise].append({
                        'Level': int(lvl),
                        'Trial': int(t+1),
                        'AvgSUM_of_list': avg_sum_list
                    })

                AvgSUM_noisy = float(np.mean(avg_sums_this_level)) if avg_sums_this_level else 0.0
                Delta = float(BaseAvgSUM - AvgSUM_noisy)
                RelDrop = float(Delta / BaseAvgSUM) if BaseAvgSUM != 0 else 0.0

                summary_rows.append({
                    'Noise': noise,
                    'Level': int(lvl),
                    'BaseAvgSUM': BaseAvgSUM,
                    'AvgSUM_noisy': AvgSUM_noisy,
                    'Delta': Delta,
                    'RelDrop': RelDrop
                })

        if progress:
            progress.setValue(100)
            progress.close()

        df_summary = pd.DataFrame(summary_rows)
        self._last_verif_results = {
            'BaseAvgSUM': BaseAvgSUM,
            'summary': df_summary,
            'journal': journal_for_export,
            'sum_per_trial': sum_per_trial
        }

        out_lines = []
        out_lines.append(f"BaseAvgSUM (среднее SUM по исходному списку) = {BaseAvgSUM:.6f}")
        out_lines.append("Сводка (Noise / Level / AvgSUM_noisy / Delta / RelDrop):")
        for _, r in df_summary.iterrows():
            out_lines.append(f"{r['Noise']:<12} {int(r['Level']):>3}% | AvgSUM={r['AvgSUM_noisy']:.6f}  Delta={r['Delta']:.6f}  RelDrop={r['RelDrop']:.3%}")
        self.verif_area.setText("\n".join(out_lines))

        try:
            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            fname = f"verification_avgsum_{ts}.xlsx"
            try:
                save_dir = os.getcwd()
            except Exception:
                save_dir = tempfile.gettempdir()
            if not os.path.isdir(save_dir):
                save_dir = tempfile.gettempdir()
            save_path = os.path.join(save_dir, fname)

            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                df_summary.to_excel(writer, sheet_name='Summary', index=False)

                for noise, rows in journal_for_export.items():
                    if rows:
                        df_j = pd.DataFrame(rows)
                        sheet_name = f"{noise}_journal"
                        if len(sheet_name) > 31:
                            sheet_name = sheet_name[:31]
                        base = sheet_name
                        idx = 1
                        while sheet_name in writer.sheets:
                            sheet_name = (base[:28] + f"_{idx}") if len(base) > 28 else f"{base}_{idx}"
                            idx += 1
                        df_j.to_excel(writer, sheet_name=sheet_name, index=False)

                for noise, rows in sum_per_trial.items():
                    if rows:
                        df_pt = pd.DataFrame(rows)
                        sheet_name = f"{noise}_trial_sums"
                        if len(sheet_name) > 31:
                            sheet_name = sheet_name[:31]
                        base = sheet_name
                        idx = 1
                        while sheet_name in writer.sheets:
                            sheet_name = (base[:28] + f"_{idx}") if len(base) > 28 else f"{base}_{idx}"
                            idx += 1
                        df_pt.to_excel(writer, sheet_name=sheet_name, index=False)

            plots_dir = os.path.join(save_dir, f"verification_plots_{ts}")
            os.makedirs(plots_dir, exist_ok=True)

            pivot = df_summary.pivot_table(index='Level', columns='Noise', values='AvgSUM_noisy')

            plt.figure(figsize=(8,5))
            for noise in pivot.columns:
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker='o', label=noise)
            plt.hlines(BaseAvgSUM, xmin=min(pivot.index), xmax=max(pivot.index), linestyles='--', label='BaseAvgSUM')
            plt.title("AvgSUM (по списку) vs Noise Level — все шумы")
            plt.xlabel("Noise level (%)")
            plt.ylabel("AvgSUM")
            plt.xticks(sorted(pivot.index))
            plt.grid(True)
            plt.legend(loc='best', fontsize='small')
            combined_png = os.path.join(plots_dir, f"avgsum_all_noises.png")
            plt.tight_layout()
            plt.savefig(combined_png)
            plt.close()

            noise_pngs = {}
            for noise in pivot.columns:
                plt.figure(figsize=(6,4))
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker='o')
                plt.hlines(BaseAvgSUM, xmin=min(pivot.index), xmax=max(pivot.index), linestyles='--')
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
            plt.figure(figsize=(8,5))
            for noise in delta_pivot.columns:
                series = delta_pivot[noise].reindex(sorted(delta_pivot.index))
                plt.plot(series.index, series.values, marker='o', label=noise)
            plt.title("Delta (BaseAvgSUM - AvgSUM_noisy) — all noises")
            plt.xlabel("Noise level (%)")
            plt.ylabel("Delta")
            plt.xticks(sorted(delta_pivot.index))
            plt.grid(True)
            plt.legend(loc='best', fontsize='small')
            delta_combined_png = os.path.join(plots_dir, f"delta_all_noises.png")
            plt.tight_layout()
            plt.savefig(delta_combined_png)
            plt.close()

            for noise in delta_pivot.columns:
                plt.figure(figsize=(6,4))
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
            charts_name = 'Charts'
            if charts_name in wb.sheetnames:
                charts_name = f"Charts_{ts}"
            ws = wb.create_sheet(title=charts_name)

            def insert_image(ws, img_path, cell):
                try:
                    img = XLImage(img_path)
                    img.width = img.width
                    img.height = img.height
                    ws.add_image(img, cell)
                except Exception:
                    pass

            insert_image(ws, combined_png, 'A1')
            insert_image(ws, delta_combined_png, 'A25')

            for noise, png_path in noise_pngs.items():
                sheet_nm = f"{noise}_chart"
                if len(sheet_nm) > 31:
                    sheet_nm = sheet_nm[:31]
                unique = sheet_nm
                idxn = 1
                while unique in wb.sheetnames:
                    unique = f"{sheet_nm}_{idxn}" if len(sheet_nm) <= 27 else (sheet_nm[:27] + f"_{idxn}")
                    idxn += 1
                wsn = wb.create_sheet(title=unique)
                insert_image(wsn, png_path, 'A1')
                dpath = delta_pngs.get(noise)
                if dpath:
                    insert_image(wsn, dpath, 'A25')

            wb.save(save_path)

            self.verif_area.append(f"\nАвто-экспорт: {save_path}")
            self.verif_area.append(f"\nPNG графики сохранены в: {plots_dir}")

        except Exception as e:
            self.verif_area.append(f"\nОшибка при экспорте/построении графиков: {e}")



class WordProcessingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.words_set1 = []
        self.words_set2 = []
        self.last_matrix = None
        self.extra_matrix = None
        self.sorted_matrix = None
        self.sorted_extra_matrix = None
        self.row_indices = []
        self.dictionary = []
        self.history_metrics = []
        self.original_set1 = []
        self.original_set2 = []
        self.sorted_indices = None

        self.model_descriptions = {
            0: "D0: Без преобразований (сравнение без учета регистра)",
            1: "D1: Гласные и согласные (гласные заменяются на H)",
            2: "D2: Только согласные (гласные удаляются)",
            3: "D3: Первые две согласные"
        }

        self.transform_type = 0
        self.metric_type = 0
        self.d3_metrics = {}
        self.russian_alphabet = ['а', 'б', 'в', 'г', 'д', 'е', 'ё', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о',
                                 'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я']

    def initUI(self):
        self.verif = VerificationSuite(self)
        self.setWindowTitle("Помощник лингвиста")
        self.setFixedSize(1800, 850)
        main_layout = QVBoxLayout()

        data_group = QHBoxLayout()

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
        self.process_button.setFixedHeight(40)
        data_buttons_layout.addWidget(self.process_button)

        data_group.addLayout(data_buttons_layout)
        main_layout.addLayout(data_group)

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
        area_layout.addWidget(label)
        area_layout.addWidget(text_edit)
        container = QWidget()
        container.setLayout(area_layout)
        return container

    def open_toponym_dialog(self):
        dlg = ToponymDialog(self)
        dlg.exec_()

    def open_batch_searcher_dialog(self):
        dlg = BatchSearcherDialog(self)
        dlg.exec_()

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
        file_path, _ = QFileDialog.getOpenFileName(self, "Загрузить список A", "",
                                                   "Excel Files (*.xlsx);;CSV Files (*.csv)")
        if not file_path:
            return
        progress = self.create_progress_dialog("Загрузка списка A", "Начало загрузки списка A...")
        if file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path, header=None)
            self.words_set1 = df[0].dropna().tolist()
        else:
            self.words_set1 = pd.read_csv(file_path, header=None)[0].tolist()

        numbered_words = [f"{i + 1}. {word}" for i, word in enumerate(self.words_set1)]
        self.words_area1.setText("\n".join(numbered_words))
        progress.setValue(100)
        progress.close()
        self.enable_buttons_if_ready()

    def load_list2(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Загрузить список B", "",
                                                   "Excel Files (*.xlsx);;CSV Files (*.csv)")
        if not file_path:
            return
        progress = self.create_progress_dialog("Загрузка списка B", "Начало загрузки списка B...")
        if file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path, header=None)
            self.words_set2 = df[0].dropna().tolist()
        else:
            self.words_set2 = pd.read_csv(file_path, header=None)[0].tolist()

        numbered_words = [f"{i + 1}. {word}" for i, word in enumerate(self.words_set2)]
        self.words_area2.setText("\n".join(numbered_words))
        progress.setValue(100)
        progress.close()
        self.enable_buttons_if_ready()

    def enable_buttons_if_ready(self):
        if self.words_set1 and self.words_set2:
            self.process_button.setEnabled(True)
            self.transform_combo.setEnabled(True)
            self.metric_combo.setEnabled(True)
            self.export_complex_dict_button.setEnabled(True)
            self.replace_button.setEnabled(True)
            self.plot_history_button.setEnabled(True)
        else:
            self.process_button.setEnabled(False)
            self.transform_combo.setEnabled(False)
            self.metric_combo.setEnabled(False)
            self.export_complex_dict_button.setEnabled(False)
            self.replace_button.setEnabled(False)
            self.plot_history_button.setEnabled(False)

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

        if self.transform_type == 3:
            progress.setLabelText("Преобразование слов по модели D3...")
            transformed_set1 = [self.dolgopolsky_transform(word, transform_type=3) for word in self.words_set1]
            transformed_set2 = [self.dolgopolsky_transform(word, transform_type=3) for word in self.words_set2]
            progress.setValue(40)
            progress.setLabelText("Сравнение слов по модели D3...")
            M = 0
            N = len(self.words_set1) * len(self.words_set2)
            for code1 in transformed_set1:
                for code2 in transformed_set2:
                    if code1 == code2:
                        M += 1
            S = M / N if N > 0 else 0.0
            self.d3_metrics = {'S': S, 'M': M, 'N': N}
            results_text = (
                f"Метрика S для D₃: {S:.4f}\n"
                f"Совпадающие пары (M): {M}\n"
                f"Общее количество пар (N): {N}"
            )
            self.matrix_area.setText(results_text)
            self.dictionary_area.clear()
            progress.setValue(100)
            progress.close()
            self.export_button.setEnabled(True)
            self.export_word_button.setEnabled(True)
            self.export_sorted_matrix_button.setEnabled(False)
            self.export_dict_button.setEnabled(False)
            self.graph_button.setEnabled(False)
            self.dict_graph_button.setEnabled(False)
            self.export_complex_dict_button.setEnabled(False)
        else:
            progress.setLabelText(f"Преобразование слов по модели {self.model_descriptions[self.transform_type]}...")
            transformed_set1 = [self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in
                                self.words_set1]
            transformed_set2 = [self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in
                                self.words_set2]
            progress.setValue(30)
            progress.setLabelText("Вычисление матрицы сходства/расстояний...")

            self.last_matrix = self.create_similarity_matrix(transformed_set1, transformed_set2)
            progress.setValue(50)
            progress.setLabelText("Сортировка матрицы и построение словаря...")
            if self.metric_type >= 3:
                self.row_indices = np.argsort(np.min(self.last_matrix, axis=1))
                self.sorted_matrix = self.last_matrix[self.row_indices]
                self.sorted_indices = np.argsort(self.sorted_matrix, axis=1)
                self.sorted_matrix = np.take_along_axis(self.sorted_matrix, self.sorted_indices, axis=1)
                self.sorted_extra_matrix = np.take_along_axis(self.extra_matrix[self.row_indices], self.sorted_indices,
                                                              axis=1)
            else:
                self.row_indices = np.argsort(-np.max(self.last_matrix, axis=1))
                self.sorted_matrix = self.last_matrix[self.row_indices]
                self.sorted_indices = np.argsort(-self.sorted_matrix, axis=1)
                self.sorted_matrix = np.take_along_axis(self.sorted_matrix, self.sorted_indices, axis=1)
                self.sorted_extra_matrix = np.take_along_axis(self.extra_matrix[self.row_indices], self.sorted_indices,
                                                              axis=1)

            avg_value = np.mean(self.last_matrix)
            row_vals = np.max(self.last_matrix, axis=1) if self.metric_type < 3 else np.min(self.last_matrix, axis=1)
            col_vals = np.max(self.last_matrix, axis=0) if self.metric_type < 3 else np.min(self.last_matrix, axis=0)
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
                    entry = {
                        "Слово A": self.words_set1[self.row_indices[i]],
                        "Слово B": self.words_set2[self.sorted_indices[i, j]],
                        "Значение": self.sorted_matrix[i, j]
                    }
                    self.dictionary.append(entry)

            dictionary_text = "\n".join(
                f"{entry['Слово A']} - {entry['Слово B']}: {entry['Значение']:.6f}" for entry in self.dictionary
            )
            self.dictionary_area.setText(dictionary_text)
            progress.setValue(100)
            progress.close()
            self.enable_all_buttons()

    def enable_all_buttons(self):
        if self.transform_type == 3:
            self.export_button.setEnabled(True)
            self.export_word_button.setEnabled(True)
            self.export_sorted_matrix_button.setEnabled(False)
            self.export_dict_button.setEnabled(False)
            self.graph_button.setEnabled(False)
            self.dict_graph_button.setEnabled(False)
            self.export_complex_dict_button.setEnabled(False)
        else:
            self.export_button.setEnabled(True)
            self.export_sorted_matrix_button.setEnabled(True)
            self.export_dict_button.setEnabled(True)
            self.export_word_button.setEnabled(True)
            self.graph_button.setEnabled(True)
            self.dict_graph_button.setEnabled(True)
            self.export_complex_dict_button.setEnabled(True)

    def create_similarity_matrix(self, list1, list2):
        coeff_matrix = np.zeros((len(list1), len(list2)))
        extra_matrix = np.zeros((len(list1), len(list2)), dtype=float)
        for i, word1 in enumerate(list1):
            for j, word2 in enumerate(list2):
                coef, extra_val = self.compute_similarity_metrics(word1, word2)
                coeff_matrix[i, j] = coef
                extra_matrix[i, j] = extra_val
        self.extra_matrix = extra_matrix
        return coeff_matrix

    def ratcliff_similarity(self, word1, word2):
        if not word1 or not word2:
            return 0.0
        word1 = word1.lower()
        word2 = word2.lower()
        common = []
        chars1 = list(word1)
        chars2 = list(word2)
        for char in chars1:
            if char in chars2:
                common.append(char)
                chars2.remove(char)
        return 2 * len(common) / (len(word1) + len(word2))

    def longest_common_substring_length(self, s1, s2):
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        longest = 0
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i - 1] == s2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                    longest = max(longest, dp[i][j])
                else:
                    dp[i][j] = 0
        return longest

    def longest_common_substring_info(self, s1, s2):
        s1_lower = s1.lower()
        s2_lower = s2.lower()
        m, n = len(s1_lower), len(s2_lower)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        longest = 0
        end_index_s1 = 0
        end_index_s2 = 0
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1_lower[i - 1] == s2_lower[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                    if dp[i][j] > longest:
                        longest = dp[i][j]
                        end_index_s1 = i
                        end_index_s2 = j
                else:
                    dp[i][j] = 0
        start_index_s1 = end_index_s1 - longest
        start_index_s2 = end_index_s2 - longest if longest > 0 else 0
        return start_index_s1, start_index_s2, longest

    def longest_common_prefix(self, s1, s2):
        s1_lower = s1.lower()
        s2_lower = s2.lower()
        count = 0
        for ch1, ch2 in zip(s1_lower, s2_lower):
            if ch1 == ch2:
                count += 1
            else:
                break
        return count

    def levenshtein_distance(self, s1, s2):
        s1 = s1.lower()
        s2 = s2.lower()
        m, n = len(s1), len(s2)
        if m == 0:
            return n
        if n == 0:
            return m
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost
                )
        return dp[m][n]

    def letter_frequency_vector(self, word):
        word_lower = word.lower()
        freq = [0] * len(self.russian_alphabet)
        for ch in word_lower:
            if ch in self.russian_alphabet:
                idx = self.russian_alphabet.index(ch)
                freq[idx] += 1
        return np.array(freq, dtype=float)

    def compute_similarity_metrics(self, word1, word2):
        if self.metric_type == 0:
            coef = self.ratcliff_similarity(word1, word2)
            extra = self.longest_common_substring_length(word1, word2)
            return coef, extra
        elif self.metric_type == 1:
            start1, start2, lcs_len = self.longest_common_substring_info(word1, word2)
            prefix1 = word1[:start1]
            prefix2 = word2[:start2]
            cp = self.longest_common_prefix(prefix1, prefix2)
            suffix1 = word1[start1 + lcs_len:]
            suffix2 = word2[start2 + lcs_len:]
            cs = self.longest_common_prefix(suffix1, suffix2)
            if (start1 == 0 and start2 + lcs_len == len(word2)) or (start2 == 0 and start1 + lcs_len == len(word1)):
                additional_common = 0
            elif start1 == 0 or start2 == 0:
                additional_common = cs
            elif start1 + lcs_len == len(word1) or start2 + lcs_len == len(word2):
                additional_common = cp
            else:
                additional_common = cp + cs

            common_total = lcs_len + additional_common
            coef = 2 * common_total / (len(word1) + len(word2)) if (len(word1) + len(word2)) > 0 else 0
            return coef, lcs_len
        elif self.metric_type == 2:
            dist = self.levenshtein_distance(word1, word2)
            max_len = max(len(word1), len(word2))
            coef = 1 - (dist / max_len) if max_len > 0 else 1
            return coef, dist
        elif self.metric_type == 3:
            vec1 = self.letter_frequency_vector(word1)
            vec2 = self.letter_frequency_vector(word2)
            dist = np.sum(np.abs(vec1 - vec2))
            return dist, 0
        elif self.metric_type == 4:
            vec1 = self.letter_frequency_vector(word1)
            vec2 = self.letter_frequency_vector(word2)
            dist = np.linalg.norm(vec1 - vec2)
            return dist, 0
        elif self.metric_type == 5:
            vec1 = self.letter_frequency_vector(word1)
            vec2 = self.letter_frequency_vector(word2)
            if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
                return 1.0, 0
            cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            dist = 1 - cosine_sim
            return dist, 0
        else:
            return 0.0, 0

    def dolgopolsky_transform(self, word, transform_type):
        return dolgopolsky_transform(word, transform_type)

    def export_to_excel(self):
        progress = self.create_progress_dialog("Экспорт в Excel", "Экспорт в Excel...")
        if self.transform_type == 3:
            if not self.d3_metrics:
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт результатов D₃", "", "Excel Files (*.xlsx)")
            if file_path:
                df = pd.DataFrame({
                    "Метрика S": [self.d3_metrics['S']],
                    "Совпадающие пары (M)": [self.d3_metrics['M']],
                    "Общее количество пар (N)": [self.d3_metrics['N']]
                })
                df.to_excel(file_path, index=False)
        else:
            if self.last_matrix is None:
                self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт матрицы в Excel", "", "Excel Files (*.xlsx)")
            if file_path:
                index_labels = [f"{word}:{self.dolgopolsky_transform(word, transform_type=self.transform_type)}" for
                                word in self.words_set1]
                column_labels = [f"{word}:{self.dolgopolsky_transform(word, transform_type=self.transform_type)}" for
                                 word in self.words_set2]
                matrix_data = []
                for i in range(self.last_matrix.shape[0]):
                    row_data = []
                    for j in range(self.last_matrix.shape[1]):
                        row_data.append(f"{self.last_matrix[i, j]:.6f}")
                    matrix_data.append(row_data)
                df = pd.DataFrame(matrix_data, index=index_labels, columns=column_labels)
                df.to_excel(file_path, sheet_name="Матрица")
        progress.setValue(100)
        progress.close()

    def export_sorted_matrix_to_excel(self):
        progress = self.create_progress_dialog("Экспорт отсортированной матрицы",
                                               "Экспорт отсортированной матрицы в Excel...")
        if self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт отсортированной матрицы в Excel", "",
                                                   "Excel Files (*.xlsx)")
        if file_path:
            index_labels = [
                f"{self.words_set1[i]}:{self.dolgopolsky_transform(self.words_set1[i], transform_type=self.transform_type)}"
                for i in self.row_indices]
            column_labels = [f"Столбец {j + 1}" for j in range(self.sorted_matrix.shape[1])]
            sorted_data = []
            for i in range(self.sorted_matrix.shape[0]):
                row_data = []
                for j in range(self.sorted_matrix.shape[1]):
                    row_data.append(f"{self.sorted_matrix[i, j]:.6f}")
                sorted_data.append(row_data)
            sorted_df = pd.DataFrame(sorted_data, index=index_labels, columns=column_labels)
            sorted_df.to_excel(file_path, sheet_name="Отсортированная матрица")
        progress.setValue(100)
        progress.close()

    def export_dictionary_to_excel(self):
        progress = self.create_progress_dialog("Экспорт словаря", "Экспорт словаря в Excel...")
        if self.last_matrix is None or self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для экспорта словаря. Пожалуйста, обработайте слова.")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт словаря в Excel", "", "Excel Files (*.xlsx)")
        if not file_path:
            return

        top_n = 10
        rows = []
        for i in range(self.sorted_matrix.shape[0]):
            main_word = self.words_set1[self.row_indices[i]]
            row = [main_word]
            num_entries = min(top_n, self.sorted_matrix.shape[1])
            for j in range(num_entries):
                word_b_index = self.sorted_indices[i, j]
                match_word = self.words_set2[word_b_index]
                value = self.sorted_matrix[i, j]
                row.extend([match_word, f"{value:.2f}"])
            rows.append(row)

        columns = ["Основное слово"]
        for j in range(1, top_n + 1):
            columns.extend([f"Слово{j}", f"Значение{j}"])

        dict_df = pd.DataFrame(rows, columns=columns)
        dict_df.to_excel(file_path, sheet_name="Словарь", index=False)
        progress.setValue(100)
        progress.close()

    def export_to_word(self):
        progress = self.create_progress_dialog("Экспорт в Word", "Экспорт в Word...")
        if self.transform_type == 3:
            if not self.d3_metrics:
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт в Word", "", "Word Files (*.docx)")
            if not file_path:
                return
            doc = Document()
            doc.add_heading('Результаты D₃', level=1)
            doc.add_paragraph(f"Метрика S: {self.d3_metrics['S']:.4f}")
            doc.add_paragraph(f"Совпадающие пары (M): {self.d3_metrics['M']}")
            doc.add_paragraph(f"Общее количество пар (N): {self.d3_metrics['N']}")
            doc.save(file_path)
        else:
            if self.last_matrix is None:
                self.matrix_area.setText("Нет данных для экспорта. Пожалуйста, обработайте слова.")
                return

            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт в Word", "", "Word Files (*.docx)")
            if not file_path:
                return

            doc = Document()
            doc.add_heading('Статистика сравнения слов', level=1)

            metric_name = self.metric_combo.currentText()
            doc.add_paragraph(f"Выбранная метрика: {metric_name}")

            avg_value = np.mean(self.last_matrix)
            row_vals = np.max(self.last_matrix, axis=1) if self.metric_type < 3 else np.min(self.last_matrix, axis=1)
            col_vals = np.max(self.last_matrix, axis=0) if self.metric_type < 3 else np.min(self.last_matrix, axis=0)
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

            stats_data = [
                ("Среднее по всему полю", f"{avg_value:.6f}"),
                ("Среднее по строкам", f"{avg_row:.6f}"),
                ("Среднее по столбцам", f"{avg_col:.6f}"),
                ("Дисперсия матрицы", f"{var_matrix:.6f}"),
                ("Дисперсия по строкам", f"{var_row:.6f}"),
                ("Дисперсия по столбцам", f"{var_col:.6f}")
            ]

            for param, value in stats_data:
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
        progress = self.create_progress_dialog("Построение графика", "Построение графика...")
        if self.sorted_matrix is None:
            self.matrix_area.setText("Нет данных для построения графика. Пожалуйста, обработайте слова.")
            progress.close()
            return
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
        max_N = min(2500, total_rows)
        N_values = list(range(max_N, 49, -50))

        avg_field_list = []
        avg_row_stat_list = []

        for N in N_values:
            matrix_subset = self.last_matrix[:N, :]
            avg_field = np.mean(matrix_subset)
            row_vals = np.max(matrix_subset, axis=1) if self.metric_type < 3 else np.min(matrix_subset, axis=1)
            avg_row_stat = np.mean(row_vals)

            avg_field_list.append(avg_field)
            avg_row_stat_list.append(avg_row_stat)

        plt.figure(figsize=(10, 6))
        plt.plot(N_values, avg_field_list, marker="o", label="Среднее по всему полю")
        plt.plot(N_values, avg_row_stat_list, marker="o", linestyle="--", label="Среднее по строкам")
        plt.xlabel("Размер словаря N")
        plt.ylabel("Значение")
        plt.title("Зависимость средних значений от размера словаря")
        plt.grid(True)
        plt.legend()
        plt.show()

    def compute_lcs_metric(self, word1, word2):
        start1, start2, lcs_len = self.longest_common_substring_info(word1, word2)
        prefix1 = word1[:start1]
        prefix2 = word2[:start2]
        cp = self.longest_common_prefix(prefix1, prefix2)
        suffix1 = word1[start1 + lcs_len:]
        suffix2 = word2[start2 + lcs_len:]
        cs = self.longest_common_prefix(suffix1, suffix2)
        if (start1 == 0 and start2 + lcs_len == len(word2)) or (start2 == 0 and start1 + lcs_len == len(word1)):
            additional_common = 0
        elif start1 == 0 or start2 == 0:
            additional_common = cs
        elif start1 + lcs_len == len(word1) or start2 + lcs_len == len(word2):
            additional_common = cp
        else:
            additional_common = cp + cs
        common_total = lcs_len + additional_common
        coef = 2 * common_total / (len(word1) + len(word2)) if (len(word1) + len(word2)) > 0 else 0
        return coef, lcs_len

    def compute_lev_metric(self, word1, word2):
        dist = self.levenshtein_distance(word1, word2)
        max_len = max(len(word1), len(word2))
        coef = 1 - (dist / max_len) if max_len > 0 else 1
        return coef, dist

    def export_complex_dictionary_to_excel(self):
        if not self.words_set1 or not self.words_set2:
            self.dictionary_area.setText("Нет данных для экспорта комплексного словаря.")
            return

        progress = self.create_progress_dialog("Экспорт комплексного словаря", "Вычисление комплексного словаря...")
        primary_metric = self.metric_type

        complex_dict = []
        top_n = 10
        for wordA in self.words_set1:
            transformedA = self.dolgopolsky_transform(wordA, self.transform_type)
            candidates = []
            for wordB in self.words_set2:
                transformedB = self.dolgopolsky_transform(wordB, self.transform_type)
                ro_coef = self.ratcliff_similarity(transformedA, transformedB)
                lcs_coef, _ = self.compute_lcs_metric(transformedA, transformedB)
                _, lev_dist = self.compute_lev_metric(transformedA, transformedB)
                # Для новых метрик используем напрямую расстояния
                man_dist = np.sum(abs(self.letter_frequency_vector(wordA) - self.letter_frequency_vector(wordB)))
                euc_dist = np.linalg.norm(self.letter_frequency_vector(wordA) - self.letter_frequency_vector(wordB))
                if np.linalg.norm(self.letter_frequency_vector(wordA)) == 0 or np.linalg.norm(
                        self.letter_frequency_vector(wordB)) == 0:
                    cos_dist = 1.0
                else:
                    cos_dist = 1 - (np.dot(self.letter_frequency_vector(wordA), self.letter_frequency_vector(wordB)) /
                                    (np.linalg.norm(self.letter_frequency_vector(wordA)) * np.linalg.norm(
                                        self.letter_frequency_vector(wordB))))
                if primary_metric == 0:
                    primary_val = ro_coef
                elif primary_metric == 1:
                    primary_val = lcs_coef
                elif primary_metric == 2:
                    primary_val = lev_dist
                elif primary_metric == 3:
                    primary_val = man_dist
                elif primary_metric == 4:
                    primary_val = euc_dist
                else:
                    primary_val = cos_dist
                candidates.append((wordB, ro_coef, lcs_coef, lev_dist, man_dist, euc_dist, cos_dist, primary_val))
            if primary_metric == 2:
                candidates_sorted = sorted(candidates, key=lambda x: x[7])  # LEV: по возрастанию dist
            elif primary_metric >= 3:
                candidates_sorted = sorted(candidates, key=lambda x: x[7])  # новыие: по возрастанию dist
            else:
                candidates_sorted = sorted(candidates, key=lambda x: x[7], reverse=True)
            for cand in candidates_sorted[:top_n]:
                row = {"Слово A": wordA, "Слово B": cand[0]}
                row["RO"] = cand[1]
                row["LCS"] = cand[2]
                row["LEV"] = cand[3]
                row["MAN"] = cand[4]
                row["EUC"] = cand[5]
                row["COS"] = cand[6]
                complex_dict.append(row)

        columns = ["Слово A", "Слово B", "RO", "LCS", "LEV", "MAN", "EUC", "COS"]

        df = pd.DataFrame(complex_dict, columns=columns)

        file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт комплексного словаря в Excel", "",
                                                   "Excel Files (*.xlsx)")
        if file_path:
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
            N = int(self.n_input.text())
        except ValueError:
            self.matrix_area.setText("Ошибка: введите целое число для шага.")
            return

        if not self.words_set1 or not self.words_set2:
            self.matrix_area.setText("Загрузите оба списка перед запуском.")
            return

        origA = self.words_set1.copy()
        origB = self.words_set2.copy()
        self.original_set1 = origA
        self.original_set2 = origB
        self.history_metrics = []
        self.history_max = []

        max_repl = min(len(origA), len(origB))
        repl_counts = list(range(0, max_repl + 1, N))
        if repl_counts[-1] != max_repl:
            repl_counts.append(max_repl)
        self.repl_counts = repl_counts

        progress = QProgressDialog("Вычисление…", None, 0, len(repl_counts) - 1, self)
        progress.setWindowTitle("Замещение")
        progress.setWindowModality(Qt.WindowModal)
        progress.setValue(0)
        progress.show()

        for idx, repl in enumerate(repl_counts):
            A = origA.copy()
            B = origB.copy()
            B[:repl] = A[:repl]

            transA = [self.dolgopolsky_transform(w, self.transform_type) for w in A]
            transB = [self.dolgopolsky_transform(w, self.transform_type) for w in B]
            mat = self.create_similarity_matrix(transA, transB)

            avg_val = np.mean(mat) if mat.size else 0.0
            self.history_metrics.append(avg_val)

            if mat.size:
                row_vals = np.max(mat, axis=1) if self.metric_type < 3 else np.min(mat, axis=1)
                avg_stat = np.mean(row_vals)
            else:
                avg_stat = 0.0
            self.history_max.append(avg_stat)

            progress.setValue(idx)
            QApplication.processEvents()

        progress.close()

        self.words_set1, self.words_set2 = origA, origB
        self.update_interface()

    def update_interface(self):
        self.words_area1.setText("\n".join(f"{i + 1}. {w}" for i, w in enumerate(self.words_set1)))
        self.words_area2.setText("\n".join(f"{i + 1}. {w}" for i, w in enumerate(self.words_set2)))

    def plot_replacement_history(self):
        if not hasattr(self, 'history_metrics') or not self.history_metrics:
            self.matrix_area.setText("Нет данных для построения графика. Сначала выполните замещение.")
            return

        repl_counts = getattr(self, 'repl_counts', None)
        if not repl_counts:
            self.matrix_area.setText("Ошибка: данные замещения не найдены.")
            return

        try:
            fig = plt.figure(figsize=(10, 6))

            plotted = False
            if self.chk_avg.isChecked() and self.history_metrics:
                plt.plot(repl_counts, self.history_metrics,
                         marker='o', linestyle='-', linewidth=2,
                         label='Среднее по матрице')
                plotted = True

            if self.chk_max.isChecked() and hasattr(self, 'history_max') and self.history_max:
                plt.plot(repl_counts, self.history_max,
                         marker='s', linestyle='--', linewidth=2,
                         label='Среднее от максимумов')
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
            print(f"Ошибка графика замещения: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = WordProcessingApp()
    ex.show()
    sys.exit(app.exec_())
