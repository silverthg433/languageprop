import contextlib
import datetime
import logging
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenuBar,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from languageprop.app_info import APP_DESCRIPTION, APP_ID, APP_NAME, APP_ORGANIZATION, APP_VERSION
from languageprop.constants import Metric, TransformModel, is_similarity_metric
from languageprop.core.avgsum_verification import run_avgsum_verification
from languageprop.core.dolgopolsky import (
    compute_ranking_sum,
    compute_similarity_metrics,
    levenshtein_distance,
)
from languageprop.core.dolgopolsky import transform as dolgopolsky_transform
from languageprop.core.matrix_analysis import (
    build_dictionary,
    build_similarity_matrices,
    compute_d3_metrics,
    compute_matrix_statistics,
    sort_matrices,
)
from languageprop.core.profiles import alphabet_for_transform
from languageprop.core.statistics_core import StatisticsAccumulator
from languageprop.data.io_utils import (
    build_statistics_dataframes,
    export_d3_report_to_word,
    export_matrix_report_to_word,
    read_word_list_file,
    write_complex_dictionary_excel,
    write_d3_excel,
    write_dictionary_excel,
    write_matrix_excel,
)
from languageprop.data.verification_extension import VerificationSuite
from languageprop.ui.linguist_searcher import BatchSearcherDialog
from languageprop.ui.ui_icons import (
    PRIMARY_COLOR,
    calculator_icon,
    chart_icon,
    folder_icon,
    play_icon,
    save_icon,
    search_icon,
)
from languageprop.ui.ui_profiles import ProfileController, ProfileSelector
from languageprop.ui.ui_state import (
    add_recent_file,
    get_int,
    get_last_directory,
    get_recent_files,
    remember_file,
    restore_geometry,
    restore_splitter,
    save_geometry,
    save_splitter,
    set_value,
)
from languageprop.ui.ui_widgets import FileDropTextEdit

logger = logging.getLogger(__name__)

APP_STYLESHEET = """
/* Base */
QWidget {
    font-family: 'Segoe UI Variable Text', 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QDialog, QWidget#appRoot {
    background-color: #f4f6fa;
}
QScrollArea {
    border: none;
    background: transparent;
}
QWidget#dialogContent {
    background: transparent;
}
QLabel {
    background: transparent;
    color: #33415c;
}
QLabel#appTitle {
    font-size: 22px;
    font-weight: 700;
    color: #172033;
    padding: 2px 0 0 0;
}
QLabel#appSubtitle {
    font-size: 12px;
    color: #6b7a90;
    padding-bottom: 6px;
}

/* Buttons */
QPushButton {
    background-color: #ffffff;
    color: #22304a;
    border: 1px solid #ccd6e4;
    border-radius: 8px;
    padding: 7px 14px;
    min-height: 18px;
    qproperty-iconSize: 16px 16px;
}
QPushButton:hover {
    background-color: #edf3ff;
    border-color: #7fa8e8;
}
QPushButton:pressed {
    background-color: #dde9fb;
    border-color: #5b8def;
}
QPushButton:focus {
    border-color: #5b8def;
}
QPushButton:disabled {
    color: #9aa7b8;
    background-color: #f0f3f7;
    border-color: #e1e7ef;
}
QPushButton#primaryButton {
    background-color: #2f6fed;
    color: #ffffff;
    border: 1px solid #2f6fed;
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: #1f5fdd;
    border-color: #1f5fdd;
}
QPushButton#primaryButton:pressed {
    background-color: #1a51bd;
    border-color: #1a51bd;
}
QPushButton#primaryButton:disabled {
    background-color: #a9c0ea;
    border-color: #a9c0ea;
    color: #f3f7ff;
}

/* Text inputs */
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #ffffff;
    color: #1f2933;
    border: 1px solid #ccd6e4;
    border-radius: 8px;
    padding: 6px 9px;
    selection-background-color: #c9dcff;
    selection-color: #102a4c;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus,
QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #5b8def;
}
QTextEdit[readOnly="true"] {
    background-color: #fbfcfe;
}
QLineEdit:disabled, QTextEdit:disabled, QComboBox:disabled {
    color: #9aa7b8;
    background-color: #f3f5f9;
}
QComboBox::drop-down {
    width: 22px;
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    border: 1px solid #ccd6e4;
    selection-background-color: #e6efff;
    selection-color: #172033;
    outline: none;
}

/* Result panes */
QTextEdit#resultArea, QTextEdit#verifArea,
QTextEdit#matrixArea, QTextEdit#dictionaryArea {
    font-family: 'Cascadia Mono', 'Consolas', monospace;
    font-size: 12px;
}

/* Containers */
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #e1e7ef;
    border-radius: 12px;
    margin-top: 12px;
    padding: 12px;
    font-weight: 600;
    color: #33415c;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    background-color: transparent;
}

/* Lists and tables */
QTableWidget, QTableView {
    background-color: #ffffff;
    alternate-background-color: #f7f9fc;
    border: 1px solid #e1e7ef;
    border-radius: 10px;
    gridline-color: #eef1f5;
    selection-background-color: #dce9ff;
    selection-color: #102a4c;
}
QHeaderView::section {
    background-color: #f2f6fb;
    color: #33415c;
    border: none;
    border-bottom: 1px solid #e1e7ef;
    padding: 6px 8px;
    font-weight: 600;
}

/* Progress and splitters */
QProgressBar {
    background-color: #e8eef6;
    border: none;
    border-radius: 7px;
    height: 14px;
    text-align: center;
    color: #33415c;
}
QProgressBar::chunk {
    background-color: #5b8def;
    border-radius: 7px;
}
QSplitter::handle {
    background-color: #e1e7ef;
}

/* Scrollbars */
QScrollBar:vertical {
    background: transparent;
    width: 12px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #c5d0df;
    min-height: 32px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #a9b8cc;
}
QScrollBar:horizontal {
    background: transparent;
    height: 12px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #c5d0df;
    min-width: 32px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal:hover {
    background: #a9b8cc;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0;
    height: 0;
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: transparent;
}

QToolTip {
    background-color: #1f2933;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 6px 8px;
}

/* Menus */
QMenuBar {
    background: transparent;
    color: #33415c;
    padding: 2px 4px;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 10px;
    border-radius: 6px;
}
QMenuBar::item:selected {
    background-color: #e6efff;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #ccd6e4;
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 26px 6px 12px;
    border-radius: 6px;
}
QMenu::item:selected {
    background-color: #e6efff;
    color: #172033;
}
QMenu::separator {
    height: 1px;
    background-color: #e1e7ef;
    margin: 4px 8px;
}
"""


class ToponymDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        parent_controller = getattr(parent, "profile_controller", None)
        self.profile_controller = parent_controller if parent_controller is not None else ProfileController(parent=self)
        self.setWindowTitle("Калькулятор лингвиста")
        self.resize(920, 700)
        self.setMinimumSize(760, 560)

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        title_label = QLabel("Калькулятор лингвиста")
        title_label.setObjectName("appTitle")
        layout.addWidget(title_label)

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(QLabel("Топоним (ввод вручную):"), 0, 0)
        self.toponym_input = QLineEdit()
        grid.addWidget(self.toponym_input, 0, 1)

        grid.addWidget(QLabel("Кандидаты (по одному на строку):"), 1, 0)
        self.candidates_input = QTextEdit()
        self.candidates_input.setMinimumHeight(140)
        self.candidates_input.setPlaceholderText("Введите список кандидатов, по одному на строку")
        grid.addWidget(self.candidates_input, 1, 1)

        grid.addWidget(QLabel("Модель преобразования:"), 2, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(
            [
                "D0: Без преобразований",
                "D1: Гласные -> H (Долгопольский)",
                "D2: Только согласные",
                "D3: Первые две согласные",
            ]
        )
        self.model_combo.setCurrentIndex(get_int("params/toponym_model", 0))
        self.model_combo.currentIndexChanged.connect(self._remember_model)
        grid.addWidget(self.model_combo, 2, 1)

        grid.addWidget(QLabel("Профили классов:"), 3, 0)
        self.profile_selector = ProfileSelector(self.profile_controller)
        grid.addWidget(self.profile_selector, 3, 1)

        layout.addLayout(grid)

        btn_layout = QGridLayout()
        btn_layout.setSpacing(8)
        self.compute_button = QPushButton(play_icon(), "Вычислить ранжирование")
        self.compute_button.setToolTip("Ctrl+Enter")
        self.compute_button.clicked.connect(self.compute_ranking)
        btn_layout.addWidget(self.compute_button, 0, 0)

        self.export_button = QPushButton(save_icon(), "Экспорт ранжирования в Excel")
        self.export_button.setToolTip("Ctrl+S")
        self.export_button.clicked.connect(self.export_results)
        self.export_button.setEnabled(False)
        btn_layout.addWidget(self.export_button, 0, 1)

        self.verify_button = QPushButton(chart_icon(), "▶ Верификация")
        self.verify_button.setToolTip("Генерация искажённых наборов и усреднение AvgSUM по кандидатам")
        self.verify_button.clicked.connect(self.run_verification_from_dialog)
        btn_layout.addWidget(self.verify_button, 1, 0, 1, 2)
        btn_layout.setColumnStretch(1, 1)

        layout.addLayout(btn_layout)

        layout.addWidget(QLabel("Результат (ранжирование):"))
        self.result_area = QTextEdit()
        self.result_area.setObjectName("resultArea")
        self.result_area.setReadOnly(True)
        self.result_area.setMinimumHeight(160)
        layout.addWidget(self.result_area)

        layout.addWidget(QLabel("Результаты верификации:"))
        self.verif_area = QTextEdit()
        self.verif_area.setObjectName("verifArea")
        self.verif_area.setReadOnly(True)
        self.verif_area.setMinimumHeight(220)
        layout.addWidget(self.verif_area)

        content = QWidget()
        content.setObjectName("dialogContent")
        content.setLayout(layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(content)

        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setLayout(outer)

        restore_geometry(self, "toponym")
        self._shortcuts = [
            QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.compute_ranking),
            QShortcut(QKeySequence("Ctrl+S"), self, activated=self.export_results),
        ]

        self.last_results = None
        self.last_statistics = None
        self._last_verif_results = None

    def _remember_model(self, index):
        set_value("params/toponym_model", index)

    def closeEvent(self, event):
        save_geometry(self, "toponym")
        super().closeEvent(event)

    def _compute_sum_for_candidate(self, top, cand, model_index):
        return compute_ranking_sum(top, cand, model_index, self.profile_controller.resolved)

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
        profile = self.profile_controller.resolved
        toponym_transformed = dolgopolsky_transform(top, model_index, profile)
        statistics = StatisticsAccumulator()
        rows = []
        for cand in candidates:
            total_sum, ro, lcs2, lev = self._compute_sum_for_candidate(top, cand, model_index)
            rows.append({"candidate": cand, "SUM": total_sum, "RO": ro, "LCS2": lcs2, "LEV": lev})
            cand_transformed = dolgopolsky_transform(cand, model_index, profile)
            statistics.add_pair(
                top,
                cand,
                toponym_transformed,
                cand_transformed,
                total_sum,
                lev_distance_transformed=levenshtein_distance(toponym_transformed, cand_transformed),
            )

        results_sorted = sorted(rows, key=lambda x: (x["SUM"], x["RO"]), reverse=True)
        self.last_results = results_sorted
        self.last_statistics = statistics
        self.export_button.setEnabled(len(results_sorted) > 0)

        out_lines = [
            f"Топоним: {top}",
            f"Модель: D{model_index}",
            f"Профили: {self.profile_controller.summary}",
            "",
            f"{'#':>2} {'Кандидат':<30}  {'RO':>6} {'LCS2':>6} {'LEV':>6} {'SUM':>7}",
            "-" * 80,
        ]
        for i, r in enumerate(results_sorted, start=1):
            out_lines.append(
                f"{i:2d}. {r['candidate']:<28} {r['RO']:6.3f} {r['LCS2']:6.3f} {r['LEV']:6.3f} {r['SUM']:7.3f}"
            )
        out_lines.append("")
        out_lines.append(
            "Количественная статистика: "
            f"пар {statistics.total_pairs}, "
            f"P = 3.0: {statistics.full_matches}, "
            f"корни ≥3: {statistics.root_counts.get(3, 0)}"
        )
        self.result_area.setText("\n".join(out_lines))

    def export_results(self):
        if not self.last_results:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт ранжирования в Excel",
            get_last_directory("toponym_export"),
            "Excel Files (*.xlsx)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".xlsx"):
            file_path += ".xlsx"
        remember_file("toponym_export", file_path)
        try:
            df = pd.DataFrame(self.last_results)
            params_df = pd.DataFrame(
                {
                    "Параметр": [
                        "Топоним",
                        "Модель",
                        "Профили классов",
                        "Кандидатов",
                        "Рейтинг P",
                    ],
                    "Значение": [
                        self.toponym_input.text().strip(),
                        self.model_combo.currentText(),
                        self.profile_controller.summary,
                        len(self.last_results),
                        "P = RO + LCS2 + LEV, максимум 3.0 (LEV как в калькуляторе)",
                    ],
                }
            )
            if self.last_statistics is not None:
                parameters = pd.DataFrame(self.last_statistics.parameters_rows())
                parameters.loc[parameters["Параметр"] == "База статистики", "Значение"] = (
                    "Все введённые кандидаты (фильтры не применяются)"
                )
                params_df = pd.concat([params_df, parameters], ignore_index=True)

            with pd.ExcelWriter(file_path) as writer:
                df.to_excel(writer, sheet_name="Ranking", index=False)
                params_df.to_excel(writer, sheet_name="Параметры", index=False)
                if self.last_statistics is not None:
                    for sheet_name, frame in build_statistics_dataframes(self.last_statistics).items():
                        frame.to_excel(writer, sheet_name=sheet_name, index=False)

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

        if not (
            self.parent and hasattr(self.parent, "verif") and hasattr(self.parent.verif, "_generate_distorted_list")
        ):
            self.verif_area.setText("Ошибка: в проекте отсутствует VerificationSuite.")
            return

        model_index = self.model_combo.currentIndex()
        verif = self.parent.verif

        progress = None
        if hasattr(self.parent, "create_progress_dialog"):
            progress = self.parent.create_progress_dialog("Верификация", "Выполняется...")

        def distorter(words, noise, lvl, seed):
            return verif._generate_distorted_list(words, noise, lvl, seed=seed)

        def on_progress(step, total_steps, message):
            if progress:
                progress.setValue(int(100 * step / total_steps))
                progress.setLabelText(message)
                QApplication.processEvents()

        run = run_avgsum_verification(
            top,
            original_candidates,
            model_index,
            distorter,
            progress_callback=on_progress if progress else None,
            profile=self.profile_controller.resolved,
        )

        if progress:
            progress.setValue(100)
            progress.close()

        base_avg_sum = run.base_avg_sum
        summary_rows = run.summary_rows
        journal_for_export = run.journal
        sum_per_trial = run.sum_per_trial
        df_summary = pd.DataFrame(summary_rows)
        self._last_verif_results = {
            "BaseAvgSUM": base_avg_sum,
            "summary": df_summary,
            "journal": journal_for_export,
            "sum_per_trial": sum_per_trial,
        }

        out_lines = [
            f"BaseAvgSUM (среднее SUM по исходному списку) = {base_avg_sum:.6f}",
            f"Профили: {self.profile_controller.summary}",
            "Сводка (Noise / Level / AvgSUM_noisy / Delta / RelDrop):",
        ]
        for _, r in df_summary.iterrows():
            out_lines.append(
                f"{r['Noise']:<14} {int(r['Level']):>3}% | "
                f"AvgSUM={r['AvgSUM_noisy']:.6f}  Delta={r['Delta']:.6f}  RelDrop={r['RelDrop']:.3%}"
            )
        self.verif_area.setText("\n".join(out_lines))

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_xlsx = f"verification_avgsum_{ts}.xlsx"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить отчёт верификации", default_xlsx, "Excel Files (*.xlsx)"
        )
        if not save_path:
            self.verif_area.append("\nСохранение в Excel и построение графиков пропущены.")
            return
        if not save_path.lower().endswith(".xlsx"):
            save_path += ".xlsx"

        try:
            with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                df_summary.to_excel(writer, sheet_name="Summary", index=False)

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

            pivot = df_summary.pivot_table(index="Level", columns="Noise", values="AvgSUM_noisy")

            plt.figure(figsize=(8, 5))
            for noise in pivot.columns:
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker="o", label=noise)
            plt.hlines(base_avg_sum, xmin=min(pivot.index), xmax=max(pivot.index), linestyles="--", label="BaseAvgSUM")
            plt.title("AvgSUM (по списку) vs Noise Level — все шумы")
            plt.xlabel("Noise level (%)")
            plt.ylabel("AvgSUM")
            plt.xticks(sorted(pivot.index))
            plt.grid(True)
            plt.legend(loc="best", fontsize="small")
            combined_png = os.path.join(plots_dir, "avgsum_all_noises.png")
            plt.tight_layout()
            plt.savefig(combined_png)
            plt.close()

            noise_pngs = {}
            for noise in pivot.columns:
                plt.figure(figsize=(6, 4))
                series = pivot[noise].reindex(sorted(pivot.index))
                plt.plot(series.index, series.values, marker="o")
                plt.hlines(base_avg_sum, xmin=min(pivot.index), xmax=max(pivot.index), linestyles="--")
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

            delta_pivot = df_summary.pivot_table(index="Level", columns="Noise", values="Delta")
            delta_pngs = {}
            plt.figure(figsize=(8, 5))
            for noise in delta_pivot.columns:
                series = delta_pivot[noise].reindex(sorted(delta_pivot.index))
                plt.plot(series.index, series.values, marker="o", label=noise)
            plt.title("Delta (BaseAvgSUM - AvgSUM_noisy) — all noises")
            plt.xlabel("Noise level (%)")
            plt.ylabel("Delta")
            plt.xticks(sorted(delta_pivot.index))
            plt.grid(True)
            plt.legend(loc="best", fontsize="small")
            delta_combined_png = os.path.join(plots_dir, "delta_all_noises.png")
            plt.tight_layout()
            plt.savefig(delta_combined_png)
            plt.close()

            for noise in delta_pivot.columns:
                plt.figure(figsize=(6, 4))
                series = delta_pivot[noise].reindex(sorted(delta_pivot.index))
                plt.plot(series.index, series.values, marker="o")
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
            charts_name = "Charts" if "Charts" not in wb.sheetnames else f"Charts_{ts}"
            ws = wb.create_sheet(title=charts_name)

            def insert_image(target_ws, img_path, cell):
                with contextlib.suppress(Exception):
                    target_ws.add_image(XLImage(img_path), cell)

            insert_image(ws, combined_png, "A1")
            insert_image(ws, delta_combined_png, "A25")

            for noise, png_path in noise_pngs.items():
                sheet_nm = f"{noise}_chart"[:31]
                unique = sheet_nm
                idxn = 1
                while unique in wb.sheetnames:
                    unique = f"{sheet_nm}_{idxn}" if len(sheet_nm) <= 27 else (sheet_nm[:27] + f"_{idxn}")
                    idxn += 1
                wsn = wb.create_sheet(title=unique)
                insert_image(wsn, png_path, "A1")
                if noise in delta_pngs:
                    insert_image(wsn, delta_pngs[noise], "A25")

            wb.save(save_path)

            self.verif_area.append(f"\nАвто-экспорт: {save_path}")
            self.verif_area.append(f"PNG графики сохранены в: {plots_dir}")

        except Exception as e:
            self.verif_area.append(f"\nОшибка при экспорте/построении графиков: {e}")


class InfoDialog(QDialog):
    """Простое информационное окно без прокрутки для справки и окна «О программе»."""

    def __init__(self, title: str, heading: str, body: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(560)

        layout = QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        self.heading_label = QLabel(heading)
        self.heading_label.setObjectName("appTitle")
        layout.addWidget(self.heading_label)

        self.body_label = QLabel(body)
        self.body_label.setWordWrap(True)
        self.body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.body_label)

        self.close_button = QPushButton("Закрыть")
        self.close_button.clicked.connect(self.accept)
        layout.addWidget(self.close_button, 0, Qt.AlignRight)

        self.setLayout(layout)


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
            3: "D3: Первые две согласные",
        }

        self.transform_type = TransformModel.RAW
        self.metric_type = Metric.RATCLIFF
        self.d3_metrics = {}
        self.profile_controller = ProfileController()
        self.initUI()

    def initUI(self):
        self.verif = VerificationSuite(self)
        self.setObjectName("appRoot")
        self.setWindowTitle("Помощник лингвиста")
        self.resize(1500, 820)
        self.setMinimumSize(1100, 680)
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(18, 16, 18, 16)
        main_layout.setSpacing(10)
        self._build_menu(main_layout)

        title_label = QLabel("Помощник лингвиста")
        title_label.setObjectName("appTitle")
        title_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        subtitle_label = QLabel(f"{APP_DESCRIPTION} · v{APP_VERSION}")
        subtitle_label.setObjectName("appSubtitle")
        subtitle_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        main_layout.addWidget(title_label)
        main_layout.addWidget(subtitle_label)

        data_group = QGroupBox("Данные")
        data_buttons_layout = QHBoxLayout()
        data_buttons_layout.setSpacing(8)
        self.load_button1 = QPushButton(folder_icon(), "Загрузить список A")
        self.load_button1.setToolTip("Ctrl+O")
        self.load_button1.clicked.connect(self.load_list1)
        data_buttons_layout.addWidget(self.load_button1)

        self.load_button2 = QPushButton(folder_icon(), "Загрузить список B")
        self.load_button2.setToolTip("Ctrl+Shift+O")
        self.load_button2.clicked.connect(self.load_list2)
        data_buttons_layout.addWidget(self.load_button2)

        self.toponym_button = QPushButton(calculator_icon(), "Калькулятор лингвиста")
        self.toponym_button.clicked.connect(self.open_toponym_dialog)
        data_buttons_layout.addWidget(self.toponym_button)

        self.batch_searcher_button = QPushButton(search_icon(), "Пакетный поиск")
        self.batch_searcher_button.clicked.connect(self.open_batch_searcher_dialog)
        data_buttons_layout.addWidget(self.batch_searcher_button)

        self.process_button = QPushButton(play_icon(PRIMARY_COLOR), "Обработать слова")
        self.process_button.setObjectName("primaryButton")
        self.process_button.setToolTip("F5")
        self.process_button.clicked.connect(self.process_words)
        self.process_button.setMinimumHeight(38)
        data_buttons_layout.addWidget(self.process_button)
        data_buttons_layout.addStretch()
        data_group.setLayout(data_buttons_layout)
        main_layout.addWidget(data_group)

        model_box = QGroupBox("Модель и метрика")
        model_group = QGridLayout()
        model_group.setHorizontalSpacing(10)
        model_group.setVerticalSpacing(8)
        model_group.addWidget(QLabel("Модель преобразования:"), 0, 0)
        self.transform_combo = QComboBox()
        self.transform_combo.setMinimumWidth(250)
        self.transform_combo.addItems(
            ["D0: Без преобразований", "D1: Гласные и согласные", "D2: Только согласные", "D3: Первые две согласные"]
        )
        self.transform_combo.currentIndexChanged.connect(self.update_transform_type)
        model_group.addWidget(self.transform_combo, 0, 1)

        model_group.addWidget(QLabel("Метрика сравнения:"), 0, 2)
        self.metric_combo = QComboBox()
        self.metric_combo.setMinimumWidth(250)
        self.metric_combo.addItems(
            [
                "Ratcliff Similarity",
                "Longest Common Substring",
                "Levenshtein Distance",
                "Manhattan Distance",
                "Euclidean Distance",
                "Cosine Distance",
            ]
        )
        self.metric_combo.currentIndexChanged.connect(self.update_metric_type)
        model_group.addWidget(self.metric_combo, 0, 3)

        model_group.addWidget(QLabel("Профили классов:"), 1, 0)
        self.profile_selector = ProfileSelector(self.profile_controller)
        model_group.addWidget(self.profile_selector, 1, 1, 1, 3)
        model_group.setColumnStretch(4, 1)
        model_box.setLayout(model_group)
        main_layout.addWidget(model_box)

        export_box = QGroupBox("Экспорт результатов")
        export_group = QHBoxLayout()
        export_group.setSpacing(8)

        self.export_button = QPushButton(save_icon(), "Матрица")
        self.export_button.clicked.connect(self.export_to_excel)
        self.export_button.setEnabled(False)
        export_group.addWidget(self.export_button)

        self.export_sorted_matrix_button = QPushButton(save_icon(), "Отсорт. матрица")
        self.export_sorted_matrix_button.clicked.connect(self.export_sorted_matrix_to_excel)
        self.export_sorted_matrix_button.setEnabled(False)
        export_group.addWidget(self.export_sorted_matrix_button)

        self.export_dict_button = QPushButton(save_icon(), "Словарь")
        self.export_dict_button.clicked.connect(self.export_dictionary_to_excel)
        self.export_dict_button.setEnabled(False)
        export_group.addWidget(self.export_dict_button)

        self.export_word_button = QPushButton(save_icon(), "Отчет в Word")
        self.export_word_button.clicked.connect(self.export_to_word)
        self.export_word_button.setEnabled(False)
        export_group.addWidget(self.export_word_button)

        self.export_complex_dict_button = QPushButton(save_icon(), "Комплексный словарь")
        self.export_complex_dict_button.clicked.connect(self.export_complex_dictionary_to_excel)
        self.export_complex_dict_button.setEnabled(False)
        export_group.addWidget(self.export_complex_dict_button)

        export_group.addStretch()
        export_box.setLayout(export_group)
        main_layout.addWidget(export_box)

        analysis_box = QGroupBox("Визуализация и анализ")
        analysis_group = QGridLayout()
        analysis_group.setHorizontalSpacing(8)
        analysis_group.setVerticalSpacing(8)

        analysis_group.addWidget(QLabel("Графики:"), 0, 0)

        self.graph_button = QPushButton(chart_icon(), "График средних")
        self.graph_button.clicked.connect(self.plot_averages_graph)
        self.graph_button.setEnabled(False)
        analysis_group.addWidget(self.graph_button, 0, 1)

        self.dict_graph_button = QPushButton(chart_icon(), "График словаря")
        self.dict_graph_button.clicked.connect(self.plot_dictionary_averages_graph)
        self.dict_graph_button.setEnabled(False)
        analysis_group.addWidget(self.dict_graph_button, 0, 2)

        self.plot_history_button = QPushButton(chart_icon(), "График замещения")
        self.plot_history_button.clicked.connect(self.plot_replacement_history)
        self.plot_history_button.setEnabled(False)
        analysis_group.addWidget(self.plot_history_button, 0, 3)

        analysis_group.addWidget(QLabel("Анализ замещения:"), 1, 0)
        self.n_input = QLineEdit()
        self.n_input.setPlaceholderText("Шаг N")
        self.n_input.setMaximumWidth(80)
        analysis_group.addWidget(self.n_input, 1, 1)

        self.replace_button = QPushButton(play_icon(), "Запустить")
        self.replace_button.clicked.connect(self.run_replacement_test)
        analysis_group.addWidget(self.replace_button, 1, 2)

        self.chk_avg = QCheckBox("Среднее по матрице")
        self.chk_avg.setChecked(True)
        analysis_group.addWidget(self.chk_avg, 1, 3)

        self.chk_max = QCheckBox("Среднее от максимумов")
        self.chk_max.setChecked(True)
        analysis_group.addWidget(self.chk_max, 1, 4)

        analysis_group.setColumnStretch(5, 1)
        analysis_box.setLayout(analysis_group)
        main_layout.addWidget(analysis_box)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.words_area1 = FileDropTextEdit(lambda path: self._load_word_list(path, 1))
        self.words_area1.setReadOnly(True)
        self.words_area1.setToolTip("Перетащите сюда файл со списком A")
        self.main_splitter.addWidget(self.create_labeled_area("Список A", self.words_area1))

        self.words_area2 = FileDropTextEdit(lambda path: self._load_word_list(path, 2))
        self.words_area2.setReadOnly(True)
        self.words_area2.setToolTip("Перетащите сюда файл со списком B")
        self.main_splitter.addWidget(self.create_labeled_area("Список B", self.words_area2))

        self.matrix_area = QTextEdit()
        self.matrix_area.setObjectName("matrixArea")
        self.matrix_area.setReadOnly(True)
        self.main_splitter.addWidget(self.create_labeled_area("Результаты сравнения", self.matrix_area))

        self.dictionary_area = QTextEdit()
        self.dictionary_area.setObjectName("dictionaryArea")
        self.dictionary_area.setReadOnly(True)
        self.main_splitter.addWidget(self.create_labeled_area("Словарь соответствий", self.dictionary_area))

        main_layout.addWidget(self.main_splitter, 1)
        self.setLayout(main_layout)

        restore_geometry(self, "main")
        restore_splitter(self.main_splitter, "main")
        self.transform_combo.setCurrentIndex(get_int("params/transform", 0))
        self.metric_combo.setCurrentIndex(get_int("params/metric", 0))

    def closeEvent(self, event):
        save_geometry(self, "main")
        save_splitter(self.main_splitter, "main")
        super().closeEvent(event)

    def _build_menu(self, layout):
        menu_bar = QMenuBar()
        menu_bar.setObjectName("appMenuBar")
        self.menu_bar = menu_bar

        file_menu = menu_bar.addMenu("Файл")
        self.load_a_action = QAction("Загрузить список A…", self)
        self.load_a_action.setShortcut(QKeySequence("Ctrl+O"))
        self.load_a_action.triggered.connect(self.load_list1)
        file_menu.addAction(self.load_a_action)

        self.load_b_action = QAction("Загрузить список B…", self)
        self.load_b_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.load_b_action.triggered.connect(self.load_list2)
        file_menu.addAction(self.load_b_action)

        self.recent_a_menu = file_menu.addMenu("Недавние списки A")
        self.recent_b_menu = file_menu.addMenu("Недавние списки B")
        self._refresh_recent_menus()
        file_menu.addSeparator()

        self.exit_action = QAction("Выход", self)
        self.exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        self.exit_action.triggered.connect(self.close)
        file_menu.addAction(self.exit_action)

        tools_menu = menu_bar.addMenu("Инструменты")
        self.calculator_action = QAction("Калькулятор лингвиста", self)
        self.calculator_action.triggered.connect(self.open_toponym_dialog)
        tools_menu.addAction(self.calculator_action)

        self.batch_action = QAction("Пакетный поиск", self)
        self.batch_action.triggered.connect(self.open_batch_searcher_dialog)
        tools_menu.addAction(self.batch_action)

        self.profiles_action = QAction("Профили классов…", self)
        self.profiles_action.triggered.connect(self.open_profile_manager)
        tools_menu.addAction(self.profiles_action)
        tools_menu.addSeparator()

        self.process_action = QAction("Обработать слова", self)
        self.process_action.setShortcut(QKeySequence("F5"))
        self.process_action.triggered.connect(self.process_words)
        tools_menu.addAction(self.process_action)

        help_menu = menu_bar.addMenu("Справка")
        self.shortcuts_action = QAction("Горячие клавиши", self)
        self.shortcuts_action.triggered.connect(self.show_shortcuts)
        help_menu.addAction(self.shortcuts_action)

        self.about_action = QAction("О программе", self)
        self.about_action.triggered.connect(self.show_about)
        help_menu.addAction(self.about_action)

        layout.setMenuBar(menu_bar)

    def _refresh_recent_menus(self):
        self._fill_recent_menu(self.recent_a_menu, "recent_list_a", 1, "Нет недавних файлов")
        self._fill_recent_menu(self.recent_b_menu, "recent_list_b", 2, "Нет недавних файлов")

    def _fill_recent_menu(self, menu, key, target, empty_text):
        menu.clear()
        paths = get_recent_files(key)
        if not paths:
            action = menu.addAction(empty_text)
            action.setEnabled(False)
            return
        for path in paths:
            action = menu.addAction(os.path.basename(path))
            action.setToolTip(path)
            action.triggered.connect(lambda _checked=False, p=path, t=target: self._open_recent(p, t))

    def _open_recent(self, file_path, target):
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "Файл не найден", f"Не удалось найти файл:\n{file_path}")
            return
        self._load_word_list(file_path, target)

    def show_about(self):
        body = (
            f"Версия {APP_VERSION}\n\n"
            f"{APP_DESCRIPTION}.\n\n"
            "Преобразования Долгопольского D0–D3, метрики сходства и расстояния, "
            "ранжирование топонимов, пакетный поиск и проверка устойчивости к искажениям."
        )
        InfoDialog("О программе", APP_NAME, body, self).exec_()

    def show_shortcuts(self):
        body = (
            "Ctrl+O — загрузить список A\n"
            "Ctrl+Shift+O — загрузить список B\n"
            "F5 — обработать слова\n"
            "Ctrl+Enter — вычислить ранжирование или запустить пакетный поиск\n"
            "Ctrl+S — экспорт результатов калькулятора\n"
            "Ctrl+F — поиск в результатах пакетного поиска"
        )
        InfoDialog("Горячие клавиши", "Горячие клавиши", body, self).exec_()

    def create_labeled_area(self, label_text, text_edit):
        area_layout = QVBoxLayout()
        area_layout.setSpacing(4)
        label = QLabel(label_text)
        label.setStyleSheet("font-weight: 600; color: #44546a;")
        area_layout.addWidget(label)
        area_layout.addWidget(text_edit)
        container = QWidget()
        container.setLayout(area_layout)
        return container

    def open_toponym_dialog(self):
        ToponymDialog(self).exec_()

    def open_batch_searcher_dialog(self):
        BatchSearcherDialog(self).exec_()

    def open_profile_manager(self):
        self.profile_selector.open_manager()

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
        self._choose_word_list(1)

    def load_list2(self):
        self._choose_word_list(2)

    def _choose_word_list(self, target: int) -> None:
        label = "A" if target == 1 else "B"
        key = "list_a" if target == 1 else "list_b"
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Загрузить список {label}",
            get_last_directory(key),
            "Excel Files (*.xlsx);;CSV Files (*.csv)",
        )
        if not file_path:
            return
        remember_file(key, file_path)
        self._load_word_list(file_path, target)

    def _load_word_list(self, file_path: str, target: int) -> None:
        label = "A" if target == 1 else "B"
        try:
            progress = self.create_progress_dialog(f"Загрузка списка {label}", f"Начало загрузки списка {label}...")
            words = read_word_list_file(file_path)
            numbered_words = [f"{i + 1}. {word}" for i, word in enumerate(words)]
            if target == 1:
                self.words_set1 = words
                self.words_area1.setText("\n".join(numbered_words))
            else:
                self.words_set2 = words
                self.words_area2.setText("\n".join(numbered_words))
            progress.setValue(100)
            progress.close()
            self.enable_buttons_if_ready()
            role = "a" if target == 1 else "b"
            add_recent_file(f"recent_list_{role}", file_path)
            self._refresh_recent_menus()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить список {label}:\n{e}")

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
        set_value("params/transform", index)

    def update_metric_type(self, index):
        self.metric_type = index
        set_value("params/metric", index)

    def process_words(self):
        if not self.words_set1 or not self.words_set2:
            self.matrix_area.setText("Пожалуйста, загрузите оба списка.")
            return

        progress = self.create_progress_dialog("Обработка слов", "Обработка слов...")
        progress.setValue(10)

        if self.transform_type == TransformModel.FIRST_TWO_CONSONANTS:
            progress.setLabelText("Преобразование слов по модели D3...")
            transformed_set1 = [
                self.dolgopolsky_transform(word, transform_type=TransformModel.FIRST_TWO_CONSONANTS)
                for word in self.words_set1
            ]
            transformed_set2 = [
                self.dolgopolsky_transform(word, transform_type=TransformModel.FIRST_TWO_CONSONANTS)
                for word in self.words_set2
            ]
            progress.setValue(40)
            progress.setLabelText("Сравнение слов по модели D3...")
            d3 = compute_d3_metrics(transformed_set1, transformed_set2)
            self.d3_metrics = {"S": d3.s_metric, "M": d3.matches, "N": d3.total_pairs}
            self.matrix_area.setText(
                f"Метрика S для D₃: {d3.s_metric:.4f}\n"
                f"Совпадающие пары (M): {d3.matches}\n"
                f"Общее количество пар (N): {d3.total_pairs}"
            )
            self.dictionary_area.clear()
            progress.setValue(100)
            progress.close()
            self.enable_all_buttons()
            return

        progress.setLabelText(f"Преобразование слов по модели {self.model_descriptions[self.transform_type]}...")
        transformed_set1 = [
            self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in self.words_set1
        ]
        transformed_set2 = [
            self.dolgopolsky_transform(word, transform_type=self.transform_type) for word in self.words_set2
        ]
        progress.setValue(30)
        progress.setLabelText("Вычисление матрицы сходства/расстояний...")

        self.last_matrix, self.extra_matrix = build_similarity_matrices(
            transformed_set1, transformed_set2, self.metric_type, self.active_alphabet()
        )
        progress.setValue(50)
        progress.setLabelText("Сортировка матрицы и построение словаря...")

        sorted_matrices = sort_matrices(self.last_matrix, self.extra_matrix, is_similarity_metric(self.metric_type))
        self.row_indices = sorted_matrices.row_indices
        self.sorted_indices = sorted_matrices.sorted_indices
        self.sorted_matrix = sorted_matrices.sorted_matrix
        self.sorted_extra_matrix = sorted_matrices.sorted_extra_matrix

        stats = compute_matrix_statistics(self.last_matrix, self.sorted_matrix, is_similarity_metric(self.metric_type))
        avg_value = stats.avg_value
        avg_row_stat = stats.avg_row_stat
        avg_col_stat = stats.avg_col_stat
        var_matrix = stats.var_matrix
        var_row = stats.var_row
        var_col = stats.var_col
        avg_col_sorted_text = "\n".join(f"Столбец {i + 1}: {value:.2f}" for i, value in enumerate(stats.avg_col_sorted))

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

        self.dictionary = build_dictionary(
            self.words_set1,
            self.words_set2,
            self.sorted_matrix,
            self.row_indices,
            self.sorted_indices,
            top_n=10,
        )

        self.dictionary_area.setText(
            "\n".join(f"{entry['Слово A']} - {entry['Слово B']}: {entry['Значение']:.6f}" for entry in self.dictionary)
        )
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

    def active_alphabet(self):
        """Возвращает алфавит для текущего профиля и модели преобразования."""

        return list(alphabet_for_transform(self.profile_controller.resolved, self.transform_type))

    def create_similarity_matrix(self, list1, list2):
        coeff_matrix, extra_matrix = build_similarity_matrices(list1, list2, self.metric_type, self.active_alphabet())
        self.extra_matrix = extra_matrix
        return coeff_matrix

    def compute_similarity_metrics(self, word1, word2):
        return compute_similarity_metrics(word1, word2, self.metric_type, self.active_alphabet())

    def dolgopolsky_transform(self, word, transform_type):
        return dolgopolsky_transform(word, transform_type, self.profile_controller.resolved)

    def export_to_excel(self):
        if self.transform_type == TransformModel.FIRST_TWO_CONSONANTS:
            if not self.d3_metrics:
                return
            file_path, _ = QFileDialog.getSaveFileName(self, "Экспорт результатов D₃", "", "Excel Files (*.xlsx)")
            if not file_path:
                return
            progress = self.create_progress_dialog("Экспорт в Excel", "Экспорт в Excel...")
            write_d3_excel(file_path, self.d3_metrics)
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
        write_matrix_excel(file_path, self.last_matrix, index_labels, column_labels, sheet_name="Матрица")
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
        write_matrix_excel(
            file_path,
            self.sorted_matrix,
            index_labels,
            column_labels,
            sheet_name="Отсортированная матрица",
        )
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
        write_dictionary_excel(
            file_path,
            self.words_set1,
            self.words_set2,
            self.sorted_matrix,
            self.row_indices,
            self.sorted_indices,
            top_n=10,
        )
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
            export_d3_report_to_word(file_path, self.d3_metrics)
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
        stats = compute_matrix_statistics(self.last_matrix, self.sorted_matrix, is_similarity_metric(self.metric_type))
        export_matrix_report_to_word(
            file_path,
            self.metric_combo.currentText(),
            self.last_matrix,
            stats,
            model_name=self.model_descriptions[self.transform_type],
            profile_name=self.profile_controller.summary,
        )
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
            row_vals = (
                np.max(matrix_subset, axis=1)
                if is_similarity_metric(self.metric_type)
                else np.min(matrix_subset, axis=1)
            )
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
        write_complex_dictionary_excel(
            file_path,
            self.words_set1,
            self.words_set2,
            self.dolgopolsky_transform,
            self.transform_type,
            self.metric_type,
            self.model_descriptions[self.transform_type],
            self.metric_combo.currentText(),
            self.active_alphabet(),
            top_n=10,
            profile_name=self.profile_controller.summary,
        )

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
                    self.repl_counts,
                    self.history_metrics,
                    marker="o",
                    linestyle="-",
                    linewidth=2,
                    label="Среднее по матрице",
                )
                plotted = True

            if self.chk_max.isChecked() and self.history_max:
                plt.plot(
                    self.repl_counts,
                    self.history_max,
                    marker="s",
                    linestyle="--",
                    linewidth=2,
                    label="Среднее от максимумов",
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

            if not hasattr(self, "_active_figures"):
                self._active_figures = []
            self._active_figures.append(fig)

            self.matrix_area.append("\nГрафик замещения построен!")

        except Exception as e:
            self.matrix_area.setText(f"Ошибка при построении графика замещения: {str(e)}")
            logger.exception("Ошибка при построении графика замещения")


def run_self_test() -> int:
    """Пишет маркер запуска для smoke-теста собранного exe.

    Тяжёлые модули (NumPy, pandas, matplotlib, PyQt5) импортируются при загрузке
    модуля, поэтому попадание сюда подтверждает, что они попали в сборку.
    """

    marker = os.environ.get("LINGUIST_SELFTEST_MARKER")
    if marker:
        with open(marker, "w", encoding="utf-8") as marker_file:
            marker_file.write("ok")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()
    app = QApplication(sys.argv)
    app.setOrganizationName(APP_ORGANIZATION)
    app.setApplicationName(APP_ID)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)
    window = WordProcessingApp()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
