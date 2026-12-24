import contextlib
import logging
import os
import random
from collections.abc import Callable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from languageprop.constants import NOISE_TYPES, NoiseType, is_similarity_metric

logger = logging.getLogger(__name__)

VerificationTable = dict[float, dict[str, Any]]
VerificationResults = dict[str, VerificationTable]

try:
    from docx import Document
    from docx.shared import Inches
except Exception:
    Document = None  # type: ignore[assignment]

try:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import (
        QApplication,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QProgressDialog,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )
except Exception:
    QWidget = object  # type: ignore[misc,assignment]
    QApplication = None  # type: ignore[misc,assignment]
    QProgressDialog = None  # type: ignore[misc,assignment]


class VerificationSuite:
    def __init__(self, app_reference: Any) -> None:
        self.app = app_reference
        self._last_results: VerificationResults | None = None
        self.russian_alphabet = list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
        self.russian_alphabet += [c.upper() for c in self.russian_alphabet]
        self.phonetic_map = self._build_phonetic_map()

    def _build_phonetic_map(self) -> dict[str, list[str]]:
        pm = {
            "в": ["ф"],
            "ф": ["в"],
            "г": ["к"],
            "к": ["г"],
            "з": ["с"],
            "с": ["з"],
            "т": ["д"],
            "д": ["т"],
            "о": ["а"],
            "а": ["о"],
            "и": ["ы"],
            "ы": ["и"],
            "е": ["э", "ё"],
            "ё": ["е"],
            "ш": ["щ"],
            "щ": ["ш"],
            "л": ["р"],
            "р": ["л"],
        }
        for k in list(pm.keys()):
            pm[k.upper()] = [x.upper() for x in pm[k]]
        return pm

    def _noise_alphabet(self) -> list[str]:
        """Возвращает исходные буквы активного профиля, а не токены преобразования."""

        controller = getattr(self.app, "profile_controller", None)
        resolved = getattr(controller, "resolved", None)
        chars = [ch for ch in getattr(resolved, "input_characters", ()) if ch]
        if chars:
            return chars
        getter = getattr(self.app, "active_alphabet", None)
        if callable(getter):
            with contextlib.suppress(Exception):
                fallback = [ch for ch in getter() if ch]
                if fallback:
                    return fallback
        return self.russian_alphabet

    def _noise_vowels(self) -> set[str]:
        """Возвращает гласные активного профиля с запасным русским набором."""

        controller = getattr(self.app, "profile_controller", None)
        resolved = getattr(controller, "resolved", None)
        vowels = getattr(resolved, "vowels", None)
        if vowels:
            return {ch for vowel in vowels for ch in (vowel.lower(), vowel.upper())}
        return set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")

    def _distort_word(self, word: str, noise_type: str, level_percent: int, rng: Any = None) -> str:
        if not word:
            return word
        lvl = max(0, min(100, int(level_percent)))
        letters = list(word)
        rng = rng or random
        alphabet = self._noise_alphabet()

        def rand_char() -> str:
            return rng.choice(alphabet)

        if noise_type == NoiseType.SUBSTITUTE:
            for i in range(len(letters)):
                if rng.randint(0, 99) < lvl:
                    letters[i] = rand_char()

        elif noise_type == NoiseType.DELETE:
            letters = [ch for ch in letters if rng.randint(0, 99) >= lvl]
            if not letters:
                letters = [word[0]]

        elif noise_type == NoiseType.INSERT:
            i = 0
            while i < len(letters):
                if rng.randint(0, 99) < lvl:
                    letters.insert(i, rand_char())
                    i += 1
                i += 1

        elif noise_type == NoiseType.TRANSPOSE:
            i = 0
            while i < len(letters) - 1:
                if rng.randint(0, 99) < lvl:
                    letters[i], letters[i + 1] = letters[i + 1], letters[i]
                    i += 2
                else:
                    i += 1

        elif noise_type == NoiseType.VOWEL_DROP:
            vowels = self._noise_vowels()
            letters = [ch for ch in letters if (ch not in vowels) or rng.randint(0, 99) >= lvl]
            if not letters:
                letters = [word[0]]

        elif noise_type == NoiseType.MIXED:
            # применяем каскад искажений меньшего уровня
            letters = list(self._distort_word("".join(letters), "substitute", min(100, lvl // 2), rng))
            letters = list(self._distort_word("".join(letters), "delete", min(100, lvl // 3), rng))
            letters = list(self._distort_word("".join(letters), "transpose", min(100, lvl // 4), rng))

        elif noise_type == NoiseType.PHONETIC_SUBS:
            # заменяем на фонетически похожие буквы с вероятностью lvl%
            for i, ch in enumerate(letters):
                if rng.randint(0, 99) < lvl:
                    subs = self.phonetic_map.get(ch, None)
                    if subs:
                        letters[i] = rng.choice(subs)
                    else:
                        if rng.randint(0, 99) < 10:
                            letters[i] = rand_char()

        elif noise_type == NoiseType.OCR_LIKE:
            # типичные OCR-путаницы (грубо) с вероятностью lvl%
            ocr_map = {
                "о": "0",
                "0": "о",
                "с": "е",
                "е": "с",
                "а": "о",
                "в": "ь",
                "к": "х",
                "х": "к",
                "л": "р",
                "р": "л",
                "м": "н",
                "н": "п",
                "п": "н",
                "т": "г",
                "г": "т",
                "и": "й",
                "й": "и",
                "ш": "щ",
                "щ": "ш",
                "з": "э",
            }
            for i, ch in enumerate(letters):
                if rng.randint(0, 99) < lvl:
                    replacement = ocr_map.get(ch.lower())
                    if replacement is None:
                        replacement = rand_char()
                    if ch.isupper():
                        replacement = replacement.upper()
                    letters[i] = replacement

        else:
            pass

        return "".join(letters)

    def _generate_distorted_list(
        self, base_list: list[str], noise_type: str, level_percent: int, seed: int | None = None
    ) -> list[str]:
        rng: Any = random.Random(seed) if seed is not None else random
        distorted = [self._distort_word(w, noise_type, level_percent, rng) for w in base_list]
        return distorted

    def _compute_ranks_for_pairing(self, listA: list[str], listB: list[str]) -> tuple[np.ndarray, np.ndarray]:
        transA = [self.app.dolgopolsky_transform(w, self.app.transform_type) for w in listA]
        transB = [self.app.dolgopolsky_transform(w, self.app.transform_type) for w in listB]
        mat = self.app.create_similarity_matrix(transA, transB)
        N = mat.shape[0]
        ranks = np.zeros(N, dtype=int)
        scores = np.zeros(N, dtype=float)
        higher_better = is_similarity_metric(self.app.metric_type)
        for i in range(N):
            row = mat[i, :]
            order = np.argsort(-row) if higher_better else np.argsort(row)
            pos = int(np.where(order == i)[0][0])
            ranks[i] = pos + 1
            scores[i] = row[i]
        return ranks, scores

    def run_verification_suite(
        self,
        base_list: list[str] | None = None,
        noise_types: Sequence[str] | None = None,
        levels: Sequence[int] | None = None,
        trials: int = 5,
        seed: int | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> VerificationResults:
        if base_list is None:
            try:
                base_list = self.app.words_set1
            except Exception:
                raise ValueError("No base_list provided and app has no words_set1") from None
        assert base_list is not None

        if noise_types is None:
            noise_types = list(NOISE_TYPES)
        if levels is None:
            levels = [0, 10, 20, 30, 40, 50]

        results: VerificationResults = {}
        total_points = len(noise_types) * len(levels) * trials
        cnt = 0

        for noise in noise_types:
            results[noise] = {}
            for lvl in levels:
                aggr: dict[str, list[float]] = {
                    "top1": [],
                    "top5": [],
                    "top10": [],
                    "mrr": [],
                    "avgrank": [],
                    "avgscore": [],
                }
                sample_B_for_level: list[str] | None = None
                for t in range(trials):
                    cnt += 1
                    if progress_callback:
                        progress_callback(int(100 * cnt / total_points), f"{noise} {lvl}% trial {t + 1}/{trials}")

                    B = self._generate_distorted_list(base_list, noise, lvl, seed=(None if seed is None else seed + t))
                    if t == 0:
                        sample_B_for_level = list(B)

                    ranks, scores = self._compute_ranks_for_pairing(base_list, B)

                    N = len(ranks)
                    top1 = float(np.mean((ranks <= 1).astype(float)))
                    top5 = (
                        float(np.mean((ranks <= 5).astype(float)))
                        if N >= 5
                        else float(np.mean((ranks <= N).astype(float)))
                    )
                    top10 = (
                        float(np.mean((ranks <= 10).astype(float)))
                        if N >= 10
                        else float(np.mean((ranks <= N).astype(float)))
                    )
                    mrr = float(np.mean(1.0 / ranks))
                    avgrank = float(np.mean(ranks))
                    avgscore = float(np.mean(scores))

                    aggr["top1"].append(top1)
                    aggr["top5"].append(top5)
                    aggr["top10"].append(top10)
                    aggr["mrr"].append(mrr)
                    aggr["avgrank"].append(avgrank)
                    aggr["avgscore"].append(avgscore)

                results[noise][lvl] = {
                    "Top1": float(np.mean(aggr["top1"])),
                    "Top5": float(np.mean(aggr["top5"])),
                    "Top10": float(np.mean(aggr["top10"])),
                    "MRR": float(np.mean(aggr["mrr"])),
                    "AvgRank": float(np.mean(aggr["avgrank"])),
                    "AvgScore": float(np.mean(aggr["avgscore"])),
                    "examples": [
                        (orig, dist) for orig, dist in zip(base_list, (sample_B_for_level or []), strict=False)
                    ],
                }
        return results

    def export_results_to_excel(self, results: VerificationResults, filename: str) -> str:
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

        with pd.ExcelWriter(filename, engine="openpyxl") as writer:
            for noise, table in results.items():
                rows = []
                for lvl in sorted(k for k in table if isinstance(k, (int, float))):
                    r = table[lvl]
                    rows.append(
                        {
                            "Level": lvl,
                            "Top1": r["Top1"],
                            "Top5": r["Top5"],
                            "Top10": r["Top10"],
                            "MRR": r["MRR"],
                            "AvgRank": r["AvgRank"],
                            "AvgScore": r["AvgScore"],
                        }
                    )
                df_metrics = pd.DataFrame(rows)
                safe_metrics_name = f"{noise[:20]}_metrics"
                safe_metrics_name = safe_metrics_name[:31]
                if df_metrics.empty:
                    df_metrics = pd.DataFrame(
                        [
                            {
                                "Level": None,
                                "Top1": None,
                                "Top5": None,
                                "Top10": None,
                                "MRR": None,
                                "AvgRank": None,
                                "AvgScore": None,
                            }
                        ]
                    )
                df_metrics.to_excel(writer, sheet_name=safe_metrics_name, index=False)
                ex_rows = []
                for lvl in sorted(k for k in table if isinstance(k, (int, float))):
                    ex_list = table[lvl].get("examples", [])
                    for idx, (orig, dist) in enumerate(ex_list, start=1):
                        ex_rows.append({"Level": lvl, "Index": idx, "Orig": orig, "Distorted": dist})
                df_examples = pd.DataFrame(ex_rows)
                safe_examples_name = f"{noise[:20]}_examples"
                safe_examples_name = safe_examples_name[:31]
                if df_examples.empty:
                    df_examples = pd.DataFrame([{"Level": None, "Index": None, "Orig": None, "Distorted": None}])
                df_examples.to_excel(writer, sheet_name=safe_examples_name, index=False)

        return filename

    def _save_plots(self, results: VerificationResults, out_dir: str = ".") -> list[str]:
        os.makedirs(out_dir, exist_ok=True)
        pngs = []
        for noise, table in results.items():
            levels_sorted = sorted(k for k in table if isinstance(k, (int, float)))
            if not levels_sorted:
                continue
            mrrs = [table[lvl]["MRR"] for lvl in levels_sorted]
            top1s = [table[lvl]["Top1"] for lvl in levels_sorted]

            plt.figure(figsize=(7, 3.5))
            plt.plot(levels_sorted, top1s, marker="o", label="Top-1")
            plt.plot(levels_sorted, mrrs, marker="s", label="MRR")
            plt.xlabel("Noise level (%)")
            plt.ylabel("Value")
            plt.title(
                f"Verification: {noise} (transform={getattr(self.app, 'transform_type', '?')}, metric={getattr(self.app, 'metric_type', '?')})"
            )
            plt.legend()
            plt.grid(True)
            fname = os.path.join(out_dir, f"verif_{noise}.png")
            plt.tight_layout()
            plt.savefig(fname)
            plt.close()

            pngs.append(fname)
        return pngs

    def export_results_to_word(self, results: VerificationResults, filename: str, include_plots: bool = True) -> str:
        if Document is None:
            raise RuntimeError("python-docx not installed (pip install python-docx)")
        doc = Document()
        doc.add_heading("Отчёт о верификации", level=1)
        doc.add_paragraph("Результаты верификации сформированы автоматически.")

        for noise, table in results.items():
            doc.add_heading(f"Шум: {noise}", level=2)
            rows = sorted((k, v) for k, v in table.items() if isinstance(k, (int, float)))
            t = doc.add_table(rows=1, cols=7)
            hdr = t.rows[0].cells
            hdr[0].text = "Уровень"
            hdr[1].text = "Top1"
            hdr[2].text = "Top5"
            hdr[3].text = "Top10"
            hdr[4].text = "MRR"
            hdr[5].text = "AvgRank"
            hdr[6].text = "AvgScore"
            for lvl, vals in rows:
                row_cells = t.add_row().cells
                row_cells[0].text = str(lvl)
                row_cells[1].text = f"{vals['Top1']:.4f}"
                row_cells[2].text = f"{vals['Top5']:.4f}"
                row_cells[3].text = f"{vals['Top10']:.4f}"
                row_cells[4].text = f"{vals['MRR']:.4f}"
                row_cells[5].text = f"{vals['AvgRank']:.2f}"
                row_cells[6].text = f"{vals['AvgScore']:.4f}"

            doc.add_paragraph("Примеры искажений (уровень: слово -> искажённое):", style=None)
            for lvl, vals in rows:
                ex = vals.get("examples", [])
                if not ex:
                    continue
                doc.add_paragraph(f"Уровень {lvl}:", style="Intense Quote")
                max_rows = min(len(ex), 1000)
                t_ex = doc.add_table(rows=1, cols=3)
                hdr = t_ex.rows[0].cells
                hdr[0].text = "Индекс"
                hdr[1].text = "Исходное"
                hdr[2].text = "Искажённое"
                for i, (orig, dist) in enumerate(ex[:max_rows], start=1):
                    rc = t_ex.add_row().cells
                    rc[0].text = str(i)
                    rc[1].text = str(orig)
                    rc[2].text = str(dist)

        if include_plots:
            pngs = self._save_plots(results, out_dir=os.path.dirname(filename) or ".")
            doc.add_page_break()
            doc.add_heading("Графики", level=1)
            for p in pngs:
                with contextlib.suppress(Exception):
                    doc.add_picture(p, width=Inches(6))
        doc.save(filename)
        return filename

    def create_ui_widget(self) -> Any:
        if QWidget is object:
            return None

        w = QWidget()
        v = QVBoxLayout()

        hl1 = QHBoxLayout()
        hl1.addWidget(QLabel("Уровни (%):"))
        self.levels_edit = QLineEdit()
        self.levels_edit.setPlaceholderText("например: 0,10,20,30,40,50")
        self.levels_edit.setText("0,10,20,30,40,50")
        hl1.addWidget(self.levels_edit)
        v.addLayout(hl1)

        hl2 = QHBoxLayout()
        hl2.addWidget(QLabel("Испытаний:"))
        self.trials_edit = QLineEdit()
        self.trials_edit.setPlaceholderText("например: 5")
        self.trials_edit.setText("5")
        hl2.addWidget(self.trials_edit)
        v.addLayout(hl2)

        btn_run = QPushButton("Верификация")
        btn_run.setToolTip("Запустить верификацию метода")
        btn_export_xlsx = QPushButton("Excel")
        btn_export_xlsx.setToolTip("Экспортировать последние результаты в Excel (.xlsx)")
        btn_export_docx = QPushButton("Word")
        btn_export_docx.setToolTip("Экспортировать последние результаты в Word (.docx) с графиками")

        for b in [btn_run, btn_export_xlsx, btn_export_docx]:
            b.setMinimumWidth(160)
            b.setMinimumHeight(36)

        btn_run.clicked.connect(self._on_run_clicked)
        btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        btn_export_docx.clicked.connect(self._on_export_docx)

        btn_row = QHBoxLayout()
        btn_row.addWidget(btn_run)
        btn_row.addWidget(btn_export_xlsx)
        btn_row.addWidget(btn_export_docx)
        v.addLayout(btn_row)

        w.setLayout(v)
        self._last_results = None
        return w

    def _on_run_clicked(self) -> None:
        try:
            levels_edit = getattr(self, "levels_edit", None)
            levels_text = levels_edit.text().strip() if levels_edit is not None else ""
            if levels_text:
                try:
                    levels = [int(x.strip()) for x in levels_text.split(",") if x.strip() != ""]
                except Exception:
                    QMessageBox.warning(None, "Ошибка", "Levels должны быть через запятую: например 0,10,20")
                    return
            else:
                levels = [0, 10, 20, 30, 40, 50]

            trials_edit = getattr(self, "trials_edit", None)
            trials_text = trials_edit.text().strip() if trials_edit is not None else ""
            try:
                trials = int(trials_text) if trials_text else 5
            except Exception:
                trials = 5

            progress = None
            if QProgressDialog is not None:
                progress = QProgressDialog("Выполняется верификация...", "Отмена", 0, 100)
                progress.setWindowModality(Qt.ApplicationModal)  # type: ignore[attr-defined]
                progress.setMinimumDuration(200)
                progress.setValue(0)

            cancelled: dict[str, bool] = {"flag": False}

            def progress_cb(pct: float, msg: str) -> None:
                if progress is not None:
                    if progress.wasCanceled():
                        cancelled["flag"] = True
                    progress.setLabelText(msg)
                    progress.setValue(int(pct))
                QApplication.processEvents()

            res = self.run_verification_suite(
                base_list=getattr(self.app, "words_set1", None),
                levels=levels,
                trials=trials,
                seed=None,
                progress_callback=progress_cb,
            )
            if progress is not None:
                progress.setValue(100)
                progress.close()

            if cancelled["flag"]:
                QMessageBox.information(None, "Отменено", "Верификация была отменена.")
                return

            self._last_results = res
            QMessageBox.information(None, "Готово", "Верификация завершена успешно.")

        except Exception as e:
            logger.exception("Верификация завершилась ошибкой")
            with contextlib.suppress(Exception):
                QMessageBox.critical(None, "Ошибка при верификации", str(e) + "\n\nПодробности в логе.")

    def _on_export_xlsx(self) -> None:
        if self._last_results is None:
            QMessageBox.warning(None, "Нет результатов", "Сначала запустите верификацию")
            return
        fname, _ = QFileDialog.getSaveFileName(
            None, "Сохранить Excel", "verification_report.xlsx", "Файлы Excel (*.xlsx)"
        )
        if not fname:
            return
        try:
            self.export_results_to_excel(self._last_results, fname)
            QMessageBox.information(None, "Сохранено", f"Файл сохранён: {fname}")
        except Exception as e:
            QMessageBox.critical(None, "Ошибка", str(e))

    def _on_export_docx(self) -> None:
        if self._last_results is None:
            QMessageBox.warning(None, "Нет результатов", "Сначала запустите верификацию")
            return
        if Document is None:
            QMessageBox.critical(None, "Нет пакета", "Для экспорта в Word нужен python-docx")
            return
        fname, _ = QFileDialog.getSaveFileName(
            None, "Сохранить Word", "verification_report.docx", "Файлы Word (*.docx)"
        )
        if not fname:
            return
        try:
            self.export_results_to_word(self._last_results, fname, include_plots=True)
            QMessageBox.information(None, "Сохранено", f"Файл сохранён: {fname}")
        except Exception as e:
            QMessageBox.critical(None, "Ошибка", str(e))
