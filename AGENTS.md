# AGENTS.md

## What this is

Windows desktop app (`Помощник лингвиста`) built with PyQt5 for comparative/historical linguistics on Russian word lists. It implements Dolgopolsky consonant transforms, similarity/distance matrices, toponym ranking, batch search, and noise-robustness verification. There is no package, CLI, or service layer — a single GUI process drives everything.

UI strings, Excel/Word headers, and generated report content are Russian. Keep them Russian when editing.

## Setup and run

```powershell
pip install -r requirements.txt   # runtime only; Python >= 3.12 (project targets 3.13)
python main.py                    # opens the GUI; needs a desktop session
```

For development install the package with tooling:

```powershell
pip install -e ".[dev]"
ruff check .
mypy
pytest
```

All data I/O is through file pickers; there is no headless entrypoint. For quick logic checks use the pure functions in `dolgopolsky.py`, e.g. `python -c "from dolgopolsky import transform, compute_ranking_sum; print(transform('молоко', 1))"`.

## Testing and verification

- `pytest` covers the pure modules (`dolgopolsky.py`, `profiles.py`, `matrix_analysis.py`, `io_utils.py`, `search_core.py`, `search_batch.py`, `statistics_core.py`, `text_distance.py`, `avgsum_verification.py`, `constants.py`), the verification RNG/noise helpers, `ui_state` and `ui_profiles` persistence helpers, and offscreen GUI smoke tests (`tests/test_gui_smoke.py`, `tests/test_ui_profiles.py`) that build the windows and dialogs with `QT_QPA_PLATFORM=offscreen`.
- `tests/test_search_batch.py` enforces that the vectorised pipeline returns exactly the same candidates, scores, order and statistics as the plain loops in `search_core.py`; `tests/test_text_distance.py` checks the bit-parallel distances against the DP reference on thousands of random pairs.
- `ruff` uses a conservative-in-progress rule set (`B`, `C4`, `E4`, `E7`, `E9`, `F`, `I`, `SIM`, `UP`) configured in `pyproject.toml`; raise it incrementally rather than reformatting the whole repo.
- `mypy` is scoped to `avgsum_verification.py`, `constants.py`, `dolgopolsky.py`, `io_utils.py`, `matrix_analysis.py`, `profiles.py`, `search_batch.py`, `search_core.py`, `statistics_core.py`, `text_distance.py`, and `verification_extension.py` for now; expand the `files` list as modules gain annotations.
- CI is `.github/workflows/ci.yml` (lint → mypy → pytest).
- End-to-end verification is manual in the GUI: `Калькулятор лингвиста` → `▶ Верификация`, or `Пакетный поиск`.
- A full verification run is expensive: 8 noise types × 6 levels × 5 trials over the loaded word list.

## Architecture

- `main.py` — entrypoint. `WordProcessingApp` (list A/B loading, transforms, matrix, exports, plots) and `ToponymDialog` (ranking + verification). Widgets orchestrate the work; reusable calculations live in the pure modules below.
- `app_info.py` — application name, version, description, organization, and ID shared by the UI and packaging.
- `avgsum_verification.py` — pure AvgSUM verification run (`compute_avg_sum`, `run_avgsum_verification`). No Qt/pandas imports; the GUI passes a distorting callable and renders progress.
- `io_utils.py` — Qt-free loading (`read_word_list_file`, `read_dictionary_file`, `read_toponym_list_file`) and Excel/Word export helpers. The GUI only selects paths and drives progress dialogs.
- `search_core.py` — pure three-layer batch search (letter filter → Ratcliff threshold → multi-metric ranking). No Qt imports. `multimetric_analysis(pair_observer=...)` reports every scored pair, with its classic Levenshtein distance, before filtering and top-N truncation.
- `search_batch.py` — vectorised batch pipeline. `PreparedDictionary.build` transforms, lower-cases and counts the dictionary once per batch (per model and profile); `candidate_indices` and `prepared_ro_filter` reproduce layers 1–2 with NumPy. The results, ordering and scores are bit-identical to `search_core.fast_filter`/`ro_filter`, which stay as the reference implementation and test oracle.
- `text_distance.py` — bit-parallel `levenshtein_distance_fast` (Myers) and `lcs_length_fast` (bit-vector), used inside the search; identical integers to the DP functions in `dolgopolsky.py`, which remain the reference for tests.
- `statistics_core.py` — Qt-free, pandas-free quantitative statistics: cumulative `P` thresholds, classic Levenshtein distance buckets (transpositions count as two edits), conditional root matches by common prefix, per-toponym counters. `io_utils.build_statistics_dataframes` turns it into Excel sheets.
- `matrix_analysis.py` — NumPy-only matrix construction, sorting, statistics, dictionary extraction, and D3 metrics. GUI-agnostic and unit-tested.
- `ui_icons.py` — small flat icons drawn with `QPainter` (no image assets); shared by the main window and dialogs.
- `ui_state.py` — `QSettings`-backed persistence for window geometry, splitter state, last directories, recent files, and saved search parameters.
- `ui_widgets.py` — `FileDropTextEdit`/`FileDropLabel` drag-and-drop targets used for loading lists and dictionaries.
- `constants.py` — `TransformModel`, `Metric`, and `NoiseType` enums, `NOISE_TYPES`, plus `is_similarity_metric`. Use these instead of raw 0–5 indices or noise-name strings in new code.
- `profiles.py` — pure profile core: `PhonemeProfile`/`ClassGroup`, built-in presets, `resolve_profiles` (priority merge, conflicts, overrides), JSON (de)serialisation, `alphabet_for_transform`. No Qt imports.
- `ui_profiles.py` — `ProfileController` (QSettings-backed shared state), `ProfileSelector`, manager/editor dialogs, JSON import/export. Pass `ProfileController.resolved` into transforms and search/verification.
- `dolgopolsky.py` — pure computational core: `transform` (models D0–D3), metrics 0–5, `compute_ranking_sum`. All accept an optional profile (`None` = built-in Russian). No Qt/pandas dependencies; safe to import and test standalone.
- `verification_extension.py` — `VerificationSuite`: distortion/noise generation, robustness metrics, Excel/Word export. PyQt and `python-docx` imports are guarded, so core methods can run headless.
- `linguist_searcher.py` — `BatchSearcherDialog` + `SearchWorker` (`QThread`): three-layer search (character-overlap filter → Ratcliff RO threshold → multimetric ranking). The prepared dictionary is built once per batch (in the worker, then cached on the dialog) and reused for every toponym until the words, model or profile change.

## Non-obvious conventions

- Metric indices in `compute_similarity_metrics`: 0 Ratcliff, 1 LCS, 2 Levenshtein, 3 Manhattan, 4 Euclidean, 5 Cosine. **0–2 are similarities (higher is better); 3–5 are distances (lower is better).** Sorting/statistics branch on `metric_type < 3`; preserve that when adding metrics.
- Transform indices: `0` returns the raw word, `1` maps vowels to `H` and consonants to class letters (`P T S M N R K`), `2` keeps only consonant class letters, `3` keeps the first two consonant class letters. UI labels are only approximations of this.
- Word-list loaders read only the first column of `.xlsx`/`.csv`/`.txt`. CSV decoding tries UTF-8, then falls back to `cp1251`.
- `VerificationSuite._generate_distorted_list` uses a local `random.Random(seed)` when a seed is provided; it must not reseed Python's global `random`. Distortions are reproducible per trial without leaking RNG state across noise types/levels.
- Plots use interactive matplotlib (`plt.show()`); exports also write PNGs into `verification_plots_<timestamp>/` beside the chosen workbook.

## Build and repo hygiene

- Packaging uses `linguist_assistant.spec`: `pip install -e ".[packaging]"` then `pyinstaller --noconfirm --clean linguist_assistant.spec`. Output goes to `build/` and `dist/`; CI builds the same spec and uploads the `.exe` artifact.
- Frozen builds can be smoke-tested with `<exe> --self-test`: it writes `ok` to the path in `LINGUIST_SELFTEST_MARKER` and exits 0. CI uses this to catch missing bundled modules.
- `.spec`, `*.xlsx`, `verification_plots_*`, `build/`, `dist/`, `venv/`, and Python caches are gitignored even though many exist locally. Do not commit them. `linguist_assistant.spec` is an explicit exception kept under version control.
- `__pycache__/` is ignored; bytecode files remain on disk but are no longer tracked in git.
- `все_результаты*.xlsx`, `verification_avgsum_*.xlsx`, and `verification_plots_*` are generated artifacts, not source.
