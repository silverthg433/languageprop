# Помощник лингвиста (languageprop)

Настольное приложение на PyQt5 для сравнительно-исторического анализа русских
списков слов: преобразования Долгопольского (D0–D3), матрицы сходства/расстояний,
ранжирование топонимов, пакетный поиск и проверка устойчивости к искажениям.

## Возможности

- Загрузка двух списков слов (`.xlsx`, `.csv`; читается первый столбец).
- Модели преобразования D0–D3 и метрики Ratcliff, LCS, Levenshtein, Manhattan,
  Euclidean, Cosine.
- Экспорт матриц, словарей и отчётов в Excel и Word, построение графиков.
- «Калькулятор лингвиста»: ранжирование кандидатов для топонима и верификация
  на искажённых наборах.
- «Пакетный поиск»: трёхслойный поиск кандидатов по словарю.
- Сохранение геометрии окон, последних папок и параметров поиска.
- Горячие клавиши и перетаскивание файлов на панели списков и загрузки.
- Меню приложения, справка по горячим клавишам и окно «О программе».
- Недавние файлы для списков A и B в меню «Файл».

## Запуск

```powershell
pip install -r requirements.txt
python main.py
```

Приложение требует графическую сессию (Windows) и не имеет CLI-режима.

## Разработка

```powershell
pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy
pytest
```

- `ruff` проверяет корректность, порядок импортов и форматирование.
- `mypy` проверяет чистое ядро: `avgsum_verification.py`, `constants.py`,
  `dolgopolsky.py`, `io_utils.py`, `matrix_analysis.py`, `search_core.py`,
  `verification_extension.py`.
- `pytest` запускает тесты чистых модулей и offscreen smoke-тесты интерфейса
  (`QT_QPA_PLATFORM=offscreen`).

## Структура

| Файл | Назначение |
| --- | --- |
| `main.py` | Точка входа, `WordProcessingApp` и `ToponymDialog` |
| `app_info.py` | Название, версия и описание приложения |
| `constants.py` | Модели преобразования, метрики и их направление |
| `avgsum_verification.py` | Чистый расчёт AvgSUM-верификации (без Qt/pandas) |
| `matrix_analysis.py` | Матрицы сходства, сортировка, статистика и словарь (только NumPy) |
| `io_utils.py` | Загрузка списков, словарей и топонимов, экспорт в Excel/Word (без Qt) |
| `search_core.py` | Трёхслойный поиск кандидатов (без Qt) |
| `ui_icons.py` | Плоские иконки, нарисованные через `QPainter` |
| `ui_state.py` | Сохранение геометрии, папок и параметров через `QSettings` |
| `ui_widgets.py` | Виджеты с поддержкой drag&drop для загрузки файлов |
| `dolgopolsky.py` | Чистое ядро: преобразования D0–D3 и метрики |
| `verification_extension.py` | `VerificationSuite`: шумы, метрики устойчивости, экспорт |
| `linguist_searcher.py` | `BatchSearcherDialog` и фоновый `SearchWorker` |

## Сборка

```powershell
pip install -e ".[packaging]"
pyinstaller --noconfirm --clean linguist_assistant.spec
```

Готовый `.exe` появится в `dist/`. CI также собирает его и выгружает артефакт
`linguist-assistant-windows`.
