# Помощник лингвиста (languageprop)

Настольное приложение на PyQt5 для сравнительно-исторического анализа русских
списков слов: преобразования Долгопольского (D0–D3), матрицы сходства/расстояний,
ранжирование топонимов, пакетный поиск.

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
- `mypy` проверяет чистое ядро и модули ввода-вывода в `languageprop/core/`
  и `languageprop/data/`.
- `pytest` запускает тесты чистых модулей и offscreen smoke-тесты интерфейса
  (`QT_QPA_PLATFORM=offscreen`).

## Структура

| Путь | Назначение |
| --- | --- |
| `main.py` | Точка входа для запуска и сборки |
| `languageprop/app_info.py` | Название, версия и описание приложения |
| `languageprop/constants.py` | Модели преобразования, метрики и их направление |
| `languageprop/core/avgsum_verification.py` | Чистый расчёт AvgSUM-верификации (без Qt/pandas) |
| `languageprop/core/matrix_analysis.py` | Матрицы сходства, сортировка, статистика и словарь (только NumPy) |
| `languageprop/core/search_core.py` | Трёхслойный поиск кандидатов (без Qt) |
| `languageprop/core/search_batch.py` | Векторизованный поиск с подготовленным словарём |
| `languageprop/core/dolgopolsky.py` | Чистое ядро: преобразования D0–D3 и метрики |
| `languageprop/core/profiles.py` | Профили фонемных классов и их слияние |
| `languageprop/core/text_distance.py` | Быстрые бит-параллельные расстояния |
| `languageprop/core/statistics_core.py` | Количественная статистика поиска |
| `languageprop/data/io_utils.py` | Загрузка списков, словарей и топонимов, экспорт в Excel/Word (без Qt) |
| `languageprop/data/verification_extension.py` | `VerificationSuite`: шумы, метрики устойчивости, экспорт |
| `languageprop/ui/main.py` | `WordProcessingApp` и `ToponymDialog` |
| `languageprop/ui/linguist_searcher.py` | `BatchSearcherDialog` и фоновый `SearchWorker` |
| `languageprop/ui/ui_icons.py` | Плоские иконки, нарисованные через `QPainter` |
| `languageprop/ui/ui_profiles.py` | Диалоги выбора и редактирования профилей |
| `languageprop/ui/ui_state.py` | Сохранение геометрии, папок и параметров через `QSettings` |
| `languageprop/ui/ui_widgets.py` | Виджеты с поддержкой drag&drop для загрузки файлов |

## Соглашения

- Метрики 0–2 (Ratcliff, LCS, Levenshtein) задают сходство — больше лучше;
  метрики 3–5 (Manhattan, Euclidean, Cosine) задают расстояние — меньше лучше.
- Модели преобразования: `0` — исходное слово, `1` — гласные заменяются на `H`,
  согласные — на классы `P T S M N R K`; `2` — только классы согласных,
  `3` — первые два класса согласных.
- CSV-файлы читаются в UTF-8 с запасным вариантом cp1251; из таблиц берётся
  первый столбец.
- Генерация отчётов воспроизводима при фиксированном seed; глобальный
  генератор случайных чисел при этом не затрагивается.
