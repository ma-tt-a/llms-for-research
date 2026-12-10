# Проверка воспроизводимости

Проверено 10 декабря 2026 года в отдельной чистой копии проекта на macOS с Python 3.12.10 и `uv`. Установлено полное окружение `uv sync --locked --extra baseline`: PyTorch 2.11.0, Transformers 5.24.0, Accelerate 1.16.0. Локальная базовая установка также проходит с `uv sync --locked`.

## Выполненные проверки

- 17 unit-тестов проходят, включая нормализацию baseline, валидацию и метрики.
- `run.py --check-inputs` проверяет 21 утверждение и три статьи, 543 блока.
- `check_submission.py` подтверждает по 21 записи в каждом обязательном файле и корректность ID доказательств, авторов и проверяющих.
- `reproduce_results.py` заново рассчитывает все таблицы, проверяет `changes_from_raw`, воспроизводит все 21 ответа baseline из неизменённых `raw_text` Kaggle и проверяет по одному модельному вызову на утверждение.
- Живой запуск общего CLI из чистой копии завершился для `adalora_03`; в [журнале](../logs/reproducibility/agent/clean_agent_smoke.jsonl) есть verify и self_check, ответ прошёл валидацию.
- Парный эксперимент завершился для 8 оригиналов и 16 вариантов; офлайн-пересчёт проверяет хеши кода/входов, соответствие трасс ответам, настройки каждого вызова и метрики.

Повторный пересчёт итоговых данных в чистой копии дал побайтно те же JSON-метрики, включая устойчивость и разбор этапов. [Финальный протокол](../logs/reproducibility/final-checks.json) также фиксирует успешную проверку ссылок отчёта.

[Журнал чистых проверок](../logs/reproducibility/clean-checks.json) содержит команды, коды возврата и вывод. Предупреждения в тестах о намеренно некорректном JSON относятся к отрицательным тестовым примерам.

```sh
uv sync --locked --extra baseline
uv run --locked python -m unittest discover -s tests -q
uv run --locked python run.py --check-inputs
uv run --locked python scripts/check_submission.py --data-dir data/submission
uv run --locked python scripts/reproduce_results.py --require-robustness
```

## Сохранённые результаты baseline

В репозитории сохранены 21 исходный ответ и журналы Kaggle-прогона на Tesla T4 (NF4, FP16). Офлайн-проверка повторно нормализует исходные `raw_text` и подтверждает точное совпадение с `data/submission/llm_raw.jsonl`.

## Новый эксперимент агента

После `ollama pull qwen3.5:9b-q4_K_M` и запуска Ollama:

```sh
uv run --locked python scripts/run_robustness.py data/robustness/manifest.jsonl \
  --gold data/submission/final_annotations.jsonl
```

Скрипт сохраняет модель и digest, параметры, SHA-256 кода и входов в `outputs/codex/robustness/run.json`; при возобновлении с несовпадающей конфигурацией останавливается. Сохранённые ответы пропускаются. Для нового независимого эксперимента используйте чистую копию без существующих файлов `outputs/codex/robustness/` и `logs/codex/robustness/` (сначала сохраните результаты текущего эксперимента). Промпты и ответы всех этапов находятся в журналах. Метаданные этой сессии собраны после начала исходного запуска через общий CLI; это явно указано числом уже имевшихся предсказаний. Тег и короткий digest модели наблюдались до запуска, полный digest зафиксирован дополнительно.
