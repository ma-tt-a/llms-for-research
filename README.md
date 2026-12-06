# llms-for-research

## Запуск агента

Проверено на macOS с Python 3.12, uv и запущенной Ollama. Из корня репозитория выполните:

```bash
ollama pull qwen3.5:9b-q4_K_M
uv sync --locked
uv run python run.py --method agent --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
```

Агент читает утверждение и статью по пути article_path. BM25 выбирает восемь блоков статьи. Qwen проверяет утверждение по этим блокам и отдельным запросом перепроверяет решение.

В outputs/agent_raw.jsonl сохраняется по одному ответу на утверждение. В logs/agent_raw.jsonl записываются кандидаты поиска, запросы к модели, ответы и время. При повторном запуске агент пропускает уже сохраненные ID. Для нового независимого прогона укажите другое имя выходного файла, например outputs/agent_repeat.jsonl.
