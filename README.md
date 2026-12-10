# SciAudit

`run.py` запускает baseline на Qwen3.5-9B для 21 утверждения по трём статьям. Модель вызывается один раз на утверждение. Для длинных статей [BM25](src/llms_for_research/bm25.py) отбирает блоки под бюджет контекста.

## Запуск

Нужен Python 3.12. На CUDA по умолчанию используется NF4. Из 4096 токенов до 512 отведено под ответ. Локальные веса можно передать через `--model-dir`.

```bash
python run.py --check-inputs
python -m pip install -r requirements.txt
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
```

`--check-inputs` работает без модели. `--instance-id` запускает одно утверждение. `--resume-from` принимает журнал с совпадающими настройками, входом и версией кода.

## Данные и результаты

- [llm_raw.jsonl](data/submission/llm_raw.jsonl) — 21 ответ с Tesla T4. BM25 передавал в среднем 8,6% блоков CUB, 19,3% AdaLoRA и 8,3% RFT.
- [Журнал Kaggle](logs/baseline/kaggle-v1) — дословные ответы, контекст и настройки. При экспорте нормализованы ID в `cub_06` и `rft_04` и кавычки в `adalora_05`.
- [llm_corrected.jsonl](data/submission/llm_corrected.jsonl) — исправления девяти ответов baseline по статье RFT.
