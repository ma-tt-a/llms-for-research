# Агент и проверка устойчивости

Рабочая база: 1d8b14b. Вход содержит 21 утверждение. BM25 ранжирует все блоки одной статьи и возвращает восемь кандидатов. При предварительном insufficient и непустом поисковом запросе агент может добавить до четырех новых блоков. Локальная Ollama выполняет проверку и отдельную перепроверку с исходным текстом блоков. Модель qwen3.5:9b-q4_K_M, температура 0, seed 42, num_ctx 16384, num_predict 768. При обрыве по длине выполняется одна повторная попытка до 1536 токенов. Журнал содержит исходные запросы, ответы, настройки и время.

## Расширенный корпус

CUB вырос с 95 до 186 блоков, AdaLoRA с 53 до 88. Для них подготовлен отдельный вход на 12 утверждений. Для RFT проверено совпадение всех девяти входных записей с версией 9f77f28, а также Git blob статьи, модулей agent.py и retrieval.py, старой выгрузки и журнала. После подтверждения той же версии модели, параметров и поведения финального агента источником девяти записей может служить data/submission/agent_raw.jsonl из 1d8b14b и logs/agent_raw.jsonl того же коммита. Старые ответы CUB и AdaLoRA не измеряют качество поиска на расширенном корпусе.

Из корня репозитория с установленной Ollama, скачанной моделью и доступным локальным API:

```bash
PYTHONPATH=src python run_agent.py --method agent --input data/kirill/agent_smoke.jsonl --output outputs/kirill/expanded_smoke.jsonl --log-dir logs/kirill/expanded
PYTHONPATH=src python run_agent.py --method agent --input data/kirill/agent_rerun_12.jsonl --output outputs/kirill/expanded_12.jsonl --log-dir logs/kirill/expanded
```

Первую команду используют для проверки запуска: одна запись, в журнале присутствуют verify и self_check. Вторую выполняют на зафиксированных настройках после интеграции общего валидатора. При изменении общих промптов, поиска или перепроверки потребуется полный прогон по data/submission/inputs.jsonl в новый файл. Последовательные запуски на том же входе и с тем же путем вывода пропускают уже готовые ID; для другого варианта эксперимента нужен новый путь.

## Устойчивость

В data/kirill/cub_paraphrase_candidates.jsonl лежат три предложения для обсуждения. После выбора командой восьми оригиналов укажите в файле выбора по одной записи с source_instance_id и paraphrase для каждого. Поля claim_paraphrase_checked_by и article_formatting_checked_by заполняются именем реального второго проверяющего после проверки эквивалентности. Пустое поле оставляет вариант непроверенным. Во втором преобразовании меняются только отступы внутри текстов блоков: слова, числа, строки таблиц, ID и порядок блоков сохраняются. Чтобы подтвердить уже подготовленный вариант, проверяющий сверяет его с оригиналом и указывает свой ID в манифесте.

```bash
python scripts/prepare_agent_robustness.py choices.jsonl --output-dir data/robustness
PYTHONPATH=src python run_agent.py --method agent --input data/robustness/originals.jsonl --output outputs/kirill/robust_originals.jsonl --log-dir logs/kirill/robustness
PYTHONPATH=src python run_agent.py --method agent --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl --log-dir logs/kirill/robustness
python scripts/score_agent_robustness.py data/robustness/manifest.jsonl outputs/kirill/robust_originals.jsonl data/robustness/predictions.jsonl data/submission/final_annotations.jsonl
```

Генератор создает по два варианта на утверждение и копии статей в отдельной папке. Оценка использует согласованные метки оригиналов. Для каждого преобразования выводятся числитель и знаменатель совпадений вердикта, точного совпадения множества bid, accuracy до и после. Список по ID позволяет выбрать два действительных случая для разбора после запуска.

## Проверка CUB

В исходном baseline на cub_02 окончательный вывод о PH3 +context подтверждается текстом на странице 7. Модель процитировала таблицу 4 и представила корреляции 0,65 и -0,43 как сравнение качества с Regular. В b061 и b062 авторы описывают обе стороны сравнения напрямую. Шесть предложенных записей для проверки baseline находятся отдельно в data/kirill/llm_corrected_draft.jsonl. Для подтвержденных без изменений исходных ответов сохранены исходное обоснование и пустой changes_from_raw. Время человеческой проверки заполняется после сверки Кириллом. Перепроверка шести записей agent_corrected зависит от результатов нового прогона.
