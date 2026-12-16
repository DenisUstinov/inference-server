# Migom 4B (decide)

Модель: smolnikov/migom-4b (4.2B параметров, bf16, Apache 2.0). Задача — типизированные решения (choice / score / noul) за один проход. Вход: ситуация и вопросы. Выход: JSON-строка (bytes).

## RPC-метод

    decide(situation, questions, device='cpu', temperature=None) -> bytes JSON

questions — JSON-строка с объектом вопросов. Формат: {"route": {"type": "choice", "instructions": "...", "criteria": {...}}, "attack": {"type": "noul", "instructions": "..."}}. situation — текст ситуации. Выход: {"answers": {...}, "total_seconds": ...}.

## Параметры и границы (валидация на сервере до записи на диск)

- situation: str, 1..10000 символов; пустая строка и строка только из пробельных символов отклоняются.
- questions: str, до 10000 символов, валидный JSON-объект, непустой. Каждый вопрос — объект с полями:
  - type: обязателен, одно из choice | score | noul;
  - instructions: если задан — str;
  - criteria для choice: объект на 2..255 вариантов (значение варианта — описание, объект или null);
  - criteria для score: массив на 2..10 уровней;
  - noul: обязателен хотя бы один из instructions или criteria.
- device: cpu | cuda, дефолт cpu.
- temperature: float 0.01..10.0 | None, дефолт None — не передаётся, действует карта temperature_by_type из decider_config.json. Заданное значение заменяет temperature и отключает карту по типам.

Типы проверяются строго: bool не принимается вместо float, str не принимается вместо числа, NaN и inf отклоняются. Превышение длины текста отклоняется общей проверкой с сообщением "text exceeds 10000 characters".

## Реализация (тонкая трансляция)

- Decider(snapshot_download("smolnikov/migom-4b", revision="2daebb5b4c091c2bfdfd31200141e8a315800bb3"), device=device[, temperature=T]).
- decider.system_one(situation, questions).
- Возврат answers из ответа модели без изменений.

## Исключения (не выставляется через RPC)

- system_many, schema, decide — другие методы Decider; контракт метода — одно решение system_one.
- temperature_by_type, temperature_schema_first, temperature_schema_first_by_type — поля decider_config.json модели, а не параметры API; калибровка по типам применяется автоматически. Эквивалент ручного управления — параметр temperature.
- DECIDER_TEMPERATURE, DECIDER_DEVICE, DECIDER_COMPILE, DECIDER_FP8, DECIDER_SCHEMA_CACHE — переменные окружения процесса, не параметры RPC; в рантайме окружение задаёт юнит.
- Схема criteria внутри варианта (строка, объект what/not_for, null) не валидируется сервером глубоко: проверяются только тип и число вариантов.

## Известные факты

- Лицензия Apache 2.0; базовая модель Mapika/decider-4b (Qwen3.5-4B-Base), LoRA r32 влита в веса bf16.
- Веса: один model.safetensors, 4 205 751 296 параметров BF16 (~8.4 ГБ).
- Архитектура Qwen3_5ForCausalLM (model_type qwen3_5_text), config.json объявляет transformers_version 5.17.0; decider-ai 1.4.0 требует transformers>=5 — ветка 4.x эту архитектуру не поддерживает.
- Архитектура гибридная: 24 слоя linear_attention и 8 слоёв full_attention из 32.
- На CPU ядра causal_conv1d и flash-linear-attention недоступны, transformers использует референсные PyTorch-реализации (causal_conv1d_fn, chunk_gated_delta_rule) и печатает предупреждение "This is correct but much slower". Результат корректен, время — существенно выше GPU.
- decider_config.json: temperature 1.099, temperature_by_type {choice 1.11, noul 1.56, score 1.287}, max_options 255, max_state_tokens 32768, isolated_levels true, schema_first false, layout plain.
- Границы типов вопросов из документации decider: Choice 2..255 вариантов, Score 2..10 уровней, Noul — вероятность «да».
- На CPU библиотека работает в bfloat16 eager; сервер CPU-only, поэтому device='cuda' в этом venv (torch с боркой +cpu) завершится ошибкой job-а.
- Ответ содержит choice/confidence/x_p_max/probabilities для choice, score/probabilities для score и noul для noul; confidence считается по формулам decider-ai начиная с 1.3.0.
- Поле total_seconds не детерминировано.

## Тесты

- tests.py: позитивные, границы, негативные, детерминизм; запуск `python tests.py --host <SERVER_IP>`.
- Прогон 2026-12-16 на las1: все тесты зелёные, детерминизм подтверждён (determinism-1 и determinism-2 совпали в пределах 1e-6), негативные кейсы отклонены валидацией сервера до запуска job-а.
- Прогрев на авторском примере: route → password-reset с вероятностью 0.9908, attack → noul 0.0361; офлайн-прогон: refund → noul 0.9546.

## Измерения

Прогон tests.py 2026-12-16, сервер las1 (CPU), Ubuntu 24.04.5, Python 3.12.3, torch 2.8.0+cpu, transformers 5.27.1, decider-ai 1.4.0. Время — клиентское wall time RPC-вызова, включает старт subprocess и загрузку весов из локального кэша; поле total_seconds в ответе считает только время внутри cli.

    default           60.2 s
    score             90.1 s
    temperature       63.5 s
    device-cpu        60.9 s
    choice-2          23.5 s
    choice-255       731.0 s
    score-2           38.8 s
    score-10         348.6 s
    situation-max   2327.5 s
    temperature-min   63.9 s
    temperature-max   66.4 s
    determinism-1     65.1 s
    determinism-2     63.7 s

    calls=13  min=23.5 s  median=63.9 s  max=2327.5 s

Обычные вызовы (2–3 варианта, один-два вопроса) — 23.5–90.1 s. Дорогие кейсы: choice-255 (255 вариантов в промпте) — 731.0 s, score-10 (10 уровней отдельными строками, isolated_levels) — 348.6 s, situation-max (10000 символов) — 2327.5 s._timeout_seconds манифеста 7200 с покрывает замеренный максимум примерно втрое; клиентский sync_request_timeout должен быть не меньше 7200 с.
