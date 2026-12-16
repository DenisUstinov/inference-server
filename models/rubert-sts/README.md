# rubert-tiny-sts-v2 (compare_texts)

Модель: sergeyzh/rubert-tiny-sts-v2 (sentence-transformers, 29 193 768 параметров F32, MIT). Задача — оценка семантического сходства двух текстов. Вход: два текста. Выход: JSON-строка (bytes).

## RPC-метод

    compare_texts(text1, text2, batch_size=32, device='cpu',
                  prompt=None, prompt_name=None, truncate_dim=None,
                  normalize_embeddings=True, show_progress_bar=False) -> bytes JSON

Формат JSON: {status, similarity, text1_length, text2_length, total_seconds}. similarity — скалярное произведение эмбеддингов, округлённое до 4 знаков; при normalize_embeddings=True это косинусное сходство в диапазоне [-1, 1]. lengths — длины текстов в символах в том виде, в котором они переданы.

## Параметры и границы (валидация на сервере до записи на диск)

- text1, text2: str, 1..10000 символов каждый; пустая строка и строка только из пробельных символов отклоняются; передаются в модель без изменений (без strip), транспортируются как поля JSON-объекта.
- batch_size: int 1..128, дефолт 32.
- device: cpu | cuda, дефолт cpu.
- prompt: str | None, до 10000 символов — текст, добавляемый перед каждым входом.
- prompt_name: str | None, до 10000 символов — имя промпта из конфигурации модели; у этой модели обученных префиксов нет.
- truncate_dim: int 1..312 | None — обрезка размерности эмбеддинга (312 — полная размерность модели).
- normalize_embeddings: bool, дефолт True. При False возвращается скалярное произведение ненормированных векторов, диапазон [-1, 1] не гарантируется.
- show_progress_bar: bool, дефолт False.

Типы проверяются строго: bool не принимается вместо int, str не принимается вместо числа, int не принимается вместо str. Превышение длины отклоняется общей проверкой с сообщением "text exceeds 10000 characters".

## Реализация (тонкая трансляция)

- SentenceTransformer("sergeyzh/rubert-tiny-sts-v2", revision="ca4178c12dd679831bc7b31c63408f1f9ade189b", device=device).
- model.encode([text1, text2], **encode_kwargs) — пробрасываются batch_size, normalize_embeddings, show_progress_bar и, если заданы, prompt, prompt_name, truncate_dim.
- similarity = float(embeddings[0] @ embeddings[1]); cli не содержит иной логики.

## Исключения (не выставляется через RPC)

- output_value — при token_embeddings и None encode возвращает список тензоров или словарей, скалярное произведение на них не определено; контракт метода — одно число similarity.
- convert_to_numpy, convert_to_tensor — управляют контейнером результата encode (numpy, тензор, список тензоров), на скаляр similarity не влияют; cli всегда работает с numpy-массивом.
- precision — квантование применяется после нормализации: int8/uint8 меняют масштаб скалярного произведения, binary/ubinary упаковывают биты в int8-массив размерности/8, и произведение теряет смысл. Контракт similarity определён для float32.
- chunk_size — размер чанков только для многопроцессного кодирования (pool или список устройств); в режиме одного устройства игнорируется.
- pool — непримитивный объект пула процессов.
- similarity_fn_name, truncate_dim конструктора, prompts, default_prompt_name, backend, model_kwargs, processor_kwargs, config_kwargs, trust_remote_code, use_kernels, kernel_config — параметры конструктора SentenceTransformer, не encode; контракт фиксирует cosine-подобное скалярное произведение и torch-бэкенд.

## Известные факты

- Лицензия MIT (карточка модели на Hugging Face).
- Базовая модель sergeyzh/rubert-tiny-turbo; получена дистилляцией эмбеддингов Qwen/Qwen3-Embedding-4B.
- Размер эмбеддинга 312, длина контекста 512, слоёв 3, префиксы не требуются (карточка модели).
- Веса: model.safetensors, 29 193 768 параметров F32; конфигурация sentence-transformers включает modules.json и 1_Pooling.
- Входы длиннее 512 токенов усекаются токенизатором модели; ограничение RPC — 10000 символов на текст.
- В sentence-transformers 6.3.0 encode по умолчанию normalize_embeddings=False; дефолт True задан контрактом ради косинусной меры.
- Время вызова почти не зависит от длины входа и параметров: контекст усекается до 512 токенов, а основную часть занимает старт subprocess и загрузка весов.
- Поле similarity детерминировано при одинаковых входах и параметрах на CPU. Поле total_seconds не детерминировано.

## Тесты

- tests.py: позитивные, границы, негативные, детерминизм; запуск `python tests.py --host <SERVER_IP>`.
- Прогон 2026-12-16 на las1: все тесты зелёные, детерминизм подтверждён (determinism-1 и determinism-2 совпали), негативные кейсы отклонены валидацией сервера до запуска job-а.
- Прогрев на установке: emb (2, 312), similarity 0.8719; офлайн-прогон на паре «Это счастливый человек» / «Это очень счастливый человек»: similarity 0.9911.

## Измерения

Прогон tests.py 2026-12-16, сервер las1 (CPU), Ubuntu 24.04.5, Python 3.12.3, torch 2.8.0+cpu, sentence-transformers 6.3.0. Время — клиентское wall time RPC-вызова, включает старт subprocess и загрузку модели из локального кэша; поле total_seconds в ответе считает только время внутри cli.

    default          5.9 s
    identical        6.3 s
    multiline        6.0 s
    spaces           5.9 s
    prompt           6.2 s
    unnormalized     6.0 s
    progress-bar     6.0 s
    batch-min        6.1 s
    batch-max        5.9 s
    truncate-min     6.0 s
    truncate-max     6.1 s
    text-max         6.1 s
    device-cpu       6.3 s
    determinism-1    6.0 s
    determinism-2    5.9 s

    calls=15  min=5.9 s  median=6.0 s  max=6.3 s

Разброс между кейсами — 0.4 s:.batch_size, truncate_dim и длина входа (включая 10000 символов) на время не влияют, контекст усекается до 512 токенов. timeout_seconds манифеста 1800 с покрывает замеренный максимум с большим запасом.
