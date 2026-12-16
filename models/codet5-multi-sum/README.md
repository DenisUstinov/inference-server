# codet5-base-multi-sum (summarize_code)

Модель: Salesforce/codet5-base-multi-sum (T5, ~220M параметров). Задача — суммаризация кода (CodeSearchNet, мультиязычная: Ruby/JavaScript/Go/Python/Java/PHP). Вход: исходный код. Выход: JSON-строка (bytes).

## RPC-метод

    summarize_code(text, max_length=256, min_length=1, num_beams=5,
                   early_stopping=None, length_penalty=2.0,
                   no_repeat_ngram_size=3, do_sample=False,
                   temperature=1.0, top_p=0.9, top_k=50,
                   repetition_penalty=1.0, encoder_no_repeat_ngram_size=0,
                   max_new_tokens=None, min_new_tokens=None,
                   bad_words_ids=None, forced_bos_token_id=None,
                   forced_eos_token_id=None, remove_invalid_values=None) -> bytes JSON

Формат JSON: {summary, input_length, summary_length, total_seconds}. input_length — длина text в символах в том виде, в котором текст передан.

## Параметры и границы (валидация на сервере до записи на диск)

- text: str, 1..10000 символов; пустая строка и строка только из пробельных символов отклоняются; передаётся в токенизатор без изменений (без strip и без truncation).
- max_length: int 1..2000, дефолт 256.
- min_length: int 0..2000, дефолт 1.
- num_beams: int 1..20, дефолт 5.
- early_stopping: bool | None, дефолт None — параметр не передаётся в generate(), действует значение generation_config модели (False).
- length_penalty: float -10.0..10.0, дефолт 2.0.
- no_repeat_ngram_size: int 0..100, дефолт 3.
- do_sample: bool, дефолт False.
- temperature: float 0.01..100.0, дефолт 1.0.
- top_p: float 0.0..1.0, дефолт 0.9.
- top_k: int 0..1000, дефолт 50.
- repetition_penalty: float 0.5..50.0, дефолт 1.0.
- encoder_no_repeat_ngram_size: int 0..100, дефолт 0.
- max_new_tokens: int 1..2000 | None.
- min_new_tokens: int 0..2000 | None.
- bad_words_ids: str | None, формат "id1,id2;id3,id4": группы через ';', id через ',', только десятичные ASCII-цифры, каждый id 0..32099; пустые группы, пустые id, пробелы и знаки запрещены.
- forced_bos_token_id: int 0..32099 | None.
- forced_eos_token_id: int 0..32099 | None.
- remove_invalid_values: bool | None, дефолт None — параметр не передаётся, действует generation_config модели (False).

Типы проверяются строго: bool не принимается там, где ожидается int или float; str не принимается вместо числа; float допускает int; NaN и inf отклоняются.

## Реализация (тонкая трансляция)

- RobertaTokenizer(use_fast=False) + T5ForConditionalGeneration, оба из репозитория Salesforce/codet5-base-multi-sum — как в примере создателей модели.
- Все параметры generate() пробрасываются из RPC-метода в cli.py без изменений; cli не содержит собственной логики.
- Граница id токенов 32099 = vocab_size (32100) из config.json модели минус один.

## Исключения (не выставляется через RPC)

- assistant_model, streamer, logits_processor, stopping_criteria, prefix_allowed_tokens_fn, cache_config, watermarking_config — непримитивные значения (объекты, вызываемые, словари структур), через RPC не передаются.
- synced_gpus — распределённый режим, сервер CPU-only.
- num_return_sequences, output_scores, output_logits, output_attentions, output_hidden_states, return_dict_in_generate — контракт метода возвращает одну суммаризацию в JSON.
- early_stopping="never" — строковый режим канонического beam search; параметр контракта типизирован как bool, смешанный тип bool|str в контракте не используется.

## Известные факты

- Лицензия модели: BSD-3-Clause (карточка модели на Hugging Face).
- В config.json есть task_specific_params.summarization: early_stopping=true, length_penalty=2.0, max_length=256, min_length=1, no_repeat_ngram_size=3, num_beams=5. generate() эти значения не применяет (они используются пайплайнами по имени задачи), поэтому дефолты RPC повторяют их явно, кроме early_stopping.
- В репозитории нет generation_config.json: generation_config строится из config модели, где early_stopping=False, remove_invalid_values=False.
- tokenizer_config.json: tokenizer_class=RobertaTokenizer, model_max_length=512. Обрезка входа не выполняется; T5 использует относительные позиции, поэтому вход длиннее 512 токенов допустим (токенизатор выдаёт предупреждение о длине).
- max_length=1 модель отвергает: generate() возбуждает ValueError при input_ids_length >= max_length, а decoder_input_ids у T5 состоит из одного decoder_start_token_id (длина 1). Минимальное рабочее значение — 2 либо задание max_new_tokens. Граница RPC остаётся 1..2000: cli не перехватывает ошибку модели, она возвращается клиенту как RuntimeError.
- Веса: pytorch_model.bin; скачиваются и прогреваются на установке, в рантайме загрузка только из локального кэша.
- При do_sample=False поле summary детерминировано. При do_sample=True — нет. total_seconds не детерминировано.

## Тесты

- tests.py: позитивные, границы, негативные, детерминизм; запуск `python tests.py --host <SERVER_IP>`.
- Прогон 2026-12-16 на las1: все тесты зелёные, детерминизм при do_sample=False подтверждён (determinism-1 и determinism-2 совпали), негативные кейсы отклонены валидацией сервера до запуска job-а.

## Измерения

Прогон tests.py 2026-12-16, сервер las1 (CPU), Ubuntu 24, Python 3.12.3, torch 2.8.0+cpu, transformers 4.46.3. Время — клиентское wall time RPC-вызова, включает старт subprocess и загрузку модели из локального кэша; поле total_seconds в ответе считает только время внутри cli.

    default          13.5 s
    spaces           14.1 s
    greedy            3.9 s
    sample            3.9 s
    options-true      4.3 s
    options-false     4.5 s
    lower             3.5 s
    upper             4.0 s
    max-length        3.8 s
    text-max         29.6 s
    token-id-max      3.7 s
    token-id-min      3.7 s
    determinism-1    14.4 s
    determinism-2    12.6 s

    calls=14  min=3.5 s  median=4.1 s  max=29.6 s

Вызовы с дефолтами (num_beams=5, max_length=256) — 12.6–14.4 s; вызовы с num_beams=1 или ограничением max_new_tokens — 3.5–4.5 s; text-max (10000 символов, max_new_tokens=1) — 29.6 s. timeout_seconds манифеста 3600 с покрывает замеренный максимум с большим запасом.
