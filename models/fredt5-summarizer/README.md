# FRED-T5-Summarizer (summarize_text)

Модель: RussianNLP/FRED-T5-Summarizer (T5, 1.7B параметров, SberDevices). Задача — абстрактивная суммаризация русского текста. Вход: текст. Выход: JSON-строка (bytes).

## RPC-метод

    summarize_text(text, max_length=None, min_length=None, num_beams=5,
                   repetition_penalty=1.0, do_sample=False, top_p=0.9,
                   temperature=1.0, top_k=50, early_stopping=False,
                   length_penalty=1.0, encoder_no_repeat_ngram_size=0,
                   bad_words_ids=None, forced_bos_token_id=None,
                   forced_eos_token_id=None, remove_invalid_values=False,
                   min_new_tokens=17, max_new_tokens=200,
                   no_repeat_ngram_size=4) -> bytes JSON

Формат JSON: {summary, input_length, summary_length, total_seconds}. input_length — длина text в символах в том виде, в котором текст передан.

## Параметры и границы (валидация на сервере до записи на диск)

- text: str, 1..10000 символов; пустая строка и строка только из пробельных символов отклоняются; передаётся без изменений (без strip и без truncation), оборачивается префиксом `<LM> Сократи текст.\n`.
- max_length: int 1..2000 | None, дефолт None — не передаётся; действует только при max_new_tokens=None.
- min_length: int 0..2000 | None, дефолт None — не передаётся; действует только при min_new_tokens=None.
- num_beams: int 1..20, дефолт 5 (авторский пример).
- repetition_penalty: float 0.5..50.0, дефолт 1.0.
- do_sample: bool, дефолт False.
- top_p: float 0.0..1.0, дефолт 0.9 (авторский пример).
- temperature: float 0.01..100.0, дефолт 1.0.
- top_k: int 0..1000, дефолт 50.
- early_stopping: bool, дефолт False.
- length_penalty: float -10.0..10.0, дефолт 1.0.
- encoder_no_repeat_ngram_size: int 0..100, дефолт 0.
- bad_words_ids: str | None, формат "id1,id2;id3,id4": группы через ';', id через ',', только десятичные ASCII-цифры, каждый id 0..50363; пустые группы, пустые id, пробелы и знаки запрещены.
- forced_bos_token_id: int 0..50363 | None.
- forced_eos_token_id: int 0..50363 | None.
- remove_invalid_values: bool, дефолт False.
- min_new_tokens: int 0..2000 | None, дефолт 17 (авторский пример).
- max_new_tokens: int 1..2000 | None, дефолт 200 (авторский пример).
- no_repeat_ngram_size: int 0..100, дефолт 4 (авторский пример).

Типы проверяются строго: bool не принимается там, где ожидается int или float; str не принимается вместо числа; float допускает int; NaN и inf отклоняются.

## Реализация (тонкая трансляция)

- GPT2Tokenizer(eos_token='</s>') + T5ForConditionalGeneration, оба из репозитория RussianNLP/FRED-T5-Summarizer.
- Вход формируется как в авторском примере: '<LM> Сократи текст.\n' + text, input_ids = torch.tensor([tokenizer.encode(input_text)]).
- generate() вызывается с eos_token_id=tokenizer.eos_token_id — как в авторском примере; остальные параметры пробрасываются из RPC без изменений.
- Ответ: tokenizer.decode(outputs[0][1:], skip_special_tokens=True); срез первого токена — из авторского примера, skip_special_tokens убирает служебные токены из строки.
- Граница id токенов 50363 = vocab_size (50364) из config.json модели минус один.

## Исключения (не выставляется через RPC)

- n_words, compression — таких параметров в API модели нет (наследие контракта rut5-base-absum); удалены из метода.
- num_return_sequences — контракт возвращает одну суммаризацию в поле summary, поэтому параметр не выставляется.
- decoder_no_repeat_ngram_size — в transformers отсутствует: есть только no_repeat_ngram_size и encoder_no_repeat_ngram_size; передача приводит к ошибке неиспользуемых model_kwargs.
- assistant_model, streamer, logits_processor, stopping_criteria, prefix_allowed_tokens_fn, cache_config, watermarking_config — непримитивные значения (объекты, вызываемые, словари структур).
- synced_gpus — распределённый режим, сервер CPU-only.
- output_scores, output_logits, output_attentions, output_hidden_states, return_dict_in_generate — контракт метода возвращает текст суммаризации в JSON.
- early_stopping="never" — строковый режим канонического beam search; параметр контракта типизирован как bool.

## Известные факты

- Лицензия модели: MIT (карточка модели на Hugging Face).
- Обучена на RussianNLP/Mixed-Summarization-Dataset, использует префиксный токен <LM>; в словаре он один токен с id 50357 (added_tokens.json), токенизация проверена на установленной версии.
- Веса: safetensors в двух шардах, torch_dtype=float32 в config.json.
- generation_config.json содержит только bos_token_id=1, eos_token_id=2, pad_token_id=0, decoder_start_token_id=0; остальные значения — дефолты GenerationConfig transformers 4.46.3 (max_length=20, min_length=0, num_beams=1, early_stopping=False, no_repeat_ngram_size=0, temperature=1.0, top_k=50, top_p=1.0, length_penalty=1.0, repetition_penalty=1.0, remove_invalid_values=False).
- Авторский пример использует do_sample=True; в контракте дефолт False ради детерминированного результата. Пример из карточки («Старик Иван живёт размеренной жизнью в деревне…») — стохастическая выборка и дословно не воспроизводится.
- Результат при контрактных параметрах совпадает символ в символ на transformers 4.46.3 и 5.27.1 (проверено на одном входе и одном наборе параметров); закрепление версии поведение модели не меняет.
- При do_sample=False transformers предупреждает о неиспользуемом top_p (контракт пробрасывает его всегда). На результат не влияет: в 5.27.1 тот же флаг помечается как игнорируемый, ответ идентичен.
- Прогрев в install.sh идёт с укороченным бюджетом (min_new_tokens=8, max_new_tokens=24), офлайн-проверка — с 8 токенами. На таком бюджете модель возвращает начало входа, а не сжатие; показателем качества суммаризации этот вывод не является.
- max_new_tokens и min_new_tokens имеют приоритет над max_length и min_length: при заданных первых пара вторых игнорируется, поэтому по умолчанию max_length/min_length не передаются.
- При max_new_tokens=None и max_length=1 модель отвечает ValueError: generate() отклоняет max_length <= длины decoder_input_ids, а decoder_input_ids у T5 состоит из одного decoder_start_token_id. Минимальное рабочее значение — 2.
- При do_sample=False поле summary детерминировано. При do_sample=True — нет. total_seconds не детерминировано.

## Тесты

- tests.py: позитивные, границы, негативные, детерминизм; запуск `python tests.py --host <SERVER_IP>`.
- Прогон 2026-12-16 на las1: все тесты зелёные, детерминизм при do_sample=False подтверждён (determinism-1 и determinism-2 совпали), негативные кейсы отклонены валидацией сервера до запуска job-а.

## Измерения

Прогон tests.py 2026-12-16, сервер las1 (CPU), Ubuntu 24, Python 3.12.3, torch 2.8.0+cpu, transformers 4.46.3. Время — клиентское wall time RPC-вызова, включает старт subprocess и загрузку модели из локального кэша; поле total_seconds в ответе считает только время внутри cli.

    default          43.9 s
    spaces           11.2 s
    greedy           11.6 s
    sample            9.9 s
    options-true     15.8 s
    options-false    11.2 s
    lower             6.0 s
    upper            11.2 s
    max-length       12.7 s
    min-length       13.8 s
    text-max         49.3 s
    token-id-max      6.1 s
    token-id-min      5.9 s
    determinism-1     9.6 s
    determinism-2    10.0 s

    calls=15  min=5.9 s  median=11.2 s  max=49.3 s

Вызов с полными авторскими дефолтами (num_beams=5, min_new_tokens=17, max_new_tokens=200) — 43.9 s; text-max (10000 символов, max_new_tokens=1) — 49.3 s; остальные кейсы с укороченной генерацией — 5.9–15.8 s. timeout_seconds манифеста 7200 с покрывает замеренный максимум с большим запасом.
