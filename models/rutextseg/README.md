# RuTextSegModel (segment_text)

Модель: mlenjoyneer/RuTextSegModel (BERT for Token Classification, часть HierBERT, Apache 2.0) + обязательная зависимость ai-forever/sbert_large_nlu_ru (эмбеддинги предложений, max-pooling, 426 908 672 параметра F32, MIT). Задача — тематическая сегментация русскоязычного текста на уровне предложений. Вход: текст. Выход: JSON-строка (bytes).

## RPC-метод

    segment_text(text, device='cpu', threshold=None) -> bytes JSON

Формат JSON: {sentences, labels, total_seconds}. sentences — список предложений (разбиение razdel.sentenize). labels — метки той же длины: 0 — предложение продолжает текущую микротему, 1 — начинает новую. Клиент может вставлять разрыв абзаца перед каждым предложением с меткой 1.

## Параметры и границы (валидация на сервере до записи на диск)

- text: str, 1..10000 символов; пустая строка и строка только из пробельных символов отклоняются; передаётся в razdel без изменений (без strip).
- device: cpu | cuda, дефолт cpu.
- threshold: float 0.0..1.0 | None, дефолт None. При None бинаризация argmax; при заданном значении — softmax(logits)[:, 1] >= threshold. Меньше порог — больше границ, больше порог — меньше границ. При threshold=0.0 все метки равны 1; для двух классов argmax эквивалентен threshold=0.5.

Типы проверяются строго: bool не принимается вместо float, str не принимается вместо числа, NaN и inf отклоняются. Превышение длины отклоняется общей проверкой с сообщением "text exceeds 10000 characters".

Отдельное ограничение модели: не больше 128 предложений на вход. Оно не проверяется сервером, потому что число предложений известно только после razdel в venv модели; при превышении job завершается ошибкой и клиент получает RuntimeError. Ограничение RPC в 10000 символов само по себе не гарантирует 128 предложений: короткие фразы дают больше.

## Реализация (тонкая трансляция)

- Текст разбивается на предложения через razdel.sentenize (razdel 0.5.0).
- Эмбеддинги предложений: ai-forever/sbert_large_nlu_ru, revision 89deeaa197d9d146e5763ac1f5fe32bf66817126, max-pooling по авторскому коду.
- Сегментатор: mlenjoyneer/RuTextSegModel, revision 84c199388e02d46f101a9d564e54e650f3b4e094, вход inputs_embeds.
- Бинаризация: argmax по классам (threshold=None) или softmax(logits)[:, 1] >= threshold.
- Классы BertForTextSegmentationEmbeddings / BertForTextSegmentation и max_pooling воспроизводят авторский пайплайн; единственное отличие — приём именованного cache_length в forward embeddings.

## Исключения (не выставляется через RPC)

- Классы BertForTextSegmentationEmbeddings / BertForTextSegmentation — часть авторского пайплайна (переопределение embeddings в BertModel из-за подачи inputs_embeds вместо input_ids); в RPC не выставляются.
- Выбор низкоуровневой модели и pooling — жёстко заданы автором: сегментатор обучен только с sbert_large_nlu_ru и max-pooling.
- attention_mask, token_type_ids, position_ids, labels и прочие входы BertForTokenClassification.forward — внутренние тензоры пайплайна, не примитивы RPC.

## Известные факты

- Лицензии: mlenjoyneer/RuTextSegModel — Apache 2.0, ai-forever/sbert_large_nlu_ru — MIT (карточки моделей на Hugging Face).
- config.json сегментатора: hidden_size 1024, num_hidden_layers 4, max_position_embeddings 128, vocab_size 120138, два класса (id2label 0/1). Значение 128, а не привычные для BERT 512, задаёт максимум предложений на вход.
- Сегментатор распространяется как config.json + pytorch_model.bin, токенизатора не имеет: токенизация выполняется моделью эмбеддингов.
- Модель обучена на mlenjoyneer/RuTextSegNews и mlenjoyneer/RuTextSegWiki; качество на других стилях может быть ниже.
- transformers 5.27.1: BertModel.forward передаёт в embeddings именованный cache_length, поэтому кастомный forward обязан его принимать; авторский код 2023 года без этого параметра на 5.x падает с TypeError.
- В transformers v5 init_weights переименован в initialize_weights; кастомная модель вызывает post_init() — документированный паттерн v5.
- Эталонный пример из карточки модели: 18 предложений про Норильск → метки [0,0,1,0,0,0,0,1,0,1,0,0,0,1,0,0,0,0]; проверяется тестом reference.
- Поле labels детерминировано: одинаковый вход, device и threshold дают одинаковые метки на CPU. Поле total_seconds не детерминировано.

## Тесты

- tests.py: позитивные, границы, негативные, детерминизм; запуск `python tests.py --host <SERVER_IP>`.
- Граничные кейсы включают ровно 128 предложений (предел модели) и текст ровно 10000 символов, собранный из длинных предложений.
- Прогон 2026-12-16 на las1: все тесты зелёные, reference совпал с эталонными метками автора, sentences-128 прошёл на пределе модели, детерминизм меток и разбиения подтверждён, негативные кейсы отклонены валидацией сервера до запуска job-а.
- Прогрев на установке: 3 предложения, метки [0, 0, 0]; офлайн-прогон: 2 предложения, метки [0, 0].

## Измерения

Прогон tests.py 2026-12-16, сервер las1 (CPU), Ubuntu 24.04.5, Python 3.12.3, torch 2.8.0+cpu, transformers 5.27.1, razdel 0.5.0. Время — клиентское wall time RPC-вызова, включает старт subprocess и загрузку обеих моделей из локального кэша; поле total_seconds в ответе считает только время внутри cli.

    reference        6.4 s
    short            4.7 s
    threshold-half   4.7 s
    device-cpu       4.8 s
    threshold-min    4.9 s
    threshold-max    4.9 s
    single           4.8 s
    sentences-128    8.0 s
    text-max        11.6 s
    determinism-1    6.5 s
    determinism-2    7.4 s

    calls=11  min=4.7 s  median=4.9 s  max=11.6 s

Время растёт с числом предложений: короткие тексты (1–3 предложения) — 4.7–4.9 s, reference (18 предложений) — 6.4–7.4 s, предел модели (128 предложений) — 8.0 s, текст 10000 символов (~72 предложения) — 11.6 s. Базовая часть около 4.7 s — старт процесса и загрузка двух моделей. timeout_seconds манифеста 7200 с покрывает замеренный максимум с большим запасом.
