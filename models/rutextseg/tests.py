"""Тесты контракта segment_text: позитивные, границы, негативные, детерминизм.

Запуск: python tests.py --host <SERVER_IP>
Скрипт печатает время каждого вызова и сводку (измерения); код возврата 1 при любом падении.
Кейс reference сверяет метки с эталонным выводом из карточки модели.
Граница модели — 128 предложений (max_position_embeddings в config.json), поэтому длинный
текст собирается из длинных предложений: 10000 символов должны давать не больше 128 штук.
Кейсы превышения длины ожидают общее сообщение validate_text ('text exceeds ...').
"""
import argparse
import json
import statistics
import time

import rpyc

REFERENCE_TEXT = (
    'В Норильске за годы работы телефона доверия консультанты приняли в общей сложности порядка '
    '75 тысяч обращений, сообщает «Заполярная Правда». Служба психологической помощи появилась '
    'в 2000 году. Руководитель службы профилактики наркомании Елена Слатвицкая рассказала '
    'журналистам, что в Заполярье настал период, когда ухудшается психо– эмоциональное состояние '
    'населения. Это происходит на входе в полярную ночь и на выходе из нее. Осень является '
    'кризисным моментом. Сейчас на телефоне доверия работают 15 специалистов. Каждый — под своим '
    'псевдонимом. Тему беседы определяет звонящий. Это могут быть наркомания и алкоголизм, '
    'ВИЧ–инфекция и прочие заболевания и зависимости, кризисы семейных отношений и многое другое. '
    'Сотрудники службы отметили, что больше стало звонков по поводу суицидальных намерений. '
    'Наибольшее количество обращений по суицидам пришлось на октябрь — ноябрь. Много звонков как '
    'от мужчин, так и от женщин с вопросами об одиночестве. Лидерами по количеству обращений пока '
    'остаются женщины. В сентябре в Норильске обнаружили тело девятиклассницы. По версии '
    'следствия, девочка сбросилась с крыши. В январе подросток нанес себе порезы стеклом от '
    'разбитой бутылки, пытаясь покончить с собой. Мальчик поссорился с матерью и в ходе ссоры '
    'нанес себе несколько порезов. Проводится расследование.'
)
REFERENCE_LABELS = [0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]
SHORT_TEXT = 'Москва — столица России. Она основана в 1147 году. Население превышает 12 миллионов.'
SINGLE_TEXT = 'Одно предложение без продолжения'
LONG_SENTENCE = ('В Норильске за годы работы телефона доверия консультанты приняли в общей сложности '
                 'порядка 75 тысяч обращений, сообщает Заполярная Правда. ')
TEXT_MAX = (LONG_SENTENCE * 100)[:10000]
SENTENCES_128 = ' '.join(f'Предложение номер {i}.' for i in range(128))
TIMINGS = []


def call(root, label, text, **kwargs):
    started = time.monotonic()
    result = json.loads(bytes(root.segment_text(text, **kwargs)))
    TIMINGS.append((label, time.monotonic() - started))
    assert set(result) == {'sentences', 'labels', 'total_seconds'}, label
    assert isinstance(result['sentences'], list), label
    assert len(result['labels']) == len(result['sentences']), label
    assert all(v in (0, 1) for v in result['labels']), label
    return result


def reject(root, label, needle, text, **kwargs):
    try:
        root.segment_text(text, **kwargs)
    except Exception as exc:
        assert needle in str(exc).lower(), f'{label}: {exc}'
        return
    raise AssertionError(f'{label}: ожидалась ошибка валидации')


def positive(root):
    result = call(root, 'reference', REFERENCE_TEXT)
    assert len(result['sentences']) == len(REFERENCE_LABELS), 'reference: число предложений не совпало'
    assert result['labels'] == REFERENCE_LABELS, f"reference: метки {result['labels']} не совпали с эталоном"
    call(root, 'short', SHORT_TEXT)
    call(root, 'threshold-half', SHORT_TEXT, threshold=0.5)
    call(root, 'device-cpu', SHORT_TEXT, device='cpu')


def boundaries(root):
    result = call(root, 'threshold-min', SHORT_TEXT, threshold=0.0)
    assert all(v == 1 for v in result['labels']), 'threshold=0.0: не все метки 1'
    call(root, 'threshold-max', SHORT_TEXT, threshold=1.0)
    result = call(root, 'single', SINGLE_TEXT)
    assert len(result['sentences']) == 1, 'single: не одно предложение'
    result = call(root, 'sentences-128', SENTENCES_128)
    assert len(result['sentences']) == 128, f"sentences-128:got {len(result['sentences'])}"
    result = call(root, 'text-max', TEXT_MAX)
    assert len(result['sentences']) <= 128, 'text-max: превышен лимит предложений модели'


def determinism(root):
    first = call(root, 'determinism-1', REFERENCE_TEXT)
    second = call(root, 'determinism-2', REFERENCE_TEXT)
    assert first['labels'] == second['labels'], 'детерминизм нарушен при одинаковом входе'
    assert first['sentences'] == second['sentences'], 'разбиение на предложения не детерминировано'


def negative(root):
    reject(root, 'text-empty', 'text', '')
    reject(root, 'text-blank', 'text', '   \n\t')
    reject(root, 'text-too-long', 'exceeds', TEXT_MAX + 'х')
    reject(root, 'text-int', 'text', 1)
    reject(root, 'text-bytes', 'text', b'abc')
    for value in (-0.1, 1.1, '0.5', True, float('nan'), float('inf')):
        reject(root, f'threshold={value!r}', 'threshold', SHORT_TEXT, threshold=value)
    reject(root, 'device-unknown', 'device', SHORT_TEXT, device='gpu')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18812)
    parser.add_argument('--timeout', type=int, default=7260)
    args = parser.parse_args()

    conn = rpyc.connect(args.host, args.port, config={'sync_request_timeout': args.timeout})
    try:
        assert 'segment_text' in conn.root.list_methods()
        positive(conn.root)
        boundaries(conn.root)
        determinism(conn.root)
        negative(conn.root)
    finally:
        conn.close()

    for label, elapsed in TIMINGS:
        print(f'{label}: {elapsed:.1f}s')
    values = [elapsed for _, elapsed in TIMINGS]
    print(f'calls={len(values)} min={min(values):.1f}s '
          f'median={statistics.median(values):.1f}s max={max(values):.1f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
