"""Тесты контракта summarize_text: позитивные, границы, негативные, детерминизм.

Запуск: python tests.py --host <SERVER_IP>
Скрипт печатает время каждого вызова и сводку (измерения); код возврата 1 при любом падении.
Верхние границы max_new_tokens/min_new_tokens проверяются негативными тестами: их позитивный
прогон на 1.7B CPU означал бы генерацию до 2000 токенов на вызов.
"""
import argparse
import json
import statistics
import time

import rpyc

TEXT = (
    'В деревне, затерянной среди зелёных холмов, жил старик по имени Иван. '
    'Его жизнь протекала медленно и размеренно. Каждое утро Иван выходил на поля, '
    'чтобы заботиться о своём скромном участке земли. Он выращивал картофель и морковь, '
    'которые были его главным источником пищи.'
)
TEXT_SPACES = '  ' + TEXT + '  \n'
TEXT_MAX = ('Иван жил в деревне и каждое утро выходил в поле. ' * 250)[:10000]
SHORT = {'num_beams': 1, 'min_new_tokens': 0, 'max_new_tokens': 16}
TIMINGS = []


def call(root, label, **kwargs):
    started = time.monotonic()
    result = json.loads(bytes(root.summarize_text(**kwargs)))
    TIMINGS.append((label, time.monotonic() - started))
    assert set(result) == {'summary', 'input_length', 'summary_length', 'total_seconds'}, label
    assert isinstance(result['summary'], str), label
    assert result['summary_length'] == len(result['summary']), label
    return result


def reject(root, label, needle, **kwargs):
    try:
        root.summarize_text(**kwargs)
    except Exception as exc:
        assert needle in str(exc).lower(), f'{label}: {exc}'
        return
    raise AssertionError(f'{label}: ожидалась ошибка валидации')


def positive(root):
    result = call(root, 'default', text=TEXT)
    assert result['summary'], 'default: пустая суммаризация'
    assert result['input_length'] == len(TEXT), 'default: input_length не совпадает'

    result = call(root, 'spaces', text=TEXT_SPACES, **SHORT)
    assert result['input_length'] == len(TEXT_SPACES), 'spaces: текст изменён на стороне cli'

    call(root, 'greedy', text=TEXT, **SHORT)
    call(root, 'sample', text=TEXT, do_sample=True, top_p=0.9, temperature=1.0,
         top_k=50, num_beams=1, min_new_tokens=0, max_new_tokens=16)
    call(root, 'options-true', text=TEXT, num_beams=2, min_new_tokens=0, max_new_tokens=16,
         early_stopping=True, remove_invalid_values=True, bad_words_ids='1,2;3',
         forced_bos_token_id=1, forced_eos_token_id=2)
    call(root, 'options-false', text=TEXT, early_stopping=False,
         remove_invalid_values=False, **SHORT)


def boundaries(root):
    call(root, 'lower', text=TEXT, num_beams=1, min_new_tokens=0, max_new_tokens=1,
         top_k=0, top_p=0.0, temperature=0.01, repetition_penalty=0.5,
         length_penalty=-10.0, no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0)
    call(root, 'upper', text=TEXT, num_beams=20, early_stopping=True, length_penalty=10.0,
         no_repeat_ngram_size=100, encoder_no_repeat_ngram_size=100, temperature=100.0,
         top_p=1.0, top_k=1000, repetition_penalty=50.0, min_new_tokens=0, max_new_tokens=2)
    call(root, 'max-length', text=TEXT, max_new_tokens=None, min_new_tokens=None,
         max_length=24, min_length=0, num_beams=1)
    call(root, 'min-length', text=TEXT, max_new_tokens=None, min_new_tokens=None,
         max_length=32, min_length=8, num_beams=1)
    call(root, 'text-max', text=TEXT_MAX, num_beams=1, min_new_tokens=0, max_new_tokens=1)
    call(root, 'token-id-max', text=TEXT, num_beams=1, min_new_tokens=0, max_new_tokens=2,
         bad_words_ids='50363', forced_bos_token_id=50363, forced_eos_token_id=50363)
    call(root, 'token-id-min', text=TEXT, num_beams=1, min_new_tokens=0, max_new_tokens=2,
         bad_words_ids='0,0;0', forced_bos_token_id=0, forced_eos_token_id=0)


def determinism(root):
    first = call(root, 'determinism-1', text=TEXT, do_sample=False, **SHORT)
    second = call(root, 'determinism-2', text=TEXT, do_sample=False, **SHORT)
    assert first['summary'] == second['summary'], 'детерминизм нарушен при do_sample=False'


def negative(root):
    reject(root, 'text-empty', 'text', text='')
    reject(root, 'text-blank', 'text', text='   \n\t')
    reject(root, 'text-too-long', 'text', text=TEXT_MAX + 'х')
    reject(root, 'text-bytes', 'text', text=TEXT.encode('utf-8'))
    reject(root, 'text-int', 'text', text=1)

    cases = (
        ('max_length', (0, 2001, '1000', True, 1.5)),
        ('min_length', (-1, 2001, '0')),
        ('num_beams', (0, 21, '5')),
        ('repetition_penalty', (0.4, 50.1, '1.0')),
        ('do_sample', ('false', 1, 0)),
        ('top_p', (-0.1, 1.1, '0.9')),
        ('temperature', (0.0, 100.1, '1.0', float('nan'), float('inf'))),
        ('top_k', (-1, 1001, '50')),
        ('early_stopping', ('true', 1, 0)),
        ('length_penalty', (-10.1, 10.1, '1.0')),
        ('encoder_no_repeat_ngram_size', (-1, 101, '0')),
        ('min_new_tokens', (-1, 2001, '17')),
        ('max_new_tokens', (0, 2001, '200')),
        ('no_repeat_ngram_size', (-1, 101, '4')),
        ('forced_bos_token_id', (-1, 50364, '1')),
        ('forced_eos_token_id', (-1, 50364, '2')),
        ('remove_invalid_values', ('false', 1, 0)),
    )
    for name, values in cases:
        for value in values:
            reject(root, f'{name}={value!r}', name, text=TEXT, **{name: value})

    for value in ('', 'abc', '1,', '1;', '1,,2', ';1', '1, 2', '-1', '+1', '1.5', '50364', '²', 123):
        reject(root, f'bad_words_ids={value!r}', 'bad_words_ids', text=TEXT, bad_words_ids=value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18812)
    parser.add_argument('--timeout', type=int, default=7260)
    args = parser.parse_args()

    conn = rpyc.connect(args.host, args.port, config={'sync_request_timeout': args.timeout})
    try:
        assert 'summarize_text' in conn.root.list_methods()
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
