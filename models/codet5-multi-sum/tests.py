"""Тесты контракта summarize_code: позитивные, границы, негативные, детерминизм.

Запуск: python tests.py --host <SERVER_IP>
Скрипт печатает время каждого вызова и сводку (измерения); код возврата 1 при любом падении.
Верхние границы max_new_tokens/min_new_tokens проверяются негативными тестами: их позитивный
прогон означал бы генерацию до 2000 токенов на вызов.
Нижняя граница max_length в позитивном тесте — 2: при max_length=1 сама модель отвечает
ValueError, так как decoder_input_ids у T5 имеет длину 1 (decoder_start_token_id).
"""
import argparse
import json
import statistics
import time

import rpyc

CODE = 'def add(a, b):\n    return a + b\n'
CODE_SPACES = '  def add(a, b):\n    return a + b  \n'
TEXT_MAX = ('def f(x):\n    return x + 1\n' * 400)[:10000]
TIMINGS = []


def call(root, label, **kwargs):
    started = time.monotonic()
    result = json.loads(bytes(root.summarize_code(**kwargs)))
    TIMINGS.append((label, time.monotonic() - started))
    assert set(result) == {'summary', 'input_length', 'summary_length', 'total_seconds'}, label
    assert isinstance(result['summary'], str), label
    assert result['summary_length'] == len(result['summary']), label
    return result


def reject(root, label, needle, **kwargs):
    try:
        root.summarize_code(**kwargs)
    except Exception as exc:
        assert needle in str(exc).lower(), f'{label}: {exc}'
        return
    raise AssertionError(f'{label}: ожидалась ошибка валидации')


def positive(root):
    result = call(root, 'default', text=CODE)
    assert result['summary'], 'default: пустая суммаризация'
    assert result['input_length'] == len(CODE), 'default: input_length не совпадает'

    result = call(root, 'spaces', text=CODE_SPACES)
    assert result['input_length'] == len(CODE_SPACES), 'spaces: текст изменён на стороне cli'

    call(root, 'greedy', text=CODE, num_beams=1, do_sample=False, max_length=32)
    call(root, 'sample', text=CODE, num_beams=1, do_sample=True, temperature=1.0,
         top_p=0.9, top_k=50, max_new_tokens=16)
    call(root, 'options-true', text=CODE, num_beams=5, early_stopping=True,
         remove_invalid_values=True, bad_words_ids='1,2;3',
         forced_bos_token_id=0, forced_eos_token_id=2, max_new_tokens=16)
    call(root, 'options-false', text=CODE, early_stopping=False,
         remove_invalid_values=False, max_new_tokens=16)


def boundaries(root):
    call(root, 'lower', text=CODE, max_length=2, min_length=0, num_beams=1, top_k=0,
         top_p=0.0, temperature=0.01, repetition_penalty=0.5, length_penalty=-10.0,
         no_repeat_ngram_size=0, encoder_no_repeat_ngram_size=0, min_new_tokens=0)
    call(root, 'upper', text=CODE, max_length=2000, min_length=0, num_beams=20,
         early_stopping=True, length_penalty=10.0, no_repeat_ngram_size=100,
         encoder_no_repeat_ngram_size=100, temperature=100.0, top_p=1.0, top_k=1000,
         repetition_penalty=50.0, max_new_tokens=8, min_new_tokens=0)
    call(root, 'max-length', text=CODE, max_length=2000, num_beams=1)
    call(root, 'text-max', text=TEXT_MAX, num_beams=1, max_new_tokens=1)
    call(root, 'token-id-max', text=CODE, num_beams=1, max_new_tokens=8,
         bad_words_ids='32099', forced_bos_token_id=32099, forced_eos_token_id=32099)
    call(root, 'token-id-min', text=CODE, num_beams=1, max_new_tokens=8,
         bad_words_ids='0,0;0', forced_bos_token_id=0, forced_eos_token_id=0)


def determinism(root):
    first = call(root, 'determinism-1', text=CODE, do_sample=False)
    second = call(root, 'determinism-2', text=CODE, do_sample=False)
    assert first['summary'] == second['summary'], 'детерминизм нарушен при do_sample=False'


def negative(root):
    reject(root, 'text-empty', 'text', text='')
    reject(root, 'text-blank', 'text', text='   \n\t')
    reject(root, 'text-too-long', 'text', text=TEXT_MAX + 'x')
    reject(root, 'text-bytes', 'text', text=b'def add(a, b): return a + b')
    reject(root, 'text-int', 'text', text=1)

    cases = (
        ('max_length', (0, 2001, '256', True, 1.5)),
        ('min_length', (-1, 2001, '1')),
        ('num_beams', (0, 21, '5')),
        ('length_penalty', (-10.1, 10.1, '2.0')),
        ('no_repeat_ngram_size', (-1, 101, '3')),
        ('do_sample', ('false', 1, 0)),
        ('temperature', (0.0, 100.1, '1.0', float('nan'), float('inf'))),
        ('top_p', (-0.1, 1.1, '0.9')),
        ('top_k', (-1, 1001, '50')),
        ('repetition_penalty', (0.4, 50.1, '1.0')),
        ('encoder_no_repeat_ngram_size', (-1, 101, '0')),
        ('max_new_tokens', (0, 2001, '16')),
        ('min_new_tokens', (-1, 2001, '0')),
        ('early_stopping', ('true', 1, 0)),
        ('forced_bos_token_id', (-1, 32100, '0')),
        ('forced_eos_token_id', (-1, 32100, '2')),
        ('remove_invalid_values', ('false', 1, 0)),
    )
    for name, values in cases:
        for value in values:
            reject(root, f'{name}={value!r}', name, text=CODE, **{name: value})

    for value in ('', 'abc', '1,', '1;', '1,,2', ';1', '1, 2', '-1', '+1', '1.5', '32100', '²', 123):
        reject(root, f'bad_words_ids={value!r}', 'bad_words_ids', text=CODE, bad_words_ids=value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18812)
    parser.add_argument('--timeout', type=int, default=3660)
    args = parser.parse_args()

    conn = rpyc.connect(args.host, args.port, config={'sync_request_timeout': args.timeout})
    try:
        assert 'summarize_code' in conn.root.list_methods()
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
