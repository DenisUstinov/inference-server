"""Тесты контракта compare_texts: позитивные, границы, негативные, детерминизм.

Запуск: python tests.py --host <SERVER_IP>
Скрипт печатает время каждого вызова и сводку (измерения); код возврата 1 при любом падении.
Кейсы превышения длины ожидают общее сообщение validate_text ('text exceeds ...').
"""
import argparse
import json
import statistics
import time

import rpyc

TEXT1 = 'Это счастливый человек'
TEXT2 = 'Это очень счастливый человек'
TEXT_MULTILINE = 'Первая строка.\n\nВторая строка после пустой строки.'
TEXT_MAX = ('Это счастливый человек. ' * 500)[:10000]
TIMINGS = []


def call(root, label, text1, text2, **kwargs):
    started = time.monotonic()
    result = json.loads(bytes(root.compare_texts(text1, text2, **kwargs)))
    TIMINGS.append((label, time.monotonic() - started))
    assert set(result) == {'status', 'similarity', 'text1_length', 'text2_length', 'total_seconds'}, label
    assert result['status'] == 'ok', label
    assert result['text1_length'] == len(text1), f'{label}: text1_length не совпадает'
    assert result['text2_length'] == len(text2), f'{label}: text2_length не совпадает'
    assert isinstance(result['similarity'], float), label
    return result['similarity']


def reject(root, label, needle, text1, text2, **kwargs):
    try:
        root.compare_texts(text1, text2, **kwargs)
    except Exception as exc:
        assert needle in str(exc).lower(), f'{label}: {exc}'
        return
    raise AssertionError(f'{label}: ожидалась ошибка валидации')


def positive(root):
    sim = call(root, 'default', TEXT1, TEXT2)
    assert -1.0 <= sim <= 1.0, 'default: similarity вне [-1, 1]'
    same = call(root, 'identical', TEXT1, TEXT1)
    assert abs(same - 1.0) < 1e-3, 'identical: similarity не равен 1'
    call(root, 'multiline', TEXT_MULTILINE, TEXT2)
    call(root, 'spaces', '  ' + TEXT1 + '  ', TEXT2)
    call(root, 'prompt', TEXT1, TEXT2, prompt='query: ')
    call(root, 'unnormalized', TEXT1, TEXT2, normalize_embeddings=False)
    call(root, 'progress-bar', TEXT1, TEXT2, show_progress_bar=True)


def boundaries(root):
    call(root, 'batch-min', TEXT1, TEXT2, batch_size=1)
    call(root, 'batch-max', TEXT1, TEXT2, batch_size=128)
    call(root, 'truncate-min', TEXT1, TEXT2, truncate_dim=1)
    call(root, 'truncate-max', TEXT1, TEXT2, truncate_dim=312)
    call(root, 'text-max', TEXT_MAX, TEXT2)
    call(root, 'device-cpu', TEXT1, TEXT2, device='cpu')


def determinism(root):
    first = call(root, 'determinism-1', TEXT1, TEXT2)
    second = call(root, 'determinism-2', TEXT1, TEXT2)
    assert first == second, 'детерминизм нарушен при одинаковом входе'


def negative(root):
    reject(root, 'text1-empty', 'text1', '', TEXT2)
    reject(root, 'text2-empty', 'text2', TEXT1, '')
    reject(root, 'text1-blank', 'text1', '   \n\t', TEXT2)
    reject(root, 'text1-too-long', 'exceeds', TEXT_MAX + 'х', TEXT2)
    reject(root, 'text2-too-long', 'exceeds', TEXT1, TEXT_MAX + 'х')
    reject(root, 'text1-int', 'text1', 1, TEXT2)
    reject(root, 'text2-bytes', 'text2', TEXT1, b'abc')

    for name, values in (
        ('batch_size', (0, 129, '32', True, 1.5)),
        ('truncate_dim', (0, 313, '312', True)),
        ('normalize_embeddings', ('true', 1, 0)),
        ('show_progress_bar', ('false', 1, 0)),
        ('prompt', (123, True)),
        ('prompt_name', (123, True)),
    ):
        for value in values:
            reject(root, f'{name}={value!r}', name, TEXT1, TEXT2, **{name: value})

    reject(root, 'device-unknown', 'device', TEXT1, TEXT2, device='gpu')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18812)
    parser.add_argument('--timeout', type=int, default=1860)
    args = parser.parse_args()

    conn = rpyc.connect(args.host, args.port, config={'sync_request_timeout': args.timeout})
    try:
        assert 'compare_texts' in conn.root.list_methods()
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
