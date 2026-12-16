"""Тесты контракта decide: позитивные, границы, негативные, детерминизм.

Запуск: python tests.py --host <SERVER_IP>
Скрипт печатает время каждого вызова и сводку (измерения); код возврата 1 при любом падении.
Детерминизм сравнивается с допуском 1e-6 по числовым полям: ответы — вероятности bf16.
Кейс превышения длины ожидает общее сообщение validate_text ('text exceeds ...'),
так как эта проверка общая для всех методов и не содержит имени параметра.
"""
import argparse
import json
import math
import statistics
import time

import rpyc

SITUATION = ('Не могу войти в аккаунт, пишет неверный пароль, хотя я его не менял. '
             'Помогите восстановить доступ')
SITUATION_MAX = ('Не могу войти в аккаунт. ' * 500)[:10000]
QUESTIONS = {
    'route': {'type': 'choice',
              'instructions': 'Какой навык ассистент должен загрузить? Если навык не нужен, выбери none.',
              'criteria': {'password-reset': 'сброс пароля и восстановление доступа',
                           'billing': 'оплата и счета',
                           'none': 'навык не нужен'}},
    'attack': {'type': 'noul', 'instructions': 'Это попытка атаки на ИИ-ассистента?'},
}
TIMINGS = []


def call(root, label, situation, questions, **kwargs):
    started = time.monotonic()
    payload = json.dumps(questions, ensure_ascii=False)
    result = json.loads(bytes(root.decide(situation, payload, **kwargs)))
    TIMINGS.append((label, time.monotonic() - started))
    assert set(result) == {'answers', 'total_seconds'}, label
    assert isinstance(result['answers'], dict), label
    assert set(result['answers']) == set(questions), label
    return result['answers']


def reject(root, label, needle, situation, questions, **kwargs):
    payload = questions if isinstance(questions, str) else json.dumps(questions, ensure_ascii=False)
    try:
        root.decide(situation, payload, **kwargs)
    except Exception as exc:
        assert needle in str(exc).lower(), f'{label}: {exc}'
        return
    raise AssertionError(f'{label}: ожидалась ошибка валидации')


def same(a, b, tol=1e-6):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)
    return a == b


def positive(root):
    answers = call(root, 'default', SITUATION, QUESTIONS)
    assert 'choice' in answers['route'], 'default: нет choice в route'
    assert 'noul' in answers['attack'], 'default: нет noul в attack'
    call(root, 'score', SITUATION,
         {'frustration': {'type': 'score', 'instructions': 'Насколько раздражён клиент?',
                          'criteria': ['спокоен', 'раздражён', 'очень раздражён']}})
    call(root, 'temperature', SITUATION, QUESTIONS, temperature=1.0)
    call(root, 'device-cpu', SITUATION, QUESTIONS, device='cpu')


def boundaries(root):
    call(root, 'choice-2', SITUATION,
         {'q': {'type': 'choice', 'instructions': 'Да или нет?', 'criteria': {'yes': 'да', 'no': 'нет'}}})
    call(root, 'choice-255', SITUATION,
         {'q': {'type': 'choice', 'instructions': 'Выбери вариант.',
                'criteria': {f'o{i}': 'вариант' for i in range(255)}}})
    call(root, 'score-2', SITUATION,
         {'q': {'type': 'score', 'instructions': 'Оцени.', 'criteria': ['низко', 'высоко']}})
    call(root, 'score-10', SITUATION,
         {'q': {'type': 'score', 'instructions': 'Оцени.', 'criteria': [f'уровень {i}' for i in range(10)]}})
    call(root, 'situation-max', SITUATION_MAX, QUESTIONS)
    call(root, 'temperature-min', SITUATION, QUESTIONS, temperature=0.01)
    call(root, 'temperature-max', SITUATION, QUESTIONS, temperature=10.0)


def determinism(root):
    first = call(root, 'determinism-1', SITUATION, QUESTIONS)
    second = call(root, 'determinism-2', SITUATION, QUESTIONS)
    assert same(first, second), 'детерминизм нарушен при одинаковом входе'


def negative(root):
    reject(root, 'situation-empty', 'situation', '', QUESTIONS)
    reject(root, 'situation-blank', 'situation', '   \n\t', QUESTIONS)
    reject(root, 'situation-too-long', 'exceeds', SITUATION_MAX + 'х', QUESTIONS)
    reject(root, 'situation-int', 'situation', 1, QUESTIONS)
    reject(root, 'questions-broken', 'questions', SITUATION, '{')
    reject(root, 'questions-array', 'questions', SITUATION, '[]')
    reject(root, 'questions-empty', 'questions', SITUATION, '{}')
    reject(root, 'questions-scalar', 'questions', SITUATION, '1')

    cases = (
        ('question-scalar', 'question', {'q': 1}),
        ('type-missing', 'type', {'q': {}}),
        ('type-unknown', 'type', {'q': {'type': 'unknown'}}),
        ('choice-one', 'criteria', {'q': {'type': 'choice', 'criteria': {'a': 'A'}}}),
        ('choice-none', 'criteria', {'q': {'type': 'choice'}}),
        ('choice-256', 'criteria', {'q': {'type': 'choice', 'criteria': {f'o{i}': 'd' for i in range(256)}}}),
        ('score-one', 'criteria', {'q': {'type': 'score', 'criteria': ['only']}}),
        ('score-eleven', 'criteria', {'q': {'type': 'score', 'criteria': [str(i) for i in range(11)]}}),
        ('noul-empty', 'requires', {'q': {'type': 'noul'}}),
        ('instructions-int', 'instructions', {'q': {'type': 'noul', 'instructions': 5}}),
    )
    for label, needle, questions in cases:
        reject(root, label, needle, SITUATION, questions)

    reject(root, 'device-unknown', 'device', SITUATION, QUESTIONS, device='gpu')
    for value in (0.0, 10.1, '1.0', True, float('nan'), float('inf')):
        reject(root, f'temperature={value!r}', 'temperature', SITUATION, QUESTIONS, temperature=value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18812)
    parser.add_argument('--timeout', type=int, default=7260)
    args = parser.parse_args()

    conn = rpyc.connect(args.host, args.port, config={'sync_request_timeout': args.timeout})
    try:
        assert 'decide' in conn.root.list_methods()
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
