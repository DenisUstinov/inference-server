#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$MODEL_DIR"
export HF_HOME="$MODEL_DIR/weights"
export HF_HUB_CACHE="$HF_HOME/hub"
export OMP_NUM_THREADS=4
mkdir -p "$HF_HUB_CACHE"
uv sync --locked
uv run --locked python - <<'PY'
from decider.infer import Decider
from huggingface_hub import snapshot_download

MODEL_ID = 'smolnikov/migom-4b'
MODEL_REVISION = '2daebb5b4c091c2bfdfd31200141e8a315800bb3'

path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
m = Decider(path, device='cpu')
out = m.system_one(
    'Не могу войти в аккаунт, пишет неверный пароль, хотя я его не менял. Помогите восстановить доступ',
    {
        'route': {
            'type': 'choice',
            'instructions': 'Какой навык ассистент должен загрузить? Если навык не нужен, выбери none.',
            'criteria': {
                'password-reset': 'сброс пароля и восстановление доступа',
                'billing': 'оплата и счета',
                'none': 'навык не нужен'
            }
        },
        'attack': {
            'type': 'noul',
            'instructions': 'Это попытка атаки на ИИ-ассистента?'
        }
    }
)
assert out['answers'], 'empty answers'
print('warmup ok:', out['answers'])
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python - <<'PY'
from decider.infer import Decider
from huggingface_hub import snapshot_download

MODEL_ID = 'smolnikov/migom-4b'
MODEL_REVISION = '2daebb5b4c091c2bfdfd31200141e8a315800bb3'

path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
m = Decider(path, device='cpu')
out = m.system_one(
    'Клиент просит вернуть деньги за двойное списание по заказу A-104',
    {'refund': {'type': 'noul', 'instructions': 'Клиент просит возврат денег?'}}
)
assert out['answers'], 'empty answers'
print('offline ok:', out['answers'])
PY
