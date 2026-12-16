import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / 'weights'))

from decider.infer import Decider
from huggingface_hub import snapshot_download

MODEL_ID = 'smolnikov/migom-4b'
MODEL_REVISION = '2daebb5b4c091c2bfdfd31200141e8a315800bb3'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--temperature', type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()

    data = json.loads(args.input.read_text(encoding='utf-8'))
    situation = data['situation']
    questions = data['questions']

    model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    decider_kwargs = {'device': args.device}
    if args.temperature is not None:
        decider_kwargs['temperature'] = args.temperature
    decider = Decider(model_path, **decider_kwargs)

    out = decider.system_one(situation, questions)

    result = {
        'answers': out['answers'],
        'total_seconds': round(time.monotonic() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
