import argparse
import json
import os
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(MODEL_DIR / 'weights'))

from sentence_transformers import SentenceTransformer

MODEL_ID = 'sergeyzh/rubert-tiny-sts-v2'
MODEL_REVISION = 'ca4178c12dd679831bc7b31c63408f1f9ade189b'


def to_bool(value: str) -> bool:
    return value.lower() == 'true'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--prompt', type=str, default=None)
    parser.add_argument('--prompt-name', type=str, default=None)
    parser.add_argument('--truncate-dim', type=int, default=None)
    parser.add_argument('--normalize-embeddings', default='true')
    parser.add_argument('--show-progress-bar', default='false')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()

    data = json.loads(args.input.read_text(encoding='utf-8'))
    text1, text2 = data['text1'], data['text2']

    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device=args.device)

    encode_kwargs = {
        'batch_size': args.batch_size,
        'normalize_embeddings': to_bool(args.normalize_embeddings),
        'show_progress_bar': to_bool(args.show_progress_bar),
    }
    if args.prompt is not None:
        encode_kwargs['prompt'] = args.prompt
    if args.prompt_name is not None:
        encode_kwargs['prompt_name'] = args.prompt_name
    if args.truncate_dim is not None:
        encode_kwargs['truncate_dim'] = args.truncate_dim

    embeddings = model.encode([text1, text2], **encode_kwargs)
    similarity = float(embeddings[0] @ embeddings[1])

    result = {
        'status': 'ok',
        'similarity': round(similarity, 4),
        'text1_length': len(text1),
        'text2_length': len(text2),
        'total_seconds': round(time.monotonic() - started, 1),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
