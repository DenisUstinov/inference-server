import argparse
import json
import os
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(MODEL_DIR / 'weights'))

import torch
from transformers import GPT2Tokenizer, T5ForConditionalGeneration

MODEL_ID = 'RussianNLP/FRED-T5-Summarizer'


def to_bool(value: str) -> bool:
    return value.lower() == 'true'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-length', type=int, default=None)
    parser.add_argument('--min-length', type=int, default=None)
    parser.add_argument('--num-beams', type=int, default=5)
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--do-sample', action='store_true')
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--early-stopping', default=None)
    parser.add_argument('--length-penalty', type=float, default=1.0)
    parser.add_argument('--encoder-no-repeat-ngram-size', type=int, default=0)
    parser.add_argument('--bad-words-ids', type=str, default=None)
    parser.add_argument('--forced-bos-token-id', type=int, default=None)
    parser.add_argument('--forced-eos-token-id', type=int, default=None)
    parser.add_argument('--remove-invalid-values', default=None)
    parser.add_argument('--min-new-tokens', type=int, default=None)
    parser.add_argument('--max-new-tokens', type=int, default=None)
    parser.add_argument('--no-repeat-ngram-size', type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    text = args.input.read_text(encoding='utf-8')

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_ID, eos_token='</s>')
    model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
    model.eval()

    input_text = f'<LM> Сократи текст.\n{text}'
    input_ids = torch.tensor([tokenizer.encode(input_text)])

    generate_kwargs = {
        'eos_token_id': tokenizer.eos_token_id,
        'num_beams': args.num_beams,
        'do_sample': args.do_sample,
        'no_repeat_ngram_size': args.no_repeat_ngram_size,
        'top_p': args.top_p,
        'temperature': args.temperature,
        'top_k': args.top_k,
        'length_penalty': args.length_penalty,
        'encoder_no_repeat_ngram_size': args.encoder_no_repeat_ngram_size,
        'repetition_penalty': args.repetition_penalty,
    }
    if args.max_length is not None:
        generate_kwargs['max_length'] = args.max_length
    if args.min_length is not None:
        generate_kwargs['min_length'] = args.min_length
    if args.min_new_tokens is not None:
        generate_kwargs['min_new_tokens'] = args.min_new_tokens
    if args.max_new_tokens is not None:
        generate_kwargs['max_new_tokens'] = args.max_new_tokens
    if args.early_stopping is not None:
        generate_kwargs['early_stopping'] = to_bool(args.early_stopping)
    if args.remove_invalid_values is not None:
        generate_kwargs['remove_invalid_values'] = to_bool(args.remove_invalid_values)
    if args.bad_words_ids is not None:
        generate_kwargs['bad_words_ids'] = [[int(x) for x in pair.split(',')]
                                            for pair in args.bad_words_ids.split(';')]
    if args.forced_bos_token_id is not None:
        generate_kwargs['forced_bos_token_id'] = args.forced_bos_token_id
    if args.forced_eos_token_id is not None:
        generate_kwargs['forced_eos_token_id'] = args.forced_eos_token_id

    with torch.inference_mode():
        outputs = model.generate(input_ids, **generate_kwargs)

    summary = tokenizer.decode(outputs[0][1:], skip_special_tokens=True)

    result = {
        'summary': summary,
        'input_length': len(text),
        'summary_length': len(summary),
        'total_seconds': round(time.monotonic() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
