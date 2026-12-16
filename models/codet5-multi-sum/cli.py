import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / 'weights'))

import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration

MODEL_ID = 'Salesforce/codet5-base-multi-sum'


def to_bool(value: str) -> bool:
    return value.lower() == 'true'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--min-length', type=int, default=1)
    parser.add_argument('--num-beams', type=int, default=5)
    parser.add_argument('--early-stopping', default=None)
    parser.add_argument('--length-penalty', type=float, default=2.0)
    parser.add_argument('--no-repeat-ngram-size', type=int, default=3)
    parser.add_argument('--do-sample', action='store_true')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--encoder-no-repeat-ngram-size', type=int, default=0)
    parser.add_argument('--max-new-tokens', type=int, default=None)
    parser.add_argument('--min-new-tokens', type=int, default=None)
    parser.add_argument('--bad-words-ids', type=str, default=None)
    parser.add_argument('--forced-bos-token-id', type=int, default=None)
    parser.add_argument('--forced-eos-token-id', type=int, default=None)
    parser.add_argument('--remove-invalid-values', default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    text = args.input.read_text(encoding='utf-8')

    tokenizer = RobertaTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
    model.eval()

    input_ids = tokenizer(text, return_tensors='pt').input_ids

    generate_kwargs = {
        'max_length': args.max_length,
        'min_length': args.min_length,
        'num_beams': args.num_beams,
        'length_penalty': args.length_penalty,
        'no_repeat_ngram_size': args.no_repeat_ngram_size,
        'do_sample': args.do_sample,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'top_k': args.top_k,
        'repetition_penalty': args.repetition_penalty,
        'encoder_no_repeat_ngram_size': args.encoder_no_repeat_ngram_size,
    }
    if args.early_stopping is not None:
        generate_kwargs['early_stopping'] = to_bool(args.early_stopping)
    if args.max_new_tokens is not None:
        generate_kwargs['max_new_tokens'] = args.max_new_tokens
    if args.min_new_tokens is not None:
        generate_kwargs['min_new_tokens'] = args.min_new_tokens
    if args.bad_words_ids is not None:
        generate_kwargs['bad_words_ids'] = [[int(x) for x in pair.split(',')]
                                            for pair in args.bad_words_ids.split(';')]
    if args.forced_bos_token_id is not None:
        generate_kwargs['forced_bos_token_id'] = args.forced_bos_token_id
    if args.forced_eos_token_id is not None:
        generate_kwargs['forced_eos_token_id'] = args.forced_eos_token_id
    if args.remove_invalid_values is not None:
        generate_kwargs['remove_invalid_values'] = to_bool(args.remove_invalid_values)

    with torch.inference_mode():
        generated_ids = model.generate(input_ids, **generate_kwargs)

    summary = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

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
