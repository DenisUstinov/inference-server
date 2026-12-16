#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$MODEL_DIR"
export HF_HOME="$MODEL_DIR/weights"
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"
uv sync --locked
uv run --locked python - <<'PY'
import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration

MODEL_ID = 'Salesforce/codet5-base-multi-sum'

tokenizer = RobertaTokenizer.from_pretrained(MODEL_ID, use_fast=False)
model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
model.eval()

text = 'def hello():\n    print("Hello, world!")'
input_ids = tokenizer(text, return_tensors='pt').input_ids
with torch.inference_mode():
    generated = model.generate(input_ids, max_length=32, min_length=1, num_beams=5,
                               length_penalty=2.0, no_repeat_ngram_size=3)
print('warmup ok:', repr(tokenizer.decode(generated[0], skip_special_tokens=True)))
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python - <<'PY'
import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration

MODEL_ID = 'Salesforce/codet5-base-multi-sum'

tokenizer = RobertaTokenizer.from_pretrained(MODEL_ID, use_fast=False)
model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
model.eval()

input_ids = tokenizer('def add(a, b):\n    return a + b', return_tensors='pt').input_ids
with torch.inference_mode():
    generated = model.generate(input_ids, max_length=32, num_beams=5)
print('offline ok:', repr(tokenizer.decode(generated[0], skip_special_tokens=True)))
PY
