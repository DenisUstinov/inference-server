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
from transformers import GPT2Tokenizer, T5ForConditionalGeneration

MODEL_ID = 'RussianNLP/FRED-T5-Summarizer'

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_ID, eos_token='</s>')
model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
model.eval()

input_text = (
    '<LM> Сократи текст.\n'
    'В деревне, затерянной среди зелёных холмов, жил старик по имени Иван. '
    'Его жизнь протекала медленно и размеренно. Каждое утро Иван выходил на поля, '
    'чтобы заботиться о своём скромном участке земли. Он выращивал картофель и морковь, '
    'которые были его главным источником пищи.'
)
input_ids = torch.tensor([tokenizer.encode(input_text)])
with torch.inference_mode():
    outputs = model.generate(input_ids, eos_token_id=tokenizer.eos_token_id,
                             num_beams=5, min_new_tokens=8, max_new_tokens=24,
                             do_sample=False, no_repeat_ngram_size=4)
summary = tokenizer.decode(outputs[0][1:], skip_special_tokens=True)
assert summary.strip(), 'empty summary'
print('warmup ok:', repr(summary[:120]))
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python - <<'PY'
import torch
from transformers import GPT2Tokenizer, T5ForConditionalGeneration

MODEL_ID = 'RussianNLP/FRED-T5-Summarizer'

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_ID, eos_token='</s>')
model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
model.eval()

input_ids = torch.tensor([tokenizer.encode('<LM> Сократи текст.\nИван жил в деревне и выращивал овощи.')])
with torch.inference_mode():
    outputs = model.generate(input_ids, eos_token_id=tokenizer.eos_token_id,
                             num_beams=1, min_new_tokens=0, max_new_tokens=8,
                             do_sample=False)
print('offline ok:', repr(tokenizer.decode(outputs[0][1:], skip_special_tokens=True)))
PY
