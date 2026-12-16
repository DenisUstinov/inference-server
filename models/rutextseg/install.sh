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
from razdel import sentenize
from cli import BertForTextSegmentation, MODEL_ID, MODEL_REVISION, sentence_embeddings

text = 'Москва — столица России. Она основана в 1147 году. Население превышает 12 миллионов.'
sentences = [s.text for s in sentenize(text)]
assert len(sentences) >= 2, sentences

embeds = sentence_embeddings(sentences, torch.device('cpu'))
model = BertForTextSegmentation.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model.eval()
with torch.no_grad():
    logits = model(inputs_embeds=embeds).logits
labels = logits.argmax(axis=2).tolist()[0]
assert len(labels) == len(sentences), (labels, sentences)
print('warmup ok: sentences', len(sentences), 'labels', labels)
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python - <<'PY'
import torch
from razdel import sentenize
from cli import BertForTextSegmentation, MODEL_ID, MODEL_REVISION, sentence_embeddings

text = 'Норильск — город в Красноярском крае. Он расположен за Полярным кругом.'
sentences = [s.text for s in sentenize(text)]
embeds = sentence_embeddings(sentences, torch.device('cpu'))
model = BertForTextSegmentation.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model.eval()
with torch.no_grad():
    logits = model(inputs_embeds=embeds).logits
print('offline ok: sentences', len(sentences), 'labels', logits.argmax(axis=2).tolist()[0])
PY
