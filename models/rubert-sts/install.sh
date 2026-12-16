#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$MODEL_DIR"
export HF_HOME="$MODEL_DIR/weights"
export HF_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"
uv sync --locked
uv run --locked python - <<'PY'
import inspect
from sentence_transformers import SentenceTransformer

MODEL_ID = 'sergeyzh/rubert-tiny-sts-v2'
MODEL_REVISION = 'ca4178c12dd679831bc7b31c63408f1f9ade189b'

sig = inspect.signature(SentenceTransformer.encode)
for name in ('batch_size', 'prompt', 'prompt_name', 'truncate_dim',
             'normalize_embeddings', 'show_progress_bar'):
    assert name in sig.parameters, sig

model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device='cpu')
assert model.get_embedding_dimension() == 312, model.get_embedding_dimension()
emb = model.encode(['Первое предложение.', 'Второе предложение.'],
                   normalize_embeddings=True, show_progress_bar=False)
assert emb.shape == (2, 312), emb.shape
sim = float(emb[0] @ emb[1])
assert -1.0 <= sim <= 1.0, sim
print('warmup ok: emb', emb.shape, 'similarity', round(sim, 4))
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python - <<'PY'
from sentence_transformers import SentenceTransformer

MODEL_ID = 'sergeyzh/rubert-tiny-sts-v2'
MODEL_REVISION = 'ca4178c12dd679831bc7b31c63408f1f9ade189b'

model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device='cpu')
emb = model.encode(['Это счастливый человек', 'Это очень счастливый человек'],
                   normalize_embeddings=True, show_progress_bar=False)
print('offline ok: similarity', round(float(emb[0] @ emb[1]), 4))
PY
