import argparse
import json
import os
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(MODEL_DIR / 'weights'))

import torch
import torch.nn as nn
from razdel import sentenize
from transformers import AutoModel, AutoTokenizer, BertForTokenClassification

MODEL_ID = 'mlenjoyneer/RuTextSegModel'
MODEL_REVISION = '84c199388e02d46f101a9d564e54e650f3b4e094'
EMB_MODEL_ID = 'ai-forever/sbert_large_nlu_ru'
EMB_MODEL_REVISION = '89deeaa197d9d146e5763ac1f5fe32bf66817126'


class BertForTextSegmentationEmbeddings(nn.Module):
    def __init__(self, config, embeddings_dim=768):
        super().__init__()
        self.config = config
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, inputs_embeds, position_ids=None, input_ids=None,
                token_type_ids=None, past_key_values_length=None,
                cache_length: int = 0):
        input_shape = inputs_embeds.size()[:-1]
        seq_length = input_shape[1]
        device = inputs_embeds.device
        assert seq_length <= self.config.max_position_embeddings
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(input_shape)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = inputs_embeds + position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class BertForTextSegmentation(BertForTokenClassification):
    def __init__(self, config):
        super().__init__(config)
        self.bert.base_model.embeddings = BertForTextSegmentationEmbeddings(config)
        self.post_init()


def max_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    token_embeddings[input_mask_expanded == 0] = -1e9
    return torch.max(token_embeddings, 1)[0]


def sentence_embeddings(sentences, device):
    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL_ID, revision=EMB_MODEL_REVISION)
    model = AutoModel.from_pretrained(EMB_MODEL_ID, revision=EMB_MODEL_REVISION).to(device)
    model.eval()
    encoded = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        output = model(**encoded.to(device))
    return max_pooling(output, encoded['attention_mask'].to(device)).unsqueeze(0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--threshold', type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    text = args.input.read_text(encoding='utf-8')

    sentences = [s.text for s in sentenize(text)]
    device = torch.device(args.device)
    embeds = sentence_embeddings(sentences, device)

    model = BertForTextSegmentation.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(inputs_embeds=embeds).logits.cpu()

    if args.threshold is not None:
        probs = torch.softmax(logits, dim=-1)
        labels = (probs[0, :, 1] >= args.threshold).long().tolist()
    else:
        labels = logits.argmax(axis=2).tolist()[0]

    result = {
        'sentences': sentences,
        'labels': labels,
        'total_seconds': round(time.monotonic() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
