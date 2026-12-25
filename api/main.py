"""FastAPI service: send financial sentences, get their sentiment back.

Run:   uvicorn api.main:app --port 8000
Docs:  http://localhost:8000/docs  (test page created automatically by FastAPI)
"""
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints
from tokenizers import Tokenizer

LABELS = ["negative", "neutral", "positive"]
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "deploy"

# Loaded once, when the server starts, and reused for every request
tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
tokenizer.enable_truncation(max_length=128)
tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
session = ort.InferenceSession(str(MODEL_DIR / "onnx" / "model_quantized.onnx"), providers=["CPUExecutionProvider"])

app = FastAPI(title="Financial News Sentiment API")

Sentence = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Request(BaseModel):
    # FastAPI checks the input for us: 1 to 32 sentences, each 1 to 2,000 characters
    sentences: list[Sentence] = Field(min_length=1, max_length=32,
                                      examples=[["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn."]])


class Prediction(BaseModel):
    sentence: str
    label: str
    probabilities: dict[str, float]


@app.get("/health")
def health():
    """Used by Docker or a monitoring tool to check that the service is alive."""
    return {"status": "ok"}


@app.post("/predict")
def predict(request: Request) -> list[Prediction]:
    encoded = tokenizer.encode_batch(request.sentences)
    logits = session.run(None, {
        "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
    })[0]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))      # softmax: scores -> probabilities
    probs = exp / exp.sum(axis=1, keepdims=True)
    return [Prediction(sentence=s, label=LABELS[int(p.argmax())],
                       probabilities={k: round(float(v), 4) for k, v in zip(LABELS, p)})
            for s, p in zip(request.sentences, probs)]
