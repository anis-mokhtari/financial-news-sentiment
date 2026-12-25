"""Checks on the API. They need the model: python src/download_model.py"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if not (ROOT / "models" / "deploy" / "onnx" / "model_quantized.onnx").exists():
    pytest.skip("model not downloaded", allow_module_level=True)

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_obvious_sentences():
    sentences = ["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn .",
                 "Net sales fell sharply and the company will cut 200 jobs .",
                 "The annual general meeting will be held on 5 March ."]
    answer = client.post("/predict", json={"sentences": sentences}).json()
    assert [a["label"] for a in answer] == ["positive", "negative", "neutral"]
    assert all(abs(sum(a["probabilities"].values()) - 1) < 0.001 for a in answer)


@pytest.mark.parametrize("bad", [{"sentences": []}, {"sentences": ["  "]}, {"sentences": ["a"] * 33}, {}])
def test_bad_requests_are_refused(bad):
    assert client.post("/predict", json=bad).status_code == 422
