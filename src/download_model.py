"""Download the already trained, quantized model, to use the API without training anything.

Run:  python src/download_model.py
"""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/anis-mokhtari/financial-news-sentiment/model-weights/"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"]
OUT = Path(__file__).resolve().parent.parent / "models" / "deploy"

for name in FILES:
    path = OUT / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", name)
        urllib.request.urlretrieve(BASE + name, path)
print("Model ready in", OUT)
