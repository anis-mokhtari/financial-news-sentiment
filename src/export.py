"""Step 5. Turn the PyTorch model into a small ONNX file for deployment.

ONNX is a standard file format: the model can then run without PyTorch,
in a light API or directly in a web browser. The big weight matrices go from
32 bits to 4 bits per number (quantization), the word embeddings to 8 bits.

Run:  python src/export.py
Output: models/deploy/ (ONNX model + tokenizer) and results/deployment.json
"""
import json
import shutil
import time

import joblib
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from sklearn.metrics import f1_score
from transformers import BertForSequenceClassification, BertTokenizerFast

from data import LABELS, ROOT, load

best = json.loads((ROOT / "results" / "comparison.json").read_text())["finbert_deployed"]
source = ROOT / "models" / f"finbert_lr{best['lr']:g}_seed{best['seed']}"
out = ROOT / "models" / "deploy"
shutil.rmtree(out, ignore_errors=True)
(out / "onnx").mkdir(parents=True)

model = BertForSequenceClassification.from_pretrained(source, attn_implementation="eager").eval()
tokenizer = BertTokenizerFast.from_pretrained(source)
model.config.save_pretrained(out)
tokenizer.save_pretrained(out)

# 1) PyTorch -> ONNX. Batch size and sentence length stay free ("dynamic axes").
example = tokenizer(["Net sales rose .", "The company lost its largest client in May ."],
                    padding=True, return_tensors="pt")
names = ["input_ids", "attention_mask", "token_type_ids"]
axes = {name: {0: "batch", 1: "length"} for name in names} | {"logits": {0: "batch"}}
full, tmp, small = (ROOT / "models" / f for f in ["full.onnx", "tmp.onnx", "deploy/onnx/model_quantized.onnx"])


class LogitsOnly(torch.nn.Module):
    """The Hugging Face model returns a dictionary; ONNX needs a plain tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


torch.onnx.export(LogitsOnly(model), tuple(example[n] for n in names), str(full), input_names=names,
                  output_names=["logits"], dynamic_axes=axes, opset_version=17, dynamo=False)

# 2) Quantization: 4 bits for the matrix products, 8 bits for the embedding table
quantizer = MatMulNBitsQuantizer(str(full), bits=4, block_size=32, is_symmetric=True, accuracy_level=4)
quantizer.process()
quantizer.model.save_model_to_file(str(tmp))
quantize_dynamic(str(tmp), str(small), op_types_to_quantize=["Gather"], weight_type=QuantType.QUInt8)

# 3) Check that the small model is still as good, on the test set
test = load().query("split == 'test'")


def evaluate(path):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    pred, times = [], []
    for sentence in test["sentence"]:
        start = time.perf_counter()
        x = tokenizer(sentence, truncation=True, max_length=128, return_tensors="np")
        logits = session.run(None, {n: x[n].astype(np.int64) for n in names})[0]
        times.append((time.perf_counter() - start) * 1000)
        pred.append(LABELS[int(logits.argmax())])
    return pred, {"size_mb": round(path.stat().st_size / 1e6, 1),
                  "macro_f1": round(f1_score(test["label"], pred, average="macro"), 4),
                  "median_ms_per_sentence": round(float(np.median(times)), 1)}


pred_full, report_full = evaluate(full)
pred_small, report_small = evaluate(small)
report = {"onnx_32_bits": report_full, "onnx_quantized": report_small,
          "same_prediction": round(float(np.mean(np.array(pred_full) == np.array(pred_small))), 4)}
(ROOT / "results" / "deployment.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
tmp.unlink()
full.unlink()

# 4) Export the baseline too (one line of numbers per word), so the web demo can compare both models
baseline = joblib.load(ROOT / "models" / "baseline.joblib")
tfidf, clf = baseline["tfidf"], baseline["clf"]
terms = {word: [round(float(tfidf.idf_[i]), 4)] + [round(float(c), 4) for c in clf.coef_[:, i]]
         for word, i in tfidf.vocabulary_.items()}
(out / "baseline.json").write_text(json.dumps(
    {"labels": list(clf.classes_), "intercept": [round(float(b), 4) for b in clf.intercept_], "terms": terms},
    separators=(",", ":")))
