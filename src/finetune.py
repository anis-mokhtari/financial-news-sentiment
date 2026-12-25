"""Step 3. Fine-tune FinBERT with a plain PyTorch training loop.

Run:  python src/finetune.py --lr 2e-5 --seed 42
Output: models/finbert_lr<lr>_seed<seed>/, results/finbert_lr<lr>_seed<seed>.json
        and the test predictions of that run

Checkpoint: yiyanghkust/finbert-pretrain (10-K/10-Q filings, earnings calls, analyst reports).
We do NOT use ProsusAI/finbert: it was already fine-tuned on Financial PhraseBank,
so testing it on these sentences would be data leakage.
"""
import argparse
import json
import random
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup)

from data import LABELS, ROOT, load

CHECKPOINT = "yiyanghkust/finbert-pretrain"
REVISION = "59fcdbcd2b865533aa5af6363fe15861fad77ced"  # same weights in the safe "safetensors" format

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_length", type=int, default=128)
args = parser.parse_args()
run_name = f"finbert_lr{args.lr:g}_seed{args.seed}"

# Fix every source of randomness (classifier init, shuffling, dropout)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# ---------- 1. Data ----------
df = load()
label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for label, i in label2id.items()}
tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT, revision=REVISION)


def collate(batch):
    """Turn a list of (sentence, label) into tensors, padded to the longest sentence of the batch."""
    sentences, labels = zip(*batch)
    inputs = tokenizer(list(sentences), truncation=True, max_length=args.max_length,
                       padding=True, return_tensors="pt")
    inputs["labels"] = torch.tensor(labels)
    return inputs


def make_loader(split, shuffle):
    part = df[df["split"] == split]
    pairs = list(zip(part["sentence"], part["label"].map(label2id)))
    return DataLoader(pairs, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)


train_loader = make_loader("train", shuffle=True)
val_loader = make_loader("val", shuffle=False)
test_loader = make_loader("test", shuffle=False)

# ---------- 2. Model ----------
# FinBERT body (pre-trained) + a new linear layer with 3 outputs (random, to be learned)
model = BertForSequenceClassification.from_pretrained(
    CHECKPOINT, revision=REVISION, use_safetensors=True,
    num_labels=len(LABELS), label2id=label2id, id2label=id2label).to(device)

# ---------- 3. Optimizer and learning rate schedule ----------
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
total_steps = len(train_loader) * args.epochs
# The learning rate goes up during the first 10% of steps (warmup), then down to 0
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)


def mixed_precision():
    """bfloat16 makes the forward pass faster on recent CPUs and GPUs."""
    return nullcontext() if device == "mps" else torch.autocast(device, dtype=torch.bfloat16)


def predict(loader):
    """Return the true label ids and the predicted probabilities."""
    model.eval()                       # turns dropout off
    y_true, probs = [], []
    with torch.no_grad():              # no gradients needed: faster, less memory
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            y_true += batch.pop("labels").tolist()
            with mixed_precision():
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu())
    return np.array(y_true), torch.cat(probs).numpy()


def scores(y_true, probs):
    y_pred = probs.argmax(axis=1)
    return {"macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "accuracy": round(accuracy_score(y_true, y_pred), 4)}


# ---------- 4. Training loop ----------
model_dir = ROOT / "models" / run_name
history, best_f1, start = [], -1, time.time()

for epoch in range(1, args.epochs + 1):
    model.train()                      # turns dropout on
    losses = []
    for step, batch in enumerate(train_loader, 1):
        batch = {k: v.to(device) for k, v in batch.items()}
        with mixed_precision():
            loss = model(**batch).loss           # forward pass + cross-entropy
        loss.backward()                          # compute the gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge updates
        optimizer.step()                         # update the weights
        scheduler.step()                         # update the learning rate
        optimizer.zero_grad()                    # reset the gradients
        losses.append(loss.item())

    val = scores(*predict(val_loader))
    history.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), **val})
    print(run_name, history[-1], f"{(time.time() - start) / 60:.1f} min", flush=True)

    # Keep only the epoch with the best validation macro-F1
    if val["macro_f1"] > best_f1:
        best_f1, best_epoch = val["macro_f1"], epoch
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

# ---------- 5. Test the best epoch, once ----------
model = BertForSequenceClassification.from_pretrained(model_dir).to(device)
y_true, probs = predict(test_loader)
results = {
    "checkpoint": CHECKPOINT, "lr": args.lr, "seed": args.seed,
    "epochs": args.epochs, "batch_size": args.batch_size, "device": device,
    "best_epoch": best_epoch, "history": history,
    "val": history[best_epoch - 1] | {"epoch": best_epoch},
    "test": scores(y_true, probs),
    "minutes": round((time.time() - start) / 60, 1),
}
(ROOT / "results" / f"{run_name}.json").write_text(json.dumps(results, indent=2) + "\n")

test = df[df["split"] == "test"]
out = pd.DataFrame(probs.round(4), columns=[f"p_{label}" for label in LABELS])
out.insert(0, "row", test.index)
out.insert(1, "label", test["label"].values)
out.insert(2, "pred", [id2label[i] for i in probs.argmax(axis=1)])
out.to_csv(ROOT / "results" / f"{run_name}_test_predictions.csv", index=False)
print("TEST", results["test"])
