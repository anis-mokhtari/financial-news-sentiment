"""Step 4. Compare the baseline and FinBERT on the same test set, and analyse the errors.

Run after baseline.py and finetune.py:  python src/evaluate.py
Output: results/comparison.json, results/error_examples.csv, figures/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from data import LABELS, ROOT, SEED, load

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

df = load()
test = df[df["split"] == "test"]
y = test["label"].to_numpy()


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)


# ---------- 1. Load the predictions ----------
base = pd.read_csv(RESULTS / "baseline_test_predictions.csv").set_index("row").loc[test.index, "pred"].to_numpy()

runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("finbert_lr*_seed*.json"))]
best_lr = max((r for r in runs if r["seed"] == SEED), key=lambda r: r["val"]["macro_f1"])["lr"]
runs = [r for r in runs if r["lr"] == best_lr]           # the 3 seeds with the chosen learning rate
preds = {}
for r in runs:
    path = RESULTS / f"finbert_lr{r['lr']:g}_seed{r['seed']}_test_predictions.csv"
    preds[r["seed"]] = pd.read_csv(path).set_index("row").loc[test.index]

# The model we deploy is chosen on VALIDATION, never on test
deployed = max(runs, key=lambda r: r["val"]["macro_f1"])
bert = preds[deployed["seed"]]["pred"].to_numpy()

# ---------- 2. Scores ----------
seed_f1 = [macro_f1(y, p["pred"]) for p in preds.values()]
seed_acc = [(y == p["pred"]).mean() for p in preds.values()]


def summary(pred):
    per_class = f1_score(y, pred, average=None, labels=LABELS)
    return {"macro_f1": round(macro_f1(y, pred), 4), "accuracy": round(float((y == pred).mean()), 4),
            "f1_per_class": {k: round(float(v), 4) for k, v in zip(LABELS, per_class)},
            "errors": int((y != pred).sum())}


# Paired bootstrap: redraw the test set 5,000 times and look at the gap each time.
# If the 95% interval stays above 0, the gain is not just luck of the test sentences.
rng = np.random.default_rng(SEED)
gaps = []
for _ in range(5000):
    i = rng.integers(0, len(y), len(y))
    gaps.append(macro_f1(y[i], bert[i]) - macro_f1(y[i], base[i]))

comparison = {
    "test_sentences": len(y),
    "majority": summary(np.full(len(y), "neutral")),
    "baseline": summary(base),
    "finbert_deployed": {"seed": deployed["seed"], "lr": best_lr, **summary(bert)},
    "finbert_3_seeds": {"macro_f1_mean": round(float(np.mean(seed_f1)), 4),
                        "macro_f1_std": round(float(np.std(seed_f1, ddof=1)), 4),
                        "accuracy_mean": round(float(np.mean(seed_acc)), 4),
                        "each_seed": {s: round(f, 4) for s, f in zip(preds, seed_f1)}},
    "gap_95_interval": [round(float(q), 4) for q in np.percentile(gaps, [2.5, 97.5])],
}

# ---------- 3. Error analysis ----------
b_ok, f_ok = base == y, bert == y
comparison["overlap"] = {
    "both_right": int((b_ok & f_ok).sum()), "only_finbert_right": int((~b_ok & f_ok).sum()),
    "only_baseline_right": int((b_ok & ~f_ok).sum()), "both_wrong": int((~b_ok & ~f_ok).sum())}

# Is a sentence harder for the models when the human annotators disagreed?
comparison["accuracy_by_agreement"] = {}
for level in ["50-66%", "66-75%", "75-99%", "100%"]:
    m = (test["agreement"] == level).to_numpy()
    comparison["accuracy_by_agreement"][level] = {
        "n": int(m.sum()), "baseline": round(float(b_ok[m].mean()), 4), "finbert": round(float(f_ok[m].mean()), 4)}

# Which kind of confusion is it? positive <-> negative is the worst one for a user.
polar = lambda p: int((((y == "positive") & (p == "negative")) | ((y == "negative") & (p == "positive"))).sum())
comparison["positive_negative_flips"] = {"baseline": polar(base), "finbert": polar(bert)}

# Sentences where the words and the meaning can disagree ("loss narrowed", "costs fell"...)
tricky = test["sentence"].str.contains(r"\b(?:loss|losses|cost|costs|expenses|debt)\b", case=False).to_numpy()
comparison["sentences_about_losses_costs_debt"] = {
    "n": int(tricky.sum()), "baseline_accuracy": round(float(b_ok[tricky].mean()), 4),
    "finbert_accuracy": round(float(f_ok[tricky].mean()), 4)}

(RESULTS / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
print(json.dumps(comparison, indent=2))

probs = preds[deployed["seed"]][[f"p_{k}" for k in LABELS]].max(axis=1).to_numpy()
errors = pd.DataFrame({"sentence": test["sentence"], "label": y, "baseline": base, "finbert": bert,
                       "finbert_confidence": probs, "agreement": test["agreement"]})
errors[(~b_ok) | (~f_ok)].to_csv(RESULTS / "error_examples.csv", index_label="row")

# ---------- 4. Figures ----------
INK, MUTED, GRID, ORANGE, BLUE = "#191919", "#666666", "#e7e7e7", "#f47230", "#257de0"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: F1 per class
names = LABELS + ["macro-F1"]
b_vals = [comparison["baseline"]["f1_per_class"][k] for k in LABELS] + [comparison["baseline"]["macro_f1"]]
f_vals = [comparison["finbert_deployed"]["f1_per_class"][k] for k in LABELS] + [comparison["finbert_deployed"]["macro_f1"]]
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(len(names))
for shift, vals, color, name in [(-0.18, b_vals, ORANGE, "TF-IDF + logistic regression"), (0.18, f_vals, BLUE, "Fine-tuned FinBERT")]:
    ax.bar(x + shift, vals, 0.33, color=color, label=name)
    for xi, v in zip(x + shift, vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, names)
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1-score on the test set")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
fig.savefig(FIGURES / "f1_per_class.png", dpi=160, bbox_inches="tight")

# Figure 2: confusion matrices (each row sums to 100%)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, pred, name in [(axes[0], base, "TF-IDF + logistic regression"), (axes[1], bert, "Fine-tuned FinBERT")]:
    counts = confusion_matrix(y, pred, labels=LABELS)
    share = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{counts[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_title(name, fontsize=11)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("True label")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrices.png", dpi=160, bbox_inches="tight")
