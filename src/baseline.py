"""Step 2. Baseline: TF-IDF features + logistic regression.

Run:  python src/baseline.py
Output: models/baseline.joblib, results/baseline.json, results/baseline_test_predictions.csv
"""
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from data import ROOT, SEED, load

df = load()
train, val, test = (df[df["split"] == name] for name in ["train", "val", "test"])

# The pipeline refits TF-IDF inside each cross-validation fold,
# so the vocabulary never comes from the fold used for scoring (no data leakage).
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=3000)),
])

grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],       # single words, or words + pairs of words
    "tfidf__min_df": [1, 2],                      # ignore words seen in fewer than min_df sentences
    "clf__C": [0.3, 1, 3, 10, 30],                # small C = strong regularisation
    "clf__class_weight": [None, "balanced"],      # "balanced" gives rare classes more weight
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
search.fit(train["sentence"], train["label"])
model = search.best_estimator_


def scores(y_true, y_pred):
    return {"macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "accuracy": round(accuracy_score(y_true, y_pred), 4)}


# Majority class: always answers "neutral". Any useful model must beat it.
majority = DummyClassifier(strategy="most_frequent").fit(train["sentence"], train["label"])
test_pred = model.predict(test["sentence"])

results = {
    "best_params": {k: str(v) for k, v in search.best_params_.items()},
    "cv_macro_f1": round(search.best_score_, 4),
    "val": scores(val["label"], model.predict(val["sentence"])),
    "test": scores(test["label"], test_pred),
    "majority_test": scores(test["label"], majority.predict(test["sentence"])),
    "vocabulary_size": len(model["tfidf"].vocabulary_),
}

# Words with the largest weight for each class: this is what the model really looks at
words = model["tfidf"].get_feature_names_out()
results["top_words"] = {
    label: [words[i] for i in model["clf"].coef_[k].argsort()[::-1][:12]]
    for k, label in enumerate(model["clf"].classes_)
}

for folder in ["models", "results"]:
    (ROOT / folder).mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "baseline.joblib")
pd.DataFrame({"row": test.index, "label": test["label"], "pred": test_pred}).to_csv(
    ROOT / "results" / "baseline_test_predictions.csv", index=False)
(ROOT / "results" / "baseline.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
