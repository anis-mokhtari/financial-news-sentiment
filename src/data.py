"""Step 1. Download Financial PhraseBank, clean it, split it into train / validation / test.

Run:  python src/data.py
Output: data/phrasebank.csv with columns sentence, label, agreement, split
"""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "phrasebank.csv"
URL = ("https://huggingface.co/datasets/takala/financial_phrasebank/"
       "resolve/main/data/FinancialPhraseBank-v1.0.zip")

# The order gives the class ids: negative = 0, neutral = 1, positive = 2
LABELS = ["negative", "neutral", "positive"]
SEED = 42


def parse(raw_bytes):
    """Each line of the file looks like:  sentence@label"""
    rows = []
    for line in raw_bytes.decode("latin-1").splitlines():
        if line.strip():
            sentence, label = line.rsplit("@", 1)
            rows.append((sentence.strip(), label.strip()))
    return pd.DataFrame(rows, columns=["sentence", "label"])


def normalise(sentence):
    """Lowercase and single spaces, so that two copies of a sentence compare as equal."""
    return re.sub(r"\s+", " ", sentence.lower()).strip()


def mask_numbers(sentence):
    """Replace every number by '#'. Sentences that differ only by numbers become equal."""
    return re.sub(r"\d[\d.,]*", "#", normalise(sentence))


def clean(df):
    """Drop sentences that have two different labels, then drop exact duplicates."""
    key = df["sentence"].map(normalise)
    labels_per_sentence = df.groupby(key)["label"].transform("nunique")
    df = df[labels_per_sentence == 1]
    return df[~df["sentence"].map(normalise).duplicated()].reset_index(drop=True)


def split(df):
    """80 / 10 / 10 split.

    Stratified: each part keeps the same class proportions.
    Grouped: sentences that differ only by their numbers stay in the same part,
    so the test set never contains a near copy of a training sentence.
    """
    groups = df["sentence"].map(mask_numbers)
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    df = df.copy()
    df["split"] = "train"
    for i, (_, idx) in enumerate(folds.split(df, df["label"], groups)):
        if i == 0:
            df.loc[idx, "split"] = "test"
        elif i == 1:
            df.loc[idx, "split"] = "val"
    return df


def build():
    print("Downloading Financial PhraseBank...")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    def read(name):
        return parse(archive.read(f"FinancialPhraseBank-v1.0/Sentences_{name}.txt"))

    raw = read("50Agree")
    df = clean(raw)

    # Agreement level: how many annotators agreed on the label (used in the error analysis)
    df["agreement"] = "50-66%"
    for name, level in [("66Agree", "66-75%"), ("75Agree", "75-99%"), ("AllAgree", "100%")]:
        subset = set(read(name)["sentence"].map(normalise))
        df.loc[df["sentence"].map(normalise).isin(subset), "agreement"] = level

    df = split(df)
    CSV_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"{len(raw)} raw sentences, {len(df)} after cleaning")
    return df


def load():
    return pd.read_csv(CSV_PATH) if CSV_PATH.exists() else build()


if __name__ == "__main__":
    df = build()
    print(pd.crosstab(df["split"], df["label"], margins=True))
    print(pd.crosstab(df["split"], df["label"], normalize="index").round(3))
