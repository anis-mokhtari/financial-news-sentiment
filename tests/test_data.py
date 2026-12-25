"""Checks on the data step. Run:  pytest"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import clean, mask_numbers, normalise, parse, split


def test_parse_keeps_at_signs_inside_the_sentence():
    df = parse(b"Contact us at info@firm.com .@neutral\nProfit rose .@positive\n")
    assert df["label"].tolist() == ["neutral", "positive"]
    assert df["sentence"][0] == "Contact us at info@firm.com ."


def test_clean_removes_duplicates_and_conflicts():
    df = pd.DataFrame({"sentence": ["Profit rose", "profit  rose", "Sales fell", "sales fell"],
                       "label": ["positive", "positive", "negative", "neutral"]})
    assert clean(df)["sentence"].tolist() == ["Profit rose"]


def test_split_has_no_leakage():
    words = ["profit", "sales", "orders", "margin", "costs", "staff"]
    rows = [(f"{w} of unit {chr(97 + i)} reached {n} mn", label)
            for w in words for i in range(20) for n, label in [(i + 1, "neutral"), (i + 50, "neutral")]]
    df = split(pd.DataFrame(rows, columns=["sentence", "label"]))
    assert set(df["split"]) == {"train", "val", "test"}
    # Sentences that differ only by their numbers must be in the same part
    assert df.groupby(df["sentence"].map(mask_numbers))["split"].nunique().max() == 1
    assert not df["sentence"].map(normalise).duplicated().any()
