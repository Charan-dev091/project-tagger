"""Load, validate and clean the data."""
import re

import pandas as pd

from tagger.config import TAGS


def validate(df: pd.DataFrame) -> None:
    """Stop early, with a clear message, if the data is broken."""
    missing = {"title", "description", "tag"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[["title", "description", "tag"]].isna().any().any():
        raise ValueError("Empty title, description or tag")
    if df.duplicated(["title", "description"]).any():
        raise ValueError("Duplicate projects")
    unknown = set(df["tag"]) - set(TAGS)
    if unknown:
        raise ValueError(f"Unknown tags: {sorted(unknown)}")


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text.lower())
    text = re.sub(r"[^a-z0-9+#]+", " ", text)
    return text.strip()


def combine(title: str, description: str) -> str:
    return clean_text(f"{title} {description}")


def load(path):
    df = pd.read_csv(path)
    validate(df)
    texts = [combine(t, d) for t, d in zip(df["title"], df["description"])]
    return texts, df["tag"].tolist()
