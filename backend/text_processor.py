"""NLP preprocessing: cleaning, tokenization, stop-word removal."""

from __future__ import annotations

import re
import string
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

_BUNDLED_NLTK = Path(__file__).resolve().parent.parent / "nltk_data"
if _BUNDLED_NLTK.is_dir():
    bundled = str(_BUNDLED_NLTK)
    if bundled not in nltk.data.path:
        nltk.data.path.insert(0, bundled)


def ensure_nltk_data() -> None:
    """Download only the tokenizer and stop-word list needed to open a document."""
    needed = (("tokenizers/punkt_tab", "punkt_tab"), ("corpora/stopwords", "stopwords"))
    for resource, package in needed:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def get_stop_words() -> set[str]:
    ensure_nltk_data()
    return set(stopwords.words("english"))


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def to_lowercase(text: str) -> str:
    return text.lower()


def remove_special_characters(text: str, keep_sentence_punct: bool = True) -> str:
    if keep_sentence_punct:
        allowed = string.ascii_letters + string.digits + " .,'!?"
        return "".join(ch if ch in allowed else " " for ch in text)
    return re.sub(r"[^a-zA-Z0-9\s]", " ", text)


def tokenize_words(text: str) -> list[str]:
    ensure_nltk_data()
    return word_tokenize(text)


def tokenize_sentences(text: str) -> list[str]:
    ensure_nltk_data()
    sentences = sent_tokenize(text)
    return [s.strip() for s in sentences if s.strip()]


def remove_stopwords(tokens: list[str]) -> list[str]:
    stops = get_stop_words()
    return [
        token
        for token in tokens
        if token.lower() not in stops and token not in string.punctuation
    ]


def preprocess_pipeline(raw_text: str) -> dict:
    """Full preprocessing pipeline used by analysis modules."""
    cleaned = clean_text(raw_text)
    lowered = to_lowercase(cleaned)
    sanitized = remove_special_characters(lowered)
    words = tokenize_words(sanitized)
    filtered = remove_stopwords(words)
    sentences = tokenize_sentences(cleaned)
    return {
        "raw": raw_text,
        "cleaned": cleaned,
        "words": words,
        "filtered_words": filtered,
        "sentences": sentences,
    }
