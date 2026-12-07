"""Sentence repair, completeness checks, and grammar polish for summaries."""

from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

from text_processor import ensure_nltk_data

_FRAGMENT_STARTS = {
    "and",
    "or",
    "but",
    "so",
    "because",
    "which",
    "that",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "while",
    "although",
    "though",
    "if",
    "as",
    "also",
    "then",
    "thus",
    "hence",
    "including",
    "such",
}

_INCOMPLETE_ENDINGS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "of",
    "to",
    "for",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
    "its",
    "their",
    "our",
}

_CUE_PHRASES = (
    "objective",
    "purpose",
    "proposed",
    "this paper",
    "this study",
    "this research",
    "methodology",
    "method",
    "approach",
    "results",
    "findings",
    "conclusion",
    "concludes",
    "therefore",
    "in this work",
    "we propose",
    "we present",
    "evaluation",
    "accuracy",
    "dataset",
)

_NOISE = re.compile(
    r"^(page\s+\d+|table of contents|contents|references|appendix|figure\s+\d+|table\s+\d+)[:.]?\s*$",
    re.I,
)


def ensure_tagger() -> None:
    ensure_nltk_data()
    for package in ("averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"):
        try:
            nltk.data.find(f"taggers/{package}")
            return
        except LookupError:
            try:
                nltk.download(package, quiet=True)
                return
            except Exception:  # noqa: BLE001
                continue


@lru_cache(maxsize=1)
def _tagger_ready() -> bool:
    try:
        ensure_tagger()
        nltk.pos_tag(["The", "system", "works"])
        return True
    except Exception:  # noqa: BLE001
        return False


def repair_document_text(text: str) -> str:
    """Rebuild wrapping and hyphenation so sentences can be tokenized cleanly."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Join mid-sentence line breaks (lowercase continuation).
    text = re.sub(r"([a-z,;:])\n([a-z])", r"\1 \2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    return text.strip()


def split_complete_sentences(text: str) -> list[str]:
    ensure_nltk_data()
    repaired = repair_document_text(text)
    raw: list[str] = []
    for para in re.split(r"\n{2,}", repaired):
        para = para.strip()
        if not para:
            continue
        raw.extend(sent_tokenize(para))

    merged: list[str] = []
    for sent in raw:
        sent = polish_sentence(sent, force_period=False)
        if not sent:
            continue
        if merged and not is_complete_sentence(merged[-1]) and (
            sent[:1].islower() or _starts_like_fragment(sent)
        ):
            merged[-1] = polish_sentence(f"{merged[-1].rstrip('. ')} {sent}")
        else:
            merged.append(sent)
    return [s for s in (polish_sentence(s) for s in merged) if is_complete_sentence(s)]


def _starts_like_fragment(sentence: str) -> bool:
    first = re.split(r"\s+", sentence.strip().lower(), maxsplit=1)[0]
    first = re.sub(r"[^a-z]", "", first)
    return first in _FRAGMENT_STARTS


def _has_verb(sentence: str) -> bool:
    tokens = word_tokenize(sentence)
    if not tokens:
        return False
    if _tagger_ready():
        tags = nltk.pos_tag(tokens)
        return any(tag.startswith("VB") for _, tag in tags)
    # Lightweight fallback if the tagger is unavailable.
    verbs = {
        "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
        "does", "do", "did", "can", "could", "will", "would", "should", "may",
        "uses", "used", "use", "propose", "proposed", "presents", "show", "shows",
        "include", "includes", "achieve", "achieved", "detect", "detected",
        "provide", "provides", "improve", "improved", "analyze", "analyzed",
        "train", "trained", "evaluate", "evaluated", "conclude", "concludes",
    }
    return any(tok.lower() in verbs for tok in tokens)


def is_complete_sentence(sentence: str) -> bool:
    sentence = sentence.strip()
    if len(sentence) < 20:
        return False
    words = re.findall(r"[A-Za-z]+", sentence)
    if len(words) < 8 or len(words) > 60:
        return False
    if _NOISE.match(sentence):
        return False
    if sentence[0] in "•-*#" or not sentence[0].isupper():
        return False
    if _starts_like_fragment(sentence):
        return False
    last = words[-1].lower()
    if last in _INCOMPLETE_ENDINGS:
        return False
    if sentence[-1] not in ".!?":
        return False
    letters = sum(ch.isalpha() for ch in sentence)
    if letters < int(len(sentence) * 0.5):
        return False
    return _has_verb(sentence)


def polish_sentence(sentence: str, force_period: bool = True) -> str:
    sentence = sentence.replace("\n", " ")
    sentence = re.sub(r"^#{1,6}\s+", "", sentence)
    sentence = re.sub(r"^[\s•\-–—*]+", "", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
    sentence = re.sub(r"([,;:])([^\s\d])", r"\1 \2", sentence)
    sentence = re.sub(r"(?<=\d),\s+(?=\d)", ",", sentence)
    sentence = sentence.replace(" ,", ",").replace(" .", ".")
    if not sentence:
        return ""
    if sentence[0].islower():
        sentence = sentence[0].upper() + sentence[1:]
    # Drop a leading coordinating conjunction after a split.
    sentence = re.sub(
        r"^(And|But|Or|So|Also)\s+",
        "",
        sentence,
        count=1,
    )
    if sentence and sentence[0].islower():
        sentence = sentence[0].upper() + sentence[1:]
    if force_period and sentence[-1] not in ".!?":
        sentence += "."
    return sentence


def cue_boost(sentence: str) -> float:
    lowered = sentence.lower()
    return 1.0 + 0.08 * sum(1 for cue in _CUE_PHRASES if cue in lowered)


def importance_rank(sentences: list[str]) -> list[tuple[int, float, str]]:
    """Unsupervised per-document ranking (TF-IDF trained on this file's sentences)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    if not sentences:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        matrix = vectorizer.fit_transform(sentences)
        scores = np.asarray(matrix.sum(axis=1)).ravel()
        if scores.max() > 0:
            scores = scores / scores.max()
    except ValueError:
        scores = [1.0] * len(sentences)

    ranked = []
    n = len(sentences)
    for idx, sentence in enumerate(sentences):
        words = len(re.findall(r"[A-Za-z]+", sentence))
        length_score = 1.0
        if words < 10:
            length_score = 0.6
        elif words > 42:
            length_score = 0.75
        position = 1.15 if idx < max(4, n // 8) else 1.0
        if idx > n * 0.85:
            position = 1.08  # conclusions often appear late
        complete = 1.12 if is_complete_sentence(sentence) else 0.7
        score = float(scores[idx]) * length_score * position * complete * cue_boost(sentence)
        ranked.append((idx, score, sentence))
    return ranked
