"""Document statistics, word frequency, and TF-IDF keyword extraction."""

from __future__ import annotations

import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from text_processor import preprocess_pipeline, tokenize_sentences

MAX_SENTENCES_FOR_TFIDF = 900


def analyze_document(text: str, top_n: int = 10) -> dict:
    processed = preprocess_pipeline(text)
    filtered = [w.lower() for w in processed["filtered_words"] if w.isalpha() and len(w) > 2]
    sentences = processed["sentences"]
    words_alpha = [w for w in processed["words"] if w.isalpha()]

    freq = Counter(filtered)
    most_common = [{"word": w, "count": c} for w, c in freq.most_common(top_n)]
    keywords = extract_keywords_tfidf(text, top_n=top_n)

    unique_words = len(set(filtered))
    avg_sentence_length = (
        round(len(words_alpha) / len(sentences), 2) if sentences else 0.0
    )
    paragraphs = [p for p in text.split("\n") if p.strip()]
    preview_source = re.sub(r"\s+", " ", text).strip()

    return {
        "statistics": {
            "total_words": len(words_alpha),
            "total_sentences": len(sentences),
            "characters": len(text),
            "unique_words": unique_words,
            "paragraphs": len(paragraphs),
            "average_sentence_length": avg_sentence_length,
        },
        "most_frequent_words": most_common,
        "keywords": keywords,
        "preview": preview_source[:500] + ("..." if len(preview_source) > 500 else ""),
    }


def extract_keywords_tfidf(text: str, top_n: int = 10) -> list[str]:
    sentences = tokenize_sentences(text)
    if not sentences:
        return []

    docs = sentences[:MAX_SENTENCES_FOR_TFIDF]
    if len(docs) < 2:
        docs = [text]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=4000,
            min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
        )
        matrix = vectorizer.fit_transform(docs)
        scores = matrix.sum(axis=0).A1
        terms = vectorizer.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
        return _dedupe_keywords([term for term, _ in ranked], top_n=top_n)
    except ValueError:
        processed = preprocess_pipeline(text)
        freq = Counter(
            w.lower()
            for w in processed["filtered_words"]
            if w.isalpha() and len(w) > 2
        )
        return [w.title() for w, _ in freq.most_common(top_n)]


def _dedupe_keywords(terms: list[str], top_n: int) -> list[str]:
    chosen: list[str] = []
    chosen_lower: list[str] = []
    for term in terms:
        normalized = re.sub(r"\s+", " ", term.strip().lower())
        if len(normalized) < 3:
            continue
        if any(normalized == existing or normalized in existing.split() for existing in chosen_lower):
            # Skip a unigram already covered by a selected phrase.
            continue
        # Drop a weaker phrase if a longer phrase already contains it later; keep mixed ngrams.
        if any(existing in normalized and " " in normalized for existing in chosen_lower):
            continue
        display = " ".join(part.capitalize() for part in normalized.split())
        chosen.append(display)
        chosen_lower.append(normalized)
        if len(chosen) >= top_n:
            break
    return chosen
