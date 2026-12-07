"""Document Q&A using semantic similarity + DistilBERT extractive QA."""

from __future__ import annotations

import logging
import re
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

from sentence_quality import _has_verb, polish_sentence, repair_document_text
from text_processor import tokenize_sentences

logger = logging.getLogger(__name__)

_NEXT_LABEL = r"Submitted\s+To|Submitted\s+By|Subject|Semester|Table of Contents"
_FIELD_SENTENCE = {
    "Subject": "The subject of this document is {value}.",
    "Semester": "The semester given in the document is {value}.",
    "Submitted To": "This document was submitted to {value}.",
    "Submitted By": "This document was submitted by {value}.",
}
_QUESTION_STOP = frozenset({
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "would",
    "should", "a", "an", "the", "of", "to", "in", "on", "for", "and", "or",
    "with", "about", "from", "this", "that", "these", "those", "it", "its",
    "be", "been", "being", "please", "tell", "me", "explain", "describe",
    "give", "into", "over", "than", "then", "there", "their", "they", "them",
    "your", "you", "our", "any", "some", "such", "not", "no", "yes", "does",
})
_WEAK_TERMS = frozenset({
    "main", "used", "using", "use", "study", "research", "system", "document",
    "paper", "based", "also", "major", "work", "project", "proposed",
})
_NO_ANSWER = "The document does not answer that question."

_embedder = None
_qa_model = None
_qa_tokenizer = None
_embedder_attempted = False
_qa_attempted = False


def _get_embedder():
    global _embedder, _embedder_attempted
    if _embedder_attempted:
        return _embedder
    _embedder_attempted = True
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading sentence embedding model...")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model loaded.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SentenceTransformer unavailable (%s). Using TF-IDF fallback.", exc)
        _embedder = None
    return _embedder


def _get_qa_model():
    global _qa_model, _qa_tokenizer, _qa_attempted
    if _qa_attempted:
        return _qa_model, _qa_tokenizer
    _qa_attempted = True
    try:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        name = "distilbert-base-cased-distilled-squad"
        logger.info("Loading DistilBERT QA model...")
        _qa_tokenizer = AutoTokenizer.from_pretrained(name)
        _qa_model = AutoModelForQuestionAnswering.from_pretrained(name)
        _qa_model.eval()
        logger.info("QA model loaded.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("DistilBERT QA unavailable (%s). Using extractive fallback.", exc)
        _qa_model = None
        _qa_tokenizer = None
    return _qa_model, _qa_tokenizer


def _read_answer_span(question: str, context: str) -> tuple[str, float] | None:
    """Read an answer span directly. The high-level QA pipeline is not available."""
    model, tokenizer = _get_qa_model()
    if model is None or tokenizer is None or not context.strip():
        return None
    import torch

    encoded = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
    )
    with torch.inference_mode():
        outputs = model(**encoded)
    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]
    start_idx = int(torch.argmax(start_logits))
    end_idx = int(torch.argmax(end_logits))
    if start_idx <= 0 or end_idx < start_idx:
        return None
    answer = tokenizer.decode(
        encoded["input_ids"][0][start_idx : end_idx + 1],
        skip_special_tokens=True,
    ).strip()
    if not answer:
        return None
    start_prob = float(torch.softmax(start_logits, dim=-1)[start_idx])
    end_prob = float(torch.softmax(end_logits, dim=-1)[end_idx])
    return answer, start_prob * end_prob


def _repair_layout_text(text: str) -> str:
    text = re.sub(r"[.\u2024…]{3,}", " ", text or "")
    text = re.sub(r"\bAnalys is\b", "Analysis", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _field_answer(question: str, document: str) -> str | None:
    """Read a labeled cover field such as Subject: when the question asks for it."""
    question_l = question.lower()
    wanted: list[str] = []
    if "subject" in question_l:
        wanted.append("Subject")
    if "semester" in question_l:
        wanted.append("Semester")
    if any(word in question_l for word in ("submitted to", "professor", "supervisor")):
        wanted.append("Submitted To")
    if any(word in question_l for word in ("submitted by", "student name", "author name")):
        wanted.append("Submitted By")
    text = _repair_layout_text(document)
    for label in wanted:
        match = re.search(
            rf"{label}\s*:\s*(.+?)(?=\s+(?:{_NEXT_LABEL})\s*:|$)",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        value = re.sub(r"\s+", " ", match.group(1)).strip(" .,-")
        if value:
            return _FIELD_SENTENCE[label].format(value=value)
    return None


def _content_terms(question: str) -> list[str]:
    terms: list[str] = []
    for word in re.findall(r"[a-z0-9]+", question.lower()):
        if word in _QUESTION_STOP or len(word) < 3 or word in terms:
            continue
        terms.append(word)
    return terms


def _covers(term: str, word: str) -> bool:
    if term == word:
        return True
    if len(term) >= 4 and word.startswith(term) and 0 < len(word) - len(term) <= 6:
        return True
    if len(word) >= 4 and term.startswith(word) and 0 < len(term) - len(word) <= 6:
        return True

    def stem(token: str) -> str:
        base = token
        if len(base) > 5 and base.endswith("ing"):
            base = base[:-3]
        elif len(base) > 4 and base.endswith("ed"):
            base = base[:-2]
        elif len(base) > 4 and base.endswith("es"):
            base = base[:-2]
        elif len(base) > 4 and base.endswith("s") and not base.endswith("ss"):
            base = base[:-1]
        if len(base) > 4 and base.endswith("e"):
            base = base[:-1]
        return base

    left, right = stem(term), stem(word)
    return len(left) >= 4 and left == right


def _usable_sentence(sentence: str) -> bool:
    sentence = sentence.strip()
    words = re.findall(r"[A-Za-z]+", sentence)
    if len(words) < 6 or len(words) > 70:
        return False
    if not sentence[0].isupper() or sentence[-1] not in ".!?":
        return False
    first = re.sub(r"[^a-z]", "", words[0].lower())
    if first in {"and", "but", "or", "so", "because", "which", "that"}:
        return False
    letters = sum(ch.isalpha() for ch in sentence)
    if letters < int(len(sentence) * 0.55):
        return False
    try:
        from sentence_quality import _tagger_ready

        if _tagger_ready():
            import nltk

            tags = nltk.pos_tag(nltk.word_tokenize(sentence))
            finite = {"VB", "VBD", "VBN", "VBP", "VBZ", "MD"}
            return any(tag in finite for _, tag in tags)
    except Exception:  # noqa: BLE001
        pass
    return _has_verb(sentence)


def _candidate_sentences(document: str) -> list[str]:
    repaired = repair_document_text(document)
    raw: list[str] = []
    for para in re.split(r"\n{2,}", repaired):
        para = para.strip()
        if not para:
            continue
        raw.extend(tokenize_sentences(para) or [para])

    sentences: list[str] = []
    seen: set[str] = set()
    for sentence in raw:
        polished = polish_sentence(sentence)
        key = polished.lower()
        if key in seen or not _usable_sentence(polished):
            continue
        seen.add(key)
        sentences.append(polished)
    return sentences[:900]


def _intent_hit(question: str, words: list[str]) -> bool:
    q = f" {question.lower()} "
    groups: list[tuple[str, ...]] = []
    if any(word in q for word in (" objective ", " aim ", " purpose ", " goal ")):
        groups.append(("objective", "aim", "purpose", "goal"))
    if any(word in q for word in (" method ", " methodology ", " approach ", " algorithm ", " how ", " technique ", " model ")):
        groups.append(("method", "methodology", "approach", "algorithm", "classifier", "training", "trained", "model", "network"))
    if any(word in q for word in (" accuracy ", " result ", " finding ", " performance ", " score ", " percent ")):
        groups.append(("accuracy", "precision", "recall", "achieved", "finding", "findings", "percent", "result"))
    if any(word in q for word in (" conclude ", " conclusion ", " summarize ", " summary ")):
        groups.append(("conclude", "concludes", "conclusion", "therefore"))
    if q.strip().startswith("who ") or " who " in q:
        groups.append(("collected", "author", "submitted", "partner", "student", "professor"))
    return any(
        any(_covers(cue, word) for word in words)
        for group in groups
        for cue in group
    )


def _coverage(terms: list[str], words: list[str]) -> float:
    if not terms:
        return 0.0
    total = 0.0
    hit = 0.0
    for term in terms:
        weight = 0.35 if term in _WEAK_TERMS else 1.0
        total += weight
        if any(_covers(term, word) for word in words):
            hit += weight
    return hit / total if total else 0.0


def _rank_sentences(question: str, sentences: list[str]) -> list[tuple[float, str]]:
    terms = _content_terms(question)
    strong = [term for term in terms if term not in _WEAK_TERMS]
    ranked: list[tuple[float, str]] = []

    if not strong:
        if sentences:
            return [(0.72, sentences[0])]
        return []

    tfidf_scores = {sentence: 0.0 for sentence in sentences}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        matrix = TfidfVectorizer(stop_words="english").fit_transform([question, *sentences])
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        tfidf_scores = {sentence: float(sims[i]) for i, sentence in enumerate(sentences)}
    except ValueError:
        pass

    for sentence in sentences:
        words = re.findall(r"[a-z0-9]+", sentence.lower())
        covered = _coverage(terms, words)
        if covered <= 0:
            continue
        score = covered
        if _intent_hit(question, words):
            score += 0.28
        score += 0.12 * tfidf_scores.get(sentence, 0.0)
        ranked.append((score, sentence))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked


def find_relevant_context(
    question: str, document: str, top_k: int = 3, neighbor_span: int = 1
) -> dict[str, Any]:
    del neighbor_span  # Answers stay on the matching sentence instead of nearby text.
    sentences = _candidate_sentences(document)
    ranked = _rank_sentences(question, sentences)
    kept = [(score, sentence) for score, sentence in ranked if score >= 0.45][:top_k]
    if not kept and ranked and _content_terms(question) == [t for t in _content_terms(question) if t in _WEAK_TERMS]:
        kept = ranked[:1]
    context = " ".join(sentence for _, sentence in kept)
    return {
        "context": context,
        "scores": [
            {"sentence": sentence, "similarity": round(min(score, 0.99), 4)}
            for score, sentence in kept
        ],
        "sentences": [sentence for _, sentence in kept],
    }


def _sentence_for_span(span: str, sentences: list[str]) -> str:
    needle = re.sub(r"\s+", " ", span or "").strip(" .").lower()
    if needle:
        for sentence in sentences:
            if needle in sentence.lower() and _usable_sentence(sentence):
                return sentence
    polished = polish_sentence(span)
    return polished if _usable_sentence(polished) else ""


def answer_question(question: str, document: str) -> dict:
    question = (question or "").strip()
    if not question:
        return {
            "answer": "",
            "confidence": 0.0,
            "context": "",
            "relevant_sentences": [],
            "method": "none",
            "found": False,
            "error": "Question cannot be empty.",
        }

    field = _field_answer(question, document)
    if field:
        return {
            "answer": field,
            "confidence": 0.92,
            "context": field,
            "relevant_sentences": [{"sentence": field, "similarity": 0.92}],
            "method": "document_field",
            "found": True,
        }

    relevant = find_relevant_context(question, document, top_k=3)
    support = relevant["scores"]
    if support:
        try:
            span = _read_answer_span(question, relevant["context"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("QA model failed: %s", exc)
            span = None
        if span is not None:
            raw_answer, model_score = span
            sentence = _sentence_for_span(
                raw_answer, [item["sentence"] for item in support]
            )
            if sentence and model_score >= 0.2:
                return {
                    "answer": sentence,
                    "confidence": round(min(0.99, max(model_score, support[0]["similarity"])), 4),
                    "context": sentence,
                    "relevant_sentences": support,
                    "method": "distilbert",
                    "found": True,
                }

        best = support[0]
        return {
            "answer": best["sentence"],
            "confidence": best["similarity"],
            "context": best["sentence"],
            "relevant_sentences": support,
            "method": "document_sentence",
            "found": True,
        }

    return {
        "answer": _NO_ANSWER,
        "confidence": 0.0,
        "context": "",
        "relevant_sentences": [],
        "method": "none",
        "found": False,
    }
