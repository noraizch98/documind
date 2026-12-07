"""Document Q&A using semantic similarity + DistilBERT extractive QA."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from text_processor import tokenize_sentences

logger = logging.getLogger(__name__)

_NEXT_LABEL = r"Submitted\s+To|Submitted\s+By|Subject|Semester|Table of Contents"
_MAX_ANSWER_WORDS = 32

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


def _tfidf_rank_sentences(question: str, sentences: list[str], top_k: int = 3) -> list[tuple[str, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [question] + sentences
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        return [(s, 0.0) for s in sentences[:top_k]]

    ranked_idx = np.argsort(sims)[::-1][:top_k]
    return [(sentences[i], float(sims[i])) for i in ranked_idx]


def _repair_layout_text(text: str) -> str:
    text = re.sub(r"[.\u2024…]{3,}", " ", text or "")
    text = re.sub(r"\bAnalys is\b", "Analysis", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _split_passages(text: str) -> list[str]:
    text = _repair_layout_text(text)
    pieces = re.split(rf"(?=(?:{_NEXT_LABEL})\s*:)", text)
    passages: list[str] = []
    for piece in pieces:
        parts = tokenize_sentences(piece) or [piece]
        for sentence in parts:
            sentence = sentence.strip(" -")
            if len(sentence.split()) >= 3:
                passages.append(sentence)
    return passages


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
            return value
    return None


def find_relevant_context(
    question: str, document: str, top_k: int = 3, neighbor_span: int = 1
) -> dict[str, Any]:
    sentences = _split_passages(document)
    if not sentences:
        return {"context": document[:2000], "scores": [], "sentences": []}
    if len(sentences) > 900:
        sentences = sentences[:900]

    embedder = _get_embedder()
    if embedder is not None:
        try:
            q_emb = embedder.encode([question])
            s_emb = embedder.encode(sentences)
            sims = cosine_similarity(q_emb, s_emb).flatten()
            ranked_idx = np.argsort(sims)[::-1][:top_k]
            scored = [(sentences[i], float(sims[i])) for i in ranked_idx]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding similarity failed: %s", exc)
            scored = _tfidf_rank_sentences(question, sentences, top_k=top_k)
            ranked_idx = [sentences.index(s) for s, _ in scored if s in sentences]
    else:
        scored = _tfidf_rank_sentences(question, sentences, top_k=top_k)
        ranked_idx = []
        for s, _ in scored:
            try:
                ranked_idx.append(sentences.index(s))
            except ValueError:
                continue

    # Expand with neighboring sentences for richer context
    context_indices: set[int] = set()
    for i in ranked_idx:
        start = max(0, int(i) - neighbor_span)
        end = min(len(sentences), int(i) + neighbor_span + 1)
        for j in range(start, end):
            context_indices.add(j)

    ordered = sorted(context_indices) if context_indices else list(range(min(top_k, len(sentences))))
    context = " ".join(sentences[i] for i in ordered)

    return {
        "context": context,
        "scores": [{"sentence": s, "similarity": round(score, 4)} for s, score in scored],
        "sentences": [s for s, _ in scored],
    }


def _complete_answer_sentence(answer: str, scored_sentences: list[dict], context: str) -> str:
    answer = re.sub(r"\s+", " ", (answer or "")).strip(" .")
    if not answer:
        return ""
    lowered = answer.lower()
    for item in scored_sentences or []:
        sentence = re.sub(r"\s+", " ", item.get("sentence") or "").strip()
        if (
            lowered in sentence.lower()
            and 4 <= len(sentence.split()) <= _MAX_ANSWER_WORDS
        ):
            if sentence[-1] not in ".!?":
                sentence += "."
            if sentence[0].islower():
                sentence = sentence[0].upper() + sentence[1:]
            return sentence
    for sentence in tokenize_sentences(context or ""):
        sentence = re.sub(r"\s+", " ", sentence).strip()
        if (
            lowered in sentence.lower()
            and 4 <= len(sentence.split()) <= _MAX_ANSWER_WORDS
        ):
            if sentence[-1] not in ".!?":
                sentence += "."
            if sentence and sentence[0].islower():
                sentence = sentence[0].upper() + sentence[1:]
            return sentence
    if answer[0].islower():
        return f"According to the document, {answer}."
    if answer[-1] not in ".!?":
        return f"{answer}."
    return answer


def _clip_answer(text: str) -> str:
    words = re.sub(r"\s+", " ", text or "").strip().split()
    if len(words) <= _MAX_ANSWER_WORDS:
        return " ".join(words)
    return " ".join(words[:_MAX_ANSWER_WORDS]).rstrip(".,;:") + "."


def _fallback_answer(question: str, context: str, scored_sentences: list[dict]) -> dict:
    field = _field_answer(question, context)
    if field:
        return {
            "answer": field,
            "confidence": 0.9,
            "method": "document_field",
        }
    if scored_sentences:
        best = _clip_answer(
            _complete_answer_sentence(
                scored_sentences[0]["sentence"], scored_sentences, context
            )
        )
        confidence = scored_sentences[0]["similarity"]
    else:
        best = _clip_answer(context[:300])
        confidence = 0.0
    return {
        "answer": best,
        "confidence": round(float(confidence), 4),
        "method": "semantic_extractive",
    }


def answer_question(question: str, document: str) -> dict:
    question = (question or "").strip()
    if not question:
        return {
            "answer": "",
            "confidence": 0.0,
            "context": "",
            "relevant_sentences": [],
            "method": "none",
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
        }

    relevant = find_relevant_context(question, document, top_k=4, neighbor_span=1)
    context = relevant["context"] or document[:2000]

    try:
        span = _read_answer_span(question, context)
    except Exception as exc:  # noqa: BLE001
        logger.warning("QA model failed: %s", exc)
        span = None

    if span is not None:
        raw_answer, score = span
        answer_text = _clip_answer(
            _complete_answer_sentence(raw_answer, relevant["scores"], context)
        )
        if answer_text and score >= 0.08:
            return {
                "answer": answer_text,
                "confidence": round(score, 4),
                "context": context,
                "relevant_sentences": relevant["scores"],
                "method": "distilbert",
            }

    fallback = _fallback_answer(question, context, relevant["scores"])
    return {
        "answer": fallback["answer"],
        "confidence": fallback["confidence"],
        "context": context,
        "relevant_sentences": relevant["scores"],
        "method": fallback["method"],
    }
