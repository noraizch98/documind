"""Extractive and abstractive document summarization with fluent complete sentences."""

from __future__ import annotations

import logging

from sentence_quality import (
    importance_rank,
    is_complete_sentence,
    polish_sentence,
    repair_document_text,
    split_complete_sentences,
)
from text_processor import tokenize_sentences

logger = logging.getLogger(__name__)

_BASE_MODEL = "facebook/bart-large-cnn"
_summarizer = None
_model_load_attempted = False


def _get_bart_pipeline():
    """Lazy-load the published BART checkpoint. The short local fine-tune was less accurate."""
    global _summarizer, _model_load_attempted
    if _model_load_attempted:
        return _summarizer
    _model_load_attempted = True
    model_name = _BASE_MODEL
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading summarizer (%s)...", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.eval()
        _summarizer = (model, tokenizer, model_name)
        logger.info("Summarizer loaded successfully.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("BART unavailable (%s). Using extractive summarization.", exc)
        _summarizer = None
    return _summarizer


def chunk_text(text: str, max_words: int = 480) -> list[str]:
    sentences = tokenize_sentences(repair_document_text(text))
    if not sentences:
        return [text] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    word_count = 0

    for sentence in sentences:
        words = len(sentence.split())
        if current and word_count + words > max_words:
            chunks.append(" ".join(current))
            current = [sentence]
            word_count = words
        else:
            current.append(sentence)
            word_count += words

    if current:
        chunks.append(" ".join(current))
    return chunks


def _dedupe_points(points: list[str], limit: int) -> list[str]:
    unique: list[str] = []
    keys: list[set[str]] = []
    for point in points:
        polished = polish_sentence(point)
        if not is_complete_sentence(polished):
            continue
        key = set(w for w in polished.lower().split() if w.isalpha() and len(w) > 3)
        if any(len(key & prev) / max(1, len(key | prev)) > 0.52 for prev in keys):
            continue
        unique.append(polished)
        keys.append(key)
        if len(unique) >= limit:
            break
    return unique


def extractive_summary_points(text: str, num_sentences: int = 6) -> list[str]:
    """Rank complete sentences from this document (TF-IDF fitted on the file)."""
    candidates = split_complete_sentences(text)
    if not candidates:
        from text_processor import tokenize_sentences

        loose = [polish_sentence(s) for s in tokenize_sentences(repair_document_text(text))]
        candidates = [s for s in loose if len(s.split()) >= 8]
    if not candidates:
        return []
    if len(candidates) <= num_sentences:
        return _dedupe_points(candidates, num_sentences)

    ranked = sorted(importance_rank(candidates), key=lambda item: item[1], reverse=True)
    selected: list[tuple[int, str]] = []
    keys: list[set[str]] = []
    for idx, _score, sentence in ranked:
        key = set(w for w in sentence.lower().split() if w.isalpha() and len(w) > 3)
        if any(len(key & prev) / max(1, len(key | prev)) > 0.52 for prev in keys):
            continue
        selected.append((idx, sentence))
        keys.append(key)
        if len(selected) >= num_sentences:
            break
    selected.sort(key=lambda item: item[0])
    return [polish_sentence(s) for _, s in selected]


def _bart_summarize_text(pipe, text: str, max_length: int, min_length: int) -> str | None:
    word_count = len(text.split())
    if word_count < 25:
        return None
    model, tokenizer, _model_name = pipe
    try:
        import torch

        encoded = tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt",
        )
        torch.set_num_threads(4)
        shortest = min(16, max(8, min(min_length, max_length // 3)))
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_length,
                min_new_tokens=shortest,
                do_sample=False,
                num_beams=1,
                no_repeat_ngram_size=3,
            )
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("BART generation failed: %s", exc)
        return None


def abstractive_summary(text: str, max_length: int = 180, min_length: int = 50) -> str | None:
    pipe = _get_bart_pipeline()
    if pipe is None:
        return None

    # First distill the document to the most informative complete sentences,
    # then rewrite that core with BART so output is fluent English.
    core_points = extractive_summary_points(text, num_sentences=6)
    core = " ".join(core_points) if core_points else repair_document_text(text)
    rewritten = _bart_summarize_text(pipe, core, max_length=max_length, min_length=min_length)
    if rewritten:
        return rewritten

    chunks = chunk_text(text, max_words=280)
    partials: list[str] = []
    for chunk in chunks[:2]:
        piece = _bart_summarize_text(pipe, chunk, max_length=max_length, min_length=min(20, min_length))
        if piece:
            partials.append(piece)
    if not partials:
        return None
    combined = " ".join(partials)
    if len(partials) > 1:
        second = _bart_summarize_text(pipe, combined, max_length=max_length, min_length=min_length)
        return second or combined
    return combined


def polish_points_with_bart(points: list[str], max_length: int, min_length: int) -> list[str]:
    pipe = _get_bart_pipeline()
    if pipe is None or not points:
        return points
    rewritten = _bart_summarize_text(
        pipe,
        " ".join(points),
        max_length=max_length,
        min_length=min_length,
    )
    if not rewritten:
        return points
    fluent = split_complete_sentences(rewritten)
    return fluent or points


def summarize(
    text: str,
    method: str = "auto",
    num_sentences: int = 5,
    summary_length: str = "medium",
) -> dict:
    """
    Analyze the document and return complete, grammatical summary sentences.

    method: 'extractive' | 'abstractive' | 'auto'
    summary_length: 'short' | 'medium' | 'detailed'
    """
    length_map = {
        "short": {"sentences": 4, "max": 48, "min": 12},
        "medium": {"sentences": 5, "max": 72, "min": 16},
        "detailed": {"sentences": 7, "max": 96, "min": 20},
    }
    cfg = length_map.get(summary_length, length_map["medium"])
    num_sentences = cfg["sentences"] if summary_length in length_map else num_sentences

    extractive_points = extractive_summary_points(text, num_sentences=num_sentences)
    used_method = "extractive"
    points: list[str] = []

    # Auto stays on the document's own sentences. That is faster and does not
    # invent wording. Abstractive is one short greedy rewrite, only when asked.
    if method == "abstractive":
        abs_summary = abstractive_summary(
            text, max_length=cfg["max"], min_length=cfg["min"]
        )
        if abs_summary:
            points = split_complete_sentences(abs_summary)
            used_method = "abstractive"
            if len(points) < 2:
                points = _dedupe_points(points + extractive_points, num_sentences)
                used_method = "hybrid"
        else:
            points = extractive_points
            used_method = "extractive (fallback)"
    else:
        points = extractive_points
        used_method = "extractive"

    points = _dedupe_points(points or extractive_points, num_sentences)
    if not points:
        points = extractive_points[:num_sentences]

    summary = "\n\n".join(f"• {point}" for point in points)
    return {
        "summary": summary,
        "points": points,
        "method": used_method,
        "original_word_count": len(text.split()),
        "summary_word_count": sum(len(p.split()) for p in points),
    }
