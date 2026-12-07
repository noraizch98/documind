"""Score the fine-tuned summarizer on the full CNN/DailyMail test split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cnn_dailymail_tiny" / "test.jsonl"
MODEL_DIR = ROOT / "models" / "bart-cnn-dailymail"
OUT_PATH = MODEL_DIR / "test_results.json"
MAX_SOURCE = 192
MAX_TARGET = 48
BATCH_SIZE = 4


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@torch.inference_mode()
def generate_batch(model, tokenizer, articles: list[str]) -> list[str]:
    encoded = tokenizer(
        articles,
        max_length=MAX_SOURCE,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    output_ids = model.generate(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        max_length=MAX_TARGET,
        min_length=12,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
    )
    return [text.strip() for text in tokenizer.batch_decode(output_ids, skip_special_tokens=True)]


def main() -> None:
    torch.set_num_threads(4)
    rows = read_jsonl(DATA_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    model.eval()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    started = time.time()
    done = 0

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        predictions = generate_batch(model, tokenizer, [row["article"] for row in batch])
        for row, prediction in zip(batch, predictions):
            scored = scorer.score(row["summary"], prediction or "")
            for name in totals:
                totals[name] += scored[name].fmeasure
            done += 1
        if done % 20 == 0 or done == len(rows):
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0
            remaining = (len(rows) - done) / rate if rate else 0
            snapshot = {name: round(value / done, 4) for name, value in totals.items()}
            print(
                f"{done}/{len(rows)} {snapshot} "
                f"{rate:.2f} art/s eta {remaining / 60:.1f} min",
                flush=True,
            )

    elapsed = time.time() - started
    results = {
        "model": str(MODEL_DIR),
        "test_file": str(DATA_PATH),
        "test_articles": len(rows),
        "max_source_tokens": MAX_SOURCE,
        "max_target_tokens": MAX_TARGET,
        "rouge": {name: round(value / len(rows), 4) for name, value in totals.items()},
        "seconds": round(elapsed, 1),
    }
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
