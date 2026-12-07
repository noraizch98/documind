"""
Fine-tune facebook/bart-large-cnn on CNN/DailyMail.

The full CNN/DailyMail set is about 287,000 articles. This laptop has no GPU
and about 6 GB of free RAM, so training uses the public 3,000-article subset
llamafactory/cnn_dailymail_tiny (2,000 train / 1,000 test), which is taken
from CNN/DailyMail v1.0.0. The encoder stays frozen. Only the last decoder
layer is updated, which is what fits in memory on CPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from torch.optim import AdamW
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cnn_dailymail_tiny"
MODEL_DIR = ROOT / "models" / "bart-cnn-dailymail"
BASE_MODEL = "facebook/bart-large-cnn"
DATASET_ID = "llamafactory/cnn_dailymail_tiny"


def save_split(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            article = (row.get("input") or "").strip()
            summary = (row.get("output") or "").strip()
            if len(article.split()) < 40 or len(summary.split()) < 8:
                continue
            handle.write(
                json.dumps({"article": article, "summary": summary}, ensure_ascii=False)
                + "\n"
            )


def download_dataset() -> tuple[list[dict], list[dict]]:
    raw = load_dataset(DATASET_ID)
    save_split(raw["train"], DATA_DIR / "train.jsonl")
    save_split(raw["test"], DATA_DIR / "test.jsonl")
    info = {
        "name": "CNN/DailyMail (tiny subset)",
        "source": DATASET_ID,
        "parent": "https://huggingface.co/datasets/cnn_dailymail",
        "parent_version": "1.0.0",
        "why": "Same news-summary dataset facebook/bart-large-cnn was fine-tuned on.",
        "train_file": "train.jsonl",
        "test_file": "test.jsonl",
    }
    (DATA_DIR / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return read_jsonl(DATA_DIR / "train.jsonl"), read_jsonl(DATA_DIR / "test.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rows(max_train: int, max_eval: int) -> tuple[list[dict], list[dict]]:
    train_path = DATA_DIR / "train.jsonl"
    test_path = DATA_DIR / "test.jsonl"
    if not train_path.exists() or not test_path.exists():
        train_rows, test_rows = download_dataset()
    else:
        train_rows, test_rows = read_jsonl(train_path), read_jsonl(test_path)
    return train_rows[:max_train], test_rows[:max_eval]


def trainable_parameters(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.model.decoder.layers[-1].parameters():
        parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def encode_batch(tokenizer, article: str, summary: str, max_source: int, max_target: int):
    source = tokenizer(
        article,
        max_length=max_source,
        truncation=True,
        return_tensors="pt",
    )
    target = tokenizer(
        summary,
        max_length=max_target,
        truncation=True,
        return_tensors="pt",
    )
    labels = target["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return source["input_ids"], source["attention_mask"], labels


@torch.inference_mode()
def generate_summary(model, tokenizer, article: str, max_source: int, max_target: int) -> str:
    encoded = tokenizer(
        article,
        max_length=max_source,
        truncation=True,
        return_tensors="pt",
    )
    output_ids = model.generate(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        max_length=max_target,
        min_length=12,
        num_beams=1,
        do_sample=False,
        no_repeat_ngram_size=3,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def rouge_scores(model, tokenizer, rows, max_source: int, max_target: int) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    if not rows:
        return totals
    model.eval()
    for row in rows:
        prediction = generate_summary(
            model, tokenizer, row["article"], max_source, max_target
        )
        scored = scorer.score(row["summary"], prediction or "")
        for name in totals:
            totals[name] += scored[name].fmeasure
    return {name: round(value / len(rows), 4) for name, value in totals.items()}


def train(args) -> None:
    torch.set_num_threads(4)
    train_rows, eval_rows = load_rows(args.train_samples, args.eval_samples)
    print(f"Dataset files: {DATA_DIR}")
    print(f"Training articles this run: {len(train_rows)}")
    print(f"Evaluation articles this run: {len(eval_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    model.config.use_cache = False
    parameters = trainable_parameters(model)
    trainable = sum(parameter.numel() for parameter in parameters)
    print(f"Trainable parameters: {trainable:,}")

    before = rouge_scores(model, tokenizer, eval_rows, args.max_source, args.max_target)
    print(f"ROUGE before fine-tuning: {before}")

    optimizer = AdamW(parameters, lr=args.learning_rate)
    model.train()
    losses = []
    started = time.time()
    step = 0
    for epoch in range(args.epochs):
        for row in train_rows:
            step += 1
            input_ids, attention_mask, labels = encode_batch(
                tokenizer, row["article"], row["summary"], args.max_source, args.max_target
            )
            with torch.no_grad():
                encoder_state = model.get_encoder()(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).last_hidden_state.detach()
            outputs = model(
                attention_mask=attention_mask,
                encoder_outputs=(encoder_state,),
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(round(float(loss.item()), 4))
            if step % 5 == 0 or step == 1:
                elapsed = time.time() - started
                print(
                    f"step {step}/{len(train_rows) * args.epochs} "
                    f"epoch {epoch + 1} loss {losses[-1]:.4f} "
                    f"elapsed {elapsed:.0f}s"
                )

    after = rouge_scores(model, tokenizer, eval_rows, args.max_source, args.max_target)
    print(f"ROUGE after fine-tuning: {after}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    results = {
        "base_model": BASE_MODEL,
        "dataset": DATASET_ID,
        "dataset_dir": str(DATA_DIR),
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "epochs": args.epochs,
        "max_source_tokens": args.max_source,
        "max_target_tokens": args.max_target,
        "learning_rate": args.learning_rate,
        "trainable_parameters": trainable,
        "trained_module": "decoder.layers[-1]",
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "mean_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "rouge_before": before,
        "rouge_after": after,
        "seconds": round(time.time() - started, 1),
    }
    (MODEL_DIR / "training_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Saved model to {MODEL_DIR}")
    print(json.dumps(results, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-samples", type=int, default=40)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-source", type=int, default=192)
    parser.add_argument("--max-target", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
