#!/usr/bin/env python3
"""
Fine-tune a ModernBERT classifier for Descriptive, Temporal, and Causal routing.
"""

import argparse
import json
import os
import re
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import classification_report, accuracy_score

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
LABEL2ID = {"Descriptive": 0, "Temporal": 1, "Causal": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "answerdotai/ModernBERT-base"


def normalize_padding(tokenizer, model):
    embedding = model.get_input_embeddings()
    num_embeddings = int(embedding.num_embeddings)
    pad_token_id = tokenizer.pad_token_id

    if pad_token_id is None or pad_token_id >= num_embeddings:
        fallback_id = None
        for candidate in (
            tokenizer.eos_token_id,
            tokenizer.unk_token_id,
            tokenizer.cls_token_id,
            0,
        ):
            if candidate is not None and 0 <= int(candidate) < num_embeddings:
                fallback_id = int(candidate)
                break
        if fallback_id is None:
            raise ValueError(f"No valid pad_token_id found for classifier with num_embeddings={num_embeddings}")
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(fallback_id)
        tokenizer.pad_token_id = fallback_id
        pad_token_id = fallback_id

    pad_token_id = int(pad_token_id)
    model.config.pad_token_id = pad_token_id
    if hasattr(model, "model") and hasattr(model.model, "config"):
        model.model.config.pad_token_id = pad_token_id
    if hasattr(model, "model") and hasattr(model.model, "embeddings"):
        model.model.embeddings.padding_idx = pad_token_id
        if hasattr(model.model.embeddings, "tok_embeddings"):
            model.model.embeddings.tok_embeddings.padding_idx = pad_token_id

class RoutingDataset(Dataset):
    """Read routing-agent JSONL files produced by prepare_routing_dataset.py."""

    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 256):
        self.samples = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                messages = obj["messages"]

                # Extract question text from the user message
                question = ""
                for msg in messages:
                    if msg["role"] == "user":
                        # Format: "Question: <text>"
                        question = msg["content"].replace("Question:", "").strip()
                        break

                # Extract label from the assistant message
                label_str = ""
                for msg in messages:
                    if msg["role"] == "assistant":
                        try:
                            label_str = json.loads(msg["content"])["type"]
                        except Exception:
                            # Fallback: regex
                            m = re.search(r'"type"\s*:\s*"(\w+)"', msg["content"])
                            label_str = m.group(1) if m else "Descriptive"
                        break

                if not question or label_str not in LABEL2ID:
                    continue

                self.samples.append((question, LABEL2ID[label_str]))

        print(f"[Dataset] Loaded {len(self.samples)} samples from {jsonl_path}")

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")
    print(f"[Train] Model: {args.model_name}")

    # Load tokenizer and model.
    print(f"[Train] Loading {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        reference_compile=False,
        device_map=device if torch.cuda.is_available() else None,
    )
    normalize_padding(tokenizer, model)
    if not torch.cuda.is_available():
        model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Train] Model parameters: {total_params:.1f}M")

    # Datasets
    train_dataset = RoutingDataset(args.train_file, tokenizer, max_length=args.max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    # Optimizer and scheduler.
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"[Train] Total steps: {total_steps}, warmup: {warmup_steps}")

    # Training loop
    best_loss = float("inf")
    best_acc = 0.0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        # tqdm progress bar per epoch
        if TQDM_AVAILABLE:
            loader = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", ncols=100)
        else:
            loader = train_loader

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            logits = outputs.logits

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if TQDM_AVAILABLE:
                loader.set_postfix({
                    "loss": f"{total_loss/(step+1):.4f}",
                    "acc": f"{correct/total:.4f}",
                })
            elif (step + 1) % 20 == 0:
                avg_loss = total_loss / (step + 1)
                acc = correct / total
                print(f"  Epoch {epoch} | Step {step+1}/{len(train_loader)} "
                      f"| Loss {avg_loss:.4f} | Acc {acc:.4f}")

        epoch_loss = total_loss / len(train_loader)
        epoch_acc = correct / total
        print(f"[Epoch {epoch}/{args.epochs}] Loss={epoch_loss:.4f}  TrainAcc={epoch_acc:.4f}")

        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_acc = epoch_acc
            os.makedirs(args.output_dir, exist_ok=True)
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Best model saved to {args.output_dir}")

    elapsed = time.time() - train_start
    print("\n" + "=" * 60)
    print(" Training Summary")
    print("=" * 60)
    print(f"  Total time   : {elapsed/60:.1f} min")
    print(f"  Best loss    : {best_loss:.4f}")
    print(f"  Best train acc: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"  Model saved  : {os.path.abspath(args.output_dir)}")
    print("=" * 60)
    print("[Train] Done.")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune ModernBERT for question routing classification"
    )
    parser.add_argument("--train_file", default="data/train.jsonl")
    parser.add_argument("--output_dir", default="modernbert_output")
    parser.add_argument("--model_name", default=MODEL_NAME,
                        help="Model name or local path (default: MODEL_NAME constant)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
