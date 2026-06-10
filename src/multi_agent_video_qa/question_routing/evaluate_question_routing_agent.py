#!/usr/bin/env python3
"""
Evaluate a fine-tuned question routing classifier.
"""

import argparse
import json
import os
import re

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
)

# Reuse dataset class and constants from training script.
try:
    from .train_question_routing_agent import RoutingDataset, LABEL2ID, ID2LABEL
except ImportError:  # Allows direct execution of this file during ad-hoc experiments.
    from train_question_routing_agent import RoutingDataset, LABEL2ID, ID2LABEL


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Using device: {device}")

    # Load fine-tuned ModernBERT model and tokenizer
    print(f"[Eval] Loading model from {args.model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Eval] Model parameters: {total_params:.1f}M")

    # Dataset
    test_dataset = RoutingDataset(args.test_file, tokenizer, max_length=args.max_length)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            preds = outputs.logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    # Compute metrics
    label_names = [ID2LABEL[i] for i in range(3)]
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4,
        output_dict=True,
    )
    report_str = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4,
    )
    cm = confusion_matrix(all_labels, all_preds)

    # Print results
    print("\n" + "=" * 60)
    print("ModernBERT-base Question Routing Results")
    print(f"Overall Accuracy: {accuracy:.4f} ({int(accuracy*len(all_labels))}/{len(all_labels)})")
    print("=" * 60)
    print(report_str)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(f"{'':15s}  " + "  ".join(f"{n:12s}" for n in label_names))
    for i, row in enumerate(cm):
        print(f"{label_names[i]:15s}  " + "  ".join(f"{v:12d}" for v in row))
    print("=" * 60)

    # Save results
    results = {
        "model": "answerdotai/ModernBERT-base",
        "accuracy": accuracy,
        "per_class": {
            k: v for k, v in report.items()
            if k in label_names
        },
        "macro_avg": report.get("macro avg", {}),
        "weighted_avg": report.get("weighted avg", {}),
        "confusion_matrix": cm.tolist(),
        "model_dir": args.model_dir,
        "test_file": args.test_file,
        "num_samples": len(all_labels),
    }

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[Eval] Results saved to {args.output_file}")

    return results


# ------------------------------------------------------------------
# Inference helper for the question routing agent.
# ------------------------------------------------------------------
class ModernBERTClassifier:
    """Wrapper around the fine-tuned routing classifier."""

    def __init__(self, model_dir: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        print(f"[ModernBERTClassifier] Loaded from {model_dir} on {self.device}")

    def classify(self, question: str) -> str:
        """Return one of: 'Descriptive', 'Temporal', 'Causal'."""
        inputs = self.tokenizer(
            question,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

        pred_id = logits.argmax(dim=-1).item()
        return ID2LABEL[pred_id]

    def classify_batch(self, questions: list) -> list:
        """Classify a batch of questions. Returns list of label strings."""
        inputs = self.tokenizer(
            questions,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).logits

        pred_ids = logits.argmax(dim=-1).tolist()
        return [ID2LABEL[p] for p in pred_ids]


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ModernBERT question routing classification"
    )
    parser.add_argument("--model_dir", default="modernbert_output")
    parser.add_argument("--test_file", default="data/test.jsonl")
    parser.add_argument("--output_file", default="modernbert_eval_results.json")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
