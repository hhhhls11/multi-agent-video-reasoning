"""
Prepare the supervised dataset for the question routing agent.

It splits labeled CSV rows into train/test chat-style JSONL files.
"""

import os
import csv
import json
import random
from collections import defaultdict

RANDOM_SEED = 42
TRAIN_RATIO = 0.8

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, "routing_task_type_results.csv")
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

TRAIN_JSONL = os.path.join(DATA_DIR, "train.jsonl")
TEST_JSONL  = os.path.join(DATA_DIR, "test.jsonl")
TRAIN_CSV   = os.path.join(DATA_DIR, "train.csv")
TEST_CSV    = os.path.join(DATA_DIR, "test.csv")

# ---------------------------------------------------------------------------
# System prompt for question-routing classification SFT.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Classify the question into one of: Descriptive, Temporal, Causal.
- Descriptive: static visual facts (color, shape, identity, location, count)
- Temporal: sequence or timing (after, before, then, next, order)
- Causal: reasons or mechanisms (why, how, what caused)
Output only: {"type": "Descriptive"} or {"type": "Temporal"} or {"type": "Causal"}"""


def make_messages(question: str, gt_type: str) -> dict:
    """Convert a question + label into SFT message format."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {question}"},
            {"role": "assistant", "content": json.dumps({"type": gt_type})}
        ]
    }


def main():
    random.seed(RANDOM_SEED)

    # Load CSV
    rows_by_class = defaultdict(list)
    csv_path = os.path.abspath(CSV_PATH)
    print(f"Loading: {csv_path}")
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            q  = row.get("question", "").strip()
            gt = row.get("gt_type",  "").strip()
            if q and gt in ("Descriptive", "Temporal", "Causal"):
                rows_by_class[gt].append(q)

    # Stratified split
    train_rows, test_rows = [], []
    for cls, questions in rows_by_class.items():
        random.shuffle(questions)
        n_train = int(len(questions) * TRAIN_RATIO)
        train_q = questions[:n_train]
        test_q  = questions[n_train:]
        train_rows.extend([(q, cls) for q in train_q])
        test_rows.extend( [(q, cls) for q in test_q])
        print(f"  {cls}: total={len(questions)}, train={len(train_q)}, test={len(test_q)}")

    random.shuffle(train_rows)
    random.shuffle(test_rows)

    # Write JSONL
    with open(TRAIN_JSONL, 'w', encoding='utf-8') as f:
        for q, gt in train_rows:
            f.write(json.dumps(make_messages(q, gt), ensure_ascii=False) + "\n")

    with open(TEST_JSONL, 'w', encoding='utf-8') as f:
        for q, gt in test_rows:
            f.write(json.dumps(make_messages(q, gt), ensure_ascii=False) + "\n")

    # Write CSV for reference
    with open(TRAIN_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["question", "gt_type"])
        w.writerows(train_rows)

    with open(TEST_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["question", "gt_type"])
        w.writerows(test_rows)

    print(f"\nDone.")
    print(f"  Train: {len(train_rows)} samples -> {TRAIN_JSONL}")
    print(f"  Test:  {len(test_rows)} samples  -> {TEST_JSONL}")


if __name__ == "__main__":
    main()
