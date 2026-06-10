#!/usr/bin/env python
"""Evaluate a video QA model on a JSON benchmark dataset.

The evaluator expects either a list of samples or a dictionary with a
``results`` list. Each sample should contain at least:

- ``problem``: question text
- ``solution``: reference answer containing ``<answer>...</answer>``
- ``path``: media path relative to ``media_root``
- ``data_type``: ``image`` or ``video``
- ``problem_type``: one of the supported scoring types
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("VIDEO_READER_BACKEND", os.environ.get("FORCE_QWENVL_VIDEO_READER", "decord"))
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", os.environ.get("VIDEO_READER_BACKEND", "decord"))

import torch
from qwen_vl_utils import process_vision_info
from rouge_score import rouge_scorer
from tqdm.auto import tqdm
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration


QUESTION_PROMPT = (
    "{question}\n"
    "Reason step by step. Put the reasoning process between <think> and </think>, "
    "then put the final answer between <answer> and </answer>."
)

ANSWER_INSTRUCTIONS = {
    "multiple choice": " Provide only the single option letter inside <answer> and </answer>.",
    "numerical": " Provide only the numerical value inside <answer> and </answer>.",
    "OCR": " Transcribe the relevant text and provide the answer inside <answer> and </answer>.",
    "free-form": " Provide the text answer inside <answer> and </answer>.",
    "regression": " Provide only the numerical value inside <answer> and </answer>.",
}

SCORED_PROBLEM_TYPES = {"multiple choice", "numerical", "regression"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a video QA benchmark dataset.")
    parser.add_argument("--model_path", required=True, help="Path or model id for the evaluated model.")
    parser.add_argument("--dataset_json", required=True, help="Benchmark JSON file.")
    parser.add_argument("--media_root", required=True, help="Root directory for image/video paths in the benchmark.")
    parser.add_argument("--output_json", required=True, help="Detailed per-sample output path.")
    parser.add_argument("--summary_json", required=True, help="Summary metrics output path.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=0, help="Use the last N samples; 0 means all samples.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=0.001)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--max_pixels", type=int, default=501760)
    parser.add_argument("--min_pixels", type=int, default=3136)
    parser.add_argument("--attn_implementation", default="sdpa")
    parser.add_argument("--video_reader_backend", default="decord")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--video_nframes", type=int, default=16)
    parser.add_argument("--use_sub_questions", action="store_true")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    return parser.parse_args()


def load_items(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return data["results"]
    raise ValueError(f"Unsupported dataset format: {path}")


def extract_tag(tag: str, text: str) -> str:
    match = re.search(fr"<{tag}>\s*(.*?)\s*</{tag}>", str(text), re.DOTALL)
    return match.group(1).strip() if match else ""


def parse_number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except Exception:
        return None


def mean_relative_accuracy(prediction: Any, target: Any) -> float:
    pred = prediction if torch.is_tensor(prediction) else torch.tensor(prediction, dtype=torch.float32)
    tgt = target if torch.is_tensor(target) else torch.tensor(target, dtype=torch.float32)
    relative_error = torch.abs(pred - tgt) / (torch.abs(tgt) + 1e-8)
    thresholds = torch.arange(0.5, 0.951, 0.05, dtype=torch.float32)
    return (relative_error < (1 - thresholds)).float().mean().item()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    rows = len(ref_words)
    cols = len(hyp_words)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]

    for i in range(rows + 1):
        dp[i][0] = i
    for j in range(cols + 1):
        dp[0][j] = j

    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[rows][cols] / max(1, rows)


def rouge_score(reference: str, hypothesis: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return (scores["rouge1"].fmeasure + scores["rouge2"].fmeasure + scores["rougeL"].fmeasure) / 3


def build_question(sample: dict[str, Any], use_sub_questions: bool) -> str:
    question = str(sample.get("problem", ""))

    if sample.get("problem_type") == "multiple choice":
        options = "\n".join(str(option) for option in sample.get("options") or [])
        question += f"\nOptions:\n{options}"

    if use_sub_questions:
        sub_questions = [str(item).strip() for item in sample.get("sub_questions") or [] if str(item).strip()]
        if sub_questions:
            formatted = "\n".join(f"{index + 1}. {item}" for index, item in enumerate(sub_questions))
            question += f"\n\nSub-questions:\n{formatted}"

    return question


def resolve_media_path(media_root: Path, sample: dict[str, Any]) -> str:
    relative_path = str(sample.get("path", ""))
    if not relative_path:
        raise FileNotFoundError(f"Sample missing media path: {sample.get('problem_id')}")
    return str((media_root / relative_path.lstrip("./\\")).resolve())


def precheck_media(media_root: Path, sample: dict[str, Any], backend: str) -> str:
    if str(sample.get("data_type", "video")) != "video" or backend != "decord":
        return ""

    try:
        import decord

        reader = decord.VideoReader(resolve_media_path(media_root, sample), ctx=decord.cpu(0))
        frame_count = len(reader)
        if frame_count <= 0:
            return "decord_empty_video"
        sample_count = min(32, frame_count)
        indices = torch.linspace(0, frame_count - 1, steps=sample_count).long().tolist()
        _ = reader.get_batch(indices)
        return ""
    except Exception as exc:
        return f"decord_precheck_error: {exc!r}"


def is_invalid_output(output: str) -> tuple[bool, str]:
    text = str(output or "").strip().lower()
    if text.startswith("<answer>error:") or text.startswith("error:"):
        return True, "runtime_error"
    if re.search(r"<answer>\s*(.*?)\s*</answer>", str(output), re.DOTALL) is None:
        return True, "format_error"
    return False, ""


def score_sample(sample: dict[str, Any], output: str) -> tuple[str, float, bool]:
    prediction = extract_tag("answer", output) or str(output).strip()
    target = extract_tag("answer", str(sample.get("solution", "")))
    problem_type = sample.get("problem_type", "")

    try:
        if problem_type == "multiple choice":
            score = 1.0 if prediction.strip() == target.strip() else 0.0
            return prediction, score, score == 1.0

        if problem_type == "numerical":
            if (("." in target) or ("," in target)) != (("." in prediction) or ("," in prediction)):
                return prediction, 0.0, False
            target_number = parse_number(target)
            pred_number = parse_number(prediction)
            if target_number is None or pred_number is None:
                return prediction, 0.0, False
            score = 1.0 if round(target_number, 2) == round(pred_number, 2) else 0.0
            return prediction, score, score == 1.0

        if problem_type == "regression":
            target_number = parse_number(target)
            pred_number = parse_number(prediction)
            if target_number is None or pred_number is None:
                return prediction, 0.0, False
            score = mean_relative_accuracy(pred_number, target_number)
            return prediction, score, score == 1.0

        if problem_type == "OCR":
            score = max(0.0, min(1.0, 1.0 - word_error_rate(target, prediction)))
            return prediction, score, score == 1.0

        if problem_type == "free-form":
            score = max(0.0, min(1.0, rouge_score(target, prediction)))
            return prediction, score, score == 1.0

        return prediction, 0.0, False
    except Exception:
        return prediction, 0.0, False


def build_messages(
    batch: list[dict[str, Any]],
    media_root: Path,
    use_sub_questions: bool,
    video_nframes: int,
) -> list[list[dict[str, Any]]]:
    messages = []
    for sample in batch:
        media_type = str(sample.get("data_type", "video"))
        media_content: dict[str, Any] = {"type": media_type, media_type: resolve_media_path(media_root, sample)}
        if media_type == "video":
            media_content["nframes"] = video_nframes

        problem_type = sample.get("problem_type", "multiple choice")
        instruction = ANSWER_INSTRUCTIONS.get(problem_type, ANSWER_INSTRUCTIONS["free-form"])
        prompt = QUESTION_PROMPT.format(question=build_question(sample, use_sub_questions)) + instruction

        messages.append(
            [
                {
                    "role": "user",
                    "content": [media_content, {"type": "text", "text": prompt}],
                }
            ]
        )
    return messages


def generate_batch(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    batch: list[dict[str, Any]],
    media_root: Path,
    use_sub_questions: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    video_nframes: int,
) -> list[str]:
    messages = build_messages(batch, media_root, use_sub_questions, video_nframes)
    prompts = [
        processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        for message in messages
    ]
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=prompts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_tokens,
            use_cache=True,
        )

    trimmed_outputs = [output[len(input_ids):] for input_ids, output in zip(inputs["input_ids"], outputs)]
    return processor.batch_decode(trimmed_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def sample_id(sample: dict[str, Any], index: int) -> str:
    return str(sample.get("problem_id", sample.get("id", index)))


def add_result(results: list[dict[str, Any]], sample: dict[str, Any], output: str) -> None:
    prediction, reward, correct = score_sample(sample, output)
    is_invalid, invalid_reason = is_invalid_output(output)
    thinking = extract_tag("think", output)

    result = dict(sample)
    result.update(
        {
            "output": output,
            "prediction": prediction,
            "process": f"<think>{thinking}</think>" if thinking else "",
            "reward": reward,
            "correct": correct,
            "is_valid_for_metrics": not is_invalid,
            "invalid_reason": invalid_reason,
        }
    )
    results.append(result)


def build_summary(
    results: list[dict[str, Any]],
    args: argparse.Namespace,
    dataset_name: str,
    shard_name: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    totals_by_type: Counter[str] = Counter()
    correct_by_type: Counter[str] = Counter()
    totals_by_source: Counter[str] = Counter()
    correct_by_source: Counter[str] = Counter()
    invalid_by_reason: Counter[str] = Counter()
    invalid_by_type: Counter[str] = Counter()
    invalid_by_source: Counter[str] = Counter()
    reward_sum = 0.0

    for result in results:
        problem_type = str(result.get("problem_type", "unknown"))
        data_source = str(result.get("data_source", "unknown"))
        reward_sum += float(result.get("reward", 0.0) or 0.0)

        if problem_type not in SCORED_PROBLEM_TYPES:
            continue

        if result.get("is_valid_for_metrics", False):
            totals_by_type[problem_type] += 1
            totals_by_source[data_source] += 1
            if result.get("correct", False):
                correct_by_type[problem_type] += 1
                correct_by_source[data_source] += 1
        else:
            reason = str(result.get("invalid_reason", "") or "unknown")
            invalid_by_reason[reason] += 1
            invalid_by_type[problem_type] += 1
            invalid_by_source[data_source] += 1

    total = len(results)
    valid = sum(totals_by_type.values())
    exact_correct = sum(correct_by_type.values())
    average_reward = reward_sum / total if total else 0.0
    samples_per_second = total / elapsed_seconds if elapsed_seconds > 0 else 0.0
    accuracy = exact_correct / valid if valid else 0.0

    return {
        "headline": (
            f"{dataset_name} | {shard_name} | scored_valid {valid}/{total} | "
            f"acc {accuracy:.4f} | reward {average_reward:.4f} | {samples_per_second:.2f} samples/s"
        ),
        "dataset_name": dataset_name,
        "shard": shard_name,
        "model_path": args.model_path,
        "dataset_json": args.dataset_json,
        "media_root": args.media_root,
        "elapsed_sec": round(elapsed_seconds, 2),
        "samples_per_sec": round(samples_per_second, 4),
        "num_samples": total,
        "scored_problem_types": sorted(SCORED_PROBLEM_TYPES),
        "num_valid_samples": valid,
        "num_invalid_samples": sum(invalid_by_reason.values()),
        "num_unscored_samples": total - valid - sum(invalid_by_reason.values()),
        "invalid_reason_counts": dict(invalid_by_reason),
        "exact_match_accuracy": accuracy,
        "exact_match_correct": exact_correct,
        "average_reward": average_reward,
        "by_problem_type": {
            key: {
                "count": totals_by_type[key],
                "correct": correct_by_type[key],
                "invalid": invalid_by_type[key],
                "accuracy": correct_by_type[key] / totals_by_type[key] if totals_by_type[key] else 0.0,
            }
            for key in sorted(set(totals_by_type) | set(invalid_by_type))
        },
        "by_data_source": {
            key: {
                "count": totals_by_source[key],
                "correct": correct_by_source[key],
                "invalid": invalid_by_source[key],
                "accuracy": correct_by_source[key] / totals_by_source[key] if totals_by_source[key] else 0.0,
            }
            for key in sorted(set(totals_by_source) | set(invalid_by_source))
        },
    }


def save_outputs(
    output_path: Path,
    summary_path: Path,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"results": results}, file, ensure_ascii=False, indent=2)
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    os.environ["VIDEO_READER_BACKEND"] = args.video_reader_backend
    os.environ["FORCE_QWENVL_VIDEO_READER"] = args.video_reader_backend

    output_path = Path(args.output_json)
    summary_path = Path(args.summary_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    items = load_items(args.dataset_json)
    if args.num_samples > 0:
        items = items[-args.num_samples:]

    if args.num_shards < 1 or args.shard_idx < 0 or args.shard_idx >= args.num_shards:
        raise ValueError(f"Invalid shard config: shard_idx={args.shard_idx}, num_shards={args.num_shards}")
    if args.num_shards > 1:
        items = items[args.shard_idx::args.num_shards]

    existing_results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as file:
                existing_data = json.load(file)
            existing_results = existing_data.get("results", [])
            completed_ids = {
                str(item.get("sample_id")) for item in existing_results if item.get("sample_id") is not None
            }
            print(f"Resuming from {len(completed_ids)} completed samples.")
        except Exception as exc:
            print(f"Warning: failed to resume existing output: {exc}")

    pending_items = []
    for index, sample in enumerate(items):
        item = dict(sample)
        item["sample_id"] = sample_id(item, index)
        if item["sample_id"] not in completed_ids:
            pending_items.append(item)

    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    processor.tokenizer = tokenizer
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = args.max_pixels
        processor.image_processor.min_pixels = args.min_pixels

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map=args.device_map,
    )
    model.eval()

    results = list(existing_results)
    media_root = Path(args.media_root)
    dataset_name = Path(args.dataset_json).stem.replace("eval_", "")
    shard_name = f"shard{args.shard_idx}/{args.num_shards}" if args.num_shards > 1 else "single"
    started_at = time.time()

    for start in tqdm(range(0, len(pending_items), args.batch_size), desc=f"Evaluating {dataset_name} {shard_name}"):
        batch = pending_items[start:start + args.batch_size]
        valid_batch = []

        for sample in batch:
            media_error = precheck_media(media_root, sample, args.video_reader_backend)
            if media_error:
                add_result(results, sample, f"<answer>error: {media_error}</answer>")
            else:
                valid_batch.append(sample)

        if valid_batch:
            try:
                outputs = generate_batch(
                    model,
                    processor,
                    valid_batch,
                    media_root,
                    args.use_sub_questions,
                    args.max_tokens,
                    args.temperature,
                    args.top_p,
                    args.video_nframes,
                )
            except Exception as exc:
                print(f"[Batch error] start={start}: {exc!r}; fallback to per-sample")
                outputs = []
                for sample in valid_batch:
                    try:
                        outputs.extend(
                            generate_batch(
                                model,
                                processor,
                                [sample],
                                media_root,
                                args.use_sub_questions,
                                args.max_tokens,
                                args.temperature,
                                args.top_p,
                                args.video_nframes,
                            )
                        )
                    except Exception as sample_exc:
                        outputs.append(f"<answer>error: {sample_exc!r}</answer>")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            for sample, output in zip(valid_batch, outputs):
                add_result(results, sample, output)

        summary = build_summary(results, args, dataset_name, shard_name, time.time() - started_at)
        save_outputs(output_path, summary_path, results, summary)

    summary = build_summary(results, args, dataset_name, shard_name, time.time() - started_at)
    save_outputs(output_path, summary_path, results, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary["headline"])
    print(f"Saved detailed results to: {output_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
