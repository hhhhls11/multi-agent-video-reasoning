import os
import re
import random
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Optional

from datasets import Dataset, DatasetDict, load_dataset
from rouge_score import rouge_scorer
try:
    from .trainer import Qwen2VLGRPOTrainer
except ImportError:  # Backward compatible with direct script execution.
    from trainer import Qwen2VLGRPOTrainer
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config

PLAN_EMPTY_TEXT = ""
SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)
QUESTION_TEMPLATE = (
    "{Question}\n{PlanBlock}"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc. "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags."
)
TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value within the <answer> </answer> tags.",
    "OCR": " Please transcribe text and provide your answer within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value within the <answer> </answer> tags.",
}


@dataclass
class GRPOScriptArguments(ScriptArguments):
    reward_funcs: list[str] = field(default_factory=lambda: ["accuracy", "format", "subq"])
    max_pixels: Optional[int] = field(default=12845056)
    min_pixels: Optional[int] = field(default=3136)
    temporal: Optional[bool] = field(default=True)
    len_control: Optional[bool] = field(default=True)
    enable_subquestions: Optional[bool] = field(default=False)
    subquestion_plan_dropout: Optional[float] = field(default=0.20)
    subquestion_max_items: Optional[int] = field(default=3)
    subquestion_min_confidence: Optional[float] = field(default=0.80)
    inject_subquestions_for_types: Optional[str] = field(default="Temporal,Causal")
    subquestion_reward_scale: Optional[float] = field(default=0.08)
    subquestion_reward_min_overlap: Optional[int] = field(default=1)
    media_root: Optional[str] = field(default=None)
    max_train_samples: Optional[int] = field(default=None)
    debug_subquestion_preview: Optional[bool] = field(default=False)
    debug_preview_max_samples: Optional[int] = field(default=3)


def accuracy_reward(completions, solution, **kwargs):
    def extract_answer(text):
        m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
        return m.group(1).strip() if m else ""

    def normalize_number(num_str):
        try:
            return float(num_str.replace(",", ""))
        except Exception:
            return None

    def wer(reference, hypothesis):
        ref_words, hyp_words = reference.split(), hypothesis.split()
        m, n = len(ref_words), len(hyp_words)
        d = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            d[i][0] = i
        for j in range(n + 1):
            d[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref_words[i - 1] == hyp_words[j - 1]:
                    d[i][j] = d[i - 1][j - 1]
                else:
                    d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
        return d[m][n] / max(1, m)

    def compute_rouge_score(reference, hypothesis):
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return (scores["rouge1"].fmeasure + scores["rouge2"].fmeasure + scores["rougeL"].fmeasure) / 3

    question_type = kwargs["problem_type"][0]
    contents = [completion[0]["content"] for completion in completions]
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    rewards = []
    for content, sol in zip(contents, solution):
        try:
            output_ans, gt_ans = extract_answer(content), extract_answer(sol)
            if question_type == "multiple choice":
                reward = 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
            elif question_type == "numerical":
                ok = (("." in gt_ans) or ("," in gt_ans)) == (("." in output_ans) or ("," in output_ans))
                gt_number, out_number = normalize_number(gt_ans), normalize_number(output_ans)
                reward = 1.0 if ok and gt_number is not None and out_number is not None and round(gt_number, 2) == round(out_number, 2) else 0.0
            elif question_type == "OCR":
                reward = max(0.0, min(1.0, 1 - wer(gt_ans, output_ans)))
            elif question_type == "free-form":
                reward = max(0.0, min(1.0, compute_rouge_score(gt_ans, output_ans)))
            elif question_type == "regression":
                gt_number, out_number = normalize_number(gt_ans), normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    reward = 0.0
                else:
                    rel_diff = (abs(out_number - gt_number) + 1e-9) / (abs(gt_number) + 1e-9)
                    reward = 1 - min(1.0, max(0.0, rel_diff))
            else:
                reward = 0.0
        except Exception as e:
            print(f"Error in reward_fn for question_type '{question_type}': {e}")
            reward = 0.0
        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true" and os.getenv("LOG_PATH"):
            with open(os.getenv("LOG_PATH"), "a", encoding="utf-8") as f:
                f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\nContent: {content}\nSolution: {sol}\n")
    return rewards


def format_reward(completions, **kwargs):
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    return [1.0 if re.fullmatch(pattern, c[0]["content"], re.DOTALL) else 0.0 for c in completions]


def subq_reward(completions, sub_questions=None, subquestions=None, subquestion_reward_scale=None, subquestion_reward_min_overlap=None, **kwargs):
    plans = sub_questions if sub_questions is not None else subquestions
    if plans is None:
        return [0.0 for _ in completions]

    try:
        reward_scale = float(subquestion_reward_scale[0] if isinstance(subquestion_reward_scale, list) else subquestion_reward_scale)
    except Exception:
        reward_scale = 0.08

    try:
        min_overlap = int(subquestion_reward_min_overlap[0] if isinstance(subquestion_reward_min_overlap, list) else subquestion_reward_min_overlap)
    except Exception:
        min_overlap = 1

    rewards = []
    for completion, plan in zip(completions, plans):
        if not isinstance(plan, list) or not plan:
            rewards.append(0.0)
            continue

        content = completion[0]["content"]
        match = re.search(r"<think>\s*(.*?)\s*</think>", content, re.DOTALL | re.IGNORECASE)
        if not match:
            rewards.append(0.0)
            continue

        think_text = match.group(1).lower()
        overlap_hits = 0
        for item in plan:
            text = str(item).strip().lower()
            if not text:
                continue
            words = [w for w in re.findall(r"[a-z0-9]+", text) if len(w) >= 4]
            if not words:
                continue
            hit_count = sum(1 for w in words if w in think_text)
            if hit_count >= min_overlap:
                overlap_hits += 1

        if overlap_hits == 0:
            rewards.append(0.0)
            continue

        coverage = overlap_hits / max(1, len(plan))
        rewards.append(min(1.0, coverage) * reward_scale)

    return rewards


reward_funcs_registry = {"accuracy": accuracy_reward, "format": format_reward, "subq": subq_reward}


class WeakSubquestionInjector:
    def __init__(self, script_args: GRPOScriptArguments):
        self.eligible_types = {x.strip() for x in (script_args.inject_subquestions_for_types or "").split(",") if x.strip()}
        self.dropout = float(script_args.subquestion_plan_dropout)
        self.max_items = max(1, int(script_args.subquestion_max_items))
        self.min_confidence = float(script_args.subquestion_min_confidence)

    def build_plan_block(self, example: dict[str, Any]) -> str:
        raw = example.get("sub_questions") or example.get("subquestions") or []
        if not isinstance(raw, list) or example.get("data_type") != "video":
            return PLAN_EMPTY_TEXT
        if self.eligible_types and str(example.get("question_type", "")).strip() not in self.eligible_types:
            return PLAN_EMPTY_TEXT
        try:
            confidence = float(example.get("classification_confidence", 0.0))
        except Exception:
            confidence = 0.0
        if confidence < self.min_confidence:
            return PLAN_EMPTY_TEXT
        plan, seen = [], set()
        for item in raw:
            text = str(item).strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                plan.append(text)
            if len(plan) >= self.max_items:
                break
        if not plan or (self.dropout > 0 and random.random() < self.dropout):
            return PLAN_EMPTY_TEXT
        lines = ["Optional decomposition guidance (use only if helpful; ignore it if direct reasoning is better):"]
        lines.extend(f"{idx}. {item}" for idx, item in enumerate(plan, start=1))
        return "\n".join(lines) + "\n"


def build_question_text(example: dict[str, Any], injector: Optional[WeakSubquestionInjector]) -> str:
    if example["problem_type"] == "multiple choice":
        question = example["problem"] + "Options:\n" + "\n".join(example.get("options", []))
        if example.get("options"):
            question += "\n"
    else:
        question = example["problem"]
    plan_block = injector.build_plan_block(example) if injector is not None else PLAN_EMPTY_TEXT
    return QUESTION_TEMPLATE.format(Question=question, PlanBlock=plan_block) + TYPE_TEMPLATE[example["problem_type"]]


def print_subquestion_preview(dataset, injector, max_samples):
    preview_count = min(int(max_samples), len(dataset))
    print(f"[Preview] Showing {preview_count} sample(s) before RL training")
    print("=" * 80)
    for idx in range(preview_count):
        example = dataset[idx]
        print(f"[Preview #{idx + 1}] problem_id={example.get('problem_id')} data_type={example.get('data_type')} problem_type={example.get('problem_type')} question_type={example.get('question_type')} confidence={example.get('classification_confidence')}")
        print(f"[Preview #{idx + 1}] sub_questions={example.get('sub_questions')}")
        print(f"[Preview #{idx + 1}] prompt=\n{build_question_text(example, injector)}\n")
        print("-" * 80)


def main(script_args, training_args, model_args):
    media_root = script_args.media_root or os.getenv("MEDIA_ROOT") or os.path.join(os.getcwd(), "data", "media")
    os.environ["VIDEO_QA_MEDIA_ROOT"] = media_root
    print(f"[Data] Using media root: {media_root}")
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    dataset = DatasetDict({"train": Dataset.from_json(script_args.dataset_name)}) if script_args.dataset_name.endswith((".json", ".jsonl")) else load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    if script_args.max_train_samples is not None:
        m = min(int(script_args.max_train_samples), len(dataset[script_args.dataset_train_split]))
        dataset[script_args.dataset_train_split] = dataset[script_args.dataset_train_split].select(range(m))
        print(f"[Data] Using first {m} training samples")
    injector = WeakSubquestionInjector(script_args) if script_args.enable_subquestions else None
    if script_args.debug_subquestion_preview:
        print_subquestion_preview(dataset[script_args.dataset_train_split], injector, script_args.debug_preview_max_samples)
        return

    def make_conversation_image_and_video(example):
        return {
            "prompt": [{"role": "user", "content": [{"type": example["data_type"]}, {"type": "text", "text": build_question_text(example, injector)}]}],
            "subquestion_reward_scale": float(script_args.subquestion_reward_scale),
            "subquestion_reward_min_overlap": int(script_args.subquestion_reward_min_overlap),
        }

    dataset = dataset.map(make_conversation_image_and_video)
    trainer_cls = Qwen2VLGRPOTrainer
    print("using: ", trainer_cls)
    trainer = trainer_cls(model=model_args.model_name_or_path, reward_funcs=reward_funcs, args=training_args, script_args=script_args, train_dataset=dataset[script_args.dataset_train_split], eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None, peft_config=get_peft_config(model_args), attn_implementation=model_args.attn_implementation, max_pixels=script_args.max_pixels, min_pixels=script_args.min_pixels)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint) if training_args.resume_from_checkpoint is not None else trainer.train()
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
