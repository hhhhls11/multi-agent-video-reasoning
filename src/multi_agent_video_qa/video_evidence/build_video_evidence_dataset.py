# Copyright 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Build evidence-oriented sub-question annotations for video QA samples.
"""

import os
import json
import gc
import argparse
import torch
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, field
try:
    from .video_evidence_subquestion_builder import Qwen25VLEvidenceSubquestionBuilder
except ImportError:  # Allows direct execution of this file during ad-hoc experiments.
    from video_evidence_subquestion_builder import Qwen25VLEvidenceSubquestionBuilder
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

# Question routing labels used throughout the thesis framework.
LABEL2ID = {"Descriptive": 0, "Temporal": 1, "Causal": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


@dataclass
class TestArguments:
    """Arguments for sharded video evidence construction."""
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        metadata={"help": "Hugging Face model ID or local model path"}
    )
    classifier_model_dir: str = field(
        default="outputs/question_routing/modernbert_classifier",
        metadata={"help": "Path to the trained question routing classifier"}
    )
    dataset_file: str = field(
        default="data/Video-R1-260k.json",
        metadata={"help": "Input video QA dataset in JSON format"}
    )
    dataset_dir: str = field(
        default="data/media",
        metadata={"help": "Root directory containing video files"}
    )
    num_samples: int = field(
        default=50,
        metadata={"help": "Number of samples to process; <=0 means all samples"}
    )
    output_dir: str = field(
        default="./results",
        metadata={"help": "Output directory"}
    )
    shard_id: int = field(
        default=0,
        metadata={"help": "Current shard index, starting from 0"}
    )
    num_shards: int = field(
        default=1,
        metadata={"help": "Total number of shards"}
    )
    bf16: bool = field(
        default=False,
        metadata={"help": "Use bfloat16 where supported"}
    )
    torch_dtype: str = field(
        default="float32",
        metadata={"help": "Torch dtype"}
    )
    confidence_threshold: float = field(
        default=0.80,
        metadata={"help": "Minimum routing confidence required for sub-question generation"}
    )
    use_video_frames: bool = field(
        default=True,
        metadata={"help": "Whether to pass sampled video frames to the evidence construction model"}
    )
    save_every: int = field(
        default=500,
        metadata={"help": "Flush intermediate chunks every N samples; <=0 writes only final files"}
    )


class VideoEvidenceDatasetBuilder:
    """Sharded processor for video evidence sub-question generation."""
    
    def __init__(self, args: TestArguments):
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dir = Path(args.dataset_dir)
        self.results = []
        self.enhanced_records = []
        self.results_buffer = []
        self.enhanced_records_buffer = []
        self.flush_count = 0
        self.processed_count = 0
        self.dataset_container = None
        self.dataset_has_results_key = False
        
        # Load the video evidence construction model.
        print(f"[Info] Loading evidence sub-question builder from {args.model_name_or_path}...")
        self.evidence_builder = Qwen25VLEvidenceSubquestionBuilder(
            args.model_name_or_path,
            use_video_frames=args.use_video_frames
        )
        
        # Load the question routing classifier.
        print(f"[Info] Loading classifier from {args.classifier_model_dir}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_tokenizer = AutoTokenizer.from_pretrained(args.classifier_model_dir)
        self.classifier = AutoModelForSequenceClassification.from_pretrained(args.classifier_model_dir)
        self.classifier.to(self.device)
        self.classifier.eval()
        print(f"[Info] Classifier loaded successfully")
    
    def load_dataset(self, dataset_file: str, num_samples: int = None) -> List[Dict[str, Any]]:
        """Load and optionally shard the input dataset."""
        print(f"[Info] Loading dataset from {dataset_file}")

        with open(dataset_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.dataset_container = data

        # Support both raw lists and {"results": [...]} containers.
        if isinstance(data, dict) and "results" in data:
            self.dataset_has_results_key = True
            all_cases = data["results"]
        elif isinstance(data, list):
            self.dataset_has_results_key = False
            all_cases = data
        else:
            raise ValueError("Unsupported dataset format")

        total_cases = len(all_cases)
        num_shards = max(1, int(self.args.num_shards))
        shard_id = int(self.args.shard_id)
        if shard_id < 0 or shard_id >= num_shards:
            raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")

        shard_start = total_cases * shard_id // num_shards
        shard_end = total_cases * (shard_id + 1) // num_shards
        test_cases = all_cases[shard_start:shard_end]

        if num_samples is not None and num_samples > 0:
            test_cases = test_cases[:num_samples]

        print(
            f"[Info] Loaded shard {shard_id + 1}/{num_shards}: "
            f"global_range=[{shard_start}, {shard_end}), shard_samples={len(test_cases)}"
        )
        return test_cases
    
    def _append_result_buffers(self, enhanced_case: Dict[str, Any], test_result: Dict[str, Any] = None):
        self.enhanced_records_buffer.append(enhanced_case)
        if test_result is not None:
            self.results_buffer.append(test_result)
        self.processed_count += 1
        self._maybe_flush_buffers()

    def _chunk_dir(self) -> Path:
        chunk_dir = self.output_dir / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        return chunk_dir

    def _write_chunk(self):
        if not self.enhanced_records_buffer and not self.results_buffer:
            return

        chunk_id = self.flush_count
        chunk_dir = self._chunk_dir()
        results_chunk_path = chunk_dir / f"evidence_construction_results_chunk_{chunk_id:06d}.json"
        enhanced_chunk_path = chunk_dir / f"enhanced_records_chunk_{chunk_id:06d}.json"

        sorted_results = sorted(self.results_buffer, key=lambda x: x.get("problem_id", float("inf")))
        sorted_records = sorted(self.enhanced_records_buffer, key=lambda x: x.get("problem_id", float("inf")))

        with open(results_chunk_path, "w", encoding="utf-8") as f:
            json.dump({"results": sorted_results}, f, indent=2, ensure_ascii=False)
        with open(enhanced_chunk_path, "w", encoding="utf-8") as f:
            json.dump({"results": sorted_records}, f, indent=2, ensure_ascii=False)

        self.flush_count += 1
        self.results_buffer.clear()
        self.enhanced_records_buffer.clear()
        gc.collect()

        print(f"[Info] Flushed chunk {chunk_id} at processed={self.processed_count}")

    def _maybe_flush_buffers(self, force: bool = False):
        save_every = int(getattr(self.args, "save_every", 0) or 0)
        if force:
            self._write_chunk()
            return
        if save_every > 0 and self.processed_count > 0 and self.processed_count % save_every == 0:
            self._write_chunk()

    def run_tests(self, test_cases: List[Dict[str, Any]]):
        """Generate evidence sub-questions for routed video QA samples."""
        print("\n" + "="*80)
        print("Video Evidence Sub-question Construction")
        print("="*80)
        print(f"Total samples: {len(test_cases)}")
        print("="*80 + "\n")

        progress_bar = tqdm(test_cases, total=len(test_cases), desc="Decomposing", unit="sample")

        for idx, test_case in enumerate(progress_bar, 1):
            problem_id = test_case.get('problem_id', 'N/A')
            problem_type = test_case.get('problem_type', 'N/A')
            problem = test_case.get('problem', 'N/A')[:100]
            data_type = test_case.get('data_type', '')
            enhanced_case = dict(test_case)
            enhanced_case["question_type"] = ""
            enhanced_case["classification_confidence"] = 0.0
            enhanced_case["sub_questions"] = []

            print(f"[{idx}/{len(test_cases)}] Problem ID: {problem_id}")
            print(f"  Type: {problem_type}")
            print(f"  Question: {problem}...")
            
            # The thesis enhancement is defined for video samples only.
            if data_type != 'video':
                print(f"  [Skip] Non-video data (type: {data_type})")
                self._append_result_buffers(enhanced_case)
                print()
                continue
            
            # Resolve the video path.
            video_path = test_case.get('path')
            if not video_path:
                print(f"  [Error] Video path not found")
                self._append_result_buffers(enhanced_case)
                print()
                continue
            
            # Build the absolute path under the configured media root.
            full_video_path = str(self.dataset_dir / video_path.lstrip('/'))
            
            # Skip missing videos while preserving the original record.
            if not Path(full_video_path).exists():
                print(f"  [Warning] Video file not found: {full_video_path}")
                self._append_result_buffers(enhanced_case)
                print()
                continue
            
            # Route the question into Descriptive, Temporal, or Causal.
            try:
                inputs = self.classifier_tokenizer(
                    test_case.get('problem', ''),
                    max_length=256,
                    truncation=True,
                    return_tensors="pt"
                )
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)

                with torch.no_grad():
                    outputs = self.classifier(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                    logits = outputs.logits
                    probs = torch.softmax(logits, dim=-1)
                    pred_label_id = probs.argmax(dim=-1).item()
                    predicted_type = ID2LABEL[pred_label_id]
                    confidence = probs[0, pred_label_id].item()

                threshold = self.args.confidence_threshold
                if confidence >= threshold:
                    task_type = predicted_type
                    system_prompt = None
                    route = "typed"
                    print(f"  [Router] Predicted: {predicted_type} (confidence: {confidence:.2%}) -> build evidence prompt")
                else:
                    task_type = predicted_type
                    system_prompt = None
                    route = "direct_solver"
                    print(f"  [Router] Predicted: {predicted_type} (confidence: {confidence:.2%}) < {threshold:.2f} -> skip evidence construction")
            except Exception as e:
                print(f"  [Warning] Question routing failed: {e}, skip evidence construction")
                predicted_type = "Unknown"
                confidence = 0.0
                task_type = "Unknown"
                system_prompt = None
                route = "direct_solver"
            
            # Generate evidence sub-questions only for high-confidence Temporal/Causal samples.
            try:
                if route == "direct_solver":
                    result = {"plan": [], "raw_response": "[Skipped] Low routing confidence"}
                    print("  [Skip] Low routing confidence -> no evidence sub-questions")
                elif route == "typed" and task_type == "Descriptive":
                    result = {"plan": [], "raw_response": "[Skipped] Descriptive type"}
                    print("  [Skip] Descriptive type -> no evidence sub-questions")
                else:
                    result = self.evidence_builder.build_subquestions(
                        task_type=task_type,
                        query=test_case.get('problem', ''),
                        video_path=full_video_path,
                        system_prompt=system_prompt
                    )
                
                sub_questions = []
                if route == "typed" and confidence >= self.args.confidence_threshold:
                    enhanced_case["question_type"] = task_type
                enhanced_case["classification_confidence"] = confidence
                if result['plan']:
                    for step in result['plan']:
                        if isinstance(step, dict):
                            question = str(step.get('question', '')).strip()
                        else:
                            question = str(step).strip()
                        if question:
                            sub_questions.append(question)
                enhanced_case["sub_questions"] = sub_questions

                # Save routing and evidence-construction outputs.
                test_result = {
                    "problem_id": problem_id,
                    "problem": test_case.get('problem'),
                    "problem_type": test_case.get('problem_type'),
                    "question_type": enhanced_case["question_type"],
                    "predicted_type": predicted_type,
                    "classification_confidence": confidence,
                    "routing": route,
                    "data_type": data_type,
                    "path": video_path,
                    "sub_questions": sub_questions,
                    "plan": result['plan'],
                    "raw_response": result['raw_response'][:500]
                }
                self._append_result_buffers(enhanced_case, test_result)
                
                # Print a compact sample-level summary.
                print(f"  [Success] Evidence construction completed")
                print(f"  Sub-questions: {len(result['plan'])}")
                if result['plan']:
                    for step in result['plan']:
                        if isinstance(step, dict):
                            q = step.get('question', 'N/A')[:80]
                            print(f"    - {q}...")
                        else:
                            print(f"    - {str(step)[:80]}")
                
            except KeyboardInterrupt:
                print(f"  [Interrupted] User interrupted")
                break
            except Exception as e:
                print(f"  [Error] Evidence construction failed: {e}")
                self._append_result_buffers(enhanced_case)
            
            print()

        self._maybe_flush_buffers(force=True)
    
    def _load_all_results(self) -> List[Dict[str, Any]]:
        merged = []
        chunk_dir = self._chunk_dir()
        for chunk_path in sorted(chunk_dir.glob("evidence_construction_results_chunk_*.json")):
            with open(chunk_path, "r", encoding="utf-8") as f:
                chunk_data = json.load(f)
            merged.extend(chunk_data.get("results", []))
        merged.sort(key=lambda x: x.get("problem_id", float("inf")))
        return merged

    def _load_all_enhanced_records(self) -> List[Dict[str, Any]]:
        merged = []
        chunk_dir = self._chunk_dir()
        for chunk_path in sorted(chunk_dir.glob("enhanced_records_chunk_*.json")):
            with open(chunk_path, "r", encoding="utf-8") as f:
                chunk_data = json.load(f)
            merged.extend(chunk_data.get("results", []))
        merged.sort(key=lambda x: x.get("problem_id", float("inf")))
        return merged

    def generate_report(self):
        """Generate a report for the evidence construction pass."""
        report_path = self.output_dir / "evaluation_report.txt"
        all_results = self._load_all_results()
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("="*80 + "\n")
            f.write("Video Evidence Sub-question Construction Report\n")
            f.write("="*80 + "\n\n")
            
            # Aggregate statistics.
            total_tests = len(all_results)
            f.write(f"Total tests: {total_tests}\n")
            f.write(f"Successful: {total_tests}\n\n")
            
            # Statistics by original benchmark problem type.
            f.write("Statistics by benchmark problem type:\n")
            f.write("-" * 80 + "\n")
            
            task_types = {}
            for result in all_results:
                task_type = result['problem_type']
                if task_type not in task_types:
                    task_types[task_type] = {"count": 0, "total_steps": 0}
                
                task_types[task_type]["count"] += 1
                task_types[task_type]["total_steps"] += len(result['plan'])
            
            for task_type, stats in task_types.items():
                avg_steps = stats["total_steps"] / stats["count"] if stats["count"] > 0 else 0
                f.write(f"\n{task_type}:\n")
                f.write(f"  Samples: {stats['count']}\n")
                f.write(f"  Avg sub-questions: {avg_steps:.1f}\n")
            
            # Detailed sample-level results.
            f.write("\n" + "="*80 + "\n")
            f.write("Detailed Results\n")
            f.write("="*80 + "\n\n")
            
            for i, result in enumerate(all_results, 1):
                f.write(f"Sample {i}: {result['problem'][:100]}\n")
                f.write(f"  Problem ID: {result['problem_id']}\n")
                f.write(f"  Task Type: {result['problem_type']}\n")
                f.write(f"  Predicted Type: {result.get('predicted_type', 'N/A')}\n")
                f.write(f"  Confidence: {result.get('classification_confidence', 0.0):.2%}\n")
                f.write(f"  Routing: {result.get('routing', 'N/A')}\n")
                f.write(f"  Video Path: {result['path']}\n")
                f.write(f"  Sub-questions: {len(result['plan'])}\n")
                
                if result['plan']:
                    f.write(f"  Plan:\n")
                    for step in result['plan']:
                        if isinstance(step, dict):
                            f.write(f"    - {step.get('question', 'N/A')}\n")
                        else:
                            f.write(f"    - {step}\n")
                
                f.write("\n")
        
        print(f"[Info] Report saved to {report_path}")
    
    def _shard_suffix(self) -> str:
        return f"_shard{self.args.shard_id}_of_{self.args.num_shards}"

    def save_results(self):
        """Save detailed routing and evidence-construction results."""
        results_path = self.output_dir / f"evidence_construction_results{self._shard_suffix()}.json"
        sorted_results = self._load_all_results()
        
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump({"results": sorted_results}, f, indent=2, ensure_ascii=False)
        
        print(f"[Info] Results saved to {results_path}")

    def save_enhanced_dataset(self):
        """Save the enhanced dataset while preserving the input JSON shape."""
        enhanced_path = self.output_dir / f"video_qa_with_evidence_subquestions{self._shard_suffix()}.json"
        sorted_records = self._load_all_enhanced_records()

        if self.dataset_has_results_key and isinstance(self.dataset_container, dict):
            enhanced_data = dict(self.dataset_container)
            enhanced_data["results"] = sorted_records
        elif isinstance(self.dataset_container, list):
            enhanced_data = sorted_records
        else:
            enhanced_data = {"results": sorted_records}

        with open(enhanced_path, "w", encoding="utf-8") as f:
            json.dump(enhanced_data, f, indent=2, ensure_ascii=False)

        print(f"[Info] Enhanced dataset saved to {enhanced_path}")


def main():
    parser = argparse.ArgumentParser(description="Build video evidence sub-question annotations")
    
    # Runtime arguments.
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--classifier_model_dir", type=str, default="outputs/question_routing/modernbert_classifier")
    parser.add_argument("--dataset_file", type=str, default="data/Video-R1-260k.json")
    parser.add_argument("--dataset_dir", type=str, default="data/media")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--torch_dtype", type=str, default="float32")
    parser.add_argument("--confidence_threshold", type=float, default=0.80)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--use_video_frames", dest="use_video_frames", action="store_true")
    parser.add_argument("--no_use_video_frames", dest="use_video_frames", action="store_false")
    parser.set_defaults(use_video_frames=True)
    
    args = parser.parse_args()

    if args.num_shards <= 0:
        print(f"[Error] num_shards must be positive, got: {args.num_shards}")
        return
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        print(f"[Error] shard_id must be in [0, {args.num_shards - 1}], got: {args.shard_id}")
        return
    
    # Validate input paths before loading large models.
    if not Path(args.dataset_file).exists():
        print(f"[Error] Dataset file not found: {args.dataset_file}")
        return

    if not Path(args.classifier_model_dir).exists():
        print(f"[Error] Classifier model directory not found: {args.classifier_model_dir}")
        return
    
    if not Path(args.dataset_dir).exists():
        print(f"[Error] Dataset directory not found: {args.dataset_dir}")
        return
    
    # Create the evidence construction processor.
    builder = VideoEvidenceDatasetBuilder(args)
    
    # Load and shard the dataset.
    test_cases = builder.load_dataset(args.dataset_file, num_samples=args.num_samples)
    
    # Build evidence sub-question annotations.
    builder.run_tests(test_cases)
    
    # Save reports and enhanced outputs.
    builder.generate_report()
    builder.save_results()
    builder.save_enhanced_dataset()
    
    print("\n[Info] Evidence construction completed!")


if __name__ == "__main__":
    main()
