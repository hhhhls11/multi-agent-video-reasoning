# Multi-Agent Video Reasoning

Multi-Agent Video Reasoning is a research codebase for evidence-guided reasoning in video multimodal question answering. It combines a lightweight question routing agent, a video evidence construction agent, and an SFT/GRPO policy reasoning stage.

The repository is intentionally compact: source code, scripts, and reusable configs are included; datasets, checkpoints, generated results, cache files, and local cluster outputs are excluded.

## Features

- Question routing for Descriptive, Temporal, and Causal video QA samples.
- Evidence-oriented sub-question generation for Temporal and Causal questions.
- SFT and GRPO-style policy reasoning built on Qwen2.5-VL/Open-R1 style components.
- Single-process multi-GPU benchmark evaluation with resumable JSON outputs.
- Repository layout designed for GitHub publication and future collaboration.

## Project Structure

```text
project/
|-- README.md
|-- LICENSE
|-- CONTRIBUTING.md
|-- Makefile
|-- pyproject.toml
|-- requirements.txt
|-- setup.cfg
|-- configs/
|   `-- rl/
|       |-- ddp.yaml
|       |-- qwen2vl_sft_config.yaml
|       |-- zero2.yaml
|       `-- zero3.yaml
|-- docs/
|   `-- architecture.md
|-- scripts/
|   |-- data/
|   |-- evaluation/
|   |-- question_routing/
|   |-- training/
|   `-- video_evidence/
`-- src/
    |-- multi_agent_video_qa/
    |   |-- question_routing/
    |   |-- video_evidence/
    |   `-- rl/
```

## Installation

Python 3.10+ is recommended. GPU training requires a CUDA/PyTorch environment compatible with your cluster.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[video,data]"
```

You can also run:

```bash
bash scripts/setup_env.sh
```

## Usage

### 1. Question Routing Agent

Prepare routing data from `routing_task_type_results.csv`, then train and evaluate the ModernBERT classifier:

```bash
python -m multi_agent_video_qa.question_routing.prepare_routing_dataset
bash scripts/question_routing/run_question_routing_agent.sh
```

Important environment variables:

- `ROUTING_DATA_DIR`: directory containing `train.jsonl` and `test.jsonl`.
- `MODEL_NAME_OR_PATH`: Hugging Face model ID or local model path. Defaults to `answerdotai/ModernBERT-base`.
- `OUTPUT_DIR`: classifier output directory.
- `RESULTS_FILE`: evaluation metrics output path.

### 2. Video Evidence Construction Agent

Run sharded evidence construction:

```bash
bash scripts/video_evidence/run_video_evidence_construction.sh
```

Important environment variables:

- `MODEL_PATH`: Hugging Face model ID or local Qwen2.5-VL model path.
- `CLASSIFIER_MODEL_DIR`: trained question routing classifier.
- `DATASET_FILE`: input Video-R1-style JSON dataset.
- `DATASET_DIR`: root directory containing video files.
- `OUTPUT_DIR`: generated evidence-construction and enhanced dataset output directory.

The generated `video_qa_with_evidence_subquestions.json` keeps all samples. Temporal and Causal samples with reliable evidence sub-questions carry the `sub_questions` field, while other samples remain available for the regular training objective.

### 3. Policy Reasoning RL Agent

Training scripts and the canonical evaluation command are grouped under:

```text
scripts/data/
scripts/training/
scripts/evaluation/
configs/rl/
```

Before running them, inspect and update model, dataset, and output paths through environment variables or script arguments.

Model arguments accept Hugging Face model IDs such as `Qwen/Qwen2.5-VL-7B-Instruct` or local model directories. For SFT and GRPO, set `DATASET_NAME` to a compatible Hugging Face dataset repository such as `your-org/video-qa-sft`, or set `DATASET_JSON` to a local JSON/JSONL file for backward compatibility. Video evidence construction still requires a local `DATASET_DIR` for media files referenced by the JSON records.

Run the canonical benchmark evaluation with:

```bash
bash scripts/evaluation/run_benchmark_evaluation.sh
```

This command calls `scripts/evaluation/tools/benchmark_evaluator.py`, writes `results.json` and `summary.json`, and uses `DEVICE_MAP=auto` by default so one model instance can be spread across the visible GPUs.

## Development

Run a syntax-level verification:

```bash
make compile
```

Run formatting/lint checks if development dependencies are installed:

```bash
make quality
```

## Data and Checkpoints

Do not commit large or generated artifacts. The following should stay local:

- datasets and downloaded benchmark videos
- model checkpoints and tokenizer files
- generated enhanced datasets
- logs, `wandb/`, `runs/`, and temporary outputs

The `.gitignore` file already excludes these paths and common model artifact formats.

## License

This project is released under the Apache License 2.0. Some policy reasoning components are adapted from Apache-licensed Open-R1/R1-V style code; keep attribution notices in adapted files.
