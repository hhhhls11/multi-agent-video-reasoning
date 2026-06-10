# Architecture

This project implements a compact multi-agent pipeline for evidence-guided video reasoning. The codebase is organized around three stages:

1. Question routing: classify each sample into Descriptive, Temporal, or Causal question types.
2. Video evidence construction: generate evidence-oriented sub-questions for Temporal and Causal samples.
3. Policy reasoning training: train and evaluate multimodal reasoning models with SFT and GRPO-style objectives.

## Directory Layout

- `src/multi_agent_video_qa/question_routing/`: ModernBERT-based routing data preparation, training, and evaluation.
- `src/multi_agent_video_qa/video_evidence/`: Qwen2.5-VL-based evidence sub-question construction and dataset enrichment.
- `src/multi_agent_video_qa/rl/`: SFT and GRPO training entry points plus the project-specific GRPO trainer.
- `scripts/`: shell entry points and standalone utilities grouped by workflow stage.
- `configs/rl/`: Accelerate and DeepSpeed configuration files used by training scripts.

## Data Flow

The expected workflow is:

```text
raw Video-R1-style data
  -> question routing dataset preparation
  -> routing model training and evaluation
  -> video evidence construction
  -> enhanced video QA dataset
  -> SFT or GRPO policy reasoning training
  -> benchmark evaluation
```

The evidence-construction stage keeps all original samples. Samples with reliable Temporal or Causal evidence sub-questions receive a `sub_questions` field; other samples remain in the dataset and can still be used by the regular training objective.

## Design Notes

The repository keeps source code, reusable configs, and runnable scripts under version control. Large datasets, model checkpoints, generated outputs, logs, and local experiment artifacts should remain outside Git or be ignored by `.gitignore`.
