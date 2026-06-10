#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

export DEBUG_MODE="true" # Enable training logs for the supervised initialization stage.
export LOG_PATH="${LOG_PATH:-$PROJECT_ROOT/outputs/logs/sft_debug.log}"
mkdir -p "$(dirname "$LOG_PATH")"

OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/checkpoints/qwen25vl-cot-sft}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATASET_NAME="${DATASET_NAME:-${DATASET_JSON:-your-org/video-qa-sft}}"
export VIDEO_QA_MEDIA_ROOT="${VIDEO_QA_MEDIA_ROOT:-$PROJECT_ROOT/data/media}"
DS_CONFIG="${DS_CONFIG:-$PROJECT_ROOT/configs/rl/zero2.yaml}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" torchrun --nproc_per_node="$NPROC_PER_NODE" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12349" \
    "$PROJECT_ROOT/src/multi_agent_video_qa/rl/sft_video.py" \
    --output_dir "$OUTPUT_DIR" \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --dataset_name "$DATASET_NAME" \
    --deepspeed "$DS_CONFIG" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-6 \
    --logging_steps 1 \
    --bf16 \
    --report_to wandb \
    --gradient_checkpointing true \
    --attn_implementation "$ATTN_IMPLEMENTATION" \
    --num_train_epochs 1 \
    --run_name Qwen2.5-VL-7B-Video-cot-sft \
    --save_steps 1000 \
    --max_grad_norm 5 \
    --save_only_model true \
