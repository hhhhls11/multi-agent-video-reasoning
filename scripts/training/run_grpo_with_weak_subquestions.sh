#!/bin/bash
set -eo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
export PYTHONPATH="$WORKDIR/src:${PYTHONPATH:-}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29500}"
RUN_NAME="${RUN_NAME:-evidence-guided-grpo-$(date +%Y-%m-%d-%H-%M-%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKDIR/checkpoints/$RUN_NAME}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-20}"
SAVE_STEPS="${SAVE_STEPS:-300}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-50}"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME:-video-qa}"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TMPDIR="/tmp/$USER/video_qa_rl_${SLURM_JOB_ID:-manual}_$$"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export TEMPDIR="$TMPDIR"
export TRITON_CACHE_DIR="$TMPDIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor-cache"
export XDG_CACHE_HOME="$TMPDIR/xdg-cache"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"
if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  CUDNN_LIB_DIR="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
  if [ -d "$CUDNN_LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$CUDNN_LIB_DIR:$LD_LIBRARY_PATH"
  fi
fi
export TOKENIZERS_PARALLELISM=false

export MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
export DATASET_NAME="${DATASET_NAME:-${DATASET_JSON:-your-org/video-qa-grpo}}"
export MEDIA_ROOT="${MEDIA_ROOT:-$WORKDIR/data/media}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

mkdir -p "$OUTPUT_DIR"
cd "$WORKDIR"

torchrun \
  --nproc_per_node "$NPROC_PER_NODE" \
  --master_port "$MASTER_PORT" \
  "$WORKDIR/src/multi_agent_video_qa/rl/grpo.py" \
  --deepspeed "$WORKDIR/configs/rl/zero3.yaml" \
  --output_dir "$OUTPUT_DIR" \
  --model_name_or_path "$MODEL_NAME_OR_PATH" \
  --dataset_name "$DATASET_NAME" \
  --media_root "$MEDIA_ROOT" \
  --max_train_samples "$MAX_TRAIN_SAMPLES" \
  --enable_subquestions true \
  --reward_funcs accuracy format subq \
  --subquestion_plan_dropout 0.0 \
  --subquestion_max_items 3 \
  --subquestion_min_confidence 0.80 \
  --subquestion_reward_scale 0.10 \
  --subquestion_reward_min_overlap 1 \
  --inject_subquestions_for_types Temporal,Causal \
  --max_prompt_length 16384 \
  --max_completion_length 768 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-6 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --logging_steps 1 \
  --bf16 \
  --gradient_checkpointing true \
  --attn_implementation "$ATTN_IMPLEMENTATION" \
  --min_pixels 3136 \
  --max_pixels 501760 \
  --num_train_epochs 1 \
  --run_name "$RUN_NAME" \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_only_model false \
  --temporal true \
  --len_control true \
  --report_to none \
  --beta 0.04 \
  --max_grad_norm 5 \
  --temperature 1.0 \
  --num_generations 8 \
  --eval_strategy no
