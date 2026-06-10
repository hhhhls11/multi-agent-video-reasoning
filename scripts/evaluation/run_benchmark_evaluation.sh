#!/bin/bash
set -eo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME:-video-qa}"
fi

if [ -n "${CONDA_PREFIX:-}" ]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  CUDNN_LIB_DIR="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cudnn/lib"
  if [ -d "$CUDNN_LIB_DIR" ]; then
    export LD_LIBRARY_PATH="$CUDNN_LIB_DIR:$LD_LIBRARY_PATH"
  fi
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
export VIDEO_READER_BACKEND="${VIDEO_READER_BACKEND:-decord}"
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-$VIDEO_READER_BACKEND}"

RUN_ID="${RUN_ID:-benchmark_$(date +%Y-%m-%d-%H-%M-%S)}"
export TMPDIR="${TMPDIR:-/tmp/$USER/video_qa_${RUN_ID}_$$}"
mkdir -p "$TMPDIR"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export TEMPDIR="$TMPDIR"
export TRITON_CACHE_DIR="$TMPDIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor-cache"
export XDG_CACHE_HOME="$TMPDIR/xdg-cache"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATASET_JSON="${DATASET_JSON:-$PROJECT_ROOT/data/evaluation/eval.json}"
MEDIA_ROOT="${MEDIA_ROOT:-$PROJECT_ROOT/data/media}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/evaluation/$RUN_ID}"

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_SAMPLES="${NUM_SAMPLES:-0}"
TEMPERATURE="${TEMPERATURE:-0.1}"
TOP_P="${TOP_P:-0.001}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
MAX_PIXELS="${MAX_PIXELS:-501760}"
MIN_PIXELS="${MIN_PIXELS:-3136}"
VIDEO_NFRAMES="${VIDEO_NFRAMES:-16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
DEVICE_MAP="${DEVICE_MAP:-auto}"

mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

python "$PROJECT_ROOT/scripts/evaluation/tools/benchmark_evaluator.py" \
  --model_path "$MODEL_PATH" \
  --dataset_json "$DATASET_JSON" \
  --media_root "$MEDIA_ROOT" \
  --output_json "$OUTPUT_DIR/results.json" \
  --summary_json "$OUTPUT_DIR/summary.json" \
  --batch_size "$BATCH_SIZE" \
  --num_samples "$NUM_SAMPLES" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --max_tokens "$MAX_TOKENS" \
  --max_pixels "$MAX_PIXELS" \
  --min_pixels "$MIN_PIXELS" \
  --video_nframes "$VIDEO_NFRAMES" \
  --attn_implementation "$ATTN_IMPLEMENTATION" \
  --video_reader_backend "$VIDEO_READER_BACKEND" \
  --device_map "$DEVICE_MAP"
