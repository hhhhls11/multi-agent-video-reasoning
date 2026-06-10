#!/bin/bash

# Run sharded video evidence construction.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODULE_DIR="$PROJECT_ROOT/src/multi_agent_video_qa/video_evidence"
cd "$PROJECT_ROOT" || exit 1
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

NUM_SHARDS=${NUM_SHARDS:-2}
NUM_SAMPLES=${NUM_SAMPLES:--1}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_ROOT/outputs/video_evidence/results_two_gpu"}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-VL-7B-Instruct"}
CLASSIFIER_MODEL_DIR=${CLASSIFIER_MODEL_DIR:-"$PROJECT_ROOT/outputs/question_routing/modernbert_classifier"}
DATASET_FILE=${DATASET_FILE:-"$PROJECT_ROOT/data/Video-R1-260k.json"}
DATASET_DIR=${DATASET_DIR:-"$PROJECT_ROOT/data/media"}
CONFIDENCE_THRESHOLD=${CONFIDENCE_THRESHOLD:-0.80}
SAVE_EVERY=${SAVE_EVERY:-500}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
USE_VIDEO_FRAMES_FLAG=${USE_VIDEO_FRAMES_FLAG:---use_video_frames}
GPU_IDS=${GPU_IDS:-0 1}

mkdir -p "$OUTPUT_DIR"

python - << 'PY'
import torch
print('[EnvCheck] cuda_available=', torch.cuda.is_available())
print('[EnvCheck] device_count=', torch.cuda.device_count())
PY

pids=()
idx=0
for gpu_id in $GPU_IDS; do
  if [ "$idx" -ge "$NUM_SHARDS" ]; then
    break
  fi

  worker_output_dir="$OUTPUT_DIR/shard_$idx"
  mkdir -p "$worker_output_dir"

  echo "[Launch] shard=$idx/$NUM_SHARDS gpu=$gpu_id output=$worker_output_dir"
  CUDA_VISIBLE_DEVICES=$gpu_id python "$MODULE_DIR/build_video_evidence_dataset.py" \
    --model_name_or_path "$MODEL_PATH" \
    --classifier_model_dir "$CLASSIFIER_MODEL_DIR" \
    --dataset_file "$DATASET_FILE" \
    --dataset_dir "$DATASET_DIR" \
    --num_samples "$NUM_SAMPLES" \
    --output_dir "$worker_output_dir" \
    --shard_id "$idx" \
    --num_shards "$NUM_SHARDS" \
    --confidence_threshold "$CONFIDENCE_THRESHOLD" \
    --save_every "$SAVE_EVERY" \
    --torch_dtype "$TORCH_DTYPE" \
    --bf16 \
    $USE_VIDEO_FRAMES_FLAG \
    > "$worker_output_dir/stdout.log" 2>&1 &

  pids+=("$!")
  idx=$((idx + 1))
done

if [ "${#pids[@]}" -eq 0 ]; then
  echo "[Error] No worker was launched"
  exit 1
fi

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

if [ "$status" -ne 0 ]; then
  echo "[Error] At least one shard failed. Check shard_*/stdout.log"
  exit "$status"
fi

echo "[Merge] All shards finished, merging outputs..."
python - <<'PY' "$OUTPUT_DIR" "$NUM_SHARDS"
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
num_shards = int(sys.argv[2])
all_results = []
all_records = []
base_container = None
base_has_results = False

for shard_id in range(num_shards):
    shard_dir = output_dir / f"shard_{shard_id}"
    results_path = shard_dir / f"evidence_construction_results_shard{shard_id}_of_{num_shards}.json"
    enhanced_path = shard_dir / f"video_qa_with_evidence_subquestions_shard{shard_id}_of_{num_shards}.json"

    if not results_path.exists():
        raise FileNotFoundError(f"Missing shard results: {results_path}")
    if not enhanced_path.exists():
        raise FileNotFoundError(f"Missing shard enhanced dataset: {enhanced_path}")

    with results_path.open("r", encoding="utf-8") as f:
        results_data = json.load(f)
    all_results.extend(results_data.get("results", []))

    with enhanced_path.open("r", encoding="utf-8") as f:
        enhanced_data = json.load(f)

    if isinstance(enhanced_data, dict) and "results" in enhanced_data:
        base_has_results = True
        if base_container is None:
            base_container = dict(enhanced_data)
        all_records.extend(enhanced_data.get("results", []))
    elif isinstance(enhanced_data, list):
        if base_container is None:
            base_container = []
        all_records.extend(enhanced_data)
    else:
        raise ValueError(f"Unsupported enhanced shard format: {enhanced_path}")

all_results.sort(key=lambda x: x.get("problem_id", float("inf")))
all_records.sort(key=lambda x: x.get("problem_id", float("inf")))

with (output_dir / "evidence_construction_results.json").open("w", encoding="utf-8") as f:
    json.dump({"results": all_results}, f, indent=2, ensure_ascii=False)

if base_has_results and isinstance(base_container, dict):
    merged_enhanced = dict(base_container)
    merged_enhanced["results"] = all_records
elif isinstance(base_container, list):
    merged_enhanced = all_records
else:
    merged_enhanced = {"results": all_records}

with (output_dir / "video_qa_with_evidence_subquestions.json").open("w", encoding="utf-8") as f:
    json.dump(merged_enhanced, f, indent=2, ensure_ascii=False)

print(f"[Merge] Saved merged results to {output_dir / 'evidence_construction_results.json'}")
print(f"[Merge] Saved merged enhanced dataset to {output_dir / 'video_qa_with_evidence_subquestions.json'}")
PY

echo "[Done] Video evidence construction completed."
