#!/bin/bash

# Train and evaluate the question routing classifier.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODULE_DIR="$PROJECT_ROOT/src/multi_agent_video_qa/question_routing"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME:-video-qa}"
fi

export TMPDIR="${TMPDIR:-/tmp}"

ROUTING_DATA_DIR=${ROUTING_DATA_DIR:-"$PROJECT_ROOT/data/routing"}
TRAIN_DATA="$ROUTING_DATA_DIR/train.jsonl"
TEST_DATA="$ROUTING_DATA_DIR/test.jsonl"
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_ROOT/outputs/question_routing/modernbert_classifier"}
RESULTS_FILE=${RESULTS_FILE:-"$PROJECT_ROOT/outputs/question_routing/eval_results.json"}
MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-"answerdotai/ModernBERT-base"}

mkdir -p "$OUTPUT_DIR"

echo "Question Routing Agent Training"
echo "Model:      $MODEL_NAME_OR_PATH"
echo "Train data: $TRAIN_DATA"
echo "Output:     $OUTPUT_DIR"

# Step 1: Verify dataset exists
echo ""
echo "Step 1: Verifying dataset..."
if [ ! -f "$TRAIN_DATA" ]; then
    echo "Error: Training data not found at $TRAIN_DATA"
    echo "Please run: python -m multi_agent_video_qa.question_routing.prepare_routing_dataset"
    exit 1
fi
echo "Train: $TRAIN_DATA"
echo "Test:  $TEST_DATA"

# Step 2: Train
echo ""
echo "Step 2: Starting ModernBERT classification training..."
python "$MODULE_DIR/train_question_routing_agent.py" \
    --train_file "$TRAIN_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME_OR_PATH" \
    --epochs 5 \
    --batch_size 32 \
    --lr 1e-5 \
    --max_length 256

if [ ! -f "$OUTPUT_DIR/config.json" ]; then
    echo "Error: Model checkpoint not found at $OUTPUT_DIR"
    exit 1
fi

# Step 3: Evaluate
echo ""
echo "Step 3: Evaluating on test set..."
python "$MODULE_DIR/evaluate_question_routing_agent.py" \
    --model_dir "$OUTPUT_DIR" \
    --test_file "$TEST_DATA" \
    --output_file "$RESULTS_FILE" \
    --max_length 256

echo ""
echo "============================================================"
echo " All done!"
echo "============================================================"
echo "  Fine-tuned model : $OUTPUT_DIR/"
echo "  Eval metrics     : $RESULTS_FILE"
echo "============================================================"
