#!/bin/bash
# Run testing/evaluation

echo "Starting CrossGuard Testing..."
echo "==============================="

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "Virtual environment activated"
fi

# Create results directory
mkdir -p results

# Check if model file is provided as argument
if [ -z "$1" ]; then
    echo "Usage: ./run_testing.sh <model_file> [fusion_model_file]"
    echo "Example: ./run_testing.sh models/checkpoints/model_20241015_120000.pt"
    exit 1
fi

MODEL_FILE=$1
FUSION_FILE=$2

# Run testing
if [ -z "$FUSION_FILE" ]; then
    python scripts/test.py \
        --config default \
        --model "$MODEL_FILE" \
        --dataset crosschain \
        --data-dir data \
        --output-dir results \
        --detailed \
        --verbose
else
    python scripts/test.py \
        --config default \
        --model "$MODEL_FILE" \
        --fusion-model "$FUSION_FILE" \
        --dataset crosschain \
        --data-dir data \
        --output-dir results \
        --detailed \
        --verbose
fi

echo "==============================="
echo "Testing completed!"
