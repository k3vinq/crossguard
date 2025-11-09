#!/bin/bash
# Run training with default configuration

echo "Starting CrossGuard Training..."
echo "================================"

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "Virtual environment activated"
fi

# Create necessary directories
mkdir -p models/checkpoints
mkdir -p logs/experiments
mkdir -p data/processed

# Run training
python scripts/train.py \
    --config default \
    --dataset crosschain \
    --data-dir data \
    --output-dir models/checkpoints \
    --verbose

echo "================================"
echo "Training completed!"
