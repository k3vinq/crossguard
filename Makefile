# Makefile for CrossGuard
# Provides convenient commands for common operations

.PHONY: help setup validate demo train test clean

help:
	@echo "CrossGuard Makefile"
	@echo ""
	@echo "Available commands:"
	@echo "  make setup      - Setup environment and install dependencies"
	@echo "  make validate   - Run validation and smoke tests"
	@echo "  make demo       - Run interactive demo"
	@echo "  make train      - Train model (quick mode)"
	@echo "  make train-full - Train model (full mode)"
	@echo "  make test       - Test trained model"
	@echo "  make stats      - Show dataset statistics"
	@echo "  make clean      - Clean generated files"
	@echo ""
	@echo "For more options, see SCRIPTS_README.md"

setup:
	@echo "Setting up CrossGuard..."
	@./setup.sh

validate:
	@echo "Validating CrossGuard installation..."
	@./validate.sh

demo:
	@echo "Running CrossGuard demo..."
	@python demo.py

train:
	@echo "Training CrossGuard (quick mode)..."
	@./train.sh quick

train-full:
	@echo "Training CrossGuard (full mode)..."
	@./train.sh full

test:
	@echo "Testing CrossGuard..."
	@./test.sh

stats:
	@echo "Dataset statistics..."
	@./prepare_data.sh stats

clean:
	@echo "Cleaning generated files..."
	@rm -rf output/models/* output/results/* logs/* cache/*
	@rm -rf __pycache__ src/__pycache__ src/*/__pycache__
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "✓ Cleaned"

# Development commands
.PHONY: lint format check-deps

lint:
	@echo "Running linter..."
	@python -m flake8 src/ scripts/ --max-line-length=120 || true

format:
	@echo "Formatting code..."
	@python -m black src/ scripts/ || true

check-deps:
	@echo "Checking dependencies..."
	@python run.py check

# Quick start commands
.PHONY: quickstart all

quickstart: setup validate demo
	@echo ""
	@echo "✓ Quickstart complete!"
	@echo ""
	@echo "Next steps:"
	@echo "  1. Prepare your dataset in data/train, data/val, data/test"
	@echo "  2. Run: make train"
	@echo "  3. Run: make test"

all: setup validate train test
	@echo ""
	@echo "✓ Full pipeline complete!"
