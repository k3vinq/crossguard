#!/bin/bash
# Dataset preparation helper script
# Helps organize contracts into proper directory structure

set -e

echo "=================================="
echo "CrossGuard Dataset Preparation"
echo "=================================="

usage() {
    echo ""
    echo "Usage: $0 [organize|stats|validate]"
    echo ""
    echo "Commands:"
    echo "  organize  - Organize contracts by vulnerability type"
    echo "  stats     - Show dataset statistics"
    echo "  validate  - Validate dataset structure"
    echo ""
    exit 1
}

organize_dataset() {
    echo ""
    echo "Organizing dataset..."
    echo ""
    echo "Expected structure:"
    echo "  data/"
    echo "    ├── train/"
    echo "    │   ├── reentrancy/"
    echo "    │   │   └── *.sol"
    echo "    │   ├── replay_attack/"
    echo "    │   └── ..."
    echo "    ├── val/"
    echo "    └── test/"
    echo ""
    echo "Place your .sol files in the appropriate directories."
    echo "Contracts should be named with their vulnerability type."
    echo ""
}

show_stats() {
    echo ""
    echo "Dataset Statistics:"
    echo ""
    
    for split in train val test; do
        split_dir="data/$split"
        if [ -d "$split_dir" ]; then
            echo "[$split]"
            total=0
            for vuln_dir in "$split_dir"/*; do
                if [ -d "$vuln_dir" ]; then
                    vuln_name=$(basename "$vuln_dir")
                    count=$(find "$vuln_dir" -name "*.sol" | wc -l)
                    total=$((total + count))
                    echo "  $vuln_name: $count contracts"
                fi
            done
            echo "  Total: $total contracts"
            echo ""
        else
            echo "[$split] - not found"
            echo ""
        fi
    done
}

validate_dataset() {
    echo ""
    echo "Validating dataset structure..."
    echo ""
    
    errors=0
    
    # Check if data directory exists
    if [ ! -d "data" ]; then
        echo "✗ data/ directory not found"
        errors=$((errors + 1))
    else
        echo "✓ data/ directory exists"
    fi
    
    # Check splits
    for split in train val test; do
        split_dir="data/$split"
        if [ ! -d "$split_dir" ]; then
            echo "✗ $split_dir/ not found"
            errors=$((errors + 1))
        else
            echo "✓ $split_dir/ exists"
            
            # Count contracts
            count=$(find "$split_dir" -name "*.sol" 2>/dev/null | wc -l)
            if [ $count -eq 0 ]; then
                echo "  ⚠  Warning: No .sol files found in $split_dir/"
            else
                echo "  ✓ Found $count .sol files"
            fi
        fi
    done
    
    echo ""
    if [ $errors -eq 0 ]; then
        echo "✓ Dataset structure is valid"
    else
        echo "✗ Found $errors error(s)"
        echo ""
        echo "To fix, run: mkdir -p data/train data/val data/test"
    fi
}

# Main
case ${1:-help} in
    organize)
        organize_dataset
        ;;
    stats)
        show_stats
        ;;
    validate)
        validate_dataset
        ;;
    help|*)
        usage
        ;;
esac
