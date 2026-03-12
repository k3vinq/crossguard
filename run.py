#!/usr/bin/env python3
"""
CrossGuard Runner
Convenience script for common operations
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_smoke_test():
    """Run smoke tests"""
    print("Running smoke tests...")
    return subprocess.call([sys.executable, "scripts/smoke_test.py"])


def train_model(args):
    """Train model"""
    cmd = [
        sys.executable, "scripts/train_integrated.py",
        "--config", args.config,
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--device", args.device
    ]
    
    if args.n_episodes:
        cmd.extend(["--n-episodes", str(args.n_episodes)])
    
    print(f"Training with: {' '.join(cmd)}")
    return subprocess.call(cmd)


def test_model(args):
    """Test model"""
    cmd = [
        sys.executable, "scripts/test_integrated.py",
        "--model-dir", args.model_dir,
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
        "--device", args.device
    ]
    
    if args.n_episodes:
        cmd.extend(["--n-episodes", str(args.n_episodes)])
    
    print(f"Testing with: {' '.join(cmd)}")
    return subprocess.call(cmd)


def check_dependencies():
    """Check if dependencies are installed"""
    print("Checking dependencies...")
    
    required = [
        "torch",
        "transformers",
        "networkx",
        "yaml",
        "numpy",
        "sklearn"
    ]
    
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
            print(f"✓ {pkg}")
        except ImportError:
            print(f"✗ {pkg} (missing)")
            missing.append(pkg)
    
    # Check Slither
    try:
        import slither
        print("✓ slither-analyzer")
    except ImportError:
        print("✗ slither-analyzer (missing)")
        missing.append("slither-analyzer")
    
    if missing:
        print("\nMissing dependencies:")
        print("  pip install " + " ".join(missing))
        return 1
    else:
        print("\n✓ All dependencies installed")
        return 0


def main():
    parser = argparse.ArgumentParser(
        description='CrossGuard Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check installation
  python run.py check
  
  # Run smoke tests
  python run.py test-smoke
  
  # Train model
  python run.py train --data-dir data/train
  
  # Test model
  python run.py test --model-dir output/models/best_model --data-dir data/test
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Check command
    subparsers.add_parser('check', help='Check dependencies')
    
    # Smoke test command
    subparsers.add_parser('test-smoke', help='Run smoke tests')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--config', default='configs/default.yaml')
    train_parser.add_argument('--data-dir', required=True)
    train_parser.add_argument('--output-dir', default='output/models')
    train_parser.add_argument('--n-episodes', type=int)
    train_parser.add_argument('--device', default='cuda')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test model')
    test_parser.add_argument('--model-dir', required=True)
    test_parser.add_argument('--data-dir', required=True)
    test_parser.add_argument('--output-dir', default='output/results')
    test_parser.add_argument('--n-episodes', type=int)
    test_parser.add_argument('--device', default='cuda')
    
    args = parser.parse_args()
    
    if args.command == 'check':
        return check_dependencies()
    elif args.command == 'test-smoke':
        return run_smoke_test()
    elif args.command == 'train':
        return train_model(args)
    elif args.command == 'test':
        return test_model(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
