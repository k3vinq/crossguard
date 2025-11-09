#!/usr/bin/env python3
"""
CrossGuard Main Pipeline
Main entry point for training and evaluation
"""

import argparse
import logging
import torch
from pathlib import Path

from src import setup_logger, ConfigLoader
from src.data_preparation import ContractCleaner, ContractTokenizer
from src.feature_extraction import (
    StructuralFeatureExtractor, TextualFeatureExtractor, InteractionFeatureExtractor
)
from src.fusion import MultiModalFeatureFusion
from src.classification import FewShotLearner
from src.evaluation import VulnerabilityMetrics
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description="CrossGuard: Cross-Chain Vulnerability Detection")
    parser.add_argument("--config", default="default", help="Configuration file name")
    parser.add_argument("--mode", choices=["train", "test", "eval"], default="train", help="Operation mode")
    parser.add_argument("--dataset", choices=["crosschain", "smartbugs"], default="crosschain", help="Dataset to use")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--model", default=None, help="Path to trained model (for test/eval)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logger("crossguard.main", level=log_level)
    
    logger.info("Starting CrossGuard pipeline...")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Config: {args.config}")
    
    # Load configuration
    config_loader = ConfigLoader()
    try:
        config = config_loader.load_config(args.config)
        logger.info("Configuration loaded successfully")
    except FileNotFoundError:
        logger.error(f"Configuration file {args.config}.yaml not found")
        return 1
    
    # Initialize components
    logger.info("Initializing components...")
    
    # Data preparation
    cleaner = ContractCleaner()
    tokenizer = ContractTokenizer(
        model_name=config['data']['tokenizer_model'],
        max_length=config['data']['max_length']
    )
    
    # Feature extractors
    structural_extractor = StructuralFeatureExtractor(
        hidden_dim=config['feature_extraction']['structural']['hidden_dim'],
        output_dim=config['feature_extraction']['structural']['output_dim']
    )
    
    textual_extractor = TextualFeatureExtractor(
        model_name=config['feature_extraction']['textual']['model_name'],
        max_length=config['feature_extraction']['textual']['max_length'],
        output_dim=config['feature_extraction']['textual']['output_dim']
    )
    
    interaction_extractor = InteractionFeatureExtractor(
        output_dim=config['feature_extraction']['interaction']['output_dim']
    )
    
    # Fusion and classification
    fusion = MultiModalFeatureFusion(
        feature_dim=config['fusion']['feature_dim'],
        hidden_dim=config['fusion']['hidden_dim']
    )
    
    learner = FewShotLearner(
        feature_dim=config['model']['feature_dim'],
        hidden_dim=config['model']['hidden_dim'],
        n_way=config['model']['n_way'],
        k_shot=config['model']['k_shot']
    )
    
    # Evaluation metrics
    metrics = VulnerabilityMetrics(
        class_names=config.get('vulnerability_classes', [])
    )
    
    if args.mode == "train":
        logger.info("Starting training mode...")
        # Delegate to training script. This keeps the CLI simple and reuses
        # the more-complete training pipeline implemented in scripts/train.py
        script = Path(__file__).parent / "scripts" / "train.py"
        if not script.exists():
            logger.error(f"Training script not found: {script}")
            return 1
        cmd = [sys.executable, str(script), "--config", args.config, "--dataset", args.dataset, "--data-dir", args.data_dir, "--output-dir", args.output_dir]
        if args.verbose:
            cmd.append("--verbose")

        logger.debug(f"Running training command: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            logger.error(f"Training script exited with code {result.returncode}")
            return result.returncode
        
    elif args.mode == "test":
        logger.info("Starting test mode...")
        # Delegate to testing script. Reuse scripts/test.py for evaluation.
        script = Path(__file__).parent / "scripts" / "test.py"
        if not script.exists():
            logger.error(f"Test script not found: {script}")
            return 1

        cmd = [sys.executable, str(script), "--config", args.config, "--dataset", args.dataset, "--data-dir", args.data_dir, "--output-dir", args.output_dir]
        if args.verbose:
            cmd.append("--verbose")
        # allow the user to pass a pretrained model path via environment variable
        if args.model:
            cmd.extend(["--model", args.model])

        logger.debug(f"Running test command: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            logger.error(f"Test script exited with code {result.returncode}")
            return result.returncode
        
    elif args.mode == "eval":
        logger.info("Starting evaluation mode...")
        # For now, evaluation will call the test pipeline with detailed output
        script = Path(__file__).parent / "scripts" / "test.py"
        if not script.exists():
            logger.error(f"Test script not found: {script}")
            return 1

        cmd = [sys.executable, str(script), "--config", args.config, "--dataset", args.dataset, "--data-dir", args.data_dir, "--output-dir", args.output_dir, "--detailed"]
        if args.verbose:
            cmd.append("--verbose")
        if args.model:
            cmd.extend(["--model", args.model])

        logger.debug(f"Running eval command: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            logger.error(f"Evaluation script exited with code {result.returncode}")
            return result.returncode
    
    logger.info("Pipeline completed successfully")
    return 0

if __name__ == "__main__":
    exit(main()) 