#!/usr/bin/env python3
"""
Testing/Evaluation script for CrossGuard
Evaluates trained models on test data
"""

import argparse
import logging
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from src import setup_logger, ConfigLoader
from src.utils.data_loader import VulnerabilityDataLoader
from src.data_preparation import ContractCleaner
from src.feature_extraction import (
    StructuralFeatureExtractor, TextualFeatureExtractor, InteractionFeatureExtractor
)
from src.fusion import MultiModalFeatureFusion
from src.classification import FewShotLearner
from src.evaluation import VulnerabilityMetrics

def extract_all_features(contracts, structural_ext, textual_ext, interaction_ext, logger):
    """Extract all features from contracts"""
    logger.info("Extracting features from contracts...")
    
    codes = [c['code'] for c in contracts]
    
    logger.info("Extracting structural features...")
    structural_features = structural_ext.extract_batch_features(codes)
    
    logger.info("Extracting textual features...")
    textual_features = textual_ext.extract_batch_features(codes)
    
    logger.info("Extracting interaction features...")
    interaction_features = interaction_ext.extract_batch_features(codes)
    
    return {
        'structural': structural_features,
        'textual': textual_features,
        'interaction': interaction_features
    }

def test_pipeline(args):
    """Main testing pipeline"""
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        "crossguard.test",
        level=args.verbose and "DEBUG" or "INFO",
        log_file=f"test_{timestamp}.log",
        log_dir="logs/experiments"
    )
    
    logger.info("="*80)
    logger.info("CrossGuard Testing Pipeline")
    logger.info("="*80)
    
    # Load configuration
    config_loader = ConfigLoader()
    config = config_loader.load_config(args.config)
    
    # Initialize data loader
    data_loader = VulnerabilityDataLoader(data_dir=args.data_dir)
    
    # Load test dataset
    logger.info("Loading test dataset...")
    if args.dataset == "crosschain":
        datasets = data_loader.load_crosschain_vulndb()
        all_contracts = datasets.get('labeled', [])
    elif args.dataset == "smartbugs":
        all_contracts = data_loader.load_smartbugs_wild()
    else:
        logger.error(f"Unknown dataset: {args.dataset}")
        return 1
    
    # Prepare test data
    few_shot_data = data_loader.prepare_few_shot_dataset(
        all_contracts,
        n_way=config['model']['n_way'],
        k_shot=config['model']['k_shot'],
        n_query=config['training']['n_query']
    )
    
    test_contracts = few_shot_data['test']
    class_names = few_shot_data['class_names']
    
    logger.info(f"Test set: {len(test_contracts)} contracts")
    logger.info(f"Classes: {class_names}")
    
    # Clean contracts
    logger.info("Cleaning contracts...")
    cleaner = ContractCleaner()
    test_contracts = cleaner.clean_batch(test_contracts)
    
    # Initialize feature extractors
    logger.info("Initializing feature extractors...")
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
    
    # Extract features
    test_features_dict = extract_all_features(
        test_contracts, structural_extractor, textual_extractor,
        interaction_extractor, logger
    )
    
    # Initialize and load fusion module
    logger.info("Loading fusion module...")
    fusion = MultiModalFeatureFusion(
        feature_dim=config['fusion']['feature_dim'],
        hidden_dim=config['fusion']['hidden_dim']
    )
    
    if args.fusion_model:
        fusion.load_fusion_model(args.fusion_model)
        logger.info(f"Loaded fusion model from {args.fusion_model}")
    
    # Fuse features
    logger.info("Fusing multi-modal features...")
    test_fused = fusion.fuse_features(test_features_dict)
    test_features = test_fused['fused_features']
    
    # Prepare labels
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    test_labels = torch.tensor([
        class_to_idx[c['vulnerability_type']] 
        for c in test_contracts
    ])
    
    # Initialize and load learner
    logger.info("Loading trained model...")
    learner = FewShotLearner(
        feature_dim=config['model']['feature_dim'],
        hidden_dim=config['model']['hidden_dim'],
        n_way=config['model']['n_way'],
        k_shot=config['model']['k_shot']
    )
    
    if args.model:
        learner.load_model(args.model)
        logger.info(f"Loaded model from {args.model}")
    else:
        logger.warning("No model file provided, using randomly initialized model")
    
    # Run meta-testing
    logger.info("Running meta-testing...")
    test_metrics = learner.meta_test(
        test_features,
        test_labels,
        n_episodes=config['evaluation']['n_test_episodes'],
        n_query=config['training']['n_query']
    )
    
    logger.info("="*80)
    logger.info("Test Results:")
    logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f} ± {test_metrics['accuracy_std']:.4f}")
    logger.info(f"  Loss: {test_metrics['loss']:.4f}")
    logger.info(f"  Episodes: {test_metrics['n_episodes']}")
    logger.info("="*80)
    
    # Save test results
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = results_dir / f"test_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    logger.info(f"Test results saved to {results_file}")
    
    # Additional detailed evaluation if requested
    if args.detailed:
        logger.info("Running detailed evaluation...")
        metrics_calculator = VulnerabilityMetrics(class_names=class_names)
        
        # Note: For detailed evaluation, we'd need predictions and true labels
        # This is a placeholder for demonstration
        logger.info("Detailed evaluation requires running individual predictions")
    
    logger.info("Testing pipeline completed successfully!")
    return 0

def main():
    parser = argparse.ArgumentParser(
        description="CrossGuard Testing Pipeline"
    )
    parser.add_argument(
        "--config",
        default="default",
        help="Configuration file name"
    )
    parser.add_argument(
        "--model",
        required=False,
        help="Path to trained model file"
    )
    parser.add_argument(
        "--fusion-model",
        required=False,
        help="Path to trained fusion model file"
    )
    parser.add_argument(
        "--dataset",
        choices=["crosschain", "smartbugs"],
        default="crosschain",
        help="Dataset to test on"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory"
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Run detailed evaluation"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose logging"
    )
    
    args = parser.parse_args()
    
    try:
        exit_code = test_pipeline(args)
        exit(exit_code)
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

if __name__ == "__main__":
    main()
