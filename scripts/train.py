#!/usr/bin/env python3
"""
Training pipeline script for CrossGuard
Handles the complete training workflow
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
from src.data_preparation import ContractCleaner, ContractTokenizer
from src.feature_extraction import (
    StructuralFeatureExtractor, TextualFeatureExtractor, InteractionFeatureExtractor
)
from src.fusion import MultiModalFeatureFusion
from src.classification import FewShotLearner
from src.evaluation import VulnerabilityMetrics

def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_all_features(contracts, structural_ext, textual_ext, interaction_ext, logger):
    """Extract all features from contracts"""
    logger.info("Extracting features from contracts...")
    
    # Extract codes
    codes = [c['code'] for c in contracts]
    
    # Extract structural features
    logger.info("Extracting structural features...")
    structural_features = structural_ext.extract_batch_features(codes)
    
    # Extract textual features
    logger.info("Extracting textual features...")
    textual_features = textual_ext.extract_batch_features(codes)
    
    # Extract interaction features
    logger.info("Extracting interaction features...")
    interaction_features = interaction_ext.extract_batch_features(codes)
    
    return {
        'structural': structural_features,
        'textual': textual_features,
        'interaction': interaction_features
    }

def train_pipeline(args):
    """Main training pipeline"""
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        "crossguard.train",
        level=args.verbose and "DEBUG" or "INFO",
        log_file=f"train_{timestamp}.log",
        log_dir="logs/experiments"
    )
    
    logger.info("="*80)
    logger.info("CrossGuard Training Pipeline")
    logger.info("="*80)
    
    # Load configuration
    config_loader = ConfigLoader()
    config = config_loader.load_config(args.config)
    
    # Set random seed
    seed = config.get('seed', 42)
    set_seed(seed)
    logger.info(f"Random seed set to: {seed}")
    
    # Initialize data loader
    data_loader = VulnerabilityDataLoader(data_dir=args.data_dir)
    
    # Load datasets
    logger.info("Loading datasets...")
    if args.dataset == "crosschain":
        datasets = data_loader.load_crosschain_vulndb()
        all_contracts = datasets.get('labeled', [])
    elif args.dataset == "smartbugs":
        all_contracts = data_loader.load_smartbugs_wild()
    else:
        logger.error(f"Unknown dataset: {args.dataset}")
        return 1
    
    logger.info(f"Loaded {len(all_contracts)} contracts")
    
    # Get data statistics
    stats = data_loader.get_data_statistics(all_contracts)
    logger.info(f"Dataset statistics: {json.dumps(stats, indent=2)}")
    
    # Data preparation
    logger.info("Preparing data for few-shot learning...")
    few_shot_data = data_loader.prepare_few_shot_dataset(
        all_contracts,
        n_way=config['model']['n_way'],
        k_shot=config['model']['k_shot'],
        n_query=config['training']['n_query']
    )
    
    train_contracts = few_shot_data['train']
    val_contracts = few_shot_data['val']
    
    logger.info(f"Train set: {len(train_contracts)} contracts")
    logger.info(f"Val set: {len(val_contracts)} contracts")
    
    # Clean contracts
    logger.info("Cleaning contracts...")
    cleaner = ContractCleaner()
    train_contracts = cleaner.clean_batch(train_contracts)
    val_contracts = cleaner.clean_batch(val_contracts)
    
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
    
    # Extract features for training set
    train_features_dict = extract_all_features(
        train_contracts, structural_extractor, textual_extractor, 
        interaction_extractor, logger
    )
    
    # Initialize fusion module
    logger.info("Initializing fusion module...")
    fusion = MultiModalFeatureFusion(
        feature_dim=config['fusion']['feature_dim'],
        hidden_dim=config['fusion']['hidden_dim']
    )
    
    # Fuse features
    logger.info("Fusing multi-modal features...")
    train_fused = fusion.fuse_features(train_features_dict)
    train_features = train_fused['fused_features']
    
    logger.info(f"Attention weights: {train_fused['modality_contributions']}")
    
    # Prepare labels
    class_names = few_shot_data['class_names']
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    train_labels = torch.tensor([
        class_to_idx[c['vulnerability_type']] 
        for c in train_contracts
    ])
    
    # Initialize few-shot learner
    logger.info("Initializing few-shot learner...")
    learner = FewShotLearner(
        feature_dim=config['model']['feature_dim'],
        hidden_dim=config['model']['hidden_dim'],
        n_way=config['model']['n_way'],
        k_shot=config['model']['k_shot']
    )
    
    # Meta-training
    logger.info("Starting meta-training...")
    training_metrics = learner.meta_train(
        train_features,
        train_labels,
        n_episodes=config['training']['n_episodes'],
        n_query=config['training']['n_query']
    )
    
    # Save training metrics
    metrics_file = Path(args.output_dir) / f"training_metrics_{timestamp}.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, 'w') as f:
        json.dump(training_metrics, f, indent=2)
    logger.info(f"Training metrics saved to {metrics_file}")
    
    # Save model
    model_file = Path(args.output_dir) / f"model_{timestamp}.pt"
    learner.save_model(str(model_file))
    logger.info(f"Model saved to {model_file}")
    
    # Save fusion model
    fusion_file = Path(args.output_dir) / f"fusion_{timestamp}.pt"
    fusion.save_fusion_model(str(fusion_file))
    logger.info(f"Fusion model saved to {fusion_file}")
    
    # Validation
    if val_contracts:
        logger.info("Running validation...")
        val_features_dict = extract_all_features(
            val_contracts, structural_extractor, textual_extractor,
            interaction_extractor, logger
        )
        val_fused = fusion.fuse_features(val_features_dict)
        val_features = val_fused['fused_features']
        val_labels = torch.tensor([
            class_to_idx[c['vulnerability_type']] 
            for c in val_contracts
        ])
        
        val_metrics = learner.meta_test(
            val_features,
            val_labels,
            n_episodes=config['evaluation']['n_test_episodes'],
            n_query=config['training']['n_query']
        )
        
        logger.info(f"Validation Results: {json.dumps(val_metrics, indent=2)}")
        
        # Save validation metrics
        val_metrics_file = Path(args.output_dir) / f"val_metrics_{timestamp}.json"
        with open(val_metrics_file, 'w') as f:
            json.dump(val_metrics, f, indent=2)
    
    logger.info("Training pipeline completed successfully!")
    return 0

def main():
    parser = argparse.ArgumentParser(
        description="CrossGuard Training Pipeline"
    )
    parser.add_argument(
        "--config", 
        default="default",
        help="Configuration file name (without .yaml extension)"
    )
    parser.add_argument(
        "--dataset",
        choices=["crosschain", "smartbugs"],
        default="crosschain",
        help="Dataset to use for training"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Data directory"
    )
    parser.add_argument(
        "--output-dir",
        default="models/checkpoints",
        help="Output directory for models and metrics"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose logging"
    )
    
    args = parser.parse_args()
    
    try:
        exit_code = train_pipeline(args)
        exit(exit_code)
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

if __name__ == "__main__":
    main()
