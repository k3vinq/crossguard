"""
CrossGuard Testing/Evaluation Script
Paper-aligned evaluation on test set
"""

import logging
import argparse
import torch
import yaml
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from tqdm import tqdm
import json

from src.pipeline.integrated_pipeline import CrossGuardPipeline
from src.utils.data_loader import load_dataset, prepare_few_shot_dataset
from src.evaluation.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Test CrossGuard model')
    parser.add_argument(
        '--model-dir',
        type=str,
        required=True,
        help='Path to trained model directory'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        required=True,
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/results',
        help='Directory to save results'
    )
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=600,
        help='Number of test episodes'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device for evaluation'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def sample_episode(
    dataset: Dict[str, List[Any]],
    n_way: int,
    k_shot: int,
    n_query: int
) -> tuple:
    """Sample a few-shot episode"""
    classes = list(dataset.keys())
    episode_classes = np.random.choice(classes, n_way, replace=False)
    
    support_codes = []
    support_labels = []
    query_codes = []
    query_labels = []
    
    for i, class_name in enumerate(episode_classes):
        class_samples = dataset[class_name]
        
        if len(class_samples) < k_shot + n_query:
            indices = np.random.choice(len(class_samples), k_shot + n_query, replace=True)
        else:
            indices = np.random.choice(len(class_samples), k_shot + n_query, replace=False)
        
        support_indices = indices[:k_shot]
        query_indices = indices[k_shot:k_shot+n_query]
        
        for idx in support_indices:
            support_codes.append(class_samples[idx]['code'])
            support_labels.append(i)
        
        for idx in query_indices:
            query_codes.append(class_samples[idx]['code'])
            query_labels.append(i)
    
    support_labels = torch.tensor(support_labels, dtype=torch.long)
    query_labels = torch.tensor(query_labels, dtype=torch.long)
    
    return support_codes, support_labels, query_codes, query_labels


def test(args):
    """Main testing loop"""
    logger.info("Starting CrossGuard evaluation")
    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Device: {args.device}")
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration from model directory
    model_path = Path(args.model_dir)
    config_path = model_path / "config.yaml"
    
    # Initialize pipeline
    logger.info("Initializing pipeline...")
    pipeline = CrossGuardPipeline(config_path=str(config_path), device=args.device)
    
    # Load trained model
    logger.info(f"Loading model from {args.model_dir}...")
    pipeline.load(args.model_dir)
    
    # Load test dataset
    logger.info(f"Loading test dataset from {args.data_dir}...")
    test_dataset = load_dataset(args.data_dir, split='test')
    
    # Prepare few-shot dataset
    logger.info("Preparing few-shot dataset...")
    test_by_class = prepare_few_shot_dataset(test_dataset)
    logger.info(f"Test classes: {len(test_by_class)}")
    
    # Testing configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    n_way = config['few_shot']['n_way']
    k_shot = config['few_shot']['k_shot']
    n_query = config['few_shot']['n_query']
    n_episodes = args.n_episodes
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Testing loop
    logger.info("Starting evaluation...")
    test_accs = []
    all_predictions = []
    all_labels = []
    all_modality_contributions = []
    
    for episode in tqdm(range(n_episodes), desc="Testing"):
        try:
            # Sample episode
            support_codes, support_labels, query_codes, query_labels = sample_episode(
                test_by_class, n_way, k_shot, n_query
            )
            
            # Move to device
            support_labels = support_labels.to(args.device)
            query_labels = query_labels.to(args.device)
            
            # Test episode
            result = pipeline.meta_test_episode(
                support_codes, support_labels,
                query_codes, query_labels
            )
            
            test_accs.append(result['accuracy'])
            all_predictions.extend(result['predictions'].cpu().numpy().tolist())
            all_labels.extend(query_labels.cpu().numpy().tolist())
            
            # Log progress
            if (episode + 1) % 100 == 0:
                avg_acc = np.mean(test_accs)
                logger.info(f"Episode {episode+1}/{n_episodes} - Avg Acc: {avg_acc:.4f}")
        
        except Exception as e:
            logger.error(f"Test episode {episode} failed: {e}")
            continue
    
    # Compute statistics
    mean_acc = np.mean(test_accs)
    std_acc = np.std(test_accs)
    ci_95 = 1.96 * std_acc / np.sqrt(len(test_accs))
    
    logger.info("=" * 60)
    logger.info("Test Results:")
    logger.info(f"Mean Accuracy: {mean_acc:.4f} ± {ci_95:.4f}")
    logger.info(f"Std Accuracy: {std_acc:.4f}")
    logger.info("=" * 60)
    
    # Compute additional metrics
    logger.info("Computing additional metrics...")
    metrics = compute_metrics(
        y_true=np.array(all_labels),
        y_pred=np.array(all_predictions)
    )
    
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall: {metrics['recall']:.4f}")
    logger.info(f"F1: {metrics['f1']:.4f}")
    
    # Save results
    results = {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'ci_95': ci_95,
        'n_episodes': n_episodes,
        'n_way': n_way,
        'k_shot': k_shot,
        'n_query': n_query,
        'all_accuracies': test_accs,
        'metrics': metrics
    }
    
    # Save to JSON
    with open(output_path / "test_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save to PyTorch
    torch.save(results, output_path / "test_results.pt")
    
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    args = parse_args()
    test(args)
