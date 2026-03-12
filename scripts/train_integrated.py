"""
CrossGuard Training Script
Paper-aligned end-to-end training with CPG+GGNN, protocol semantics, and fusion
"""

import logging
import argparse
import torch
import yaml
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from tqdm import tqdm

from src.pipeline.integrated_pipeline import CrossGuardPipeline
from src.utils.data_loader import load_dataset, prepare_few_shot_dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train CrossGuard model')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file'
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
        default='output/models',
        help='Directory to save models'
    )
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=10000,
        help='Number of training episodes'
    )
    parser.add_argument(
        '--val-interval',
        type=int,
        default=500,
        help='Validation interval'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device for training'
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
    """
    Sample a few-shot episode
    
    Args:
        dataset: Dataset with samples organized by class
        n_way: Number of classes
        k_shot: Number of support examples per class
        n_query: Number of query examples per class
        
    Returns:
        support_codes, support_labels, query_codes, query_labels
    """
    # Get available classes
    classes = list(dataset.keys())
    
    # Sample n_way classes
    episode_classes = np.random.choice(classes, n_way, replace=False)
    
    support_codes = []
    support_labels = []
    query_codes = []
    query_labels = []
    
    for i, class_name in enumerate(episode_classes):
        class_samples = dataset[class_name]
        
        # Sample k_shot + n_query examples
        if len(class_samples) < k_shot + n_query:
            # Not enough samples, sample with replacement
            indices = np.random.choice(len(class_samples), k_shot + n_query, replace=True)
        else:
            indices = np.random.choice(len(class_samples), k_shot + n_query, replace=False)
        
        # Split into support and query
        support_indices = indices[:k_shot]
        query_indices = indices[k_shot:k_shot+n_query]
        
        # Add to episode
        for idx in support_indices:
            support_codes.append(class_samples[idx]['code'])
            support_labels.append(i)
        
        for idx in query_indices:
            query_codes.append(class_samples[idx]['code'])
            query_labels.append(i)
    
    support_labels = torch.tensor(support_labels, dtype=torch.long)
    query_labels = torch.tensor(query_labels, dtype=torch.long)
    
    return support_codes, support_labels, query_codes, query_labels


def train(args):
    """Main training loop"""
    logger.info("Starting CrossGuard training")
    logger.info(f"Config: {args.config}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Device: {args.device}")
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize pipeline
    logger.info("Initializing pipeline...")
    pipeline = CrossGuardPipeline(config_path=args.config, device=args.device)
    
    # Load dataset
    logger.info(f"Loading dataset from {args.data_dir}...")
    train_dataset = load_dataset(args.data_dir, split='train')
    val_dataset = load_dataset(args.data_dir, split='val')
    
    # Prepare few-shot datasets (organize by class)
    logger.info("Preparing few-shot dataset...")
    train_by_class = prepare_few_shot_dataset(train_dataset)
    val_by_class = prepare_few_shot_dataset(val_dataset)
    
    logger.info(f"Train classes: {len(train_by_class)}")
    logger.info(f"Val classes: {len(val_by_class)}")
    
    # Training configuration
    n_way = config['few_shot']['n_way']
    k_shot = config['few_shot']['k_shot']
    n_query = config['few_shot']['n_query']
    n_episodes = args.n_episodes
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    logger.info("Starting training loop...")
    best_val_acc = 0.0
    train_losses = []
    train_accs = []
    
    for episode in tqdm(range(n_episodes), desc="Training"):
        # Sample episode
        support_codes, support_labels, query_codes, query_labels = sample_episode(
            train_by_class, n_way, k_shot, n_query
        )
        
        # Move labels to device
        support_labels = support_labels.to(args.device)
        query_labels = query_labels.to(args.device)
        
        # Train episode
        try:
            result = pipeline.meta_train_episode(
                support_codes, support_labels,
                query_codes, query_labels
            )
            
            train_losses.append(result['loss'])
            train_accs.append(result['accuracy'])
            
            # Log progress
            if (episode + 1) % 100 == 0:
                avg_loss = np.mean(train_losses[-100:])
                avg_acc = np.mean(train_accs[-100:])
                logger.info(
                    f"Episode {episode+1}/{n_episodes} - "
                    f"Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}"
                )
        
        except Exception as e:
            logger.error(f"Episode {episode} failed: {e}")
            continue
        
        # Validation
        if (episode + 1) % args.val_interval == 0:
            logger.info("Running validation...")
            val_accs = []
            
            for val_ep in range(100):  # 100 validation episodes
                try:
                    support_codes, support_labels, query_codes, query_labels = sample_episode(
                        val_by_class, n_way, k_shot, n_query
                    )
                    
                    support_labels = support_labels.to(args.device)
                    query_labels = query_labels.to(args.device)
                    
                    result = pipeline.meta_test_episode(
                        support_codes, support_labels,
                        query_codes, query_labels
                    )
                    
                    val_accs.append(result['accuracy'])
                
                except Exception as e:
                    logger.error(f"Val episode {val_ep} failed: {e}")
                    continue
            
            avg_val_acc = np.mean(val_accs)
            logger.info(f"Validation Accuracy: {avg_val_acc:.4f}")
            
            # Save best model
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                logger.info(f"New best validation accuracy: {best_val_acc:.4f}")
                pipeline.save(str(output_path / "best_model"))
    
    # Save final model
    logger.info("Training complete. Saving final model...")
    pipeline.save(str(output_path / "final_model"))
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'best_val_acc': best_val_acc
    }
    torch.save(history, output_path / "training_history.pt")
    
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
    logger.info(f"Models saved to {output_path}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
