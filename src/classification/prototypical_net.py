"""
Prototypical Network module for CrossGuard
Implements few-shot classification for vulnerability detection
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
import numpy as np
from collections import defaultdict

logger = logging.getLogger(__name__)

class PrototypicalNetwork(nn.Module):
    """
    Prototypical Network for few-shot vulnerability classification
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128):
        """
        Initialize Prototypical Network
        
        Args:
            feature_dim: Dimension of input features
            hidden_dim: Dimension of hidden layers
        """
        super(PrototypicalNetwork, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # Embedding network
        self.embedding_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        logger.info(f"Initialized PrototypicalNetwork with feature_dim: {feature_dim}")
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through embedding network
        
        Args:
            features: Input feature tensor [batch_size, feature_dim]
            
        Returns:
            Embedded features [batch_size, feature_dim]
        """
        return self.embedding_net(features)
    
    def compute_prototypes(self, support_features: torch.Tensor, 
                          support_labels: torch.Tensor) -> torch.Tensor:
        """
        Compute class prototypes from support set
        
        Args:
            support_features: Support set features [n_support, feature_dim]
            support_labels: Support set labels [n_support]
            
        Returns:
            Class prototypes [n_classes, feature_dim]
        """
        # Embed support features
        embedded_support = self.forward(support_features)
        
        # Get unique classes
        unique_classes = torch.unique(support_labels)
        n_classes = len(unique_classes)
        
        # Compute prototypes for each class
        prototypes = torch.zeros(n_classes, self.feature_dim)
        
        for i, class_label in enumerate(unique_classes):
            class_mask = (support_labels == class_label)
            class_features = embedded_support[class_mask]
            prototypes[i] = torch.mean(class_features, dim=0)
        
        return prototypes
    
    def compute_distances(self, query_features: torch.Tensor, 
                         prototypes: torch.Tensor) -> torch.Tensor:
        """
        Compute distances between query features and prototypes
        
        Args:
            query_features: Query set features [n_query, feature_dim]
            prototypes: Class prototypes [n_classes, feature_dim]
            
        Returns:
            Distance matrix [n_query, n_classes]
        """
        # Embed query features
        embedded_query = self.forward(query_features)
        
        # Compute Euclidean distances
        n_query = embedded_query.size(0)
        n_classes = prototypes.size(0)
        
        distances = torch.zeros(n_query, n_classes)
        
        for i in range(n_query):
            for j in range(n_classes):
                distances[i, j] = torch.norm(embedded_query[i] - prototypes[j])
        
        return distances
    
    def classify(self, query_features: torch.Tensor, 
                prototypes: torch.Tensor) -> torch.Tensor:
        """
        Classify query examples using prototypes
        
        Args:
            query_features: Query set features [n_query, feature_dim]
            prototypes: Class prototypes [n_classes, feature_dim]
            
        Returns:
            Classification logits [n_query, n_classes]
        """
        distances = self.compute_distances(query_features, prototypes)
        
        # Convert distances to logits (negative distances)
        logits = -distances
        
        return logits

class FewShotLearner:
    """
    Few-shot learning framework for vulnerability detection
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128, 
                 n_way: int = 5, k_shot: int = 1):
        """
        Initialize few-shot learner
        
        Args:
            feature_dim: Dimension of input features
            hidden_dim: Dimension of hidden layers
            n_way: Number of classes per episode
            k_shot: Number of examples per class in support set
        """
        self.prototypical_net = PrototypicalNetwork(feature_dim, hidden_dim)
        self.n_way = n_way
        self.k_shot = k_shot
        self.feature_dim = feature_dim
        
        # Optimizer
        self.optimizer = torch.optim.Adam(self.prototypical_net.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Initialized FewShotLearner with {n_way}-way {k_shot}-shot setup")
    
    def create_episode(self, features: torch.Tensor, labels: torch.Tensor,
                      n_query: int = 15) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create a few-shot learning episode
        
        Args:
            features: All available features [n_samples, feature_dim]
            labels: All available labels [n_samples]
            n_query: Number of query examples per class
            
        Returns:
            Tuple of (support_features, support_labels, query_features, query_labels)
        """
        # Get unique classes and sample n_way classes
        unique_classes = torch.unique(labels)
        if len(unique_classes) < self.n_way:
            raise ValueError(f"Not enough classes. Need {self.n_way}, got {len(unique_classes)}")
        
        selected_classes = unique_classes[torch.randperm(len(unique_classes))[:self.n_way]]
        
        support_features = []
        support_labels = []
        query_features = []
        query_labels = []
        
        for i, class_label in enumerate(selected_classes):
            # Get all examples for this class
            class_mask = (labels == class_label)
            class_features = features[class_mask]
            
            if len(class_features) < self.k_shot + n_query:
                raise ValueError(f"Not enough examples for class {class_label}")
            
            # Randomly sample k_shot + n_query examples
            indices = torch.randperm(len(class_features))[:self.k_shot + n_query]
            
            # Split into support and query
            support_indices = indices[:self.k_shot]
            query_indices = indices[self.k_shot:]
            
            support_features.append(class_features[support_indices])
            support_labels.append(torch.full((self.k_shot,), i))  # Use episode class index
            
            query_features.append(class_features[query_indices])
            query_labels.append(torch.full((n_query,), i))  # Use episode class index
        
        # Concatenate all support and query examples
        support_features = torch.cat(support_features, dim=0)
        support_labels = torch.cat(support_labels, dim=0)
        query_features = torch.cat(query_features, dim=0)
        query_labels = torch.cat(query_labels, dim=0)
        
        return support_features, support_labels, query_features, query_labels
    
    def train_episode(self, support_features: torch.Tensor, support_labels: torch.Tensor,
                     query_features: torch.Tensor, query_labels: torch.Tensor) -> float:
        """
        Train on a single episode
        
        Args:
            support_features: Support set features
            support_labels: Support set labels
            query_features: Query set features
            query_labels: Query set labels
            
        Returns:
            Episode loss
        """
        self.optimizer.zero_grad()
        
        # Compute prototypes
        prototypes = self.prototypical_net.compute_prototypes(support_features, support_labels)
        
        # Classify query examples
        logits = self.prototypical_net.classify(query_features, prototypes)
        
        # Compute loss
        loss = self.criterion(logits, query_labels)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate_episode(self, support_features: torch.Tensor, support_labels: torch.Tensor,
                        query_features: torch.Tensor, query_labels: torch.Tensor) -> Dict[str, float]:
        """
        Evaluate on a single episode
        
        Args:
            support_features: Support set features
            support_labels: Support set labels
            query_features: Query set features
            query_labels: Query set labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        with torch.no_grad():
            # Compute prototypes
            prototypes = self.prototypical_net.compute_prototypes(support_features, support_labels)
            
            # Classify query examples
            logits = self.prototypical_net.classify(query_features, prototypes)
            
            # Compute predictions
            predictions = torch.argmax(logits, dim=1)
            
            # Compute accuracy
            accuracy = (predictions == query_labels).float().mean().item()
            
            # Compute loss
            loss = self.criterion(logits, query_labels).item()
        
        return {
            'accuracy': accuracy,
            'loss': loss
        }
    
    def meta_train(self, features: torch.Tensor, labels: torch.Tensor,
                  n_episodes: int = 1000, n_query: int = 15) -> List[Dict[str, float]]:
        """
        Meta-training loop
        
        Args:
            features: Training features
            labels: Training labels
            n_episodes: Number of training episodes
            n_query: Number of query examples per class
            
        Returns:
            List of training metrics per episode
        """
        training_metrics = []
        
        for episode in range(n_episodes):
            try:
                # Create episode
                support_feat, support_lab, query_feat, query_lab = self.create_episode(
                    features, labels, n_query
                )
                
                # Train on episode
                loss = self.train_episode(support_feat, support_lab, query_feat, query_lab)
                
                # Evaluate on episode
                metrics = self.evaluate_episode(support_feat, support_lab, query_feat, query_lab)
                metrics['loss'] = loss
                metrics['episode'] = episode
                
                training_metrics.append(metrics)
                
                if episode % 100 == 0:
                    logger.info(f"Episode {episode}: Loss={loss:.4f}, Accuracy={metrics['accuracy']:.4f}")
                    
            except ValueError as e:
                logger.warning(f"Skipping episode {episode}: {e}")
                continue
        
        return training_metrics
    
    def meta_test(self, features: torch.Tensor, labels: torch.Tensor,
                 n_episodes: int = 100, n_query: int = 15) -> Dict[str, float]:
        """
        Meta-testing evaluation
        
        Args:
            features: Test features
            labels: Test labels
            n_episodes: Number of test episodes
            n_query: Number of query examples per class
            
        Returns:
            Dictionary with average test metrics
        """
        test_metrics = []
        
        for episode in range(n_episodes):
            try:
                # Create episode
                support_feat, support_lab, query_feat, query_lab = self.create_episode(
                    features, labels, n_query
                )
                
                # Evaluate on episode
                metrics = self.evaluate_episode(support_feat, support_lab, query_feat, query_lab)
                test_metrics.append(metrics)
                
            except ValueError as e:
                logger.warning(f"Skipping test episode {episode}: {e}")
                continue
        
        if not test_metrics:
            return {'accuracy': 0.0, 'loss': float('inf')}
        
        # Compute average metrics
        avg_metrics = {
            'accuracy': np.mean([m['accuracy'] for m in test_metrics]),
            'loss': np.mean([m['loss'] for m in test_metrics]),
            'accuracy_std': np.std([m['accuracy'] for m in test_metrics]),
            'n_episodes': len(test_metrics)
        }
        
        logger.info(f"Test Results: Accuracy={avg_metrics['accuracy']:.4f}±{avg_metrics['accuracy_std']:.4f}")
        
        return avg_metrics
    
    def save_model(self, path: str):
        """Save the prototypical network model"""
        torch.save(self.prototypical_net.state_dict(), path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load the prototypical network model"""
        self.prototypical_net.load_state_dict(torch.load(path))
        logger.info(f"Model loaded from {path}") 