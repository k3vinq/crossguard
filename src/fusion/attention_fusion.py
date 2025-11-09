"""
Attention-based fusion module for CrossGuard
Combines structural, textual, and interaction features using attention mechanism
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)

class AttentionFusion(nn.Module):
    """
    Attention-based fusion layer for combining multi-modal features
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128):
        """
        Initialize attention fusion module
        
        Args:
            feature_dim: Dimension of input feature vectors
            hidden_dim: Dimension of hidden layers in attention network
        """
        super(AttentionFusion, self).__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        
        # Attention networks for each modality
        self.structural_attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.textual_attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.interaction_attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Feature transformation layers
        self.structural_transform = nn.Linear(feature_dim, feature_dim)
        self.textual_transform = nn.Linear(feature_dim, feature_dim)
        self.interaction_transform = nn.Linear(feature_dim, feature_dim)
        
        # Final projection layer
        self.output_projection = nn.Linear(feature_dim, feature_dim)
        
        logger.info(f"Initialized AttentionFusion with feature_dim: {feature_dim}, hidden_dim: {hidden_dim}")
    
    def forward(self, structural_features: torch.Tensor, 
                textual_features: torch.Tensor, 
                interaction_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through attention fusion
        
        Args:
            structural_features: Structural feature embeddings [batch_size, feature_dim]
            textual_features: Textual feature embeddings [batch_size, feature_dim]
            interaction_features: Interaction feature embeddings [batch_size, feature_dim]
            
        Returns:
            Tuple of (fused_features, attention_weights)
        """
        batch_size = structural_features.size(0)
        
        # Transform features
        structural_transformed = self.structural_transform(structural_features)
        textual_transformed = self.textual_transform(textual_features)
        interaction_transformed = self.interaction_transform(interaction_features)
        
        # Compute attention weights
        structural_att = self.structural_attention(structural_transformed)  # [batch_size, 1]
        textual_att = self.textual_attention(textual_transformed)  # [batch_size, 1]
        interaction_att = self.interaction_attention(interaction_transformed)  # [batch_size, 1]
        
        # Stack attention scores and apply softmax
        attention_scores = torch.cat([structural_att, textual_att, interaction_att], dim=1)  # [batch_size, 3]
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, 3]
        
        # Stack transformed features
        features_stack = torch.stack([
            structural_transformed,
            textual_transformed,
            interaction_transformed
        ], dim=2)  # [batch_size, feature_dim, 3]
        
        # Apply attention weights
        attention_weights_expanded = attention_weights.unsqueeze(1)  # [batch_size, 1, 3]
        fused_features = torch.bmm(features_stack, attention_weights_expanded.transpose(1, 2))  # [batch_size, feature_dim, 1]
        fused_features = fused_features.squeeze(2)  # [batch_size, feature_dim]
        
        # Final projection
        fused_features = self.output_projection(fused_features)
        
        return fused_features, attention_weights
    
    def get_attention_weights(self, structural_features: torch.Tensor,
                            textual_features: torch.Tensor,
                            interaction_features: torch.Tensor) -> torch.Tensor:
        """
        Get attention weights without computing full forward pass
        
        Args:
            structural_features: Structural feature embeddings
            textual_features: Textual feature embeddings
            interaction_features: Interaction feature embeddings
            
        Returns:
            Attention weights tensor [batch_size, 3]
        """
        with torch.no_grad():
            _, attention_weights = self.forward(structural_features, textual_features, interaction_features)
        return attention_weights

class MultiModalFeatureFusion:
    """
    High-level interface for multi-modal feature fusion
    """
    
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128):
        """
        Initialize multi-modal feature fusion
        
        Args:
            feature_dim: Dimension of feature vectors
            hidden_dim: Dimension of hidden layers
        """
        self.fusion_layer = AttentionFusion(feature_dim, hidden_dim)
        self.feature_dim = feature_dim
        
    def fuse_features(self, features_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Fuse multi-modal features
        
        Args:
            features_dict: Dictionary with keys 'structural', 'textual', 'interaction'
            
        Returns:
            Dictionary with fused features and attention weights
        """
        structural = features_dict.get('structural')
        textual = features_dict.get('textual')
        interaction = features_dict.get('interaction')
        
        # Validate inputs
        if structural is None or textual is None or interaction is None:
            raise ValueError("All three modalities (structural, textual, interaction) must be provided")
        
        # Ensure all features have the same batch size
        batch_size = structural.size(0)
        if textual.size(0) != batch_size or interaction.size(0) != batch_size:
            raise ValueError("All feature tensors must have the same batch size")
        
        # Ensure all features have the correct dimension
        if (structural.size(1) != self.feature_dim or 
            textual.size(1) != self.feature_dim or 
            interaction.size(1) != self.feature_dim):
            raise ValueError(f"All feature tensors must have dimension {self.feature_dim}")
        
        # Perform fusion
        fused_features, attention_weights = self.fusion_layer(structural, textual, interaction)
        
        return {
            'fused_features': fused_features,
            'attention_weights': attention_weights,
            'modality_contributions': {
                'structural': attention_weights[:, 0].mean().item(),
                'textual': attention_weights[:, 1].mean().item(),
                'interaction': attention_weights[:, 2].mean().item()
            }
        }
    
    def fuse_batch(self, batch_features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Fuse features for a batch of samples
        
        Args:
            batch_features: List of feature dictionaries
            
        Returns:
            Dictionary with batched fused features
        """
        # Stack features from all samples
        structural_batch = torch.stack([features['structural'] for features in batch_features])
        textual_batch = torch.stack([features['textual'] for features in batch_features])
        interaction_batch = torch.stack([features['interaction'] for features in batch_features])
        
        # Create batch feature dictionary
        batch_dict = {
            'structural': structural_batch,
            'textual': textual_batch,
            'interaction': interaction_batch
        }
        
        # Perform fusion
        return self.fuse_features(batch_dict)
    
    def analyze_attention_patterns(self, features_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Analyze attention patterns across modalities
        
        Args:
            features_dict: Dictionary with multi-modal features
            
        Returns:
            Dictionary with attention analysis
        """
        fusion_result = self.fuse_features(features_dict)
        attention_weights = fusion_result['attention_weights']
        
        # Compute statistics
        structural_att = attention_weights[:, 0]
        textual_att = attention_weights[:, 1]
        interaction_att = attention_weights[:, 2]
        
        analysis = {
            'mean_attention': {
                'structural': structural_att.mean().item(),
                'textual': textual_att.mean().item(),
                'interaction': interaction_att.mean().item()
            },
            'std_attention': {
                'structural': structural_att.std().item(),
                'textual': textual_att.std().item(),
                'interaction': interaction_att.std().item()
            },
            'dominant_modality': ['structural', 'textual', 'interaction'][
                attention_weights.mean(dim=0).argmax().item()
            ],
            'attention_entropy': self._compute_attention_entropy(attention_weights),
            'attention_variance': attention_weights.var(dim=0).tolist()
        }
        
        return analysis
    
    def _compute_attention_entropy(self, attention_weights: torch.Tensor) -> float:
        """
        Compute entropy of attention weights
        
        Args:
            attention_weights: Attention weights tensor [batch_size, 3]
            
        Returns:
            Average entropy across batch
        """
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        attention_weights = attention_weights + eps
        
        # Compute entropy for each sample
        entropy = -torch.sum(attention_weights * torch.log(attention_weights), dim=1)
        
        return entropy.mean().item()
    
    def save_fusion_model(self, path: str):
        """Save the fusion model to disk"""
        torch.save(self.fusion_layer.state_dict(), path)
        logger.info(f"Fusion model saved to {path}")
    
    def load_fusion_model(self, path: str):
        """Load the fusion model from disk"""
        self.fusion_layer.load_state_dict(torch.load(path))
        logger.info(f"Fusion model loaded from {path}") 