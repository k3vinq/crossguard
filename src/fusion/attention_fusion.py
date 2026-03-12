"""
Multi-Modal Feature Fusion
Paper-aligned implementation with normalized projection and lightweight scoring
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class MultiModalFeatureFusion(nn.Module):
    """
    Paper-aligned multi-modal fusion
    
    Implementation:
    1. LayerNorm on each modality embedding
    2. L2 normalization on each modality embedding
    3. Linear projection to shared dimension d=256
    4. Shared lightweight scoring MLP
    5. Softmax across the three modalities
    6. Weighted sum of projected modality embeddings
    """
    
    def __init__(
        self,
        structural_dim: int = 256,
        textual_dim: int = 768,  # CodeBERT output
        interaction_dim: int = 256,
        shared_dim: int = 256,
        scoring_hidden_dim: int = 64,
        use_layer_norm: bool = True,
        use_l2_norm: bool = True,
        eps: float = 1e-8
    ):
        """
        Initialize fusion module
        
        Args:
            structural_dim: Structural modality dimension
            textual_dim: Textual modality dimension (CodeBERT)
            interaction_dim: Interaction modality dimension
            shared_dim: Shared projection dimension
            scoring_hidden_dim: Hidden dimension for scoring network
            use_layer_norm: Apply LayerNorm
            use_l2_norm: Apply L2 normalization
            eps: Epsilon for numerical stability
        """
        super().__init__()
        
        self.structural_dim = structural_dim
        self.textual_dim = textual_dim
        self.interaction_dim = interaction_dim
        self.shared_dim = shared_dim
        self.use_layer_norm = use_layer_norm
        self.use_l2_norm = use_l2_norm
        self.eps = eps
        
        # Layer normalization
        if use_layer_norm:
            self.layer_norm_struct = nn.LayerNorm(structural_dim)
            self.layer_norm_text = nn.LayerNorm(textual_dim)
            self.layer_norm_inter = nn.LayerNorm(interaction_dim)
        
        # Projection layers to shared dimension
        self.proj_structural = nn.Linear(structural_dim, shared_dim)
        self.proj_textual = nn.Linear(textual_dim, shared_dim)
        self.proj_interaction = nn.Linear(interaction_dim, shared_dim)
        
        # Shared lightweight scoring network
        # Takes projected embedding and outputs a scalar score
        self.scoring_network = nn.Sequential(
            nn.Linear(shared_dim, scoring_hidden_dim),
            nn.Tanh(),
            nn.Linear(scoring_hidden_dim, 1)
        )
        
        logger.info(
            f"Initialized MultiModalFeatureFusion: "
            f"structural={structural_dim}, textual={textual_dim}, "
            f"interaction={interaction_dim} -> shared={shared_dim}"
        )
    
    def forward(
        self,
        structural_features: torch.Tensor,
        textual_features: torch.Tensor,
        interaction_features: torch.Tensor,
        modality_mask: Optional[Dict[str, bool]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Fuse multi-modal features
        
        Args:
            structural_features: [batch_size, structural_dim]
            textual_features: [batch_size, textual_dim]
            interaction_features: [batch_size, interaction_dim]
            modality_mask: Optional mask to disable modalities
            
        Returns:
            fused_features: [batch_size, shared_dim]
            attention_weights: [batch_size, 3]
            modality_contributions: Dict with mean weights per modality
        """
        # Default mask: all modalities enabled
        if modality_mask is None:
            modality_mask = {
                'structural': True,
                'textual': True,
                'interaction': True
            }
        
        # Step 1: Layer normalization
        if self.use_layer_norm:
            e_struct_norm = self.layer_norm_struct(structural_features)
            e_text_norm = self.layer_norm_text(textual_features)
            e_inter_norm = self.layer_norm_inter(interaction_features)
        else:
            e_struct_norm = structural_features
            e_text_norm = textual_features
            e_inter_norm = interaction_features
        
        # Step 2: L2 normalization
        if self.use_l2_norm:
            e_struct_norm = F.normalize(e_struct_norm, p=2, dim=-1, eps=self.eps)
            e_text_norm = F.normalize(e_text_norm, p=2, dim=-1, eps=self.eps)
            e_inter_norm = F.normalize(e_inter_norm, p=2, dim=-1, eps=self.eps)
        
        # Step 3: Project to shared dimension
        z_struct = self.proj_structural(e_struct_norm)  # [batch_size, shared_dim]
        z_text = self.proj_textual(e_text_norm)        # [batch_size, shared_dim]
        z_inter = self.proj_interaction(e_inter_norm)  # [batch_size, shared_dim]
        
        # Step 4: Compute scores using shared scoring network
        score_struct = self.scoring_network(z_struct).squeeze(-1)  # [batch_size]
        score_text = self.scoring_network(z_text).squeeze(-1)      # [batch_size]
        score_inter = self.scoring_network(z_inter).squeeze(-1)    # [batch_size]
        
        # Stack scores
        scores = torch.stack([score_struct, score_text, score_inter], dim=-1)  # [batch_size, 3]
        
        # Apply modality mask (set disabled modality scores to -inf)
        if not modality_mask.get('structural', True):
            scores[:, 0] = float('-inf')
        if not modality_mask.get('textual', True):
            scores[:, 1] = float('-inf')
        if not modality_mask.get('interaction', True):
            scores[:, 2] = float('-inf')
        
        # Step 5: Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)  # [batch_size, 3]
        
        # Step 6: Weighted sum fusion
        alpha_struct = attention_weights[:, 0:1]  # [batch_size, 1]
        alpha_text = attention_weights[:, 1:2]    # [batch_size, 1]
        alpha_inter = attention_weights[:, 2:3]   # [batch_size, 1]
        
        fused_features = (
            alpha_struct * z_struct +
            alpha_text * z_text +
            alpha_inter * z_inter
        )  # [batch_size, shared_dim]
        
        # Compute mean contributions across batch
        modality_contributions = {
            'structural': alpha_struct.mean().item(),
            'textual': alpha_text.mean().item(),
            'interaction': alpha_inter.mean().item()
        }
        
        return fused_features, attention_weights, modality_contributions
    
    def fuse_features(self, features_dict: Dict[str, torch.Tensor]) -> Dict[str, any]:
        """
        Convenience method matching old interface
        
        Args:
            features_dict: Dict with keys 'structural', 'textual', 'interaction'
            
        Returns:
            Dict with fused features and metadata
        """
        structural = features_dict['structural']
        textual = features_dict['textual']
        interaction = features_dict['interaction']
        
        fused, weights, contributions = self.forward(
            structural, textual, interaction
        )
        
        return {
            'fused_features': fused,
            'attention_weights': weights,
            'modality_contributions': contributions
        }
    
    def save_fusion_model(self, path: str) -> None:
        """Save fusion model"""
        torch.save(self.state_dict(), path)
        logger.info(f"Saved fusion model to {path}")
    
    def load_fusion_model(self, path: str) -> None:
        """Load fusion model"""
        self.load_state_dict(torch.load(path))
        logger.info(f"Loaded fusion model from {path}")


class AblationFusion(MultiModalFeatureFusion):
    """
    Fusion module with built-in ablation support
    Allows easy disabling of modalities for ablation studies
    """
    
    def __init__(
        self,
        enable_structural: bool = True,
        enable_textual: bool = True,
        enable_interaction: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.enable_structural = enable_structural
        self.enable_textual = enable_textual
        self.enable_interaction = enable_interaction
        
        logger.info(
            f"AblationFusion: structural={enable_structural}, "
            f"textual={enable_textual}, interaction={enable_interaction}"
        )
    
    def forward(
        self,
        structural_features: torch.Tensor,
        textual_features: torch.Tensor,
        interaction_features: torch.Tensor,
        modality_mask: Optional[Dict[str, bool]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Forward with built-in ablation mask"""
        
        # Use built-in ablation settings if no mask provided
        if modality_mask is None:
            modality_mask = {
                'structural': self.enable_structural,
                'textual': self.enable_textual,
                'interaction': self.enable_interaction
            }
        
        return super().forward(
            structural_features,
            textual_features,
            interaction_features,
            modality_mask
        )
