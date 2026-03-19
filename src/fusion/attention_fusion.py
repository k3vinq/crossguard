import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class MultiModalFeatureFusion(nn.Module):
    
    def __init__(
        self,
        structural_dim: int = 256,
        textual_dim: int = 768,
        interaction_dim: int = 256,
        shared_dim: int = 256,
        scoring_hidden_dim: int = 64,
        use_layer_norm: bool = True,
        use_l2_norm: bool = True,
        eps: float = 1e-8
    ):
        super().__init__()
        
        self.structural_dim = structural_dim
        self.textual_dim = textual_dim
        self.interaction_dim = interaction_dim
        self.shared_dim = shared_dim
        self.use_layer_norm = use_layer_norm
        self.use_l2_norm = use_l2_norm
        self.eps = eps
        
        if use_layer_norm:
            self.layer_norm_struct = nn.LayerNorm(structural_dim)
            self.layer_norm_text = nn.LayerNorm(textual_dim)
            self.layer_norm_inter = nn.LayerNorm(interaction_dim)
        
        self.proj_structural = nn.Linear(structural_dim, shared_dim)
        self.proj_textual = nn.Linear(textual_dim, shared_dim)
        self.proj_interaction = nn.Linear(interaction_dim, shared_dim)
        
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
        if modality_mask is None:
            modality_mask = {
                'structural': True,
                'textual': True,
                'interaction': True
            }
        
        if self.use_layer_norm:
            e_struct_norm = self.layer_norm_struct(structural_features)
            e_text_norm = self.layer_norm_text(textual_features)
            e_inter_norm = self.layer_norm_inter(interaction_features)
        else:
            e_struct_norm = structural_features
            e_text_norm = textual_features
            e_inter_norm = interaction_features
        
        if self.use_l2_norm:
            e_struct_norm = F.normalize(e_struct_norm, p=2, dim=-1, eps=self.eps)
            e_text_norm = F.normalize(e_text_norm, p=2, dim=-1, eps=self.eps)
            e_inter_norm = F.normalize(e_inter_norm, p=2, dim=-1, eps=self.eps)
        
        z_struct = self.proj_structural(e_struct_norm)
        z_text = self.proj_textual(e_text_norm)
        z_inter = self.proj_interaction(e_inter_norm)
        
        score_struct = self.scoring_network(z_struct).squeeze(-1)
        score_text = self.scoring_network(z_text).squeeze(-1)
        score_inter = self.scoring_network(z_inter).squeeze(-1)
        
        scores = torch.stack([score_struct, score_text, score_inter], dim=-1)
        
        if not modality_mask.get('structural', True):
            scores[:, 0] = float('-inf')
        if not modality_mask.get('textual', True):
            scores[:, 1] = float('-inf')
        if not modality_mask.get('interaction', True):
            scores[:, 2] = float('-inf')
        
        attention_weights = F.softmax(scores, dim=-1)
        
        alpha_struct = attention_weights[:, 0:1]
        alpha_text = attention_weights[:, 1:2]
        alpha_inter = attention_weights[:, 2:3]
        
        fused_features = (
            alpha_struct * z_struct +
            alpha_text * z_text +
            alpha_inter * z_inter
        )
        
        modality_contributions = {
            'structural': alpha_struct.mean().item(),
            'textual': alpha_text.mean().item(),
            'interaction': alpha_inter.mean().item()
        }
        
        return fused_features, attention_weights, modality_contributions
    
    def fuse_features(self, features_dict: Dict[str, torch.Tensor]) -> Dict[str, any]:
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
        torch.save(self.state_dict(), path)
        logger.info(f"Saved fusion model to {path}")
    
    def load_fusion_model(self, path: str) -> None:
        self.load_state_dict(torch.load(path))
        logger.info(f"Loaded fusion model from {path}")


class AblationFusion(MultiModalFeatureFusion):
    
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
