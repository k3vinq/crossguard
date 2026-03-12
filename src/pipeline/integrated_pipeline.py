"""
CrossGuard Integrated Pipeline
End-to-end multi-modal feature extraction and few-shot learning
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional
from pathlib import Path
import yaml

from src.feature_extraction.structural import StructuralFeatureExtractor
from src.feature_extraction.textual import TextualFeatureExtractor
from src.interaction.primitives import InteractionFeatureExtractor
from src.fusion.attention_fusion import MultiModalFeatureFusion
from src.classification.prototypical_net import FewShotLearner

logger = logging.getLogger(__name__)


class CrossGuardPipeline:
    """
    Integrated CrossGuard pipeline
    Combines all modalities and few-shot learning
    """
    
    def __init__(self, config_path: Optional[str] = None, device: str = "cuda"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
            device: Device for computation
        """
        self.device = device
        
        # Load configuration
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._default_config()
        
        logger.info("Initializing CrossGuard pipeline components...")
        
        # Initialize feature extractors
        self._init_extractors()
        
        # Initialize fusion module
        self._init_fusion()
        
        # Initialize few-shot learner
        self._init_few_shot_learner()
        
        logger.info("CrossGuard pipeline initialized successfully")
    
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration"""
        return {
            'model': {
                'shared_dim': 256,
                'feature_dim': 256,
                'hidden_dim': 128,
            },
            'structural': {
                'enabled': True,
                'hidden_dim': 128,
                'output_dim': 256,
                'num_propagation_steps': 5,
            },
            'textual': {
                'enabled': True,
                'model_name': 'microsoft/codebert-base',
                'max_length': 512,
                'pooling': 'cls',
            },
            'interaction': {
                'enabled': True,
                'output_dim': 256,
            },
            'fusion': {
                'use_layer_norm': True,
                'use_l2_norm': True,
            },
            'few_shot': {
                'n_way': 5,
                'k_shot': 1,
                'n_query': 15,
                'temperature': 1.0,
            }
        }
    
    def _init_extractors(self):
        """Initialize feature extractors"""
        # Structural extractor (CPG + GGNN)
        if self.config['structural']['enabled']:
            self.structural_extractor = StructuralFeatureExtractor(
                hidden_dim=self.config['structural']['hidden_dim'],
                output_dim=self.config['structural']['output_dim'],
                num_propagation_steps=self.config['structural']['num_propagation_steps'],
                device=self.device
            )
        else:
            self.structural_extractor = None
        
        # Textual extractor (CodeBERT)
        if self.config['textual']['enabled']:
            self.textual_extractor = TextualFeatureExtractor(
                model_name=self.config['textual']['model_name'],
                max_length=self.config['textual']['max_length'],
                pooling=self.config['textual']['pooling'],
                device=self.device
            )
        else:
            self.textual_extractor = None
        
        # Interaction extractor
        if self.config['interaction']['enabled']:
            self.interaction_extractor = InteractionFeatureExtractor(
                output_dim=self.config['interaction']['output_dim'],
                device=self.device
            )
        else:
            self.interaction_extractor = None
    
    def _init_fusion(self):
        """Initialize fusion module"""
        # Get dimensions
        structural_dim = self.config['structural']['output_dim']
        textual_dim = self.textual_extractor.output_dim if self.textual_extractor else 768
        interaction_dim = self.config['interaction']['output_dim']
        shared_dim = self.config['model']['shared_dim']
        
        self.fusion_module = MultiModalFeatureFusion(
            structural_dim=structural_dim,
            textual_dim=textual_dim,
            interaction_dim=interaction_dim,
            shared_dim=shared_dim,
            use_layer_norm=self.config['fusion']['use_layer_norm'],
            use_l2_norm=self.config['fusion']['use_l2_norm']
        ).to(self.device)
    
    def _init_few_shot_learner(self):
        """Initialize few-shot learner"""
        self.few_shot_learner = FewShotLearner(
            feature_dim=self.config['model']['shared_dim'],
            hidden_dim=self.config['model']['hidden_dim'],
            n_way=self.config['few_shot']['n_way'],
            k_shot=self.config['few_shot']['k_shot'],
            device=self.device
        )
    
    def extract_features(self, code: str) -> Dict[str, torch.Tensor]:
        """
        Extract all modality features from a contract
        
        Args:
            code: Solidity source code
            
        Returns:
            Dict with features from each modality
        """
        features = {}
        
        # Extract structural features
        if self.structural_extractor:
            try:
                features['structural'] = self.structural_extractor.extract_features(code)
            except Exception as e:
                logger.error(f"Structural extraction failed: {e}")
                features['structural'] = torch.zeros(
                    self.config['structural']['output_dim'],
                    device=self.device
                )
        else:
            features['structural'] = torch.zeros(
                self.config['structural']['output_dim'],
                device=self.device
            )
        
        # Extract textual features
        if self.textual_extractor:
            try:
                features['textual'] = self.textual_extractor.extract_features(code)
            except Exception as e:
                logger.error(f"Textual extraction failed: {e}")
                features['textual'] = torch.zeros(
                    self.textual_extractor.output_dim,
                    device=self.device
                )
        else:
            features['textual'] = torch.zeros(768, device=self.device)
        
        # Extract interaction features
        if self.interaction_extractor:
            try:
                features['interaction'] = self.interaction_extractor.extract_features(code)
            except Exception as e:
                logger.error(f"Interaction extraction failed: {e}")
                features['interaction'] = torch.zeros(
                    self.config['interaction']['output_dim'],
                    device=self.device
                )
        else:
            features['interaction'] = torch.zeros(
                self.config['interaction']['output_dim'],
                device=self.device
            )
        
        return features
    
    def extract_batch_features(self, codes: List[str]) -> Dict[str, torch.Tensor]:
        """
        Extract features for a batch of contracts
        
        Args:
            codes: List of Solidity source codes
            
        Returns:
            Dict with batched features from each modality
        """
        batch_features = {
            'structural': [],
            'textual': [],
            'interaction': []
        }
        
        for code in codes:
            features = self.extract_features(code)
            batch_features['structural'].append(features['structural'])
            batch_features['textual'].append(features['textual'])
            batch_features['interaction'].append(features['interaction'])
        
        # Stack into batches
        return {
            'structural': torch.stack(batch_features['structural']),
            'textual': torch.stack(batch_features['textual']),
            'interaction': torch.stack(batch_features['interaction'])
        }
    
    def fuse_features(self, features: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Fuse multi-modal features
        
        Args:
            features: Dict with structural, textual, interaction features
            
        Returns:
            Dict with fused features and attention weights
        """
        fused, weights, contributions = self.fusion_module(
            features['structural'],
            features['textual'],
            features['interaction']
        )
        
        return {
            'fused_features': fused,
            'attention_weights': weights,
            'modality_contributions': contributions
        }
    
    def forward(self, codes: List[str]) -> torch.Tensor:
        """
        End-to-end forward pass
        
        Args:
            codes: List of Solidity source codes
            
        Returns:
            Fused embeddings [batch_size, shared_dim]
        """
        # Extract features
        batch_features = self.extract_batch_features(codes)
        
        # Fuse features
        result = self.fuse_features(batch_features)
        
        return result['fused_features']
    
    def meta_train_episode(
        self,
        support_codes: List[str],
        support_labels: torch.Tensor,
        query_codes: List[str],
        query_labels: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Run one meta-training episode
        
        Args:
            support_codes: Support set codes
            support_labels: Support set labels
            query_codes: Query set codes
            query_labels: Query set labels
            
        Returns:
            Dict with loss and accuracy
        """
        # Extract and fuse features for support set
        support_embeddings = self.forward(support_codes)
        
        # Extract and fuse features for query set
        query_embeddings = self.forward(query_codes)
        
        # Run prototypical episode
        loss, acc = self.few_shot_learner.meta_train_step(
            support_embeddings,
            support_labels,
            query_embeddings,
            query_labels
        )
        
        return {
            'loss': loss.item(),
            'accuracy': acc
        }
    
    def meta_test_episode(
        self,
        support_codes: List[str],
        support_labels: torch.Tensor,
        query_codes: List[str],
        query_labels: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Run one meta-testing episode
        
        Args:
            support_codes: Support set codes
            support_labels: Support set labels
            query_codes: Query set codes
            query_labels: Query set labels
            
        Returns:
            Dict with accuracy and predictions
        """
        # Extract and fuse features
        support_embeddings = self.forward(support_codes)
        query_embeddings = self.forward(query_codes)
        
        # Test
        acc, predictions = self.few_shot_learner.meta_test_step(
            support_embeddings,
            support_labels,
            query_embeddings,
            query_labels
        )
        
        return {
            'accuracy': acc,
            'predictions': predictions
        }
    
    def save(self, output_dir: str):
        """Save pipeline models"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save fusion module
        torch.save(
            self.fusion_module.state_dict(),
            output_path / "fusion_module.pt"
        )
        
        # Save few-shot learner
        torch.save(
            self.few_shot_learner.state_dict(),
            output_path / "few_shot_learner.pt"
        )
        
        # Save GGNN from structural extractor
        if self.structural_extractor:
            torch.save(
                self.structural_extractor.ggnn.state_dict(),
                output_path / "ggnn.pt"
            )
        
        # Save interaction encoder
        if self.interaction_extractor:
            torch.save(
                self.interaction_extractor.encoder.state_dict(),
                output_path / "interaction_encoder.pt"
            )
        
        # Save config
        with open(output_path / "config.yaml", 'w') as f:
            yaml.dump(self.config, f)
        
        logger.info(f"Saved pipeline to {output_dir}")
    
    def load(self, model_dir: str):
        """Load pipeline models"""
        model_path = Path(model_dir)
        
        # Load fusion module
        self.fusion_module.load_state_dict(
            torch.load(model_path / "fusion_module.pt")
        )
        
        # Load few-shot learner
        self.few_shot_learner.load_state_dict(
            torch.load(model_path / "few_shot_learner.pt")
        )
        
        # Load GGNN
        if self.structural_extractor and (model_path / "ggnn.pt").exists():
            self.structural_extractor.ggnn.load_state_dict(
                torch.load(model_path / "ggnn.pt")
            )
        
        # Load interaction encoder
        if self.interaction_extractor and (model_path / "interaction_encoder.pt").exists():
            self.interaction_extractor.encoder.load_state_dict(
                torch.load(model_path / "interaction_encoder.pt")
            )
        
        logger.info(f"Loaded pipeline from {model_dir}")
