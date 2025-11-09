"""
Unit tests for fusion module
"""

import unittest
import torch
import sys
sys.path.insert(0, '.')

from src.fusion import MultiModalFeatureFusion, AttentionFusion

class TestAttentionFusion(unittest.TestCase):
    """Test cases for AttentionFusion"""
    
    def setUp(self):
        self.fusion = AttentionFusion(feature_dim=128, hidden_dim=64)
        
    def test_forward(self):
        """Test forward pass"""
        batch_size = 4
        feature_dim = 128
        
        structural = torch.randn(batch_size, feature_dim)
        textual = torch.randn(batch_size, feature_dim)
        interaction = torch.randn(batch_size, feature_dim)
        
        fused, attention_weights = self.fusion(structural, textual, interaction)
        
        self.assertEqual(fused.shape, (batch_size, feature_dim))
        self.assertEqual(attention_weights.shape, (batch_size, 3))
        
        # Check attention weights sum to 1
        weights_sum = attention_weights.sum(dim=1)
        self.assertTrue(torch.allclose(weights_sum, torch.ones(batch_size), atol=1e-6))
        
    def test_attention_weights(self):
        """Test attention weight computation"""
        batch_size = 2
        feature_dim = 128
        
        structural = torch.randn(batch_size, feature_dim)
        textual = torch.randn(batch_size, feature_dim)
        interaction = torch.randn(batch_size, feature_dim)
        
        attention_weights = self.fusion.get_attention_weights(
            structural, textual, interaction
        )
        
        self.assertEqual(attention_weights.shape, (batch_size, 3))
        self.assertTrue(torch.all(attention_weights >= 0))
        self.assertTrue(torch.all(attention_weights <= 1))

class TestMultiModalFeatureFusion(unittest.TestCase):
    """Test cases for MultiModalFeatureFusion"""
    
    def setUp(self):
        self.fusion = MultiModalFeatureFusion(feature_dim=128, hidden_dim=64)
        
    def test_fuse_features(self):
        """Test feature fusion"""
        batch_size = 4
        feature_dim = 128
        
        features_dict = {
            'structural': torch.randn(batch_size, feature_dim),
            'textual': torch.randn(batch_size, feature_dim),
            'interaction': torch.randn(batch_size, feature_dim)
        }
        
        result = self.fusion.fuse_features(features_dict)
        
        self.assertIn('fused_features', result)
        self.assertIn('attention_weights', result)
        self.assertIn('modality_contributions', result)
        
        self.assertEqual(result['fused_features'].shape, (batch_size, feature_dim))
        
    def test_analyze_attention_patterns(self):
        """Test attention pattern analysis"""
        batch_size = 4
        feature_dim = 128
        
        features_dict = {
            'structural': torch.randn(batch_size, feature_dim),
            'textual': torch.randn(batch_size, feature_dim),
            'interaction': torch.randn(batch_size, feature_dim)
        }
        
        analysis = self.fusion.analyze_attention_patterns(features_dict)
        
        self.assertIn('mean_attention', analysis)
        self.assertIn('std_attention', analysis)
        self.assertIn('dominant_modality', analysis)

if __name__ == '__main__':
    unittest.main()
