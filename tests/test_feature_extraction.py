"""
Unit tests for feature extraction modules
"""

import unittest
import torch
import sys
sys.path.insert(0, '.')

from src.feature_extraction import (
    StructuralFeatureExtractor,
    TextualFeatureExtractor,
    InteractionFeatureExtractor
)

class TestStructuralFeatureExtractor(unittest.TestCase):
    """Test cases for StructuralFeatureExtractor"""
    
    def setUp(self):
        self.extractor = StructuralFeatureExtractor(
            hidden_dim=64,
            output_dim=128
        )
        
    def test_extract_features(self):
        """Test structural feature extraction"""
        code = """
        pragma solidity ^0.8.0;
        contract Test {
            function test() public {
                uint256 x = 1;
            }
        }
        """
        features = self.extractor.extract_features(code)
        
        self.assertIsInstance(features, torch.Tensor)
        self.assertEqual(features.shape[0], 128)
        
    def test_extract_batch_features(self):
        """Test batch feature extraction"""
        codes = [
            "contract A { function f() {} }",
            "contract B { function g() {} }"
        ]
        features = self.extractor.extract_batch_features(codes)
        
        self.assertIsInstance(features, torch.Tensor)
        self.assertEqual(features.shape[0], 2)
        self.assertEqual(features.shape[1], 128)

class TestTextualFeatureExtractor(unittest.TestCase):
    """Test cases for TextualFeatureExtractor"""
    
    def setUp(self):
        self.extractor = TextualFeatureExtractor(
            model_name="microsoft/codebert-base",
            max_length=256,
            output_dim=128
        )
        
    def test_extract_features(self):
        """Test textual feature extraction"""
        code = "pragma solidity ^0.8.0; contract Test {}"
        features = self.extractor.extract_features(code)
        
        self.assertIsInstance(features, torch.Tensor)
        self.assertEqual(features.shape[0], 128)
        
    def test_extract_batch_features(self):
        """Test batch feature extraction"""
        codes = [
            "contract A {}",
            "contract B {}"
        ]
        features = self.extractor.extract_batch_features(codes)
        
        self.assertIsInstance(features, torch.Tensor)
        self.assertEqual(features.shape[0], 2)

class TestInteractionFeatureExtractor(unittest.TestCase):
    """Test cases for InteractionFeatureExtractor"""
    
    def setUp(self):
        self.extractor = InteractionFeatureExtractor(output_dim=128)
        
    def test_extract_features(self):
        """Test interaction feature extraction"""
        code = """
        contract Bridge {
            function lock() public {}
            function unlock() public {}
            function bridge() public {}
        }
        """
        features = self.extractor.extract_features(code)
        
        self.assertIsInstance(features, torch.Tensor)
        self.assertEqual(features.shape[0], 128)
        
    def test_detect_primitives(self):
        """Test cross-chain primitives detection"""
        code = """
        contract Oracle {
            function getPrice() public {}
            function latestRoundData() public {}
        }
        """
        analysis = self.extractor.analyze_cross_chain_patterns(code)
        
        self.assertIn('primitives', analysis)
        self.assertIn('risk_scores', analysis)

if __name__ == '__main__':
    unittest.main()
