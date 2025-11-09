"""
Unit tests for classification module
"""

import unittest
import torch
import sys
sys.path.insert(0, '.')

from src.classification import FewShotLearner, PrototypicalNetwork

class TestPrototypicalNetwork(unittest.TestCase):
    """Test cases for PrototypicalNetwork"""
    
    def setUp(self):
        self.proto_net = PrototypicalNetwork(feature_dim=128, hidden_dim=64)
        
    def test_forward(self):
        """Test forward pass"""
        batch_size = 8
        feature_dim = 128
        
        features = torch.randn(batch_size, feature_dim)
        embedded = self.proto_net(features)
        
        self.assertEqual(embedded.shape, (batch_size, feature_dim))
        
    def test_compute_prototypes(self):
        """Test prototype computation"""
        n_support = 15  # 5 classes x 3 examples
        feature_dim = 128
        
        support_features = torch.randn(n_support, feature_dim)
        support_labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
        
        prototypes = self.proto_net.compute_prototypes(support_features, support_labels)
        
        self.assertEqual(prototypes.shape, (5, feature_dim))
        
    def test_classify(self):
        """Test classification"""
        n_query = 10
        n_classes = 5
        feature_dim = 128
        
        query_features = torch.randn(n_query, feature_dim)
        prototypes = torch.randn(n_classes, feature_dim)
        
        logits = self.proto_net.classify(query_features, prototypes)
        
        self.assertEqual(logits.shape, (n_query, n_classes))

class TestFewShotLearner(unittest.TestCase):
    """Test cases for FewShotLearner"""
    
    def setUp(self):
        self.learner = FewShotLearner(
            feature_dim=128,
            hidden_dim=64,
            n_way=5,
            k_shot=3
        )
        
    def test_create_episode(self):
        """Test episode creation"""
        n_samples = 100
        feature_dim = 128
        n_classes = 5
        
        features = torch.randn(n_samples, feature_dim)
        labels = torch.randint(0, n_classes, (n_samples,))
        
        support_feat, support_lab, query_feat, query_lab = self.learner.create_episode(
            features, labels, n_query=5
        )
        
        # 5 classes x 3 examples = 15 support samples
        self.assertEqual(support_feat.shape[0], 15)
        # 5 classes x 5 examples = 25 query samples
        self.assertEqual(query_feat.shape[0], 25)
        
    def test_train_episode(self):
        """Test training on an episode"""
        n_way = 3
        k_shot = 2
        n_query = 5
        feature_dim = 128
        
        support_features = torch.randn(n_way * k_shot, feature_dim)
        support_labels = torch.tensor([0, 0, 1, 1, 2, 2])
        query_features = torch.randn(n_way * n_query, feature_dim)
        query_labels = torch.randint(0, n_way, (n_way * n_query,))
        
        loss = self.learner.train_episode(
            support_features, support_labels,
            query_features, query_labels
        )
        
        self.assertIsInstance(loss, float)
        self.assertGreater(loss, 0)
        
    def test_evaluate_episode(self):
        """Test evaluation on an episode"""
        n_way = 3
        k_shot = 2
        n_query = 5
        feature_dim = 128
        
        support_features = torch.randn(n_way * k_shot, feature_dim)
        support_labels = torch.tensor([0, 0, 1, 1, 2, 2])
        query_features = torch.randn(n_way * n_query, feature_dim)
        query_labels = torch.randint(0, n_way, (n_way * n_query,))
        
        metrics = self.learner.evaluate_episode(
            support_features, support_labels,
            query_features, query_labels
        )
        
        self.assertIn('accuracy', metrics)
        self.assertIn('loss', metrics)
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)

if __name__ == '__main__':
    unittest.main()
