"""
Unit tests for evaluation module
"""

import unittest
import numpy as np
import sys
sys.path.insert(0, '.')

from src.evaluation import VulnerabilityMetrics, CrossValidationEvaluator

class TestVulnerabilityMetrics(unittest.TestCase):
    """Test cases for VulnerabilityMetrics"""
    
    def setUp(self):
        self.metrics = VulnerabilityMetrics(
            class_names=["Reentrancy", "Bridge Attack", "Oracle"]
        )
        
    def test_compute_basic_metrics(self):
        """Test basic metrics computation"""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 2])
        
        metrics = self.metrics.compute_basic_metrics(y_true, y_pred)
        
        self.assertIn('accuracy', metrics)
        self.assertIn('precision_macro', metrics)
        self.assertIn('recall_macro', metrics)
        self.assertIn('f1_macro', metrics)
        
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)
        
    def test_compute_per_class_metrics(self):
        """Test per-class metrics computation"""
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 2, 2, 2])
        
        per_class = self.metrics.compute_per_class_metrics(y_true, y_pred)
        
        self.assertIsInstance(per_class, dict)
        for class_name, class_metrics in per_class.items():
            self.assertIn('precision', class_metrics)
            self.assertIn('recall', class_metrics)
            self.assertIn('f1', class_metrics)
            
    def test_compute_confusion_matrix(self):
        """Test confusion matrix computation"""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 2])
        
        cm = self.metrics.compute_confusion_matrix(y_true, y_pred)
        
        self.assertEqual(cm.shape, (3, 3))
        self.assertGreaterEqual(cm.sum(), len(y_true))
        
    def test_evaluate_few_shot_performance(self):
        """Test few-shot performance evaluation"""
        episode_results = [
            {'accuracy': 0.8, 'loss': 0.5},
            {'accuracy': 0.85, 'loss': 0.45},
            {'accuracy': 0.75, 'loss': 0.6}
        ]
        
        metrics = self.metrics.evaluate_few_shot_performance(episode_results)
        
        self.assertIn('mean_accuracy', metrics)
        self.assertIn('std_accuracy', metrics)
        self.assertIn('confidence_interval_95', metrics)
        
        self.assertAlmostEqual(metrics['mean_accuracy'], 0.8, places=2)

class TestCrossValidationEvaluator(unittest.TestCase):
    """Test cases for CrossValidationEvaluator"""
    
    def setUp(self):
        self.evaluator = CrossValidationEvaluator(n_folds=3)
        
    def test_stratified_split(self):
        """Test stratified split creation"""
        n_samples = 60
        features = np.random.randn(n_samples, 10)
        labels = np.repeat([0, 1, 2], 20)
        
        splits = self.evaluator.stratified_split(features, labels)
        
        self.assertEqual(len(splits), 3)
        
        for train_idx, test_idx in splits:
            self.assertIsInstance(train_idx, np.ndarray)
            self.assertIsInstance(test_idx, np.ndarray)
            self.assertGreater(len(train_idx), len(test_idx))

if __name__ == '__main__':
    unittest.main()
