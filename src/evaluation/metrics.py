"""
Evaluation metrics module for CrossGuard
Computes precision, recall, F1-score and other performance metrics
"""

import logging
import numpy as np
import torch
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class VulnerabilityMetrics:
    """
    Comprehensive metrics for vulnerability detection evaluation
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize metrics calculator
        
        Args:
            class_names: Names of vulnerability classes
        """
        self.class_names = class_names or []
        
    def compute_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Compute basic classification metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with basic metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_micro': precision_score(y_true, y_pred, average='micro', zero_division=0),
            'recall_micro': recall_score(y_true, y_pred, average='micro', zero_division=0),
            'f1_micro': f1_score(y_true, y_pred, average='micro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        return metrics
    
    def compute_per_class_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Compute per-class metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with per-class metrics
        """
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        
        precision_scores = precision_score(y_true, y_pred, labels=unique_classes, average=None, zero_division=0)
        recall_scores = recall_score(y_true, y_pred, labels=unique_classes, average=None, zero_division=0)
        f1_scores = f1_score(y_true, y_pred, labels=unique_classes, average=None, zero_division=0)
        
        per_class_metrics = {}
        for i, class_label in enumerate(unique_classes):
            class_name = self.class_names[class_label] if class_label < len(self.class_names) else f"class_{class_label}"
            per_class_metrics[class_name] = {
                'precision': precision_scores[i],
                'recall': recall_scores[i],
                'f1': f1_scores[i],
                'support': np.sum(y_true == class_label)
            }
        
        return per_class_metrics
    
    def compute_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Compute confusion matrix
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix
        """
        return confusion_matrix(y_true, y_pred)
    
    def compute_roc_metrics(self, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        """
        Compute ROC-related metrics
        
        Args:
            y_true: Ground truth labels (binary)
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with ROC metrics
        """
        try:
            auc_score = roc_auc_score(y_true, y_prob)
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            
            return {
                'auc': auc_score,
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds
            }
        except Exception as e:
            logger.warning(f"Could not compute ROC metrics: {e}")
            return {'auc': 0.0, 'fpr': [], 'tpr': [], 'thresholds': []}
    
    def compute_pr_metrics(self, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        """
        Compute Precision-Recall metrics
        
        Args:
            y_true: Ground truth labels (binary)
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with PR metrics
        """
        try:
            precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
            
            # Compute area under PR curve
            pr_auc = np.trapz(precision, recall)
            
            return {
                'pr_auc': pr_auc,
                'precision': precision,
                'recall': recall,
                'thresholds': thresholds
            }
        except Exception as e:
            logger.warning(f"Could not compute PR metrics: {e}")
            return {'pr_auc': 0.0, 'precision': [], 'recall': [], 'thresholds': []}
    
    def evaluate_few_shot_performance(self, episode_results: List[Dict[str, float]]) -> Dict[str, float]:
        """
        Evaluate few-shot learning performance across episodes
        
        Args:
            episode_results: List of episode evaluation results
            
        Returns:
            Dictionary with aggregated performance metrics
        """
        if not episode_results:
            return {}
        
        accuracies = [result['accuracy'] for result in episode_results]
        losses = [result['loss'] for result in episode_results if 'loss' in result]
        
        metrics = {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'min_accuracy': np.min(accuracies),
            'max_accuracy': np.max(accuracies),
            'confidence_interval_95': {
                'lower': np.percentile(accuracies, 2.5),
                'upper': np.percentile(accuracies, 97.5)
            }
        }
        
        if losses:
            metrics.update({
                'mean_loss': np.mean(losses),
                'std_loss': np.std(losses)
            })
        
        return metrics
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> str:
        """
        Generate detailed classification report
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            
        Returns:
            Classification report string
        """
        target_names = self.class_names if self.class_names else None
        return classification_report(y_true, y_pred, target_names=target_names)
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                             save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            save_path: Path to save the plot
        """
        cm = self.compute_confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names or range(cm.shape[1]),
                    yticklabels=self.class_names or range(cm.shape[0]))
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray,
                      save_path: Optional[str] = None) -> None:
        """
        Plot ROC curve
        
        Args:
            y_true: Ground truth labels (binary)
            y_prob: Predicted probabilities
            save_path: Path to save the plot
        """
        roc_metrics = self.compute_roc_metrics(y_true, y_prob)
        
        if not roc_metrics['fpr']:
            logger.warning("Cannot plot ROC curve: no valid data")
            return
        
        plt.figure(figsize=(8, 6))
        plt.plot(roc_metrics['fpr'], roc_metrics['tpr'], 
                label=f"ROC Curve (AUC = {roc_metrics['auc']:.3f})")
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_prob: np.ndarray,
                                   save_path: Optional[str] = None) -> None:
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: Ground truth labels (binary)
            y_prob: Predicted probabilities
            save_path: Path to save the plot
        """
        pr_metrics = self.compute_pr_metrics(y_true, y_prob)
        
        if not pr_metrics['precision']:
            logger.warning("Cannot plot PR curve: no valid data")
            return
        
        plt.figure(figsize=(8, 6))
        plt.plot(pr_metrics['recall'], pr_metrics['precision'],
                label=f"PR Curve (AUC = {pr_metrics['pr_auc']:.3f})")
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"PR curve saved to {save_path}")
        
        plt.show()
    
    def compute_comprehensive_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray,
                                       y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Compute comprehensive evaluation metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)
            
        Returns:
            Dictionary with all evaluation metrics
        """
        evaluation = {
            'basic_metrics': self.compute_basic_metrics(y_true, y_pred),
            'per_class_metrics': self.compute_per_class_metrics(y_true, y_pred),
            'confusion_matrix': self.compute_confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': self.generate_classification_report(y_true, y_pred)
        }
        
        # Add probability-based metrics if available
        if y_prob is not None:
            # For binary classification
            if len(np.unique(y_true)) == 2:
                evaluation['roc_metrics'] = self.compute_roc_metrics(y_true, y_prob)
                evaluation['pr_metrics'] = self.compute_pr_metrics(y_true, y_prob)
        
        return evaluation

class CrossValidationEvaluator:
    """
    Cross-validation evaluator for robust performance assessment
    """
    
    def __init__(self, n_folds: int = 5, metrics_calculator: Optional[VulnerabilityMetrics] = None):
        """
        Initialize cross-validation evaluator
        
        Args:
            n_folds: Number of cross-validation folds
            metrics_calculator: Metrics calculator instance
        """
        self.n_folds = n_folds
        self.metrics_calculator = metrics_calculator or VulnerabilityMetrics()
    
    def stratified_split(self, features: np.ndarray, labels: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create stratified splits for cross-validation
        
        Args:
            features: Feature array
            labels: Label array
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        from sklearn.model_selection import StratifiedKFold
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        splits = []
        
        for train_idx, test_idx in skf.split(features, labels):
            splits.append((train_idx, test_idx))
        
        return splits
    
    def evaluate_cross_validation(self, model, features: np.ndarray, labels: np.ndarray,
                                 fit_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Perform cross-validation evaluation
        
        Args:
            model: Model to evaluate (should have fit and predict methods)
            features: Feature array
            labels: Label array
            fit_params: Additional parameters for model fitting
            
        Returns:
            Dictionary with cross-validation results
        """
        fit_params = fit_params or {}
        splits = self.stratified_split(features, labels)
        
        fold_results = []
        
        for fold, (train_idx, test_idx) in enumerate(splits):
            logger.info(f"Evaluating fold {fold + 1}/{self.n_folds}")
            
            # Split data
            X_train, X_test = features[train_idx], features[test_idx]
            y_train, y_test = labels[train_idx], labels[test_idx]
            
            # Train model
            model.fit(X_train, y_train, **fit_params)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Compute metrics
            fold_metrics = self.metrics_calculator.compute_basic_metrics(y_test, y_pred)
            fold_metrics['fold'] = fold
            fold_results.append(fold_metrics)
        
        # Aggregate results
        cv_results = self._aggregate_cv_results(fold_results)
        
        return cv_results
    
    def _aggregate_cv_results(self, fold_results: List[Dict[str, float]]) -> Dict[str, Any]:
        """
        Aggregate cross-validation results
        
        Args:
            fold_results: List of fold evaluation results
            
        Returns:
            Aggregated results
        """
        metric_names = [key for key in fold_results[0].keys() if key != 'fold']
        
        aggregated = {}
        
        for metric in metric_names:
            values = [result[metric] for result in fold_results]
            aggregated[f'{metric}_mean'] = np.mean(values)
            aggregated[f'{metric}_std'] = np.std(values)
            aggregated[f'{metric}_min'] = np.min(values)
            aggregated[f'{metric}_max'] = np.max(values)
        
        aggregated['fold_results'] = fold_results
        aggregated['n_folds'] = len(fold_results)
        
        return aggregated 