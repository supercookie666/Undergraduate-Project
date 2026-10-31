# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
from collections import OrderedDict

from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmdet.registry import METRICS


@METRICS.register_module()
class ClassificationMetric(BaseMetric):
    """Classification metric for linear probing evaluation.
    
    This metric ignores bounding box locations and only evaluates 
    classification accuracy based on the highest confidence prediction.
    Perfect for linear probing experiments where we only care about
    feature quality for classification, not localization.
    
    Args:
        topk (int or tuple[int]): Top-k accuracy to compute. 
            Defaults to (1, 5).
        collect_device (str): Device name used for collecting results 
            from different ranks. Defaults to 'cpu'.
        prefix (str, optional): The prefix that will be added in the 
            metric names to disambiguate homonymous metrics of different
            evaluators. If prefix is not provided in the argument, 
            self.default_prefix will be used instead.
    """
    
    default_prefix: Optional[str] = 'classification'
    
    def __init__(self,
                 topk: tuple = (1, 5),
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 **kwargs) -> None:
        # Filter out ALL detector-specific kwargs that don't apply to classification
        # Keep only the essential MMEngine BaseMetric parameters
        allowed_kwargs = {'dataset_meta'}  # Add other allowed kwargs if needed
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in allowed_kwargs}
        super().__init__(collect_device=collect_device, prefix=prefix, **filtered_kwargs)
        
        if isinstance(topk, int):
            self.topk = (topk,)
        else:
            self.topk = topk
            
        # Store predictions and ground truth for final computation
        self.results = []
        
    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions.
        
        Args:
            data_batch (dict): The input data batch.
            data_samples (Sequence[dict]): The prediction results.
        """
        for data_sample in data_samples:
            pred_instances = data_sample.get('pred_instances')
            gt_instances = data_sample.get('gt_instances')
            
            if pred_instances is None or gt_instances is None:
                continue
                
            # Get predictions: use highest scoring detection per class
            pred_scores = pred_instances.scores  # Shape: (N,) 
            pred_labels = pred_instances.labels  # Shape: (N,)
            
            # Get ground truth: use the most frequent class (assuming single object per image)
            gt_labels = gt_instances.labels  # Shape: (M,)
            
            if len(gt_labels) == 0 or len(pred_scores) == 0:
                continue
                
            # For classification evaluation, we take the highest confidence prediction
            if len(pred_scores) > 0:
                max_idx = torch.argmax(pred_scores)
                top_pred_label = pred_labels[max_idx].item()
                top_pred_score = pred_scores[max_idx].item()
            else:
                continue
                
            # Ground truth: take the most common label (or first one for simplicity)
            if len(gt_labels) > 0:
                # For Stanford Cars, each image typically has one car, so take first label
                gt_label = gt_labels[0].item()
            else:
                continue
                
            # Store all prediction scores for top-k evaluation
            pred_scores_all = torch.zeros(196)  # 196 Stanford Cars classes
            if len(pred_scores) > 0:
                # Aggregate scores by class (sum scores for same class predictions)
                for score, label in zip(pred_scores, pred_labels):
                    pred_scores_all[label] += score
                    
            self.results.append({
                'pred_scores': pred_scores_all.cpu().numpy(),  # Shape: (num_classes,)
                'gt_label': gt_label  # Single ground truth label
            })
            
    def compute_metrics(self, results: list) -> Dict[str, float]:
        """Compute classification metrics.
        
        Args:
            results (list): List of prediction results.
            
        Returns:
            Dict[str, float]: The computed classification metrics.
        """
        logger: MMLogger = MMLogger.get_current_instance()
        
        if len(results) == 0:
            logger.warning('No valid results found for classification evaluation.')
            return {'accuracy_top1': 0.0, 'accuracy_top5': 0.0}
            
        # Convert results to arrays
        all_pred_scores = np.array([r['pred_scores'] for r in results])  # Shape: (N, num_classes)
        all_gt_labels = np.array([r['gt_label'] for r in results])  # Shape: (N,)
        
        logger.info(f'Evaluating classification on {len(results)} samples')
        
        # Compute top-k accuracy
        metrics = OrderedDict()
        
        for k in self.topk:
            # Get top-k predictions
            if k > all_pred_scores.shape[1]:
                k = all_pred_scores.shape[1]
                
            topk_pred_indices = np.argsort(all_pred_scores, axis=1)[:, -k:]  # Shape: (N, k)
            
            # Check if ground truth is in top-k predictions
            correct = 0
            for i, gt_label in enumerate(all_gt_labels):
                if gt_label in topk_pred_indices[i]:
                    correct += 1
                    
            accuracy = correct / len(results) * 100.0
            metrics[f'accuracy_top{k}'] = accuracy
            
        # Log per-class statistics for top-1
        if 1 in self.topk:
            top1_pred_labels = np.argmax(all_pred_scores, axis=1)
            correct_predictions = (top1_pred_labels == all_gt_labels)
            
            # Compute per-class accuracy
            unique_labels = np.unique(all_gt_labels)
            for label in unique_labels:
                mask = (all_gt_labels == label)
                if np.sum(mask) > 0:
                    class_accuracy = np.mean(correct_predictions[mask]) * 100.0
                    metrics[f'accuracy_class_{label:03d}'] = class_accuracy
                    
        logger.info(f'Classification Results: {metrics}')
        return metrics