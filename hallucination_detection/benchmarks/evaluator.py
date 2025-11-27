"""
Benchmark evaluator
"""

from typing import List, Dict, Any
import numpy as np
from dataclasses import dataclass


@dataclass
class EvaluationMetrics:
    """Evaluation metrics"""
    precision: float
    recall: float
    f1: float
    accuracy: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    threshold: float = 0.5


class BenchmarkEvaluator:
    """
    Evaluate detector performance on benchmark
    """
    
    def evaluate(
        self,
        predictions: List[Dict[str, Any]],
        test_cases: List[Dict[str, Any]],
        threshold: float = 0.5
    ) -> EvaluationMetrics:
        """
        Evaluate predictions against test cases
        
        Args:
            predictions: List of {id, score, is_hallucination}
            test_cases: List of {id, is_hallucination}
            threshold: Score threshold for classification
        
        Returns:
            EvaluationMetrics
        """
        # Align predictions with test cases
        pred_dict = {p['id']: p for p in predictions}
        
        tp = fp = tn = fn = 0
        
        for test_case in test_cases:
            test_id = test_case['id']
            true_label = test_case['is_hallucination']
            
            if test_id in pred_dict:
                pred = pred_dict[test_id]
                pred_label = pred['score'] > threshold
                
                if true_label and pred_label:
                    tp += 1
                elif not true_label and pred_label:
                    fp += 1
                elif not true_label and not pred_label:
                    tn += 1
                elif true_label and not pred_label:
                    fn += 1
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
        
        return EvaluationMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            accuracy=accuracy,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            threshold=threshold
        )
