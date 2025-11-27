import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from .result import Issue, IssueSeverity


@dataclass
class MethodConfig:
    weight: float = 1.0
    threshold: float = 0.5
    enabled: bool = True


class EnsembleAggregator:
    """Combines multiple detection methods with weighted averaging and domain-specific tuning."""
    
    def __init__(self, aggregation_mode: str = "weighted_average",
                 strictness: str = "medium", domain: Optional[str] = None):
        self.aggregation_mode = aggregation_mode
        self.strictness = strictness
        self.domain = domain
        self.method_configs = self._get_default_configs()
        
        self._apply_strictness(strictness)
        if domain:
            self._apply_domain_config(domain)
    
    def aggregate(self, method_scores: Dict[str, float],
                  issues: List[Issue]) -> Tuple[float, float]:
        """Combine method scores and return (final_score, confidence)."""
        if not method_scores:
            return 0.0, 0.0
        
        valid_scores = {}
        for method, score in method_scores.items():
            if method in self.method_configs and self.method_configs[method].enabled:
                valid_scores[method] = max(0.0, min(1.0, score))
        
        if not valid_scores:
            return 0.0, 0.0
        
        if self.aggregation_mode == "weighted_average":
            final_score = self._weighted_average(valid_scores)
        elif self.aggregation_mode == "max":
            final_score = self._max_score(valid_scores)
        elif self.aggregation_mode == "voting":
            final_score = self._voting(valid_scores)
        else:
            final_score = self._weighted_average(valid_scores)
        
        confidence = self._calculate_confidence(valid_scores, issues)
        final_score, confidence = self._calibrate(final_score, confidence, issues)
        
        return final_score, confidence
    
    def _weighted_average(self, scores: Dict[str, float]) -> float:
        total_weight = 0.0
        weighted_sum = 0.0
        
        for method, score in scores.items():
            weight = self.method_configs[method].weight
            weighted_sum += score * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _max_score(self, scores: Dict[str, float]) -> float:
        return max(scores.values()) if scores else 0.0
    
    def _voting(self, scores: Dict[str, float]) -> float:
        votes = 0
        total = 0
        
        for method, score in scores.items():
            threshold = self.method_configs[method].threshold
            if score > threshold:
                votes += 1
            total += 1
        
        return votes / total if total > 0 else 0.0
    
    def _calculate_confidence(self, scores: Dict[str, float], issues: List[Issue]) -> float:
        """Calculate confidence based on method agreement and issue quality."""
        if not scores:
            return 0.0
        
        score_values = list(scores.values())
        score_std = np.std(score_values)
        agreement = 1.0 - min(score_std, 1.0)
        
        avg_score = np.mean(score_values)
        borderline_penalty = 1.0 - 2.0 * abs(avg_score - 0.5)
        score_confidence = max(0.0, borderline_penalty)
        
        if issues:
            issue_confidences = [issue.confidence for issue in issues]
            avg_issue_confidence = np.mean(issue_confidences)
        else:
            avg_issue_confidence = 0.5
        
        confidence = (
            0.4 * agreement +
            0.3 * score_confidence +
            0.3 * avg_issue_confidence
        )
        
        return max(0.0, min(1.0, confidence))
    
    def _calibrate(self, score: float, confidence: float, issues: List[Issue]) -> Tuple[float, float]:
        
        if confidence < 0.5:
            calibrated_score = 0.5 + (score - 0.5) * 0.7
        else:
            calibrated_score = score
        
        critical_issues = [i for i in issues if i.severity == IssueSeverity.CRITICAL]
        if critical_issues:
            calibrated_score = min(1.0, calibrated_score + 0.1 * len(critical_issues))
            confidence = min(1.0, confidence + 0.05 * len(critical_issues))
        
        return calibrated_score, confidence
    
    def _get_default_configs(self) -> Dict[str, MethodConfig]:
        return {
            'uncertainty': MethodConfig(weight=0.15, threshold=0.6),
            'self_consistency': MethodConfig(weight=0.15, threshold=0.6),
            'attention': MethodConfig(weight=0.10, threshold=0.7),
            'semantic_entropy': MethodConfig(weight=0.10, threshold=0.7),
            'multi_perspective': MethodConfig(weight=0.15, threshold=0.6),
            'contradiction': MethodConfig(weight=0.15, threshold=0.5),
            'entity': MethodConfig(weight=0.10, threshold=0.6),
            'numerical': MethodConfig(weight=0.05, threshold=0.7),
            'temporal': MethodConfig(weight=0.05, threshold=0.7),
        }
    
    def _apply_strictness(self, level: str):
        if level == "low":
            multiplier = 1.2
        elif level == "high":
            multiplier = 0.8
        else:
            multiplier = 1.0
        
        for config in self.method_configs.values():
            config.threshold *= multiplier
            config.threshold = max(0.1, min(0.9, config.threshold))
    
    def _apply_domain_config(self, domain: str):
        if domain == "medical":
            self.method_configs['entity'].weight = 0.20
            self.method_configs['numerical'].weight = 0.15
            self.method_configs['uncertainty'].weight = 0.20
            self.method_configs['contradiction'].weight = 0.20
        
        elif domain == "creative":
            self.method_configs['entity'].weight = 0.05
            self.method_configs['contradiction'].weight = 0.10
            for config in self.method_configs.values():
                config.threshold *= 1.3
        
        elif domain == "factual":
            self.method_configs['entity'].weight = 0.15
            self.method_configs['numerical'].weight = 0.15
            self.method_configs['temporal'].weight = 0.15
            self.method_configs['contradiction'].weight = 0.20
    
    def configure_domain(self, domain: str, config: Dict[str, Any]):
        self.domain = domain
        self._apply_domain_config(domain)
        
        if 'method_weights' in config:
            for method, weight in config['method_weights'].items():
                if method in self.method_configs:
                    self.method_configs[method].weight = weight
        
        if 'method_thresholds' in config:
            for method, threshold in config['method_thresholds'].items():
                if method in self.method_configs:
                    self.method_configs[method].threshold = threshold
    
    def set_strictness(self, level: str):
        self.strictness = level
        self._apply_strictness(level)
    
    def set_method_weight(self, method: str, weight: float):
        if method in self.method_configs:
            self.method_configs[method].weight = weight
    
    def enable_method(self, method: str, enabled: bool = True):
        if method in self.method_configs:
            self.method_configs[method].enabled = enabled
