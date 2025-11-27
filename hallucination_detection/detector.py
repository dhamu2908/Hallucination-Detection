from typing import List, Dict, Optional, Any
import numpy as np

from .result import DetectionResult, Issue, IssueType, IssueSeverity
from .detectors.intrinsic import UncertaintyDetector, SelfConsistencyDetector, AttentionAnalyzer
from .detectors.consistency import MultiPerspectiveChecker, ContradictionDetector
from .detectors.verification import EntityVerifier, NumericalVerifier, TemporalVerifier
from .ensemble import EnsembleAggregator


class HallucinationDetector:
    """Detects hallucinations using intrinsic signals, consistency checks, and external verification."""
    
    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        enable_intrinsic: bool = True,
        enable_consistency: bool = True,
        enable_verification: bool = True,
        domain: Optional[str] = None,
        strictness: str = "medium",
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.model_name = model_name
        self.domain = domain
        self.strictness = strictness
        self.config = config or {}
        
        self.detectors = {}
        
        if enable_intrinsic:
            self.detectors['uncertainty'] = UncertaintyDetector(model_name, api_key)
            self.detectors['self_consistency'] = SelfConsistencyDetector(model_name, api_key)
            self.detectors['attention'] = AttentionAnalyzer()
        
        if enable_consistency:
            self.detectors['multi_perspective'] = MultiPerspectiveChecker(model_name, api_key)
            self.detectors['contradiction'] = ContradictionDetector(model_name, api_key)
        
        if enable_verification:
            self.detectors['entity'] = EntityVerifier()
            self.detectors['numerical'] = NumericalVerifier()
            self.detectors['temporal'] = TemporalVerifier()
        
        self.aggregator = EnsembleAggregator(strictness=strictness, domain=domain)
    
    def detect(self, text: str, context: Optional[str] = None, 
               question: Optional[str] = None, return_details: bool = True) -> DetectionResult:
        """Analyze text and return detection results with score, confidence, and issues."""
        all_issues = []
        method_scores = {}
        metadata = {
            'text_length': len(text),
            'domain': self.domain,
            'strictness': self.strictness
        }
        
        # Run intrinsic detectors
        if 'uncertainty' in self.detectors:
            uncertainty_result = self.detectors['uncertainty'].analyze(
                text, context
            )
            method_scores['uncertainty'] = uncertainty_result['score']
            all_issues.extend(uncertainty_result.get('issues', []))
            if return_details:
                metadata['uncertainty_details'] = uncertainty_result
        
        if 'self_consistency' in self.detectors and question:
            consistency_result = self.detectors['self_consistency'].check(
                question, text, context
            )
            method_scores['self_consistency'] = consistency_result['score']
            all_issues.extend(consistency_result.get('issues', []))
            if return_details:
                metadata['self_consistency_details'] = consistency_result
        
        if 'attention' in self.detectors:
            attention_result = self.detectors['attention'].analyze(text)
            method_scores['attention'] = attention_result['score']
            all_issues.extend(attention_result.get('issues', []))
        
        # Run consistency checkers
        if 'multi_perspective' in self.detectors and question:
            perspective_result = self.detectors['multi_perspective'].check(
                question, text, context
            )
            method_scores['multi_perspective'] = perspective_result['score']
            all_issues.extend(perspective_result.get('issues', []))
        
        if 'contradiction' in self.detectors:
            contradiction_result = self.detectors['contradiction'].detect(text)
            method_scores['contradiction'] = contradiction_result['score']
            all_issues.extend(contradiction_result.get('issues', []))
        
        # Run verification methods
        if 'entity' in self.detectors:
            entity_result = self.detectors['entity'].verify(text)
            method_scores['entity'] = entity_result['score']
            all_issues.extend(entity_result.get('issues', []))
        
        if 'numerical' in self.detectors:
            numerical_result = self.detectors['numerical'].verify(text)
            method_scores['numerical'] = numerical_result['score']
            all_issues.extend(numerical_result.get('issues', []))
        
        if 'temporal' in self.detectors:
            temporal_result = self.detectors['temporal'].verify(text)
            method_scores['temporal'] = temporal_result['score']
            all_issues.extend(temporal_result.get('issues', []))
        
        # Aggregate results
        final_score, confidence = self.aggregator.aggregate(
            method_scores,
            all_issues
        )
        
        return DetectionResult(
            score=final_score,
            confidence=confidence,
            issues=all_issues,
            method_scores=method_scores,
            metadata=metadata
        )
    
    def detect_batch(self, texts: List[str], contexts: Optional[List[str]] = None,
                     questions: Optional[List[str]] = None) -> List[DetectionResult]:
        """Process multiple texts and return their detection results."""
        contexts = contexts or [None] * len(texts)
        questions = questions or [None] * len(texts)
        
        results = []
        for text, context, question in zip(texts, contexts, questions):
            result = self.detect(text, context, question, return_details=False)
            results.append(result)
        
        return results
    
    def configure_domain(self, domain: str, config: Dict[str, Any]):
        """Update domain-specific settings."""
        self.domain = domain
        self.config.update(config)
        self.aggregator.configure_domain(domain, config)
    
    def set_strictness(self, level: str):
        """Adjust detection threshold (low, medium, high)."""
        self.strictness = level
        self.aggregator.set_strictness(level)
    
    def get_available_methods(self) -> List[str]:
        return list(self.detectors.keys())
