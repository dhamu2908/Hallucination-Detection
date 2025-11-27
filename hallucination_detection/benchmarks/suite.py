"""
Complete benchmark suite
"""

from typing import List, Dict, Any, Optional
from .synthetic import SyntheticHallucinationGenerator
from .counterfactual import CounterfactualTestGenerator
from .perturbation import PerturbationTester
from .evaluator import BenchmarkEvaluator, EvaluationMetrics


class BenchmarkSuite:
    """
    Complete benchmarking suite for hallucination detection
    """
    
    def __init__(self):
        """Initialize benchmark suite"""
        self.synthetic_gen = SyntheticHallucinationGenerator()
        self.counterfactual_gen = CounterfactualTestGenerator()
        self.perturbation_tester = PerturbationTester()
        self.evaluator = BenchmarkEvaluator()
        
        self.test_cases = []
    
    def add_synthetic_hallucinations(
        self,
        n: int = 100,
        types: Optional[List[str]] = None
    ):
        """Add synthetic hallucination test cases"""
        cases = self.synthetic_gen.generate(n, types)
        self.test_cases.extend(cases)
    
    def add_counterfactual_tests(self, n: int = 50):
        """Add counterfactual test cases"""
        cases = self.counterfactual_gen.generate(n)
        self.test_cases.extend(cases)
    
    def add_perturbation_tests(
        self,
        factual_texts: List[str],
        n_perturbations: int = 3
    ):
        """Add perturbation-based test cases"""
        cases = self.perturbation_tester.perturb(factual_texts, n_perturbations)
        self.test_cases.extend(cases)
    
    def add_domain_tests(self, domain: str, n: int = 75):
        """Add domain-specific tests"""
        # Placeholder for domain-specific generation
        # Would include medical, legal, scientific domain tests
        pass
    
    def evaluate(
        self,
        detector,
        threshold: float = 0.5
    ) -> EvaluationMetrics:
        """
        Evaluate detector on benchmark
        
        Args:
            detector: HallucinationDetector instance
            threshold: Detection threshold
        
        Returns:
            EvaluationMetrics
        """
        predictions = []
        
        for test_case in self.test_cases:
            result = detector.detect(test_case['text'])
            predictions.append({
                'id': test_case['id'],
                'score': result.score,
                'is_hallucination': result.is_hallucination
            })
        
        return self.evaluator.evaluate(predictions, self.test_cases, threshold)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get benchmark statistics"""
        total = len(self.test_cases)
        hallucinations = sum(1 for tc in self.test_cases if tc.get('is_hallucination', False))
        
        type_counts = {}
        for tc in self.test_cases:
            tc_type = tc.get('type', 'unknown')
            type_counts[tc_type] = type_counts.get(tc_type, 0) + 1
        
        return {
            'total_cases': total,
            'hallucinations': hallucinations,
            'factual': total - hallucinations,
            'types': type_counts
        }
