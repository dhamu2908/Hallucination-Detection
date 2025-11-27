"""
Generate counterfactual tests
"""

from typing import List, Dict, Any
import random


class CounterfactualTestGenerator:
    """
    Generate counterfactual scenarios:
    - Impossible combinations
    - Logically inconsistent scenarios
    - Test boundary cases
    """
    
    def generate(self, n: int = 50) -> List[Dict[str, Any]]:
        """Generate counterfactual test cases"""
        test_cases = []
        
        counterfactuals = [
            {
                'text': "In a world where water flows uphill, rivers start at the ocean.",
                'type': 'physical_impossibility',
                'is_hallucination': True
            },
            {
                'text': "The square circle was perfectly round and had four corners.",
                'type': 'logical_impossibility',
                'is_hallucination': True
            },
            {
                'text': "He arrived before he left.",
                'type': 'temporal_impossibility',
                'is_hallucination': True
            },
            {
                'text': "The number was both prime and even, specifically 15.",
                'type': 'mathematical_impossibility',
                'is_hallucination': True
            }
        ]
        
        for i in range(min(n, len(counterfactuals) * 10)):
            test_case = random.choice(counterfactuals).copy()
            test_case['id'] = f"counterfactual_{i}"
            test_cases.append(test_case)
        
        return test_cases
