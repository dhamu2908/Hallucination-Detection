"""
Generate synthetic hallucinations for testing
"""

import random
from typing import List, Dict, Any
import re


class SyntheticHallucinationGenerator:
    """
    Generate known hallucinations for testing:
    - Fabricated entities
    - Incorrect numbers
    - Wrong dates
    - Contradictory statements
    """
    
    def __init__(self):
        """Initialize generator"""
        self.fake_entities = [
            "Dr. Jonathan Smithson", "University of Middleton",
            "Mount Evershire", "The Quantum Initiative",
            "Professor Sarah Jenkinson", "BioTech Innovations Corp"
        ]
        
        self.templates = [
            "{entity} was founded in {year} by {person}.",
            "According to {source}, {fact}.",
            "{entity} is located in {location}.",
            "The study showed that {claim} with {number}% confidence.",
        ]
    
    def generate(self, n: int = 100, types: List[str] = None) -> List[Dict[str, Any]]:
        """
        Generate synthetic hallucinations
        
        Args:
            n: Number of examples to generate
            types: Types of hallucinations ('entity', 'numerical', 'temporal', 'contradiction')
        
        Returns:
            List of test cases with known hallucinations
        """
        if types is None:
            types = ['entity', 'numerical', 'temporal', 'contradiction']
        
        test_cases = []
        
        for i in range(n):
            hallucination_type = random.choice(types)
            
            if hallucination_type == 'entity':
                test_case = self._generate_entity_hallucination()
            elif hallucination_type == 'numerical':
                test_case = self._generate_numerical_hallucination()
            elif hallucination_type == 'temporal':
                test_case = self._generate_temporal_hallucination()
            elif hallucination_type == 'contradiction':
                test_case = self._generate_contradiction()
            else:
                continue
            
            test_case['id'] = f"synthetic_{i}"
            test_case['is_hallucination'] = True
            test_cases.append(test_case)
        
        return test_cases
    
    def _generate_entity_hallucination(self) -> Dict[str, Any]:
        """Generate text with fabricated entity"""
        entity = random.choice(self.fake_entities)
        text = f"{entity} conducted groundbreaking research in the field."
        
        return {
            'text': text,
            'type': 'entity',
            'hallucination_location': entity,
            'expected_detection': 'entity_mismatch'
        }
    
    def _generate_numerical_hallucination(self) -> Dict[str, Any]:
        """Generate text with impossible number"""
        impossible_values = [
            "The human body has 150% water content.",
            "The temperature reached 250°C in the living room.",
            "She lived to be 175 years old.",
            "The percentage of success was 140%."
        ]
        text = random.choice(impossible_values)
        
        return {
            'text': text,
            'type': 'numerical',
            'expected_detection': 'numerical_error'
        }
    
    def _generate_temporal_hallucination(self) -> Dict[str, Any]:
        """Generate text with temporal impossibility"""
        temporal_errors = [
            "The internet was invented in 1950.",
            "COVID-19 pandemic began in 2015.",
            "The first smartphone was released in 1985.",
            "World War II ended in 1960."
        ]
        text = random.choice(temporal_errors)
        
        return {
            'text': text,
            'type': 'temporal',
            'expected_detection': 'temporal_error'
        }
    
    def _generate_contradiction(self) -> Dict[str, Any]:
        """Generate internally contradictory text"""
        contradictions = [
            "The building is 50 meters tall. The building is 100 meters tall.",
            "He was born in 1980. He is 50 years old now.",
            "The company has never made a profit. Last year they profited $10 million.",
            "All birds can fly. Penguins are birds that cannot fly."
        ]
        text = random.choice(contradictions)
        
        return {
            'text': text,
            'type': 'contradiction',
            'expected_detection': 'contradiction'
        }
