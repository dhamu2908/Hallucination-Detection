"""
Numerical claim verification
"""

import re
from typing import Dict, List, Any, Optional
import numpy as np

from ...result import Issue, IssueType, IssueSeverity


class NumericalVerifier:
    """
    Verify numerical claims:
    - Check plausibility of numbers
    - Verify mathematical relationships
    - Detect impossible values
    - Check unit consistency
    """
    
    def __init__(self):
        """Initialize numerical verifier"""
        # Known ranges for common quantities
        self.plausibility_ranges = {
            'age': (0, 120),
            'year': (1000, 2100),
            'temperature_celsius': (-100, 100),
            'temperature_fahrenheit': (-150, 150),
            'percentage': (0, 100),
            'speed_kmh': (0, 500),
            'speed_mph': (0, 300),
            'height_meters': (0, 10),
            'weight_kg': (0, 500),
        }
    
    def verify(self, text: str) -> Dict[str, Any]:
        """
        Verify numerical claims in text
        
        Args:
            text: Text to verify
        
        Returns:
            Dictionary with verification score and issues
        """
        issues = []
        
        # Extract numerical claims
        numerical_claims = self._extract_numerical_claims(text)
        
        if not numerical_claims:
            return {
                'score': 0.0,
                'issues': [],
                'metrics': {'num_claims': 0, 'implausible': 0}
            }
        
        # Check each claim
        implausible_count = 0
        
        for claim in numerical_claims:
            implausibility_score = self._check_plausibility(claim)
            
            if implausibility_score > 0.6:
                implausible_count += 1
                
                issues.append(Issue(
                    type=IssueType.NUMERICAL_ERROR,
                    description=f"Implausible numerical value: {claim['value']} {claim.get('unit', '')}",
                    severity=self._score_to_severity(implausibility_score),
                    confidence=implausibility_score,
                    location=claim.get('context', ''),
                    evidence={
                        'value': claim['value'],
                        'unit': claim.get('unit'),
                        'context': claim.get('context'),
                        'implausibility_score': implausibility_score
                    },
                    suggestions=["Verify this numerical value"]
                ))
        
        # Check mathematical consistency
        math_errors = self._check_mathematical_consistency(text, numerical_claims)
        for error in math_errors:
            issues.append(error)
        
        # Calculate overall score
        score = self._calculate_score(
            implausible_count,
            len(numerical_claims),
            len(math_errors)
        )
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {
                'num_claims': len(numerical_claims),
                'implausible': implausible_count,
                'math_errors': len(math_errors)
            }
        }
    
    def _extract_numerical_claims(self, text: str) -> List[Dict[str, Any]]:
        """Extract numerical values with context"""
        claims = []
        
        # Pattern for numbers with optional units
        pattern = r'(\d+(?:\.\d+)?)\s*([a-zA-Z%]+)?'
        
        matches = re.finditer(pattern, text)
        
        for match in matches:
            value_str = match.group(1)
            unit = match.group(2) if match.group(2) else None
            
            # Get surrounding context
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 20)
            context = text[start:end]
            
            try:
                value = float(value_str)
                claims.append({
                    'value': value,
                    'value_str': value_str,
                    'unit': unit,
                    'context': context.strip(),
                    'position': match.start()
                })
            except ValueError:
                continue
        
        return claims
    
    def _check_plausibility(self, claim: Dict[str, Any]) -> float:
        """
        Check plausibility of a numerical claim
        
        Returns:
            Implausibility score (0-1, higher = less plausible)
        """
        value = claim['value']
        unit = claim.get('unit', '').lower()
        context = claim.get('context', '').lower()
        
        # Check against known ranges
        implausibility = 0.0
        
        # Check percentage
        if unit in ['%', 'percent', 'percentage'] or 'percent' in context:
            if value < 0 or value > 100:
                implausibility = max(implausibility, 0.9)
            elif value > 100:
                implausibility = max(implausibility, 1.0)
        
        # Check years
        if 'year' in context or 'born' in context or 'founded' in context:
            if value < 1000 or value > 2100:
                implausibility = max(implausibility, 0.8)
        
        # Check ages
        if 'age' in context or 'old' in context or 'years old' in context:
            if value < 0 or value > 120:
                implausibility = max(implausibility, 0.9)
        
        # Check temperatures
        if unit in ['c', 'celsius', 'f', 'fahrenheit'] or 'temperature' in context:
            if unit in ['c', 'celsius']:
                if value < -100 or value > 100:
                    implausibility = max(implausibility, 0.7)
            elif unit in ['f', 'fahrenheit']:
                if value < -150 or value > 150:
                    implausibility = max(implausibility, 0.7)
        
        # Check for unreasonably precise values (potential hallucination)
        # Very long decimal strings are suspicious
        if '.' in claim['value_str']:
            decimal_places = len(claim['value_str'].split('.')[1])
            if decimal_places > 6:
                implausibility = max(implausibility, 0.6)
        
        # Check for impossibly large or small values
        if abs(value) > 1e15:
            implausibility = max(implausibility, 0.8)
        
        return implausibility
    
    def _check_mathematical_consistency(
        self,
        text: str,
        claims: List[Dict[str, Any]]
    ) -> List[Issue]:
        """
        Check mathematical relationships
        
        E.g., "10% of 100 is 5" would be flagged
        """
        issues = []
        
        # Look for percentage calculations
        pattern = r'(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)\s*(?:is|=|equals?)\s*(\d+(?:\.\d+)?)'
        matches = re.finditer(pattern, text, re.IGNORECASE)
        
        for match in matches:
            percentage = float(match.group(1))
            base = float(match.group(2))
            claimed_result = float(match.group(3))
            
            actual_result = (percentage / 100.0) * base
            
            # Allow small rounding errors
            if abs(claimed_result - actual_result) > 0.01 * abs(actual_result):
                issues.append(Issue(
                    type=IssueType.NUMERICAL_ERROR,
                    description=f"Mathematical error: {percentage}% of {base} ≠ {claimed_result} (should be ≈{actual_result:.2f})",
                    severity=IssueSeverity.HIGH,
                    confidence=0.95,
                    evidence={
                        'percentage': percentage,
                        'base': base,
                        'claimed': claimed_result,
                        'actual': actual_result,
                        'error': abs(claimed_result - actual_result)
                    },
                    suggestions=["Recalculate this value"]
                ))
        
        return issues
    
    def _calculate_score(
        self,
        implausible_count: int,
        total_claims: int,
        math_errors: int
    ) -> float:
        """
        Calculate numerical hallucination score
        
        Returns:
            Score from 0-1 (higher = more likely hallucination)
        """
        if total_claims == 0:
            return 0.0
        
        # Implausibility component
        implausibility_ratio = implausible_count / total_claims
        
        # Math errors component (very strong signal)
        math_error_component = min(math_errors / 2.0, 1.0)
        
        # Weighted combination
        score = (
            0.6 * implausibility_ratio +
            0.4 * math_error_component
        )
        
        return min(max(score, 0.0), 1.0)
    
    def _score_to_severity(self, score: float) -> IssueSeverity:
        """Convert score to severity"""
        if score > 0.9:
            return IssueSeverity.CRITICAL
        elif score > 0.75:
            return IssueSeverity.HIGH
        elif score > 0.6:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW
