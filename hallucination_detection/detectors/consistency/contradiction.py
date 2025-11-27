"""
Contradiction detection within generated text
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Set
import re

from ...result import Issue, IssueType, IssueSeverity


class ContradictionDetector:
    """
    Detects internal contradictions in generated text:
    - Identify opposing statements
    - Check logical consistency
    - Detect conflicting facts
    - Analyze temporal inconsistencies
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize contradiction detector
        
        Args:
            model_name: LLM model name for NLI
            api_key: API key for model access
        """
        self.model_name = model_name
        self.api_key = api_key
    
    def detect(self, text: str) -> Dict[str, Any]:
        """
        Detect contradictions in text
        
        Args:
            text: Text to analyze
        
        Returns:
            Dictionary with contradiction score and issues
        """
        issues = []
        
        # Split text into statements
        statements = self._extract_statements(text)
        
        if len(statements) < 2:
            return {
                'score': 0.0,
                'issues': [],
                'metrics': {'num_statements': len(statements), 'contradictions': 0}
            }
        
        # Find contradictions
        contradictions = self._find_contradictions(statements)
        
        for stmt1_idx, stmt2_idx, confidence in contradictions:
            stmt1 = statements[stmt1_idx]
            stmt2 = statements[stmt2_idx]
            
            issues.append(Issue(
                type=IssueType.CONTRADICTION,
                description=f"Potential contradiction detected",
                severity=self._confidence_to_severity(confidence),
                confidence=confidence,
                location=f"statements {stmt1_idx+1} and {stmt2_idx+1}",
                evidence={
                    "statement1": stmt1,
                    "statement2": stmt2,
                    "contradiction_score": confidence
                },
                suggestions=[
                    "Review these statements for logical consistency",
                    "One of these claims may be incorrect"
                ]
            ))
        
        # Check for negation patterns
        negation_conflicts = self._detect_negation_conflicts(statements)
        for idx1, idx2 in negation_conflicts:
            issues.append(Issue(
                type=IssueType.CONTRADICTION,
                description="Negation conflict detected",
                severity=IssueSeverity.HIGH,
                confidence=0.8,
                location=f"statements {idx1+1} and {idx2+1}",
                evidence={
                    "statement1": statements[idx1],
                    "statement2": statements[idx2]
                }
            ))
        
        # Check for numerical contradictions
        numerical_conflicts = self._detect_numerical_conflicts(statements)
        for idx1, idx2, value1, value2 in numerical_conflicts:
            issues.append(Issue(
                type=IssueType.NUMERICAL_ERROR,
                description=f"Numerical contradiction: {value1} vs {value2}",
                severity=IssueSeverity.HIGH,
                confidence=0.9,
                location=f"statements {idx1+1} and {idx2+1}",
                evidence={
                    "statement1": statements[idx1],
                    "statement2": statements[idx2],
                    "value1": value1,
                    "value2": value2
                }
            ))
        
        # Calculate overall contradiction score
        contradiction_score = self._calculate_score(
            len(contradictions),
            len(negation_conflicts),
            len(numerical_conflicts),
            len(statements)
        )
        
        return {
            'score': contradiction_score,
            'issues': issues,
            'metrics': {
                'num_statements': len(statements),
                'contradictions': len(contradictions),
                'negation_conflicts': len(negation_conflicts),
                'numerical_conflicts': len(numerical_conflicts)
            }
        }
    
    def _extract_statements(self, text: str) -> List[str]:
        """Extract individual statements from text"""
        # Split by sentence boundaries
        statements = re.split(r'[.!?]+', text)
        
        # Clean and filter
        statements = [
            stmt.strip()
            for stmt in statements
            if len(stmt.strip()) > 10  # Filter very short fragments
        ]
        
        return statements
    
    def _find_contradictions(
        self,
        statements: List[str]
    ) -> List[Tuple[int, int, float]]:
        """
        Find contradictory statement pairs
        
        Returns:
            List of (statement1_idx, statement2_idx, confidence)
        """
        contradictions = []
        
        # Check all pairs
        for i in range(len(statements)):
            for j in range(i + 1, len(statements)):
                contradiction_score = self._check_contradiction(
                    statements[i], statements[j]
                )
                
                if contradiction_score > 0.6:  # Threshold for contradiction
                    contradictions.append((i, j, contradiction_score))
        
        return contradictions
    
    def _check_contradiction(self, stmt1: str, stmt2: str) -> float:
        """
        Check if two statements contradict each other
        
        Returns:
            Contradiction score (0-1, higher = more likely contradiction)
        """
        # Simple heuristic-based approach for demo
        # Production should use NLI model (e.g., DeBERTa fine-tuned on MNLI)
        
        stmt1_lower = stmt1.lower()
        stmt2_lower = stmt2.lower()
        
        score = 0.0
        
        # Check for explicit negation patterns
        if self._has_negation_conflict(stmt1_lower, stmt2_lower):
            score += 0.4
        
        # Check for antonyms
        antonym_score = self._check_antonyms(stmt1_lower, stmt2_lower)
        score += antonym_score * 0.3
        
        # Check for conflicting numbers on same entity
        if self._has_numerical_conflict(stmt1, stmt2):
            score += 0.3
        
        # Check for opposing quantifiers (all vs none, always vs never)
        if self._has_quantifier_conflict(stmt1_lower, stmt2_lower):
            score += 0.3
        
        return min(score, 1.0)
    
    def _has_negation_conflict(self, stmt1: str, stmt2: str) -> bool:
        """Check if statements have negation conflict"""
        # Extract core content (remove negations)
        def remove_negations(s):
            return re.sub(r'\b(not|no|never|n\'t|cannot|can\'t)\b', '', s)
        
        core1 = remove_negations(stmt1).strip()
        core2 = remove_negations(stmt2).strip()
        
        # Check if cores are similar
        similarity = self._text_similarity(core1, core2)
        
        # Check if one has negation and other doesn't
        has_neg1 = bool(re.search(r'\b(not|no|never|n\'t|cannot|can\'t)\b', stmt1))
        has_neg2 = bool(re.search(r'\b(not|no|never|n\'t|cannot|can\'t)\b', stmt2))
        
        return similarity > 0.6 and (has_neg1 != has_neg2)
    
    def _check_antonyms(self, stmt1: str, stmt2: str) -> float:
        """
        Check for antonym usage in similar contexts
        
        Returns:
            Antonym score (0-1)
        """
        # Simple antonym pairs (expand in production)
        antonym_pairs = [
            ('hot', 'cold'), ('big', 'small'), ('fast', 'slow'),
            ('high', 'low'), ('old', 'new'), ('good', 'bad'),
            ('before', 'after'), ('above', 'below'), ('increase', 'decrease'),
            ('rise', 'fall'), ('begin', 'end'), ('true', 'false')
        ]
        
        for word1, word2 in antonym_pairs:
            if word1 in stmt1 and word2 in stmt2:
                # Check if used in similar context
                context_similarity = self._text_similarity(stmt1, stmt2)
                if context_similarity > 0.5:
                    return 0.8
        
        return 0.0
    
    def _has_numerical_conflict(self, stmt1: str, stmt2: str) -> bool:
        """Check for conflicting numbers about same entity"""
        # Extract numbers and their contexts
        nums1 = self._extract_numbers_with_context(stmt1)
        nums2 = self._extract_numbers_with_context(stmt2)
        
        for num1, ctx1 in nums1:
            for num2, ctx2 in nums2:
                # If contexts similar but numbers different
                if self._text_similarity(ctx1, ctx2) > 0.6 and num1 != num2:
                    return True
        
        return False
    
    def _has_quantifier_conflict(self, stmt1: str, stmt2: str) -> bool:
        """Check for conflicting quantifiers"""
        universal_positive = ['all', 'every', 'always', 'everyone', 'everything']
        universal_negative = ['none', 'never', 'no one', 'nothing', 'nobody']
        
        has_pos1 = any(q in stmt1 for q in universal_positive)
        has_neg1 = any(q in stmt1 for q in universal_negative)
        has_pos2 = any(q in stmt2 for q in universal_positive)
        has_neg2 = any(q in stmt2 for q in universal_negative)
        
        # Check if statements are about similar topics
        similarity = self._text_similarity(stmt1, stmt2)
        
        if similarity > 0.5:
            if (has_pos1 and has_neg2) or (has_neg1 and has_pos2):
                return True
        
        return False
    
    def _detect_negation_conflicts(self, statements: List[str]) -> List[Tuple[int, int]]:
        """Detect explicit negation conflicts"""
        conflicts = []
        
        for i in range(len(statements)):
            for j in range(i + 1, len(statements)):
                if self._has_negation_conflict(
                    statements[i].lower(), statements[j].lower()
                ):
                    conflicts.append((i, j))
        
        return conflicts
    
    def _detect_numerical_conflicts(
        self,
        statements: List[str]
    ) -> List[Tuple[int, int, str, str]]:
        """Detect conflicting numerical claims"""
        conflicts = []
        
        for i in range(len(statements)):
            for j in range(i + 1, len(statements)):
                nums1 = self._extract_numbers_with_context(statements[i])
                nums2 = self._extract_numbers_with_context(statements[j])
                
                for num1, ctx1 in nums1:
                    for num2, ctx2 in nums2:
                        if (self._text_similarity(ctx1, ctx2) > 0.6 and 
                            num1 != num2):
                            conflicts.append((i, j, num1, num2))
        
        return conflicts
    
    def _extract_numbers_with_context(
        self,
        text: str,
        context_window: int = 5
    ) -> List[Tuple[str, str]]:
        """Extract numbers with surrounding context"""
        results = []
        words = text.split()
        
        for i, word in enumerate(words):
            if re.search(r'\d+', word):
                # Extract context window
                start = max(0, i - context_window)
                end = min(len(words), i + context_window + 1)
                context = ' '.join(words[start:end])
                results.append((word, context))
        
        return results
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using word overlap"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_score(
        self,
        num_contradictions: int,
        num_negation_conflicts: int,
        num_numerical_conflicts: int,
        num_statements: int
    ) -> float:
        """
        Calculate overall contradiction score
        
        Returns:
            Score from 0-1 (higher = more contradictions)
        """
        if num_statements == 0:
            return 0.0
        
        # Normalize by number of possible pairs
        possible_pairs = (num_statements * (num_statements - 1)) / 2
        
        if possible_pairs == 0:
            return 0.0
        
        # Weight different types of contradictions
        weighted_contradictions = (
            num_contradictions * 1.0 +
            num_negation_conflicts * 1.2 +
            num_numerical_conflicts * 1.5
        )
        
        score = weighted_contradictions / possible_pairs
        
        # Scale and clip
        score = min(score * 5.0, 1.0)  # Multiply to make more sensitive
        
        return score
    
    def _confidence_to_severity(self, confidence: float) -> IssueSeverity:
        """Convert confidence to severity level"""
        if confidence > 0.9:
            return IssueSeverity.CRITICAL
        elif confidence > 0.75:
            return IssueSeverity.HIGH
        elif confidence > 0.6:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW
