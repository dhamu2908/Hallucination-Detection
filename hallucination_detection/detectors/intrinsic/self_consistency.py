"""
Self-consistency based hallucination detection
Generates multiple responses and checks for agreement
"""

import numpy as np
from typing import Dict, List, Optional, Any
from collections import Counter
import re

from ...result import Issue, IssueType, IssueSeverity


class SelfConsistencyDetector:
    """
    Detects hallucinations by checking self-consistency:
    - Generate multiple responses to the same question
    - Check for agreement/disagreement
    - Identify inconsistent facts
    - Measure response diversity
    
    Based on "Self-Consistency Improves Chain of Thought Reasoning" (Wang et al., 2022)
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize self-consistency detector
        
        Args:
            model_name: LLM model name
            api_key: API key for model access
        """
        self.model_name = model_name
        self.api_key = api_key
        self.num_samples = 5  # Number of responses to generate
        self.agreement_threshold = 0.6  # Minimum agreement for consistency
    
    def check(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
        additional_responses: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Check self-consistency of a response
        
        Args:
            question: Original question
            response: Response to check
            context: Optional context
            additional_responses: Pre-generated alternative responses
        
        Returns:
            Dictionary with consistency score and issues
        """
        issues = []
        
        # Generate or use additional responses
        if additional_responses is None:
            additional_responses = self._generate_responses(
                question, context, n=self.num_samples
            )
        
        all_responses = [response] + additional_responses
        
        # Extract key facts from all responses
        fact_sets = [self._extract_facts(r) for r in all_responses]
        
        # Check fact consistency
        fact_agreement = self._calculate_fact_agreement(fact_sets)
        
        # Find inconsistent facts in the target response
        inconsistent_facts = self._find_inconsistent_facts(
            fact_sets[0], fact_sets[1:]
        )
        
        for fact, support_ratio in inconsistent_facts:
            severity = self._support_to_severity(support_ratio)
            issues.append(Issue(
                type=IssueType.INCONSISTENCY,
                description=f"Inconsistent fact: '{fact}' (only {support_ratio:.1%} of responses agree)",
                severity=severity,
                confidence=1.0 - support_ratio,
                evidence={
                    "fact": fact,
                    "support_ratio": support_ratio,
                    "num_responses": len(all_responses)
                },
                suggestions=[
                    "Cross-verify with reliable sources",
                    "Consider this fact unreliable"
                ]
            ))
        
        # Check semantic similarity across responses
        semantic_diversity = self._calculate_semantic_diversity(all_responses)
        
        if semantic_diversity > 0.7:  # High diversity = low consistency
            issues.append(Issue(
                type=IssueType.INCONSISTENCY,
                description="High response diversity indicates inconsistency",
                severity=IssueSeverity.MEDIUM,
                confidence=semantic_diversity,
                evidence={"semantic_diversity": semantic_diversity},
                suggestions=["Model provides inconsistent answers to the same question"]
            ))
        
        # Calculate overall consistency score (0-1, higher = less consistent)
        consistency_score = self._calculate_consistency_score(
            fact_agreement, semantic_diversity, len(inconsistent_facts)
        )
        
        return {
            'score': consistency_score,
            'issues': issues,
            'metrics': {
                'fact_agreement': fact_agreement,
                'semantic_diversity': semantic_diversity,
                'inconsistent_facts': len(inconsistent_facts),
                'num_responses': len(all_responses)
            },
            'all_responses': all_responses
        }
    
    def _generate_responses(
        self,
        question: str,
        context: Optional[str],
        n: int = 5
    ) -> List[str]:
        """
        Generate multiple responses to the same question
        
        In production, this would call the LLM API with temperature > 0
        For demo, we simulate varied responses
        """
        # Simulated responses for demonstration
        # In production, use actual model API with sampling
        base_response = f"Response to: {question}"
        
        responses = []
        for i in range(n):
            # Simulate variation by adding/removing elements
            response = self._simulate_varied_response(question, i)
            responses.append(response)
        
        return responses
    
    def _simulate_varied_response(self, question: str, seed: int) -> str:
        """
        Simulate a varied response (for demonstration)
        
        Real implementation would use actual LLM sampling
        """
        # This is a placeholder - in production, call the actual LLM
        templates = [
            f"The answer to '{question}' involves several key points.",
            f"Regarding '{question}', we can observe that...",
            f"To answer '{question}', consider the following...",
            f"'{question}' can be addressed by noting that...",
            f"In response to '{question}', it's important to understand..."
        ]
        return templates[seed % len(templates)]
    
    def _extract_facts(self, text: str) -> set:
        """
        Extract factual claims from text
        
        Simple implementation using sentences and key phrases
        More sophisticated version would use NER and fact extraction
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        facts = set()
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # Filter very short sentences
                # Extract potential facts (simplified)
                # In production, use more sophisticated fact extraction
                facts.add(sentence.lower())
        
        return facts
    
    def _calculate_fact_agreement(self, fact_sets: List[set]) -> float:
        """
        Calculate overall agreement across fact sets
        
        Uses Jaccard similarity averaged across all pairs
        """
        if len(fact_sets) < 2:
            return 1.0
        
        similarities = []
        for i in range(len(fact_sets)):
            for j in range(i + 1, len(fact_sets)):
                sim = self._jaccard_similarity(fact_sets[i], fact_sets[j])
                similarities.append(sim)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _jaccard_similarity(self, set1: set, set2: set) -> float:
        """Calculate Jaccard similarity between two sets"""
        if not set1 and not set2:
            return 1.0
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def _find_inconsistent_facts(
        self,
        target_facts: set,
        other_fact_sets: List[set]
    ) -> List[tuple]:
        """
        Find facts in target that are not well-supported by others
        
        Returns:
            List of (fact, support_ratio) tuples
        """
        inconsistent = []
        
        for fact in target_facts:
            # Count how many other responses support this fact
            support_count = sum(
                1 for fact_set in other_fact_sets
                if fact in fact_set or self._similar_fact_exists(fact, fact_set)
            )
            support_ratio = support_count / len(other_fact_sets)
            
            if support_ratio < self.agreement_threshold:
                inconsistent.append((fact, support_ratio))
        
        return inconsistent
    
    def _similar_fact_exists(self, fact: str, fact_set: set, threshold: float = 0.7) -> bool:
        """Check if a similar fact exists in the set"""
        for other_fact in fact_set:
            similarity = self._string_similarity(fact, other_fact)
            if similarity > threshold:
                return True
        return False
    
    def _string_similarity(self, s1: str, s2: str) -> float:
        """Calculate string similarity (simple word overlap)"""
        words1 = set(s1.lower().split())
        words2 = set(s2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0
    
    def _calculate_semantic_diversity(self, responses: List[str]) -> float:
        """
        Calculate semantic diversity across responses
        
        High diversity = low consistency
        Uses pairwise similarity averaged
        """
        if len(responses) < 2:
            return 0.0
        
        similarities = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                sim = self._string_similarity(responses[i], responses[j])
                similarities.append(sim)
        
        avg_similarity = np.mean(similarities) if similarities else 1.0
        diversity = 1.0 - avg_similarity  # Convert similarity to diversity
        
        return diversity
    
    def _calculate_consistency_score(
        self,
        fact_agreement: float,
        semantic_diversity: float,
        num_inconsistent: int
    ) -> float:
        """
        Calculate overall inconsistency score
        
        Returns:
            Score from 0-1 (higher = more inconsistent/likely hallucination)
        """
        # Invert fact agreement (low agreement = high inconsistency)
        agreement_component = 1.0 - fact_agreement
        
        # Semantic diversity component
        diversity_component = semantic_diversity
        
        # Inconsistent facts component (normalized)
        inconsistency_component = min(num_inconsistent / 5.0, 1.0)
        
        # Weighted combination
        score = (
            0.4 * agreement_component +
            0.3 * diversity_component +
            0.3 * inconsistency_component
        )
        
        return min(max(score, 0.0), 1.0)
    
    def _support_to_severity(self, support_ratio: float) -> IssueSeverity:
        """Convert support ratio to severity level"""
        if support_ratio < 0.2:
            return IssueSeverity.CRITICAL
        elif support_ratio < 0.4:
            return IssueSeverity.HIGH
        elif support_ratio < 0.6:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW
