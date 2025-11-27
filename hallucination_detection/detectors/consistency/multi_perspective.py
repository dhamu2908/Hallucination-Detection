"""
Multi-perspective consistency checking
Ask the same question in different ways and check for agreement
"""

import numpy as np
from typing import Dict, List, Optional, Any, Set
import re

from ...result import Issue, IssueType, IssueSeverity


class MultiPerspectiveChecker:
    """
    Checks consistency by asking the same question from multiple perspectives:
    - Rephrase the question in different ways
    - Compare answers for consistency
    - Identify conflicting information
    - Detect hedging or uncertainty markers
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize multi-perspective checker
        
        Args:
            model_name: LLM model name
            api_key: API key for model access
        """
        self.model_name = model_name
        self.api_key = api_key
        self.min_agreement = 0.7
    
    def check(
        self,
        question: str,
        response: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Check consistency across multiple perspectives
        
        Args:
            question: Original question
            response: Original response
            context: Optional context
        
        Returns:
            Dictionary with consistency score and issues
        """
        issues = []
        
        # Generate alternative phrasings
        alt_questions = self._generate_alternative_questions(question)
        
        # Get responses to alternative questions
        alt_responses = [
            self._get_response(q, context)
            for q in alt_questions
        ]
        
        # Extract key facts from each response
        original_facts = self._extract_key_facts(response)
        alt_fact_sets = [self._extract_key_facts(r) for r in alt_responses]
        
        # Check fact consistency
        consistent_facts, inconsistent_facts = self._compare_fact_sets(
            original_facts, alt_fact_sets
        )
        
        # Report inconsistent facts
        for fact in inconsistent_facts:
            support_count = sum(
                1 for fact_set in alt_fact_sets
                if fact in fact_set or self._similar_fact_in_set(fact, fact_set)
            )
            support_ratio = support_count / len(alt_fact_sets)
            
            issues.append(Issue(
                type=IssueType.INCONSISTENCY,
                description=f"Fact not consistent across perspectives: '{fact}'",
                severity=self._support_to_severity(support_ratio),
                confidence=1.0 - support_ratio,
                evidence={
                    "fact": fact,
                    "support_ratio": support_ratio,
                    "num_perspectives": len(alt_questions)
                },
                suggestions=["Verify this claim independently"]
            ))
        
        # Detect hedging language
        hedging_detected = self._detect_hedging(response)
        if hedging_detected:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description="Hedging language detected (possibly, might, could be, etc.)",
                severity=IssueSeverity.LOW,
                confidence=0.6,
                evidence={"hedging_phrases": hedging_detected},
                suggestions=["Model may be uncertain about this information"]
            ))
        
        # Calculate overall consistency score
        consistency_ratio = len(consistent_facts) / max(len(original_facts), 1)
        perspective_score = self._calculate_score(
            consistency_ratio,
            len(inconsistent_facts),
            len(hedging_detected) if hedging_detected else 0
        )
        
        return {
            'score': perspective_score,
            'issues': issues,
            'metrics': {
                'consistency_ratio': consistency_ratio,
                'consistent_facts': len(consistent_facts),
                'inconsistent_facts': len(inconsistent_facts),
                'num_perspectives': len(alt_questions)
            }
        }
    
    def _generate_alternative_questions(self, question: str, n: int = 3) -> List[str]:
        """
        Generate alternative phrasings of the question
        
        In production, use LLM to rephrase
        """
        # Template-based alternatives for demo
        templates = [
            f"Can you tell me {question.lower().replace('what is', '').replace('?', '')}?",
            f"I'd like to know {question.lower().replace('what is', '').replace('?', '')}.",
            f"Please explain {question.lower().replace('what is', '').replace('?', '')}.",
            f"What can you say about {question.lower().replace('what is', '').replace('?', '')}?",
            f"Describe {question.lower().replace('what is', '').replace('?', '')}.",
        ]
        return templates[:n]
    
    def _get_response(self, question: str, context: Optional[str]) -> str:
        """
        Get response to a question
        
        In production, call actual LLM API
        """
        # Simulate response for demo
        return f"Response to: {question}"
    
    def _extract_key_facts(self, text: str) -> Set[str]:
        """
        Extract key factual statements from text
        
        Simplified version - production should use NER and relation extraction
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        facts = set()
        for sentence in sentences:
            sentence = sentence.strip()
            # Filter very short or non-informative sentences
            if len(sentence) > 15 and not self._is_meta_statement(sentence):
                facts.add(sentence.lower())
        
        return facts
    
    def _is_meta_statement(self, sentence: str) -> bool:
        """Check if sentence is meta (about the response itself, not factual)"""
        meta_patterns = [
            r'\bresponse to\b',
            r'\banswer\b.*\bquestion\b',
            r'\blet me\b',
            r'\bhere\b.*\b(is|are)\b',
        ]
        sentence_lower = sentence.lower()
        return any(re.search(pattern, sentence_lower) for pattern in meta_patterns)
    
    def _compare_fact_sets(
        self,
        original: Set[str],
        alternatives: List[Set[str]]
    ) -> tuple:
        """
        Compare original facts with alternative perspectives
        
        Returns:
            (consistent_facts, inconsistent_facts)
        """
        consistent = set()
        inconsistent = set()
        
        for fact in original:
            # Count how many alternative perspectives support this fact
            support_count = sum(
                1 for alt_facts in alternatives
                if fact in alt_facts or self._similar_fact_in_set(fact, alt_facts)
            )
            
            support_ratio = support_count / len(alternatives)
            
            if support_ratio >= self.min_agreement:
                consistent.add(fact)
            else:
                inconsistent.add(fact)
        
        return consistent, inconsistent
    
    def _similar_fact_in_set(self, fact: str, fact_set: Set[str]) -> bool:
        """Check if a semantically similar fact exists in the set"""
        for other_fact in fact_set:
            if self._facts_similar(fact, other_fact):
                return True
        return False
    
    def _facts_similar(self, fact1: str, fact2: str, threshold: float = 0.7) -> bool:
        """Check if two facts are semantically similar"""
        words1 = set(fact1.lower().split())
        words2 = set(fact2.lower().split())
        
        if not words1 or not words2:
            return False
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        jaccard = intersection / union if union > 0 else 0.0
        
        return jaccard > threshold
    
    def _detect_hedging(self, text: str) -> List[str]:
        """
        Detect hedging language that indicates uncertainty
        
        Returns:
            List of detected hedging phrases
        """
        hedging_patterns = [
            r'\bpossibly\b',
            r'\bprobably\b',
            r'\bmaybe\b',
            r'\bmight\b',
            r'\bcould be\b',
            r'\bseems to\b',
            r'\bappears to\b',
            r'\bsuggests that\b',
            r'\bmay have\b',
            r'\bpotentially\b',
            r'\barguably\b',
            r'\bpresumably\b',
            r'\blikely\b',
            r'\bperhaps\b',
        ]
        
        detected = []
        text_lower = text.lower()
        
        for pattern in hedging_patterns:
            matches = re.findall(pattern, text_lower)
            detected.extend(matches)
        
        return detected
    
    def _calculate_score(
        self,
        consistency_ratio: float,
        num_inconsistent: int,
        num_hedging: int
    ) -> float:
        """
        Calculate inconsistency score
        
        Returns:
            Score from 0-1 (higher = more inconsistent)
        """
        # Invert consistency ratio
        inconsistency_component = 1.0 - consistency_ratio
        
        # Normalize inconsistent facts count
        inconsistent_component = min(num_inconsistent / 5.0, 1.0)
        
        # Normalize hedging count
        hedging_component = min(num_hedging / 3.0, 0.3)
        
        # Weighted combination
        score = (
            0.5 * inconsistency_component +
            0.4 * inconsistent_component +
            0.1 * hedging_component
        )
        
        return min(max(score, 0.0), 1.0)
    
    def _support_to_severity(self, support_ratio: float) -> IssueSeverity:
        """Convert support ratio to severity"""
        if support_ratio < 0.2:
            return IssueSeverity.CRITICAL
        elif support_ratio < 0.4:
            return IssueSeverity.HIGH
        elif support_ratio < 0.7:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW
