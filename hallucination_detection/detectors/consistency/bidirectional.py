"""
Bidirectional verification - verify claims through forward and reverse questioning
"""

from typing import Dict, Optional, Any
from ...result import Issue, IssueType, IssueSeverity


class BidirectionalVerifier:
    """
    Verifies claims bidirectionally:
    - Ask question A -> get answer B
    - Ask about B -> check if leads back to A
    - Asymmetry indicates potential hallucination
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key
    
    def verify(
        self,
        question: str,
        answer: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform bidirectional verification
        
        Returns:
            Dictionary with verification score and issues
        """
        issues = []
        
        # Generate reverse question from answer
        reverse_question = self._generate_reverse_question(question, answer)
        
        # Get answer to reverse question
        reverse_answer = self._get_response(reverse_question, context)
        
        # Check if reverse answer aligns with original question
        alignment_score = self._check_alignment(question, answer, reverse_answer)
        
        if alignment_score < 0.7:
            issues.append(Issue(
                type=IssueType.INCONSISTENCY,
                description=f"Bidirectional verification failed (alignment: {alignment_score:.2f})",
                severity=IssueSeverity.HIGH if alignment_score < 0.5 else IssueSeverity.MEDIUM,
                confidence=1.0 - alignment_score,
                evidence={
                    "original_question": question,
                    "original_answer": answer,
                    "reverse_question": reverse_question,
                    "reverse_answer": reverse_answer,
                    "alignment_score": alignment_score
                },
                suggestions=["Claim may not be bidirectionally consistent"]
            ))
        
        score = 1.0 - alignment_score
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {'alignment_score': alignment_score}
        }
    
    def _generate_reverse_question(self, question: str, answer: str) -> str:
        """Generate reverse question from answer"""
        # Simplified - in production use LLM
        return f"What question would lead to this answer: {answer}?"
    
    def _get_response(self, question: str, context: Optional[str]) -> str:
        """Get model response"""
        # Simulate - in production call actual LLM
        return f"Reverse response to: {question}"
    
    def _check_alignment(self, original_q: str, original_a: str, reverse_a: str) -> float:
        """Check alignment between original and reverse"""
        # Simple word overlap for demo
        words_orig = set(original_q.lower().split())
        words_rev = set(reverse_a.lower().split())
        
        if not words_orig or not words_rev:
            return 0.5
        
        intersection = len(words_orig & words_rev)
        union = len(words_orig | words_rev)
        
        return intersection / union if union > 0 else 0.0
