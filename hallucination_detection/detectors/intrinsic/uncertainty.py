"""
Uncertainty-based hallucination detection using token probabilities and entropy
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import re

from ...result import Issue, IssueType, IssueSeverity


class UncertaintyDetector:
    """
    Detects hallucinations by analyzing model uncertainty through:
    - Token-level probability analysis
    - Sequence-level entropy
    - Low-confidence spans
    - Probability drop patterns
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize uncertainty detector
        
        Args:
            model_name: LLM model name
            api_key: API key for model access
        """
        self.model_name = model_name
        self.api_key = api_key
        
        # Thresholds (can be tuned)
        self.low_prob_threshold = 0.3
        self.high_entropy_threshold = 2.0
        self.min_confidence_span = 0.5
    
    def analyze(
        self,
        text: str,
        context: Optional[str] = None,
        token_probs: Optional[List[Tuple[str, float]]] = None
    ) -> Dict[str, Any]:
        """
        Analyze text for uncertainty-based hallucination signals
        
        Args:
            text: Generated text to analyze
            context: Optional context/prompt
            token_probs: Optional pre-computed token probabilities [(token, prob), ...]
        
        Returns:
            Dictionary with uncertainty score and detected issues
        """
        issues = []
        
        # If token probabilities not provided, simulate or request from model
        if token_probs is None:
            token_probs = self._get_token_probabilities(text, context)
        
        # Analyze token-level probabilities
        low_prob_spans = self._find_low_probability_spans(text, token_probs)
        for span_start, span_end, avg_prob in low_prob_spans:
            issues.append(Issue(
                type=IssueType.LOW_CONFIDENCE,
                description=f"Low probability span detected: '{text[span_start:span_end]}'",
                severity=self._prob_to_severity(avg_prob),
                confidence=1.0 - avg_prob,
                location=f"chars {span_start}-{span_end}",
                evidence={
                    "average_probability": avg_prob,
                    "span": text[span_start:span_end]
                },
                suggestions=["Verify this information", "Consider regenerating"]
            ))
        
        # Calculate entropy-based metrics
        entropy = self._calculate_entropy(token_probs)
        if entropy > self.high_entropy_threshold:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description=f"High uncertainty detected (entropy: {entropy:.2f})",
                severity=IssueSeverity.MEDIUM,
                confidence=min(entropy / 3.0, 1.0),
                evidence={"entropy": entropy},
                suggestions=["Model shows high uncertainty", "Cross-verify information"]
            ))
        
        # Detect probability drops (sudden confidence loss)
        drops = self._detect_probability_drops(token_probs)
        for drop_idx, drop_magnitude in drops:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description="Sudden confidence drop detected",
                severity=IssueSeverity.MEDIUM if drop_magnitude > 0.4 else IssueSeverity.LOW,
                confidence=drop_magnitude,
                location=f"token {drop_idx}",
                evidence={"drop_magnitude": drop_magnitude}
            ))
        
        # Calculate overall uncertainty score
        avg_prob = np.mean([prob for _, prob in token_probs]) if token_probs else 0.5
        prob_std = np.std([prob for _, prob in token_probs]) if token_probs else 0.0
        
        # Composite uncertainty score (0-1, higher = more uncertain)
        uncertainty_score = self._calculate_uncertainty_score(
            avg_prob, prob_std, entropy, len(low_prob_spans), len(drops)
        )
        
        return {
            'score': uncertainty_score,
            'issues': issues,
            'metrics': {
                'average_probability': avg_prob,
                'probability_std': prob_std,
                'entropy': entropy,
                'low_prob_spans': len(low_prob_spans),
                'probability_drops': len(drops)
            }
        }
    
    def _get_token_probabilities(
        self,
        text: str,
        context: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Get token probabilities from model (or simulate for demo)
        
        In production, this would call the actual LLM API with logprobs enabled
        """
        # For demonstration, we simulate token probabilities based on heuristics
        # In real implementation, use model API with logprobs
        
        tokens = self._tokenize(text)
        probs = []
        
        for i, token in enumerate(tokens):
            # Simulate probability based on token characteristics
            prob = self._simulate_token_probability(token, i, tokens)
            probs.append((token, prob))
        
        return probs
    
    def _simulate_token_probability(
        self,
        token: str,
        position: int,
        all_tokens: List[str]
    ) -> float:
        """
        Simulate token probability for demonstration
        
        Real implementation would use actual model logprobs
        """
        # Base probability
        prob = 0.7
        
        # Numbers and dates often have lower probability (harder to predict)
        if re.search(r'\d+', token):
            prob *= 0.7
        
        # Named entities (capitalized words) may have lower probability
        if token[0].isupper() and position > 0:
            prob *= 0.8
        
        # Later tokens in long sequences tend to have lower probability
        if position > 50:
            prob *= 0.9
        
        # Technical or uncommon words (heuristic: longer words)
        if len(token) > 12:
            prob *= 0.85
        
        # Add some randomness to simulate variability
        prob += np.random.normal(0, 0.1)
        
        return max(0.1, min(0.99, prob))
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple word tokenization for demonstration"""
        # In production, use actual model tokenizer
        return re.findall(r'\b\w+\b|[^\w\s]', text)
    
    def _find_low_probability_spans(
        self,
        text: str,
        token_probs: List[Tuple[str, float]],
        window_size: int = 5
    ) -> List[Tuple[int, int, float]]:
        """
        Find continuous spans of low-probability tokens
        
        Returns:
            List of (start_char, end_char, avg_probability)
        """
        spans = []
        current_span_tokens = []
        char_position = 0
        char_positions = []
        
        # Track character positions for each token
        for token, _ in token_probs:
            idx = text.find(token, char_position)
            if idx != -1:
                char_positions.append((idx, idx + len(token)))
                char_position = idx + len(token)
            else:
                char_positions.append((char_position, char_position))
        
        # Find low probability spans
        for i, (token, prob) in enumerate(token_probs):
            if prob < self.low_prob_threshold:
                current_span_tokens.append(i)
            else:
                if len(current_span_tokens) >= 2:  # At least 2 tokens
                    start_idx = current_span_tokens[0]
                    end_idx = current_span_tokens[-1]
                    start_char = char_positions[start_idx][0]
                    end_char = char_positions[end_idx][1]
                    avg_prob = np.mean([token_probs[j][1] for j in current_span_tokens])
                    spans.append((start_char, end_char, avg_prob))
                current_span_tokens = []
        
        # Check final span
        if len(current_span_tokens) >= 2:
            start_idx = current_span_tokens[0]
            end_idx = current_span_tokens[-1]
            start_char = char_positions[start_idx][0]
            end_char = char_positions[end_idx][1]
            avg_prob = np.mean([token_probs[j][1] for j in current_span_tokens])
            spans.append((start_char, end_char, avg_prob))
        
        return spans
    
    def _calculate_entropy(self, token_probs: List[Tuple[str, float]]) -> float:
        """Calculate Shannon entropy of token probability distribution"""
        if not token_probs:
            return 0.0
        
        probs = np.array([prob for _, prob in token_probs])
        # Clip to avoid log(0)
        probs = np.clip(probs, 1e-10, 1.0)
        entropy = -np.sum(probs * np.log2(probs)) / len(probs)
        
        return entropy
    
    def _detect_probability_drops(
        self,
        token_probs: List[Tuple[str, float]],
        drop_threshold: float = 0.3
    ) -> List[Tuple[int, float]]:
        """
        Detect sudden drops in token probability
        
        Returns:
            List of (token_index, drop_magnitude)
        """
        drops = []
        
        for i in range(1, len(token_probs)):
            prev_prob = token_probs[i-1][1]
            curr_prob = token_probs[i][1]
            drop = prev_prob - curr_prob
            
            if drop > drop_threshold:
                drops.append((i, drop))
        
        return drops
    
    def _calculate_uncertainty_score(
        self,
        avg_prob: float,
        prob_std: float,
        entropy: float,
        num_low_spans: int,
        num_drops: int
    ) -> float:
        """
        Calculate composite uncertainty score
        
        Returns:
            Score from 0-1 (higher = more uncertain/likely hallucination)
        """
        # Invert average probability (low prob = high uncertainty)
        prob_component = 1.0 - avg_prob
        
        # Normalize entropy (typical range 0-3)
        entropy_component = min(entropy / 3.0, 1.0)
        
        # Normalize variability
        std_component = min(prob_std * 2.0, 1.0)
        
        # Normalize spans and drops
        span_component = min(num_low_spans / 5.0, 1.0)
        drop_component = min(num_drops / 5.0, 1.0)
        
        # Weighted combination
        score = (
            0.35 * prob_component +
            0.25 * entropy_component +
            0.15 * std_component +
            0.15 * span_component +
            0.10 * drop_component
        )
        
        return min(max(score, 0.0), 1.0)
    
    def _prob_to_severity(self, prob: float) -> IssueSeverity:
        """Convert probability to severity level"""
        if prob < 0.2:
            return IssueSeverity.CRITICAL
        elif prob < 0.3:
            return IssueSeverity.HIGH
        elif prob < 0.4:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW
