"""
Attention pattern analysis for hallucination detection
"""

import numpy as np
from typing import Dict, List, Optional, Any
import re

from ...result import Issue, IssueType, IssueSeverity


class AttentionAnalyzer:
    """
    Analyzes attention patterns to detect hallucinations:
    - Unusual attention distributions
    - Low attention to context
    - Attention to padding/spurious tokens
    - Attention entropy analysis
    
    Note: Requires access to model attention weights
    """
    
    def __init__(self):
        """Initialize attention analyzer"""
        self.min_context_attention = 0.3  # Minimum attention to context
        self.max_entropy = 3.0  # Maximum acceptable attention entropy
    
    def analyze(
        self,
        text: str,
        attention_weights: Optional[np.ndarray] = None,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze attention patterns for hallucination signals
        
        Args:
            text: Generated text
            attention_weights: Attention weight matrices [layers, heads, seq_len, seq_len]
            context: Optional context text
        
        Returns:
            Dictionary with attention-based score and issues
        """
        issues = []
        
        # Simulate attention if not provided (for demo)
        if attention_weights is None:
            attention_weights = self._simulate_attention(text, context)
        
        # Analyze attention to context
        if context:
            context_attention = self._analyze_context_attention(
                attention_weights, len(context), len(text)
            )
            
            if context_attention < self.min_context_attention:
                issues.append(Issue(
                    type=IssueType.UNCERTAINTY,
                    description=f"Low attention to context ({context_attention:.2%})",
                    severity=IssueSeverity.HIGH,
                    confidence=1.0 - context_attention,
                    evidence={"context_attention": context_attention},
                    suggestions=["Response may not be grounded in context"]
                ))
        
        # Analyze attention entropy
        entropy = self._calculate_attention_entropy(attention_weights)
        if entropy > self.max_entropy:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description=f"High attention entropy ({entropy:.2f})",
                severity=IssueSeverity.MEDIUM,
                confidence=min(entropy / 5.0, 1.0),
                evidence={"attention_entropy": entropy},
                suggestions=["Unfocused attention pattern detected"]
            ))
        
        # Detect attention anomalies
        anomalies = self._detect_attention_anomalies(attention_weights)
        for anomaly_type, location, score in anomalies:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description=f"Attention anomaly: {anomaly_type}",
                severity=IssueSeverity.MEDIUM if score > 0.7 else IssueSeverity.LOW,
                confidence=score,
                location=location,
                evidence={"anomaly_type": anomaly_type, "score": score}
            ))
        
        # Calculate overall attention-based score
        attention_score = self._calculate_attention_score(
            context_attention if context else 1.0,
            entropy,
            len(anomalies)
        )
        
        return {
            'score': attention_score,
            'issues': issues,
            'metrics': {
                'attention_entropy': entropy,
                'context_attention': context_attention if context else None,
                'num_anomalies': len(anomalies)
            }
        }
    
    def _simulate_attention(
        self,
        text: str,
        context: Optional[str]
    ) -> np.ndarray:
        """
        Simulate attention weights for demonstration
        
        Real implementation would extract from actual model
        """
        text_len = len(text.split())
        context_len = len(context.split()) if context else 0
        total_len = text_len + context_len
        
        # Create simulated attention matrix
        # Shape: [layers=12, heads=12, seq_len, seq_len]
        attention = np.random.dirichlet(
            np.ones(total_len), size=(12, 12, total_len)
        )
        
        return attention
    
    def _analyze_context_attention(
        self,
        attention_weights: np.ndarray,
        context_len: int,
        text_len: int
    ) -> float:
        """
        Calculate proportion of attention to context tokens
        
        Args:
            attention_weights: Attention matrices
            context_len: Number of context tokens
            text_len: Number of generated tokens
        
        Returns:
            Average attention to context (0-1)
        """
        if context_len == 0:
            return 1.0
        
        # Average across layers and heads
        avg_attention = attention_weights.mean(axis=(0, 1))
        
        # Focus on generated tokens attending to context
        generated_start = context_len
        context_attention = avg_attention[generated_start:, :context_len]
        
        return context_attention.mean()
    
    def _calculate_attention_entropy(self, attention_weights: np.ndarray) -> float:
        """
        Calculate entropy of attention distributions
        
        High entropy = unfocused attention = potential hallucination
        """
        # Average across layers, heads, and source positions
        avg_attention = attention_weights.mean(axis=(0, 1, 2))
        
        # Calculate Shannon entropy
        # Clip to avoid log(0)
        clipped = np.clip(avg_attention, 1e-10, 1.0)
        entropy = -np.sum(clipped * np.log2(clipped))
        
        return entropy
    
    def _detect_attention_anomalies(
        self,
        attention_weights: np.ndarray,
        threshold: float = 0.8
    ) -> List[tuple]:
        """
        Detect unusual attention patterns
        
        Returns:
            List of (anomaly_type, location, score) tuples
        """
        anomalies = []
        
        # Average across layers and heads
        avg_attention = attention_weights.mean(axis=(0, 1))
        seq_len = avg_attention.shape[0]
        
        # Detect positions with abnormally high self-attention
        for i in range(seq_len):
            self_attention = avg_attention[i, i]
            if self_attention > threshold:
                anomalies.append((
                    "high_self_attention",
                    f"position {i}",
                    self_attention
                ))
        
        # Detect positions with very diffuse attention
        for i in range(seq_len):
            position_entropy = -np.sum(
                avg_attention[i] * np.log2(np.clip(avg_attention[i], 1e-10, 1.0))
            )
            max_entropy = np.log2(seq_len)
            normalized_entropy = position_entropy / max_entropy
            
            if normalized_entropy > 0.9:
                anomalies.append((
                    "diffuse_attention",
                    f"position {i}",
                    normalized_entropy
                ))
        
        return anomalies
    
    def _calculate_attention_score(
        self,
        context_attention: float,
        entropy: float,
        num_anomalies: int
    ) -> float:
        """
        Calculate attention-based hallucination score
        
        Returns:
            Score from 0-1 (higher = more likely hallucination)
        """
        # Low context attention component
        context_component = 1.0 - context_attention
        
        # High entropy component (normalized)
        entropy_component = min(entropy / 5.0, 1.0)
        
        # Anomalies component (normalized)
        anomaly_component = min(num_anomalies / 10.0, 1.0)
        
        # Weighted combination
        score = (
            0.5 * context_component +
            0.3 * entropy_component +
            0.2 * anomaly_component
        )
        
        return min(max(score, 0.0), 1.0)
