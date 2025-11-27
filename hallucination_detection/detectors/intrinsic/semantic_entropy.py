"""
Semantic entropy based hallucination detection
Measures semantic diversity in model outputs
"""

import numpy as np
from typing import Dict, List, Optional, Any
from collections import defaultdict

from ...result import Issue, IssueType, IssueSeverity


class SemanticEntropyDetector:
    """
    Detects hallucinations using semantic entropy:
    - Generate multiple responses
    - Cluster semantically similar responses
    - Calculate entropy over semantic clusters
    - High entropy = model uncertainty = potential hallucination
    
    Based on "Semantic Uncertainty" (Kuhn et al., 2023)
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: Optional[str] = None):
        """
        Initialize semantic entropy detector
        
        Args:
            model_name: LLM model name
            api_key: API key for model access
        """
        self.model_name = model_name
        self.api_key = api_key
        self.num_samples = 10  # Number of responses to generate
        self.high_entropy_threshold = 0.7
    
    def analyze(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
        additional_responses: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analyze semantic entropy of responses
        
        Args:
            question: Original question
            response: Response to check
            context: Optional context
            additional_responses: Pre-generated alternative responses
        
        Returns:
            Dictionary with semantic entropy score and issues
        """
        issues = []
        
        # Generate or use additional responses
        if additional_responses is None:
            additional_responses = self._generate_responses(
                question, context, n=self.num_samples
            )
        
        all_responses = [response] + additional_responses
        
        # Cluster responses by semantic similarity
        clusters = self._cluster_responses(all_responses)
        
        # Calculate semantic entropy
        semantic_entropy = self._calculate_semantic_entropy(clusters)
        
        if semantic_entropy > self.high_entropy_threshold:
            issues.append(Issue(
                type=IssueType.UNCERTAINTY,
                description=f"High semantic entropy ({semantic_entropy:.2f})",
                severity=IssueSeverity.HIGH,
                confidence=semantic_entropy,
                evidence={
                    "semantic_entropy": semantic_entropy,
                    "num_clusters": len(clusters),
                    "num_responses": len(all_responses)
                },
                suggestions=[
                    "Model shows high uncertainty about the answer",
                    "Multiple semantically different answers generated"
                ]
            ))
        
        # Check if target response is in minority cluster
        target_cluster = self._find_response_cluster(response, clusters)
        cluster_size = len(clusters[target_cluster])
        cluster_ratio = cluster_size / len(all_responses)
        
        if cluster_ratio < 0.3:  # Response is in minority
            issues.append(Issue(
                type=IssueType.INCONSISTENCY,
                description=f"Response in minority cluster ({cluster_ratio:.1%} support)",
                severity=IssueSeverity.HIGH,
                confidence=1.0 - cluster_ratio,
                evidence={
                    "cluster_size": cluster_size,
                    "total_responses": len(all_responses),
                    "support_ratio": cluster_ratio
                },
                suggestions=["This answer is not the most common semantic interpretation"]
            ))
        
        # Calculate overall score
        score = self._calculate_score(semantic_entropy, cluster_ratio)
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {
                'semantic_entropy': semantic_entropy,
                'num_clusters': len(clusters),
                'target_cluster_ratio': cluster_ratio,
                'num_responses': len(all_responses)
            },
            'clusters': {i: len(cluster) for i, cluster in enumerate(clusters)}
        }
    
    def _generate_responses(
        self,
        question: str,
        context: Optional[str],
        n: int = 10
    ) -> List[str]:
        """
        Generate multiple diverse responses
        
        In production, use actual LLM with temperature > 0
        """
        # Simulate varied responses for demo
        responses = []
        for i in range(n):
            response = f"Response {i+1} to: {question}"
            responses.append(response)
        return responses
    
    def _cluster_responses(
        self,
        responses: List[str],
        similarity_threshold: float = 0.8
    ) -> List[List[str]]:
        """
        Cluster responses by semantic similarity
        
        Uses simple string similarity for demo
        Production should use embeddings
        """
        clusters = []
        used = set()
        
        for i, response in enumerate(responses):
            if i in used:
                continue
            
            # Start new cluster
            cluster = [response]
            used.add(i)
            
            # Find similar responses
            for j, other_response in enumerate(responses):
                if j in used:
                    continue
                
                similarity = self._semantic_similarity(response, other_response)
                if similarity > similarity_threshold:
                    cluster.append(other_response)
                    used.add(j)
            
            clusters.append(cluster)
        
        return clusters
    
    def _semantic_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate semantic similarity between two strings
        
        Simple word overlap for demo
        Production should use sentence embeddings (e.g., SBERT)
        """
        words1 = set(s1.lower().split())
        words2 = set(s2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_semantic_entropy(self, clusters: List[List[str]]) -> float:
        """
        Calculate Shannon entropy over semantic clusters
        
        Args:
            clusters: List of response clusters
        
        Returns:
            Normalized semantic entropy (0-1)
        """
        total_responses = sum(len(cluster) for cluster in clusters)
        
        if total_responses == 0:
            return 0.0
        
        # Calculate probability of each cluster
        cluster_probs = [len(cluster) / total_responses for cluster in clusters]
        
        # Calculate Shannon entropy
        entropy = -sum(
            p * np.log2(p) if p > 0 else 0
            for p in cluster_probs
        )
        
        # Normalize by maximum possible entropy (uniform distribution)
        max_entropy = np.log2(len(clusters)) if len(clusters) > 1 else 1.0
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        
        return normalized_entropy
    
    def _find_response_cluster(
        self,
        response: str,
        clusters: List[List[str]]
    ) -> int:
        """Find which cluster a response belongs to"""
        for i, cluster in enumerate(clusters):
            if response in cluster:
                return i
            # Check similarity to cluster members
            for cluster_response in cluster:
                if self._semantic_similarity(response, cluster_response) > 0.8:
                    return i
        return 0  # Default to first cluster
    
    def _calculate_score(
        self,
        semantic_entropy: float,
        cluster_ratio: float
    ) -> float:
        """
        Calculate hallucination score from semantic entropy
        
        Returns:
            Score from 0-1 (higher = more likely hallucination)
        """
        # High entropy component
        entropy_component = semantic_entropy
        
        # Minority cluster component
        minority_component = 1.0 - cluster_ratio
        
        # Weighted combination
        score = 0.6 * entropy_component + 0.4 * minority_component
        
        return min(max(score, 0.0), 1.0)
