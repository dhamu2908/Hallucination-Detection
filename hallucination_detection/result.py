from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class IssueSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IssueType(Enum):
    UNCERTAINTY = "uncertainty"
    INCONSISTENCY = "inconsistency"
    CONTRADICTION = "contradiction"
    ENTITY_MISMATCH = "entity_mismatch"
    TEMPORAL_ERROR = "temporal_error"
    NUMERICAL_ERROR = "numerical_error"
    FACTUAL_ERROR = "factual_error"
    LOW_CONFIDENCE = "low_confidence"


@dataclass
class Issue:
    """A detected hallucination issue with type, severity, and supporting evidence."""
    type: IssueType
    description: str
    severity: IssueSeverity
    confidence: float
    location: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)
    suggestions: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "description": self.description,
            "severity": self.severity.value,
            "confidence": self.confidence,
            "location": self.location,
            "evidence": self.evidence,
            "suggestions": self.suggestions
        }


@dataclass
class DetectionResult:
    """Complete detection result with score (0-1), confidence, issues, and method breakdown."""
    score: float
    confidence: float
    issues: List[Issue]
    method_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_hallucination(self) -> bool:
        return self.score > 0.5
    
    @property
    def severity(self) -> IssueSeverity:
        if not self.issues:
            return IssueSeverity.LOW
        
        severities = [issue.severity for issue in self.issues]
        if IssueSeverity.CRITICAL in severities:
            return IssueSeverity.CRITICAL
        elif IssueSeverity.HIGH in severities:
            return IssueSeverity.HIGH
        elif IssueSeverity.MEDIUM in severities:
            return IssueSeverity.MEDIUM
        return IssueSeverity.LOW
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "confidence": self.confidence,
            "is_hallucination": self.is_hallucination,
            "severity": self.severity.value,
            "issues": [issue.to_dict() for issue in self.issues],
            "method_scores": self.method_scores,
            "metadata": self.metadata
        }
    
    def get_report(self) -> str:
        """Generate formatted report with scores, issues, and method breakdown."""
        lines = [
            "=== Hallucination Detection Report ===",
            f"Overall Score: {self.score:.3f} (0=factual, 1=hallucination)",
            f"Confidence: {self.confidence:.3f}",
            f"Classification: {'HALLUCINATION' if self.is_hallucination else 'FACTUAL'}",
            f"Severity: {self.severity.value.upper()}",
            "",
            f"Issues Found: {len(self.issues)}",
        ]
        
        if self.issues:
            lines.append("")
            for i, issue in enumerate(self.issues, 1):
                lines.append(f"{i}. [{issue.severity.value.upper()}] {issue.type.value}")
                lines.append(f"   {issue.description}")
                lines.append(f"   Confidence: {issue.confidence:.3f}")
                if issue.location:
                    lines.append(f"   Location: {issue.location}")
                if issue.suggestions:
                    lines.append(f"   Suggestions: {', '.join(issue.suggestions)}")
                lines.append("")
        
        if self.method_scores:
            lines.append("Method Scores:")
            for method, score in self.method_scores.items():
                lines.append(f"  - {method}: {score:.3f}")
        
        return "\n".join(lines)
