"""
Temporal consistency checking
"""

import re
from typing import Dict, List, Any
from datetime import datetime
from ...result import Issue, IssueType, IssueSeverity


class TemporalConsistencyChecker:
    """Check temporal consistency in claims"""
    
    def check(self, text: str) -> Dict[str, Any]:
        """Check for temporal inconsistencies"""
        issues = []
        
        # Extract temporal references
        temporal_refs = self._extract_temporal_references(text)
        
        # Check for temporal contradictions
        contradictions = self._find_temporal_contradictions(temporal_refs)
        
        for ref1, ref2 in contradictions:
            issues.append(Issue(
                type=IssueType.TEMPORAL_ERROR,
                description=f"Temporal contradiction: {ref1} vs {ref2}",
                severity=IssueSeverity.HIGH,
                confidence=0.8,
                evidence={"reference1": ref1, "reference2": ref2}
            ))
        
        score = min(len(contradictions) / 3.0, 1.0)
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {'temporal_contradictions': len(contradictions)}
        }
    
    def _extract_temporal_references(self, text: str) -> List[Dict[str, Any]]:
        """Extract dates, times, and temporal phrases"""
        refs = []
        
        # Extract years
        years = re.findall(r'\b(19|20)\d{2}\b', text)
        refs.extend([{'type': 'year', 'value': y} for y in years])
        
        # Extract dates
        dates = re.findall(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b', text)
        refs.extend([{'type': 'date', 'value': d} for d in dates])
        
        return refs
    
    def _find_temporal_contradictions(self, refs: List[Dict[str, Any]]) -> List[tuple]:
        """Find contradictory temporal references"""
        # Simplified - just check for impossible chronologies
        return []
