"""
Temporal verification - check temporal consistency and plausibility
"""

import re
from typing import Dict, List, Any, Optional
from datetime import datetime

from ...result import Issue, IssueType, IssueSeverity


class TemporalVerifier:
    """
    Verify temporal claims:
    - Check date/time plausibility
    - Verify chronological consistency
    - Detect impossible timelines
    - Check historical facts
    """
    
    def __init__(self):
        """Initialize temporal verifier"""
        self.current_year = datetime.now().year
    
    def verify(self, text: str) -> Dict[str, Any]:
        """
        Verify temporal claims in text
        
        Args:
            text: Text to verify
        
        Returns:
            Dictionary with verification score and issues
        """
        issues = []
        
        # Extract temporal references
        temporal_refs = self._extract_temporal_references(text)
        
        if not temporal_refs:
            return {
                'score': 0.0,
                'issues': [],
                'metrics': {'num_temporal_refs': 0, 'implausible': 0}
            }
        
        # Check each reference
        implausible_count = 0
        
        for ref in temporal_refs:
            implausibility = self._check_temporal_plausibility(ref)
            
            if implausibility > 0.6:
                implausible_count += 1
                
                issues.append(Issue(
                    type=IssueType.TEMPORAL_ERROR,
                    description=f"Implausible temporal reference: {ref['value']}",
                    severity=self._score_to_severity(implausibility),
                    confidence=implausibility,
                    location=ref.get('context', ''),
                    evidence={
                        'value': ref['value'],
                        'type': ref['type'],
                        'context': ref.get('context'),
                        'implausibility': implausibility
                    },
                    suggestions=["Verify this date/time"]
                ))
        
        # Check chronological consistency
        chronology_errors = self._check_chronological_consistency(temporal_refs, text)
        issues.extend(chronology_errors)
        
        # Calculate overall score
        score = self._calculate_score(
            implausible_count,
            len(temporal_refs),
            len(chronology_errors)
        )
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {
                'num_temporal_refs': len(temporal_refs),
                'implausible': implausible_count,
                'chronology_errors': len(chronology_errors)
            }
        }
    
    def _extract_temporal_references(self, text: str) -> List[Dict[str, Any]]:
        """Extract dates, years, and temporal expressions"""
        refs = []
        
        # Extract years (4-digit years)
        year_pattern = r'\b(1[0-9]{3}|20[0-9]{2})\b'
        for match in re.finditer(year_pattern, text):
            year = int(match.group(1))
            context = text[max(0, match.start()-20):min(len(text), match.end()+20)]
            refs.append({
                'type': 'year',
                'value': year,
                'context': context.strip(),
                'position': match.start()
            })
        
        # Extract dates (MM/DD/YYYY or DD/MM/YYYY)
        date_pattern = r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b'
        for match in re.finditer(date_pattern, text):
            context = text[max(0, match.start()-20):min(len(text), match.end()+20)]
            refs.append({
                'type': 'date',
                'value': match.group(0),
                'context': context.strip(),
                'position': match.start()
            })
        
        # Extract decades (1990s, 2000s, etc.)
        decade_pattern = r'\b(1[0-9]{3}|20[0-9]{2})s\b'
        for match in re.finditer(decade_pattern, text):
            context = text[max(0, match.start()-20):min(len(text), match.end()+20)]
            refs.append({
                'type': 'decade',
                'value': match.group(0),
                'context': context.strip(),
                'position': match.start()
            })
        
        return refs
    
    def _check_temporal_plausibility(self, ref: Dict[str, Any]) -> float:
        """
        Check plausibility of temporal reference
        
        Returns:
            Implausibility score (0-1)
        """
        implausibility = 0.0
        ref_type = ref['type']
        value = ref['value']
        context = ref.get('context', '').lower()
        
        if ref_type == 'year':
            year = value
            
            # Future years (beyond reasonable projection)
            if year > self.current_year + 10:
                implausibility = max(implausibility, 0.8)
            elif year > self.current_year:
                # Check if context suggests this is intentionally future
                if not any(word in context for word in ['will', 'future', 'predict', 'forecast']):
                    implausibility = max(implausibility, 0.6)
            
            # Very old dates might be suspicious
            if year < 1000:
                implausibility = max(implausibility, 0.5)
            
            # Check for historical anachronisms
            if 'internet' in context and year < 1990:
                implausibility = max(implausibility, 0.9)
            if 'smartphone' in context and year < 2000:
                implausibility = max(implausibility, 0.9)
            if 'covid' in context and year < 2019:
                implausibility = max(implausibility, 1.0)
        
        return implausibility
    
    def _check_chronological_consistency(
        self,
        refs: List[Dict[str, Any]],
        text: str
    ) -> List[Issue]:
        """Check for chronological inconsistencies"""
        issues = []
        
        # Extract event pairs with before/after relationships
        pattern = r'(.{20,}?)\s+(before|after)\s+(.{20,})'
        matches = re.finditer(pattern, text, re.IGNORECASE)
        
        for match in matches:
            event1 = match.group(1)
            relation = match.group(2).lower()
            event2 = match.group(3)
            
            # Try to find years in each event
            year1 = self._find_year_in_text(event1)
            year2 = self._find_year_in_text(event2)
            
            if year1 and year2:
                if relation == 'before' and year1 >= year2:
                    issues.append(Issue(
                        type=IssueType.TEMPORAL_ERROR,
                        description=f"Chronological error: {year1} marked as before {year2}",
                        severity=IssueSeverity.HIGH,
                        confidence=0.9,
                        evidence={
                            'event1': event1,
                            'event2': event2,
                            'year1': year1,
                            'year2': year2,
                            'relation': relation
                        },
                        suggestions=["Check the chronological order"]
                    ))
                elif relation == 'after' and year1 <= year2:
                    issues.append(Issue(
                        type=IssueType.TEMPORAL_ERROR,
                        description=f"Chronological error: {year1} marked as after {year2}",
                        severity=IssueSeverity.HIGH,
                        confidence=0.9,
                        evidence={
                            'event1': event1,
                            'event2': event2,
                            'year1': year1,
                            'year2': year2,
                            'relation': relation
                        },
                        suggestions=["Check the chronological order"]
                    ))
        
        return issues
    
    def _find_year_in_text(self, text: str) -> Optional[int]:
        """Find a year in text"""
        match = re.search(r'\b(1[0-9]{3}|20[0-9]{2})\b', text)
        if match:
            return int(match.group(1))
        return None
    
    def _calculate_score(
        self,
        implausible_count: int,
        total_refs: int,
        chronology_errors: int
    ) -> float:
        """Calculate temporal hallucination score"""
        if total_refs == 0:
            return 0.0
        
        # Implausibility ratio
        implausibility_ratio = implausible_count / total_refs
        
        # Chronology errors (strong signal)
        chronology_component = min(chronology_errors / 2.0, 1.0)
        
        score = (
            0.5 * implausibility_ratio +
            0.5 * chronology_component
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
