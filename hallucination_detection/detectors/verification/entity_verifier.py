"""
Entity verification against reliable sources
"""

import re
from typing import Dict, List, Optional, Any, Set
import requests

from ...result import Issue, IssueType, IssueSeverity


class EntityVerifier:
    """
    Verify entities against reliable sources:
    - Extract named entities from text
    - Check against Wikipedia, Wikidata
    - Verify entity relationships
    - Detect fabricated entities
    """
    
    def __init__(self):
        """Initialize entity verifier"""
        self.wikipedia_api = "https://en.wikipedia.org/w/api.php"
        self.wikidata_api = "https://www.wikidata.org/w/api.php"
    
    def verify(self, text: str) -> Dict[str, Any]:
        """
        Verify entities in text
        
        Args:
            text: Text to verify
        
        Returns:
            Dictionary with verification score and issues
        """
        issues = []
        
        # Extract entities
        entities = self._extract_entities(text)
        
        if not entities:
            return {
                'score': 0.0,
                'issues': [],
                'metrics': {'num_entities': 0, 'verified': 0, 'unverified': 0}
            }
        
        # Verify each entity
        verified_count = 0
        unverified_entities = []
        
        for entity, entity_type in entities:
            is_verified = self._verify_entity(entity, entity_type)
            
            if is_verified:
                verified_count += 1
            else:
                unverified_entities.append((entity, entity_type))
                
                issues.append(Issue(
                    type=IssueType.ENTITY_MISMATCH,
                    description=f"Entity could not be verified: '{entity}'",
                    severity=IssueSeverity.MEDIUM,
                    confidence=0.6,
                    evidence={
                        "entity": entity,
                        "type": entity_type,
                        "verified": False
                    },
                    suggestions=[
                        "Entity may be fabricated or misspelled",
                        "Verify against reliable sources"
                    ]
                ))
        
        # Extract and verify relationships
        relationships = self._extract_relationships(text, entities)
        invalid_relationships = self._verify_relationships(relationships)
        
        for rel in invalid_relationships:
            issues.append(Issue(
                type=IssueType.FACTUAL_ERROR,
                description=f"Unverified relationship: {rel['subject']} {rel['predicate']} {rel['object']}",
                severity=IssueSeverity.MEDIUM,
                confidence=0.7,
                evidence=rel,
                suggestions=["Verify this relationship independently"]
            ))
        
        # Calculate verification score
        verification_rate = verified_count / len(entities)
        score = self._calculate_score(
            verification_rate,
            len(unverified_entities),
            len(invalid_relationships)
        )
        
        return {
            'score': score,
            'issues': issues,
            'metrics': {
                'num_entities': len(entities),
                'verified': verified_count,
                'unverified': len(unverified_entities),
                'verification_rate': verification_rate,
                'invalid_relationships': len(invalid_relationships)
            }
        }
    
    def _extract_entities(self, text: str) -> List[tuple]:
        """
        Extract named entities from text
        
        Simple heuristic extraction for demo
        Production should use proper NER (spaCy, Stanza, etc.)
        """
        entities = []
        
        # Extract capitalized phrases (potential proper nouns)
        # This is a simplified approach
        words = text.split()
        current_entity = []
        
        for word in words:
            # Clean word
            clean_word = re.sub(r'[^\w\s]', '', word)
            
            if clean_word and clean_word[0].isupper():
                current_entity.append(clean_word)
            else:
                if current_entity:
                    entity = ' '.join(current_entity)
                    if len(entity) > 1:  # Filter single letters
                        entity_type = self._guess_entity_type(entity)
                        entities.append((entity, entity_type))
                    current_entity = []
        
        # Don't forget last entity
        if current_entity:
            entity = ' '.join(current_entity)
            if len(entity) > 1:
                entity_type = self._guess_entity_type(entity)
                entities.append((entity, entity_type))
        
        # Remove duplicates
        entities = list(set(entities))
        
        return entities
    
    def _guess_entity_type(self, entity: str) -> str:
        """Guess entity type from simple heuristics"""
        # Very simplified - production should use proper NER
        if any(word in entity.lower() for word in ['mr', 'mrs', 'dr', 'prof']):
            return 'PERSON'
        elif any(word in entity.lower() for word in ['university', 'company', 'corp', 'inc']):
            return 'ORG'
        elif any(word in entity.lower() for word in ['city', 'country', 'river', 'mountain']):
            return 'LOC'
        else:
            return 'UNKNOWN'
    
    def _verify_entity(self, entity: str, entity_type: str) -> bool:
        """
        Verify entity against Wikipedia/Wikidata
        
        Simplified for demo - returns probabilistic result
        """
        try:
            # Try Wikipedia search
            params = {
                'action': 'query',
                'list': 'search',
                'srsearch': entity,
                'format': 'json',
                'srlimit': 1
            }
            
            # For demo, simulate verification
            # In production, make actual API call:
            # response = requests.get(self.wikipedia_api, params=params, timeout=5)
            # data = response.json()
            
            # Simulate: well-known entities are "verified"
            common_entities = [
                'Einstein', 'Paris', 'New York', 'Google', 'Microsoft',
                'London', 'China', 'America', 'Europe', 'Asia'
            ]
            
            # Check if entity or part of it matches known entities
            for known in common_entities:
                if known.lower() in entity.lower():
                    return True
            
            # Simulate probabilistic verification
            # Real implementation would check actual Wikipedia results
            return len(entity.split()) <= 2  # Shorter names more likely to be real
            
        except Exception:
            return False
    
    def _extract_relationships(
        self,
        text: str,
        entities: List[tuple]
    ) -> List[Dict[str, str]]:
        """
        Extract relationships between entities
        
        Simplified pattern matching
        Production should use dependency parsing
        """
        relationships = []
        entity_names = [e[0] for e in entities]
        
        # Simple patterns for relationships
        patterns = [
            (r'(\w+(?:\s+\w+)*)\s+is\s+(?:the\s+)?(\w+)\s+of\s+(\w+(?:\s+\w+)*)', 'is_X_of'),
            (r'(\w+(?:\s+\w+)*)\s+was\s+born\s+in\s+(\w+(?:\s+\w+)*)', 'born_in'),
            (r'(\w+(?:\s+\w+)*)\s+founded\s+(\w+(?:\s+\w+)*)', 'founded'),
            (r'(\w+(?:\s+\w+)*)\s+is\s+located\s+in\s+(\w+(?:\s+\w+)*)', 'located_in'),
        ]
        
        for pattern, rel_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                groups = match.groups()
                if len(groups) >= 2:
                    relationships.append({
                        'subject': groups[0],
                        'predicate': rel_type,
                        'object': groups[-1]
                    })
        
        return relationships
    
    def _verify_relationships(
        self,
        relationships: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Verify relationships against knowledge base
        
        Simplified for demo
        """
        invalid = []
        
        # In production, check against Wikidata or similar
        # For demo, assume most relationships are valid
        # Could implement basic plausibility checks
        
        return invalid
    
    def _calculate_score(
        self,
        verification_rate: float,
        num_unverified: int,
        num_invalid_rels: int
    ) -> float:
        """
        Calculate hallucination score based on entity verification
        
        Returns:
            Score from 0-1 (higher = more likely hallucination)
        """
        # Invert verification rate
        unverified_component = 1.0 - verification_rate
        
        # Normalize unverified count
        unverified_normalized = min(num_unverified / 5.0, 1.0)
        
        # Normalize invalid relationships
        invalid_rel_normalized = min(num_invalid_rels / 3.0, 1.0)
        
        # Weighted combination
        score = (
            0.5 * unverified_component +
            0.3 * unverified_normalized +
            0.2 * invalid_rel_normalized
        )
        
        return min(max(score, 0.0), 1.0)
