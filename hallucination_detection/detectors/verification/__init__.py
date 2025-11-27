"""
Lightweight verification methods using external sources
"""

from .entity_verifier import EntityVerifier
from .numerical_verifier import NumericalVerifier
from .temporal_verifier import TemporalVerifier
from .knowledge_graph import KnowledgeGraphVerifier

__all__ = [
    "EntityVerifier",
    "NumericalVerifier",
    "TemporalVerifier",
    "KnowledgeGraphVerifier"
]
