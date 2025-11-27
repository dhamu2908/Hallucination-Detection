"""
Hallucination Detection Framework

A systematic approach to detect and quantify hallucinations in LLM-generated content
using intrinsic model signals, consistency checks, and lightweight verification methods.
"""

from .detector import HallucinationDetector
from .result import DetectionResult, Issue

__version__ = "0.1.0"
__all__ = ["HallucinationDetector", "DetectionResult", "Issue"]
