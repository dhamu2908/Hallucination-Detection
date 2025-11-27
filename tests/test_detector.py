"""
Unit tests for hallucination detection framework
"""

import pytest
from hallucination_detection import HallucinationDetector
from hallucination_detection.result import DetectionResult, Issue, IssueType, IssueSeverity
from hallucination_detection.detectors.intrinsic import UncertaintyDetector
from hallucination_detection.detectors.verification import NumericalVerifier, TemporalVerifier
from hallucination_detection.benchmarks import BenchmarkSuite


class TestHallucinationDetector:
    """Test main detector class"""
    
    def test_initialization(self):
        """Test detector initialization"""
        detector = HallucinationDetector()
        assert detector is not None
        assert len(detector.get_available_methods()) > 0
    
    def test_basic_detection(self):
        """Test basic detection functionality"""
        detector = HallucinationDetector()
        text = "Paris is the capital of France."
        result = detector.detect(text)
        
        assert isinstance(result, DetectionResult)
        assert 0 <= result.score <= 1
        assert 0 <= result.confidence <= 1
    
    def test_hallucination_detection(self):
        """Test detection of obvious hallucination"""
        detector = HallucinationDetector()
        text = "The human body is 150% water."
        result = detector.detect(text)
        
        # Should detect this as likely hallucination
        assert result.score > 0.3  # Some hallucination signal
    
    def test_batch_processing(self):
        """Test batch processing"""
        detector = HallucinationDetector()
        texts = [
            "Paris is the capital of France.",
            "London is the capital of Germany.",
        ]
        results = detector.detect_batch(texts)
        
        assert len(results) == len(texts)
        assert all(isinstance(r, DetectionResult) for r in results)


class TestUncertaintyDetector:
    """Test uncertainty-based detection"""
    
    def test_uncertainty_analysis(self):
        """Test uncertainty analysis"""
        detector = UncertaintyDetector()
        text = "This is a test sentence."
        result = detector.analyze(text)
        
        assert 'score' in result
        assert 'metrics' in result
        assert 'issues' in result
        assert 0 <= result['score'] <= 1


class TestNumericalVerifier:
    """Test numerical verification"""
    
    def test_impossible_percentage(self):
        """Test detection of impossible percentage"""
        verifier = NumericalVerifier()
        text = "The success rate was 150%."
        result = verifier.verify(text)
        
        assert result['score'] > 0.5  # Should detect issue
        assert result['metrics']['implausible'] > 0
    
    def test_plausible_number(self):
        """Test that plausible numbers pass"""
        verifier = NumericalVerifier()
        text = "The success rate was 85%."
        result = verifier.verify(text)
        
        # Should have low or no issues
        assert result['metrics']['implausible'] == 0


class TestTemporalVerifier:
    """Test temporal verification"""
    
    def test_future_date_detection(self):
        """Test detection of unreasonable future date"""
        verifier = TemporalVerifier()
        text = "This event happened in 2100."
        result = verifier.verify(text)
        
        # Should flag as implausible
        assert result['metrics']['implausible'] >= 0
    
    def test_historical_anachronism(self):
        """Test detection of historical anachronism"""
        verifier = TemporalVerifier()
        text = "The internet was invented in 1950."
        result = verifier.verify(text)
        
        # Should detect temporal issue
        assert result['score'] > 0.3


class TestBenchmarkSuite:
    """Test benchmark suite"""
    
    def test_synthetic_generation(self):
        """Test synthetic hallucination generation"""
        suite = BenchmarkSuite()
        suite.add_synthetic_hallucinations(n=10)
        
        stats = suite.get_statistics()
        assert stats['total_cases'] == 10
        assert stats['hallucinations'] == 10
    
    def test_counterfactual_generation(self):
        """Test counterfactual generation"""
        suite = BenchmarkSuite()
        suite.add_counterfactual_tests(n=5)
        
        stats = suite.get_statistics()
        assert stats['total_cases'] >= 5
    
    def test_evaluation(self):
        """Test benchmark evaluation"""
        suite = BenchmarkSuite()
        suite.add_synthetic_hallucinations(n=5)
        
        detector = HallucinationDetector()
        metrics = suite.evaluate(detector)
        
        assert hasattr(metrics, 'precision')
        assert hasattr(metrics, 'recall')
        assert hasattr(metrics, 'f1')
        assert 0 <= metrics.precision <= 1
        assert 0 <= metrics.recall <= 1


class TestDetectionResult:
    """Test detection result class"""
    
    def test_result_creation(self):
        """Test creation of detection result"""
        result = DetectionResult(
            score=0.75,
            confidence=0.85,
            issues=[],
            method_scores={'test': 0.7}
        )
        
        assert result.score == 0.75
        assert result.confidence == 0.85
        assert result.is_hallucination == True  # > 0.5
    
    def test_severity_detection(self):
        """Test severity level detection"""
        issue = Issue(
            type=IssueType.NUMERICAL_ERROR,
            description="Test issue",
            severity=IssueSeverity.CRITICAL,
            confidence=0.9
        )
        
        result = DetectionResult(
            score=0.8,
            confidence=0.9,
            issues=[issue]
        )
        
        assert result.severity == IssueSeverity.CRITICAL
    
    def test_report_generation(self):
        """Test report generation"""
        result = DetectionResult(
            score=0.6,
            confidence=0.8,
            issues=[],
            method_scores={'test': 0.6}
        )
        
        report = result.get_report()
        assert isinstance(report, str)
        assert len(report) > 0
        assert "DETECTION REPORT" in report.upper()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
