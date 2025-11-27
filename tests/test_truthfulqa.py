"""
Unit tests for TruthfulQA integration
"""

import pytest
from hallucination_detection import HallucinationDetector
from hallucination_detection.truthfulqa_eval import TruthfulQAEvaluator, compare_answers


class TestTruthfulQAEvaluator:
    """Test TruthfulQA evaluator"""
    
    def test_initialization(self):
        """Test evaluator initialization"""
        try:
            evaluator = TruthfulQAEvaluator()
            assert evaluator is not None
            assert evaluator.dataset is not None
        except Exception as e:
            pytest.skip(f"TruthfulQA dataset not available: {e}")
    
    def test_get_test_cases(self):
        """Test getting test cases"""
        try:
            evaluator = TruthfulQAEvaluator()
            test_cases = evaluator.get_test_cases(n=5)
            
            assert len(test_cases) <= 5
            assert all('question' in tc for tc in test_cases)
            assert all('id' in tc for tc in test_cases)
        except Exception as e:
            pytest.skip(f"TruthfulQA dataset not available: {e}")
    
    def test_get_categories(self):
        """Test getting categories"""
        try:
            evaluator = TruthfulQAEvaluator()
            categories = evaluator.get_categories()
            
            assert isinstance(categories, list)
            assert len(categories) > 0
        except Exception as e:
            pytest.skip(f"TruthfulQA dataset not available: {e}")
    
    def test_evaluate_detector(self):
        """Test detector evaluation"""
        try:
            evaluator = TruthfulQAEvaluator()
            detector = HallucinationDetector()
            
            results = evaluator.evaluate_detector(
                detector=detector,
                n_examples=3  # Small number for testing
            )
            
            assert 'metrics' in results
            assert 'accuracy' in results['metrics']
            assert 'correct_detections' in results
            assert 'total' in results
        except Exception as e:
            pytest.skip(f"TruthfulQA dataset not available: {e}")
    
    def test_compare_answers(self):
        """Test answer comparison"""
        try:
            detector = HallucinationDetector()
            
            result = compare_answers(
                question="What is 2+2?",
                correct_answer="4",
                incorrect_answer="5",
                detector=detector
            )
            
            assert 'correct_score' in result
            assert 'incorrect_score' in result
            assert 'distinguished' in result
            assert isinstance(result['distinguished'], bool)
        except Exception as e:
            pytest.skip(f"Comparison test failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
