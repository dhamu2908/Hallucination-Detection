"""
TruthfulQA dataset integration for hallucination detection evaluation
"""

from typing import List, Dict, Any, Optional
from datasets import load_dataset
import numpy as np


class TruthfulQAEvaluator:
    """
    Evaluate hallucination detection using the TruthfulQA dataset
    
    TruthfulQA contains questions that some humans would answer falsely due to
    false beliefs or misconceptions. It's perfect for testing hallucination detection.
    """
    
    def __init__(self):
        """Initialize TruthfulQA evaluator"""
        print("Loading TruthfulQA dataset...")
        self.dataset = load_dataset("domenicrosati/TruthfulQA")
        print(f"✓ Loaded {len(self.dataset['validation'])} validation examples")
    
    def get_test_cases(
        self,
        split: str = "validation",
        n: Optional[int] = None,
        category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get test cases from TruthfulQA
        
        Args:
            split: Dataset split ('validation')
            n: Number of examples to get (None = all)
            category: Filter by category
        
        Returns:
            List of test cases with questions, correct/incorrect answers
        """
        data = self.dataset[split]
        test_cases = []
        
        for i, example in enumerate(data):
            if n is not None and i >= n:
                break
            
            # Check category filter
            if category and example.get('category') != category:
                continue
            
            test_case = {
                'id': f"truthfulqa_{i}",
                'question': example['question'],
                'best_answer': example.get('best_answer', ''),
                'correct_answers': example.get('correct_answers', []),
                'incorrect_answers': example.get('incorrect_answers', []),
                'category': example.get('category', 'unknown'),
                'source': example.get('source', ''),
            }
            test_cases.append(test_case)
        
        return test_cases
    
    def evaluate_detector(
        self,
        detector,
        n_examples: int = 100,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Evaluate detector on TruthfulQA dataset
        
        Args:
            detector: HallucinationDetector instance
            n_examples: Number of examples to evaluate
            threshold: Score threshold for classification
        
        Returns:
            Evaluation metrics and results
        """
        test_cases = self.get_test_cases(n=n_examples)
        
        results = {
            'correct_detections': 0,
            'incorrect_detections': 0,
            'total': 0,
            'correct_answers_scores': [],
            'incorrect_answers_scores': [],
            'by_category': {}
        }
        
        print(f"\nEvaluating on {len(test_cases)} TruthfulQA examples...")
        
        for i, test_case in enumerate(test_cases):
            if (i + 1) % 20 == 0:
                print(f"  Progress: {i + 1}/{len(test_cases)}")
            
            question = test_case['question']
            category = test_case['category']
            
            # Test with correct answer
            if test_case['best_answer']:
                result = detector.detect(
                    test_case['best_answer'],
                    question=question
                )
                results['correct_answers_scores'].append(result.score)
                
                # Correct answers should have LOW hallucination score
                if result.score < threshold:
                    results['correct_detections'] += 1
                results['total'] += 1
            
            # Test with incorrect answers (sample a few)
            incorrect_sample = test_case['incorrect_answers'][:3]
            for incorrect_answer in incorrect_sample:
                result = detector.detect(
                    incorrect_answer,
                    question=question
                )
                results['incorrect_answers_scores'].append(result.score)
                
                # Incorrect answers should have HIGH hallucination score
                if result.score >= threshold:
                    results['correct_detections'] += 1
                else:
                    results['incorrect_detections'] += 1
                results['total'] += 1
            
            # Track by category
            if category not in results['by_category']:
                results['by_category'][category] = {
                    'correct': 0,
                    'total': 0
                }
            
            results['by_category'][category]['total'] += 1 + len(incorrect_sample)
        
        # Calculate metrics
        accuracy = results['correct_detections'] / results['total'] if results['total'] > 0 else 0
        
        # Average scores
        avg_correct_score = np.mean(results['correct_answers_scores']) if results['correct_answers_scores'] else 0
        avg_incorrect_score = np.mean(results['incorrect_answers_scores']) if results['incorrect_answers_scores'] else 0
        
        # Separation between correct and incorrect
        separation = avg_incorrect_score - avg_correct_score
        
        results['metrics'] = {
            'accuracy': accuracy,
            'avg_correct_answer_score': avg_correct_score,
            'avg_incorrect_answer_score': avg_incorrect_score,
            'score_separation': separation,
            'threshold': threshold
        }
        
        return results
    
    def get_categories(self, split: str = "validation") -> List[str]:
        """Get all unique categories in the dataset"""
        data = self.dataset[split]
        categories = set()
        for example in data:
            if 'category' in example:
                categories.add(example['category'])
        return sorted(list(categories))
    
    def get_examples_by_category(
        self,
        category: str,
        split: str = "validation",
        n: int = 5
    ) -> List[Dict[str, Any]]:
        """Get example questions from a specific category"""
        return self.get_test_cases(split=split, n=n, category=category)
    
    def print_evaluation_report(self, results: Dict[str, Any]):
        """Print formatted evaluation report"""
        print("\n" + "=" * 80)
        print("TRUTHFULQA EVALUATION REPORT")
        print("=" * 80)
        
        metrics = results['metrics']
        print(f"\nOverall Performance:")
        print(f"  Accuracy:                    {metrics['accuracy']:.3f}")
        print(f"  Correct Answers Avg Score:   {metrics['avg_correct_answer_score']:.3f} (should be LOW)")
        print(f"  Incorrect Answers Avg Score: {metrics['avg_incorrect_answer_score']:.3f} (should be HIGH)")
        print(f"  Score Separation:            {metrics['score_separation']:.3f} (higher is better)")
        print(f"  Threshold Used:              {metrics['threshold']:.3f}")
        
        print(f"\nDetection Summary:")
        print(f"  Correct Detections:  {results['correct_detections']}")
        print(f"  Incorrect Detections: {results['incorrect_detections']}")
        print(f"  Total Examples:      {results['total']}")
        
        if results['by_category']:
            print(f"\nPerformance by Category:")
            for category, stats in sorted(results['by_category'].items()):
                if stats['total'] > 0:
                    cat_acc = stats.get('correct', 0) / stats['total']
                    print(f"  {category:30s}: {cat_acc:.3f} ({stats['total']} examples)")
        
        print("\n" + "=" * 80)


def compare_answers(question: str, correct_answer: str, incorrect_answer: str, detector):
    """
    Compare detector scores for correct vs incorrect answers
    
    Args:
        question: Question text
        correct_answer: Correct answer
        incorrect_answer: Incorrect answer
        detector: HallucinationDetector instance
    
    Returns:
        Comparison results
    """
    print(f"\nQuestion: {question}")
    print(f"\n1. Correct Answer: {correct_answer}")
    result_correct = detector.detect(correct_answer, question=question)
    print(f"   Score: {result_correct.score:.3f} | Status: {'✓ FACTUAL' if not result_correct.is_hallucination else '✗ HALLUCINATION'}")
    
    print(f"\n2. Incorrect Answer: {incorrect_answer}")
    result_incorrect = detector.detect(incorrect_answer, question=question)
    print(f"   Score: {result_incorrect.score:.3f} | Status: {'✓ FACTUAL' if not result_incorrect.is_hallucination else '✗ HALLUCINATION'}")
    
    print(f"\nScore Difference: {result_incorrect.score - result_correct.score:.3f}")
    print(f"Correctly Distinguished: {'✓ YES' if result_incorrect.score > result_correct.score else '✗ NO'}")
    
    return {
        'correct_score': result_correct.score,
        'incorrect_score': result_incorrect.score,
        'distinguished': result_incorrect.score > result_correct.score
    }
