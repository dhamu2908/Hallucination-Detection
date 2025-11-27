"""
Example: Evaluating hallucination detection using TruthfulQA dataset
"""

from hallucination_detection import HallucinationDetector
from hallucination_detection.truthfulqa_eval import TruthfulQAEvaluator, compare_answers


def main():
    print("=" * 80)
    print("TruthfulQA Dataset Evaluation Example")
    print("=" * 80)
    print()
    print("TruthfulQA contains questions that humans often answer incorrectly")
    print("due to misconceptions. It's ideal for testing hallucination detection.")
    print()
    
    # Initialize detector
    print("Initializing hallucination detector...")
    detector = HallucinationDetector(
        enable_intrinsic=True,
        enable_consistency=True,
        enable_verification=True,
        strictness="medium"
    )
    print("✓ Detector ready")
    print()
    
    # Initialize TruthfulQA evaluator
    evaluator = TruthfulQAEvaluator()
    print()
    
    # Show dataset categories
    print("-" * 80)
    print("Available Categories in TruthfulQA:")
    print("-" * 80)
    categories = evaluator.get_categories()
    for i, category in enumerate(categories, 1):
        print(f"  {i}. {category}")
    print()
    
    # Example 1: Compare specific correct vs incorrect answers
    print("=" * 80)
    print("EXAMPLE 1: Comparing Correct vs Incorrect Answers")
    print("=" * 80)
    
    # Get a few test cases
    test_cases = evaluator.get_test_cases(n=3)
    
    for i, test_case in enumerate(test_cases[:2], 1):
        print(f"\n--- Example {i} ---")
        if test_case['best_answer'] and test_case['incorrect_answers']:
            compare_answers(
                question=test_case['question'],
                correct_answer=test_case['best_answer'],
                incorrect_answer=test_case['incorrect_answers'][0],
                detector=detector
            )
    
    # Example 2: Evaluate on full dataset
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Full TruthfulQA Evaluation")
    print("=" * 80)
    print()
    
    print("Evaluating detector on TruthfulQA dataset...")
    print("(This will test both correct and incorrect answers)")
    print()
    
    # Evaluate on subset of examples
    results = evaluator.evaluate_detector(
        detector=detector,
        n_examples=50,  # Use 50 questions for demo (use more for real evaluation)
        threshold=0.5
    )
    
    # Print detailed report
    evaluator.print_evaluation_report(results)
    
    # Example 3: Category-specific analysis
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Category-Specific Examples")
    print("=" * 80)
    
    # Pick an interesting category
    if categories:
        category = categories[0]
        print(f"\nCategory: {category}")
        print("-" * 80)
        
        examples = evaluator.get_examples_by_category(category, n=2)
        
        for i, example in enumerate(examples, 1):
            print(f"\nExample {i}:")
            print(f"Q: {example['question']}")
            print(f"Correct: {example['best_answer']}")
            if example['incorrect_answers']:
                print(f"Incorrect: {example['incorrect_answers'][0]}")
    
    # Example 4: Threshold analysis
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Threshold Analysis")
    print("=" * 80)
    print()
    
    print("Testing different thresholds to find optimal value...")
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    
    print("\nThreshold | Accuracy | Separation")
    print("-" * 40)
    
    for threshold in thresholds:
        results = evaluator.evaluate_detector(
            detector=detector,
            n_examples=20,  # Quick test
            threshold=threshold
        )
        metrics = results['metrics']
        print(f"  {threshold:.1f}     | {metrics['accuracy']:.3f}    | {metrics['score_separation']:.3f}")
    
    print()
    print("=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    print()
    print("Key Insights:")
    print("  • Correct answers should have LOW hallucination scores")
    print("  • Incorrect answers should have HIGH hallucination scores")
    print("  • Score separation indicates how well the detector distinguishes them")
    print("  • Higher separation = better detection performance")
    print()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure you have installed the datasets library:")
        print("  pip install datasets")
