"""
Basic usage example of the hallucination detection framework
"""

from hallucination_detection import HallucinationDetector

def main():
    print("=" * 80)
    print("Hallucination Detection Framework - Basic Example")
    print("=" * 80)
    print()
    
    # Initialize detector
    print("Initializing detector...")
    detector = HallucinationDetector(
        model_name="gpt-3.5-turbo",
        enable_intrinsic=True,
        enable_consistency=True,
        enable_verification=True
    )
    print(f"Available methods: {', '.join(detector.get_available_methods())}")
    print()
    
    # Example 1: Factual content
    print("-" * 80)
    print("Example 1: Factual Content")
    print("-" * 80)
    factual_text = """
    The Eiffel Tower is a wrought-iron lattice tower located in Paris, France.
    It was constructed between 1887 and 1889 as the entrance arch for the 1889
    World's Fair. The tower is 330 meters (1,083 ft) tall, about the same height
    as an 81-story building. It was the tallest man-made structure in the world
    for 41 years until the Chrysler Building was completed in 1930.
    """
    
    print(f"Text: {factual_text.strip()[:100]}...")
    print()
    
    result = detector.detect(factual_text)
    
    print(f"Hallucination Score: {result.score:.3f}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Classification: {'HALLUCINATION' if result.is_hallucination else 'FACTUAL'}")
    print(f"Issues Found: {len(result.issues)}")
    print()
    
    # Example 2: Content with hallucinations
    print("-" * 80)
    print("Example 2: Content with Potential Hallucinations")
    print("-" * 80)
    hallucinated_text = """
    The Eiffel Tower was completed in 1875 and stands at 450 meters tall.
    It was designed by Dr. Marcel Beaumont and built using aluminum alloy.
    The tower has 150 floors and can accommodate 50,000 visitors at once.
    It was originally intended as a telecommunications tower for radio broadcasts
    in the early 1800s, before radio was even invented.
    """
    
    print(f"Text: {hallucinated_text.strip()[:100]}...")
    print()
    
    result = detector.detect(hallucinated_text)
    
    print(f"Hallucination Score: {result.score:.3f}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Classification: {'HALLUCINATION' if result.is_hallucination else 'FACTUAL'}")
    print(f"Issues Found: {len(result.issues)}")
    print()
    
    if result.issues:
        print("Detected Issues:")
        for i, issue in enumerate(result.issues[:5], 1):  # Show first 5
            print(f"  {i}. [{issue.severity.value.upper()}] {issue.type.value}")
            print(f"     {issue.description}")
            print(f"     Confidence: {issue.confidence:.3f}")
            print()
    
    # Example 3: Contradictory content
    print("-" * 80)
    print("Example 3: Self-Contradictory Content")
    print("-" * 80)
    contradictory_text = """
    The company was founded in 1995 and has never been profitable.
    Last year, they reported record profits of $100 million.
    The CEO stated that they have 5,000 employees worldwide.
    The company maintains a small team of just 500 people.
    """
    
    print(f"Text: {contradictory_text.strip()}")
    print()
    
    result = detector.detect(contradictory_text)
    
    print(f"Hallucination Score: {result.score:.3f}")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Classification: {'HALLUCINATION' if result.is_hallucination else 'FACTUAL'}")
    print()
    
    # Show method scores
    print("Method Breakdown:")
    for method, score in result.method_scores.items():
        print(f"  {method:20s}: {score:.3f}")
    print()
    
    # Example 4: Generate full report
    print("-" * 80)
    print("Example 4: Detailed Report")
    print("-" * 80)
    print(result.get_report())
    print()


if __name__ == "__main__":
    main()
