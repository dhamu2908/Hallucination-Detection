# Hallucination Detection Framework

Detect and quantify hallucinations in LLM-generated content using intrinsic model signals, consistency checks, and lightweight verification.

## Features

- **Intrinsic Detection**: Uncertainty estimation, self-consistency, attention analysis, semantic entropy
- **Consistency Checks**: Multi-perspective verification, contradiction detection, temporal validation
- **Lightweight Verification**: Entity checking, numerical validation, knowledge graph alignment
- **Ensemble System**: Weighted aggregation with domain-specific tuning
- **Benchmarking**: Synthetic test generation, perturbation testing, TruthfulQA integration

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from hallucination_detection import HallucinationDetector

detector = HallucinationDetector()
text = "The Eiffel Tower was completed in 1889 and stands at 324 meters tall."
result = detector.detect(text)

print(f"Score: {result.score:.2f}, Confidence: {result.confidence:.2f}")
print(f"Classification: {'HALLUCINATION' if result.is_hallucination else 'FACTUAL'}")

for issue in result.issues:
    print(f"- [{issue.severity.value}] {issue.type.value}: {issue.description}")
```

## Project Structure

```
hallucination_detection/
├── detectors/
│   ├── intrinsic/          # Uncertainty, self-consistency, attention
│   ├── consistency/        # Multi-perspective, contradiction detection
│   └── verification/       # Entity, numerical, temporal checks
├── benchmarks/             # Test generation and evaluation
├── truthfulqa_eval.py      # TruthfulQA dataset integration
└── ensemble.py             # Weighted aggregation system
```

## Usage Examples

### Basic Detection

```python
from hallucination_detection import HallucinationDetector

detector = HallucinationDetector()
result = detector.detect("Text to analyze")
```

### Domain-Specific Configuration

```python
# Medical domain with strict checking
detector = HallucinationDetector(domain="medical", strictness="high")

# Creative content with relaxed thresholds
detector = HallucinationDetector(domain="creative", strictness="low")

# Factual content with balanced settings
detector = HallucinationDetector(domain="factual", strictness="medium")
```

### Batch Processing

```python
texts = ["First text", "Second text", "Third text"]
results = detector.detect_batch(texts)

for i, result in enumerate(results):
    print(f"Text {i+1}: Score = {result.score:.2f}")
```

## Individual Detection Methods

### Uncertainty Analysis

```python
from hallucination_detection.detectors.intrinsic import UncertaintyDetector

detector = UncertaintyDetector()
result = detector.analyze(text)
```

### Self-Consistency

```python
from hallucination_detection.detectors.consistency import SelfConsistencyDetector

detector = SelfConsistencyDetector()
result = detector.check(question="What is the capital of France?", answer="Paris")
```

### Entity Verification

```python
from hallucination_detection.detectors.verification import EntityVerifier

verifier = EntityVerifier()
result = verifier.verify("Einstein was born in 1879 in Ulm, Germany.")
```

## Benchmarking

### Synthetic Tests

```python
from hallucination_detection.benchmarks import BenchmarkSuite

suite = BenchmarkSuite()
suite.add_synthetic_hallucinations(n=100)
suite.add_counterfactual_tests(n=50)

results = suite.evaluate(detector)
print(f"F1 Score: {results.f1:.3f}")
```

### TruthfulQA Evaluation

```python
from hallucination_detection.truthfulqa_eval import TruthfulQAEvaluator

evaluator = TruthfulQAEvaluator()
results = evaluator.evaluate_detector(detector, n_examples=100)

print(f"Accuracy: {results['metrics']['accuracy']:.3f}")
```

## Running Examples

```bash
# Basic usage example
python examples/basic_usage.py

# TruthfulQA evaluation
python examples/truthfulqa_evaluation.py
```

## Testing

```bash
pytest tests/ -v
```

## Detection Methods

The framework combines nine detection methods across three categories:

**Intrinsic Methods** (analyze model behavior)

- Uncertainty estimation via token probabilities
- Self-consistency through multiple sampling
- Attention pattern analysis
- Semantic entropy measurement

**Consistency Methods** (check logical coherence)

- Multi-perspective verification
- Contradiction detection
- Bidirectional checking
- Temporal consistency validation

**Verification Methods** (external validation)

- Entity verification against knowledge sources
- Numerical plausibility checks
- Temporal fact validation
- Knowledge graph alignment

## Ensemble Aggregation

The ensemble system combines method scores using:

- Weighted averaging with configurable weights
- Domain-specific configurations (medical, creative, factual)
- Adaptive thresholding based on strictness level
- Confidence calibration using method agreement

## Configuration Options

```python
detector = HallucinationDetector(
    model_name="gpt-3.5-turbo",           # LLM model identifier
    enable_intrinsic=True,                 # Enable intrinsic methods
    enable_consistency=True,               # Enable consistency checks
    enable_verification=True,              # Enable verification methods
    domain="medical",                      # Domain configuration
    strictness="high",                     # Detection sensitivity
    api_key="your-api-key"                # API key for LLM access
)
```

## License

MIT License

## References

- Wang et al. (2022) - Self-Consistency Improves Chain of Thought Reasoning
- Kuhn et al. (2023) - Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation
- Kadavath et al. (2022) - Language Models (Mostly) Know What They Know
