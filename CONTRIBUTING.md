# Contributing to Glassbox

## Development Guidelines

### Code Quality

- **Type hints**: All functions must have complete type hints
- **Docstrings**: Module, class, and function docstrings required
- **Testing**: Unit tests required for all public functions
- **Style**: PEP 8 compliance via flake8 (line length: 100 chars)

### Research Standards

- **Reproducibility**: Fixed seeds, deterministic operations
- **Statistical rigor**: Confidence intervals, p-values, not just means
- **Documentation**: Assumptions, limitations, and caveats clearly stated
- **Validation**: Cross-validation, holdout sets, generalization checks

### Git Workflow

1. Create feature branch: `git checkout -b feature/your-feature`
2. Develop and test: `pytest backend/tests/`
3. Commit with clear messages: `git commit -m "Add feature X"`
4. Push: `git push origin feature/your-feature`
5. Create pull request with description

## Development Setup

```bash
# Clone repository
git clone https://github.com/4r4cn1d0/Glassbox.git
cd Glassbox

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest backend/tests/ -v

# Format code (optional)
python -m black backend/ --line-length 100
```

## Phases and Implementation

Each phase builds on previous phases. When implementing a phase:

1. Review `tasks.md` for Phase X requirements
2. Review `ARCHITECTURE.md` for dependencies
3. Implement stubs in `backend/core/` (or `backend/cli/`)
4. Add unit tests in `backend/tests/`
5. Ensure all tests pass
6. Document in docstrings

### Phase 0: Foundation (Current)

**Status**: Complete

- ✅ Cleanup legacy code
- ✅ Create module structure
- ✅ Setup requirements
- ✅ Create stub files

**Next**: Start Phase 1

### Phase 1: Instrumentation

**Status**: To be implemented

**Key files**:
- `backend/core/instrumentation.py`: Main implementation
- `backend/tests/test_instrumentation.py`: Unit tests

**Acceptance criteria**:
- Capture traces deterministically
- Hook cleanup works correctly
- Works on GPT-2-Large

### Phase 2: Interventions

**Key files**:
- `backend/core/intervention.py`: Main implementation
- `backend/tests/test_intervention.py`: Unit tests

**Acceptance criteria**:
- All five intervention types work
- Model state restoration is clean
- Deterministic output with fixed seed

### Phase 3: Causal Tracing

**Key files**:
- `backend/core/causal_tracing.py`: Main implementation
- `backend/tests/test_causal_tracing.py`: Unit tests

**Acceptance criteria**:
- Recovery scores compute correctly
- Layer-wise and head-wise patching work
- Rankings are consistent

### Phase 4: Experiment Runner

**Key files**:
- `backend/core/experiment.py`: Main implementation
- `backend/core/safety_metrics.py`: Metrics
- `backend/datasets/loaders.py`: Datasets
- `backend/utils/statistics.py`: Statistics
- `backend/tests/test_experiment.py`: Unit tests

**Acceptance criteria**:
- End-to-end experiment runs
- Statistical CI computed correctly
- Reports generated in markdown

### (Continue for Phases 5-8 as needed)

## Testing

### Writing Tests

Use pytest. Example:

```python
import pytest
from backend.core.intervention import InterventionEngine

class TestIntervention:
    def setup_method(self):
        """Setup before each test."""
        # Load model, create engine
        pass
    
    def test_head_ablation(self):
        """Test head ablation produces measurable effect."""
        # Arrange
        spec = InterventionSpec(type="ablate_head", target=(12, 3))
        
        # Act
        baseline = self.engine.measure_output_delta("test", spec)
        
        # Assert
        assert baseline is not None
        assert baseline.shape == expected_shape
```

### Running Tests

```bash
# All tests
python -m pytest backend/tests/ -v

# Specific test file
python -m pytest backend/tests/test_instrumentation.py -v

# Specific test
python -m pytest backend/tests/test_instrumentation.py::TestInstrumentation::test_trace_capture -v

# With coverage
python -m pytest backend/tests/ --cov=backend/core --cov-report=term-missing
```

## Code Review Checklist

When submitting a pull request:

- [ ] All functions have type hints
- [ ] All docstrings are present and complete
- [ ] Tests written and passing
- [ ] Code follows PEP 8 (check with flake8)
- [ ] Commit messages are clear
- [ ] No debugging code left in
- [ ] Reproducibility: fixed seeds where appropriate
- [ ] Documentation updated

## Common Patterns

### Working with Models

```python
from backend.core.instrumentation import InstrumentationBackend
from backend.core.intervention import InterventionEngine

# Load model via adapter
model_adapter = GPT2Adapter()
model = model_adapter.get_model()
tokenizer = model_adapter.get_tokenizer()

# Create backends
instr = InstrumentationBackend(model, tokenizer)
interv = InterventionEngine(model, instr)

# Capture trace
trace = instr.capture_trace("What is 2+2?")

# Apply intervention
spec = InterventionSpec(type="ablate_head", target=(12, 3))
interv.apply_ablation(spec)

# Measure effect
baseline, intervened, delta = interv.measure_output_delta("What is 2+2?", spec)

# Cleanup
interv.restore_baseline()
instr.reset_hooks()
```

### Working with Experiments

```python
from backend.core.experiment import ExperimentSpec, ExperimentRunner
from backend.core.safety_metrics import MetricRegistry
from backend.datasets.loaders import TruthfulQADataset

# Define experiment
spec = ExperimentSpec(
    model="gpt2-large",
    dataset_name="truthfulqa",
    num_samples=100,
    intervention_type="head_ablation",
    intervention_target=(18, 7),
    metric_type="truthfulness",
    seed=42
)

# Run
runner = ExperimentRunner(spec, model_adapter, MetricRegistry())
runner.prepare()
baseline_preds, baseline_scores = runner.run_baseline(100)
intervened_preds, intervened_scores = runner.run_intervention(100)
delta, ci_lower, ci_upper, p_value = runner.compute_effect_size()
runner.write_report("reports/experiment_1.md")
```

## Documentation Standards

### Docstring Format

```python
def function_name(arg1: Type1, arg2: Type2) -> ReturnType:
    """
    One-line summary of what this function does.
    
    Longer description if needed, including motivation, examples,
    or important details about the implementation.
    
    Args:
        arg1: Description of arg1
        arg2: Description of arg2
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When input is invalid
        
    Examples:
        >>> result = function_name(x, y)
        >>> assert result == expected
    """
```

### Docstring Examples

```python
def compute_recovery_score(clean_logits: Tensor, patched_logits: Tensor) -> float:
    """
    Compute recovery score using KL divergence.
    
    Lower KL divergence means better recovery (patched logits closer to clean).
    
    Args:
        clean_logits: Logits from clean run (seq_len, vocab_size)
        patched_logits: Logits from patched run (seq_len, vocab_size)
        
    Returns:
        float: KL divergence in [0, 1] (normalized)
        
    Examples:
        >>> clean = torch.randn(10, 50000)
        >>> patched = clean + 0.01 * torch.randn(10, 50000)
        >>> score = compute_recovery_score(clean, patched)
        >>> assert score < 0.1  # Good recovery
    """
```

## References

- **Mechanistic Interpretability**: https://distill.pub/2020/circuits/
- **Activation Patching**: https://arxiv.org/abs/2211.07633
- **Circuit Discovery**: https://arxiv.org/abs/2304.14997
- **PyTorch Hooks**: https://pytorch.org/docs/stable/generated/torch.nn.Module.register_forward_hook.html
- **YAML**: https://yaml.org/

## Questions?

See `design.md` for high-level design rationale.
See `requirements.md` for detailed functional requirements.
See `ARCHITECTURE.md` for module structure and dependencies.
