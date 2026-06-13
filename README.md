# Glassbox

**Mechanistic Interpretability Research Platform**

Glassbox is a research instrument for understanding why language models behave the way they do. It answers two questions:

1. **Why did the model do X?** (behavioral localization)
2. **What internal mechanism caused X?** (circuit discovery and validation)

## Overview

Glassbox enables causal intervention research on transformer models through:

- **Instrumentation**: Capture residual streams, attention patterns, MLP outputs
- **Interventions**: Ablate heads, neurons, or patch activations
- **Activation Patching**: Identify causally important components via clean/corrupted runs
- **Experiment Runner**: YAML-driven, reproducible experiments with statistical significance
- **Behavioral Localization**: Find critical layers/heads/neurons for specific behaviors
- **Circuit Discovery**: Identify candidate mechanisms with cross-validation

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Install the local CLI
pip install -e .

# Run an experiment
glassbox experiment experiments/truthfulness.yaml

# Analyze prompt differences
glassbox diff --prompt-a safe.txt --prompt-b jailbreak.txt

# Localize a behavior
glassbox localize --dataset truthfulqa --behavior truthfulness --num-samples 100

# Discover circuits
glassbox discover --dataset truthfulqa --behavior truthfulness --num-samples 500
```

## Architecture

- `backend/core/`: Core research engines
  - `instrumentation.py`: Model hook system
  - `intervention.py`: Ablation and patching
  - `causal_tracing.py`: Activation patching
  - `localization.py`: Behavioral localization
  - `circuit_discovery.py`: Circuit search
  - `prompt_diff.py`: Prompt divergence analysis
  - `safety_metrics.py`: Behavioral measurement
  - `experiment.py`: Experiment runner

- `backend/cli/`: Command-line interface
  - `experiment.py`: Run YAML experiments
  - `trace.py`: Capture model traces
  - `patch.py`: Activation patching CLI
  - `diff.py`: Prompt comparison
  - `localize.py`: Behavioral localization
  - `discover.py`: Circuit discovery

- `backend/datasets/`: Behavior datasets
  - `loaders.py`: TruthfulQA, jailbreak, refusal datasets

- `backend/utils/`: Utilities
  - `statistics.py`: Bootstrap CIs, variance, validation

## Design Philosophy

**Research-first, not SaaS-first.** Glassbox prioritizes:

1. Scientific validity (reproducibility, statistical significance)
2. Mechanistic clarity (causal interventions, not correlations)
3. Publication quality (rigorous reporting)

APIs come later. The core artifact is a research instrument.

## Development

The canonical dependency list is `requirements.txt` at the repository root.
`backend/requirements.txt` exists only as a compatibility shim for tools that
expect a backend-local requirements file.

See `CONTRIBUTING.md` for development guidelines.
See `ARCHITECTURE.md` for module dependencies.
See `design.md` for high-level design.
See `requirements.md` for functional requirements.
See `tasks.md` for implementation roadmap.

## License

MIT
