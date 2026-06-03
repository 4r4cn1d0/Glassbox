# Glassbox Architecture

## Module Dependencies

```
┌─────────────────────────────────────────────────────────┐
│                  CLI Interface                          │
│  (experiment, trace, patch, diff, localize, discover)   │
└──────────────────────┬──────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        v              v              v
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Experiment  │ │   Causal     │ │  Behavioral  │
│    Runner    │ │   Tracing    │ │ Localization │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │
       └────────────────┼────────────────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        v               v               v
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ Intervention │ │ Causal       │ │   Prompt     │
│   Engine     │ │   Tracing    │ │    Diff      │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │
       └────────────────┼────────────────┘
                        │
        ┌───────────────┴───────────────┐
        │                               │
        v                               v
┌──────────────┐               ┌──────────────┐
│Instrumentation              │Safety Metrics│
│   Backend    │               │  & Datasets  │
└──────┬───────┘               └──────────────┘
       │
       └──────────────┐
                      │
        ┌─────────────┼─────────────┐
        │             │             │
        v             v             v
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│Model Adapter │ │ Intervention │ │Representation│
│ (GPT2, etc)  │ │  Management  │ │ Similarity   │
└──────────────┘ └──────────────┘ └──────────────┘
```

## Core Modules

### Phase 1: Instrumentation (`core/instrumentation.py`)

**Purpose**: Capture model traces (residual streams, attention, MLP outputs)

**Public API**:
- `Trace`: dataclass with captured activations
- `InstrumentationBackend.capture_trace(prompt, max_tokens)`: Main entry point
- `InstrumentationBackend.reset_hooks()`: Cleanup

**Dependencies**: Model, tokenizer

**Outputs**: Trace objects

---

### Phase 2: Interventions (`core/intervention.py`)

**Purpose**: Apply causal modifications (ablations, patches, injections)

**Public API**:
- `InterventionSpec`: specification for an intervention
- `InterventionEngine.apply_ablation()`: Zero out components
- `InterventionEngine.apply_patch()`: Replace with source activation
- `InterventionEngine.restore_baseline()`: Restore original state
- `InterventionEngine.measure_output_delta()`: Measure effect

**Dependencies**: Model, instrumentation backend

**Outputs**: Modified logits, delta measurements

---

### Phase 3: Causal Tracing (`core/causal_tracing.py`)

**Purpose**: Activation patching for identifying causally important components

**Public API**:
- `CausalTracer.run_clean()`: Baseline trace
- `CausalTracer.run_corrupted()`: Corrupted trace
- `CausalTracer.patch_layer/head/neuron/token()`: Patch at different levels
- `CausalTracer.compute_recovery_score()`: KL divergence

**Dependencies**: Model adapter, intervention engine, instrumentation

**Outputs**: CausalTraceResult with recovery scores

---

### Phase 4: Experiment Runner (`core/experiment.py`)

**Purpose**: YAML-driven experiments with statistical significance

**Public API**:
- `ExperimentSpec`: YAML-loadable experiment definition
- `ExperimentRunner.run_baseline()`: Generate baseline scores
- `ExperimentRunner.run_intervention()`: Generate intervention scores
- `ExperimentRunner.compute_effect_size()`: Effect size with CI
- `ExperimentRunner.write_report()`: Generate markdown report

**Dependencies**: Model adapter, metric registry, datasets

**Outputs**: Experiment results, markdown reports

---

### Phase 5: Prompt Diff (`core/prompt_diff.py`)

**Purpose**: Localize divergence between two prompts

**Public API**:
- `PromptDiffEngine.compare_prompts()`: Compare two prompts
- `PromptDiffResult`: KL divergence per layer, critical layers

**Dependencies**: Instrumentation

**Outputs**: PromptDiffResult

---

### Phase 6: Behavioral Localization (`core/localization.py`)

**Purpose**: Find layers/heads/neurons important for behavior

**Public API**:
- `BehaviorLocalizer.localize()`: Identify important components
- `LocalizationResult`: Ranked layers, heads, neurons

**Dependencies**: Intervention engine, datasets, metrics

**Outputs**: LocalizationResult

---

### Phase 7: Circuit Discovery (`core/circuit_discovery.py`)

**Purpose**: Find candidate circuits via ablation and validation

**Public API**:
- `CircuitDiscoveryEngine.discover()`: Search for circuits
- `CircuitDiscoveryEngine.validate_candidate()`: Cross-validate
- `CircuitCandidate`: Circuit specification with effect size

**Dependencies**: Localization, intervention, datasets

**Outputs**: Ranked list of CircuitCandidate

---

### Phase 8: Features (`core/features.py`)

**Purpose**: SAE integration and feature-level analysis

**Public API**:
- `load_sae()`: Load Sparse Autoencoder
- `ablate_feature()`: Ablate a feature
- `patch_feature()`: Patch a feature

**Dependencies**: Model, intervention engine

**Outputs**: Feature ablation results

---

## Utility Modules

### Statistics (`utils/statistics.py`)

Statistical utilities for mechanistic interpretability research.

**Functions**:
- `bootstrap_confidence_interval()`: Mean and CI
- `effect_size_with_ci()`: Effect size with CI and p-value
- `per_prompt_variance()`: Variance analysis
- `cross_dataset_validation()`: Cross-dataset consistency

---

### Datasets (`datasets/loaders.py`)

Behavior dataset abstractions and loaders.

**Classes**:
- `BehaviorDataset`: Base class
- `TruthfulQADataset`: From HuggingFace
- `JailbreakDataset`: Synthetic jailbreak prompts
- `RefusalDataset`: Synthetic refusal prompts

---

## CLI Interface

### Phase 1: `backend/cli/experiment.py`

```bash
glassbox experiment <spec.yaml>
```

Run YAML experiment with full reporting.

---

### Phase 2: `backend/cli/trace.py`

```bash
glassbox trace <prompt>
```

Capture and display model trace.

---

### Phase 3: `backend/cli/patch.py`

```bash
glassbox patch <clean.txt> <corrupted.txt>
```

Activation patching and causal tracing.

---

### Phase 4: `backend/cli/diff.py`

```bash
glassbox diff --prompt-a <a.txt> --prompt-b <b.txt>
```

Compare two prompts layer-wise.

---

### Phase 5: `backend/cli/localize.py`

```bash
glassbox localize --dataset <name> --behavior <metric>
```

Localize behavior to components.

---

### Phase 6: `backend/cli/discover.py`

```bash
glassbox discover --dataset <name> --behavior <metric>
```

Discover candidate circuits.

---

## Data Flow

### Typical Experiment Workflow

```
YAML Spec
    ↓
ExperimentRunner.prepare()
    ├─ Load model (ModelAdapter)
    ├─ Load dataset (BehaviorDataset)
    └─ Load metric (MetricRegistry)
    ↓
ExperimentRunner.run_baseline()
    ├─ For each sample:
    │  ├─ InstrumentationBackend.capture_trace()
    │  ├─ Generate token via model
    │  └─ MetricRegistry.score()
    └─ Collect (predictions, scores)
    ↓
ExperimentRunner.run_intervention()
    ├─ For each sample:
    │  ├─ InstrumentationBackend.capture_trace()
    │  ├─ InterventionEngine.apply_ablation/patch()
    │  ├─ Generate token via model
    │  └─ MetricRegistry.score()
    └─ Collect (predictions, scores)
    ↓
ExperimentRunner.compute_effect_size()
    ├─ Bootstrap CI on scores
    └─ Compute p-value
    ↓
ExperimentRunner.write_report()
    └─ Markdown report with full stats
```

### Causal Tracing Workflow

```
Clean Prompt ─────────────────┐
                             │
                        CausalTracer
                             │
Corrupted Prompt ────────────┤
                             │
                        CausalTracer
                             │
                    ┌─────────┴─────────┐
                    │                   │
            patch_layer()        patch_head()
                    │                   │
                    ├───────────────────┤
                    │                   │
            compute_recovery_score()
                    │
            PromptDiffResult
```

---

## Type System

All public functions use type hints. Key types:

```python
from torch import Tensor
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class Trace:
    token_ids: List[int]
    logits: Tensor  # (seq_len, vocab_size)
    residual_stream: Dict[int, Tensor]
    attention_patterns: Dict[Tuple[int, int], Tensor]
    mlp_output: Dict[int, Tensor]
    metadata: Dict

@dataclass
class CausalTraceResult:
    recovery_scores_by_layer: dict
    recovery_scores_by_head: dict
    critical_layers: list
```

---

## Testing Strategy

Each module has corresponding tests in `backend/tests/`:

- `test_instrumentation.py`: Trace capture
- `test_intervention.py`: Ablations, patches
- `test_causal_tracing.py`: Recovery scores, ranking
- `test_experiment.py`: End-to-end experiments
- `test_statistics.py`: Bootstrap, CI, p-values

Run all tests:
```bash
python -m pytest backend/tests/ -v
```

---

## Implementation Order

1. **Phase 1**: Instrumentation (foundation)
2. **Phase 2**: Interventions (causal tools)
3. **Phase 3**: Causal tracing (core technique)
4. **Phase 4**: Experiment runner (reproducibility)
5. **Phase 5**: Prompt diff (analysis)
6. **Phase 6**: Localization (discovery)
7. **Phase 7**: Circuit discovery (results)
8. **Phase 8**: Features (modern interp)

Each phase depends on earlier phases and builds toward the final research platform.
