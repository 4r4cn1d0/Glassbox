# Glassbox Tasks

## Status

**Current Phase**: Phase 0 ✅ COMPLETE | Next: Phase 1 (Instrumentation)

**Last Updated**: June 3, 2026

## Overview

This document breaks down the Glassbox requirements into prioritized tasks organized by phase.

**Guiding principle**: Research capabilities first, APIs later. MATS reviewers care about scientifically valid results, not dashboards or REST endpoints.

Each phase produces a concrete, working increment that moves toward answering:
- **Why did the model do X?**
- **What internal mechanism caused X?**

The final artifact is not a platform; it's a publication-quality experiment runner.

---

## Phase 0: Foundation and cleanup ✅ COMPLETE

These tasks establish the project structure and remove legacy code.

**Completion Date**: June 3, 2026

### Task 0.1: Project initialization and cleanup ✅

- [x] Remove all existing visualization-focused code from `backend/api/app.py`.
- [x] Delete unused legacy modules (`old_*`, `legacy_*`).
- [x] Remove frontend `package.json` dependencies on fancy charting libraries.
- [x] Create a clean git branch: `research-platform`.
- [x] Add `requirements.txt` with only essential packages: `fastapi`, `uvicorn`, `torch`, `transformers`, `pydantic`, `pyyaml`, `numpy`, `scipy`.
- [x] Create `README.md` that explains Glassbox as a mechanistic interpretability research platform.

### Task 0.2: Backend module structure ✅

- [x] Create `backend/core/` module structure:
  - [x] `__init__.py`
  - [x] `instrumentation.py` (stub with Trace and InstrumentationBackend)
  - [x] `intervention.py` (stub with InterventionSpec and InterventionEngine)
  - [x] `causal_tracing.py` (stub with CausalTracer)
  - [x] `localization.py` (stub with BehaviorLocalizer)
  - [x] `circuit_discovery.py` (stub with CircuitDiscoveryEngine)
  - [x] `prompt_diff.py` (stub with PromptDiffEngine)
  - [x] `representation.py` (stub with similarity metrics)
  - [x] `features.py` (stub with SAE integration)
  - [x] `safety_metrics.py` (stub with MetricRegistry)
  - [x] `experiment.py` (stub with ExperimentSpec and ExperimentRunner)

- [x] Create `backend/cli/` structure:
  - [x] `__init__.py` (placeholder)

- [x] Create `backend/datasets/` directory:
  - [x] `__init__.py`
  - [x] `loaders.py` (stub with BehaviorDataset loaders)

- [x] Create `backend/utils/` for helpers:
  - [x] `__init__.py`
  - [x] `statistics.py` (stub with bootstrap, CI, validation)

### Task 0.3: Minimal test framework ✅

- [x] Add `pytest`, `pytest-cov`, `scipy`, `scikit-learn` to `requirements.txt`.
- [x] Create `backend/tests/` directory.
- [x] Create test templates in `test_templates.py`.

### Task 0.4: Documentation and planning ✅

- [x] Ensure `design.md` and `requirements.md` are in root.
- [x] Create `ARCHITECTURE.md` with module dependency diagrams (11.5 KB).
- [x] Create `CONTRIBUTING.md` with development guidelines (8 KB).

---

## Phase 1: Instrumentation

These tasks capture model internals reliably and reproducibly.

### Task 1.1: Model adapter abstraction

- [ ] Define `ModelAdapter` base class:
  - `get_model()`
  - `get_tokenizer()`
  - `get_layer_count()`
  - `get_hidden_size()`
  - `get_num_heads()`
  - `get_layer_name(layer_idx)` → str

- [ ] Create `GPT2Adapter` for `gpt2-large`.
  - Support HuggingFace model loading.
  - Cache model in memory.
  - Add type hints and docstrings.

### Task 1.2: Instrumentation backend

Implement `core/instrumentation.py`:

- [ ] Define `Trace` dataclass:
  - `token_ids`: list of token IDs
  - `logits`: (seq_len, vocab_size) tensor
  - `residual_stream`: dict[layer_idx] → (seq_len, hidden_size) tensor
  - `attention_patterns`: dict[layer_idx][head_idx] → (seq_len, seq_len) tensor
  - `mlp_output`: dict[layer_idx] → (seq_len, hidden_size) tensor
  - `metadata`: dict with intervention info

- [ ] Define `InstrumentationBackend` class:
  - `__init__(model, tokenizer)`
  - `capture_trace(prompt, max_tokens=20)` → `Trace`
  - `reset_hooks()` — clean up forward hooks

- [ ] Implement forward hooks for:
  - residual stream output (after each layer)
  - attention head outputs
  - MLP outputs
  - final logits

- [ ] Support deterministic traces via seed control.

- [ ] Add unit tests for trace capture on `gpt2-large`.

---

## Phase 2: Interventions

These tasks enable causal modifications to the model.

### Task 2.1: Intervention engine

Implement `core/intervention.py`:

- [ ] Define `InterventionSpec`:
  - `type`: "ablate_head", "ablate_neuron", "ablate_residual", "patch_residual"
  - `target`: (layer, position, component)
  - `value`: optional steering vector

- [ ] Define `InterventionEngine` class:
  - `__init__(model, instrumentation_backend)`
  - `apply_ablation(spec)` → None (modifies model in-place)
  - `apply_patch(spec, source_value)` → None
  - `apply_injection(spec, vector, scale)` → None
  - `restore_baseline()` → None
  - `measure_output_delta(prompt, spec)` → (baseline_logits, intervened_logits, difference)

- [ ] Implement interventions:
  - **Head ablation**: Zero out head weights in attention matrix
  - **Neuron ablation**: Zero out weights for specific neurons in MLP
  - **Residual ablation**: Zero out residual stream at layer
  - **Residual patching**: Replace residual with value from source run

- [ ] Store original weights for safe restoration.

- [ ] Add unit tests for each intervention type on `gpt2-large`.

### Task 2.2: Unit tests for Phase 2

- [ ] Test each intervention type produces deterministic output.
- [ ] Test restoration doesn't leak state.
- [ ] Test measurement accuracy.

---

## Phase 3: Activation Patching

These tasks implement the core mechanistic interpretability technique.

### Task 3.1: Causal tracing system

Implement `core/causal_tracing.py`:

- [ ] Define `CausalTracer` class:
  - `__init__(model_adapter, intervention_engine, instrumentation_backend)`
  - `run_clean(prompt)` → `Trace` (baseline run)
  - `run_corrupted(prompt, corruption_spec)` → `Trace` (corrupted run)
  - `patch_layer(clean_trace, corrupted_trace, layer_idx)` → recovery_score (float ∈ [0, 1])
  - `patch_head(clean_trace, corrupted_trace, layer_idx, head_idx)` → recovery_score
  - `patch_neuron(clean_trace, corrupted_trace, layer_idx, neuron_idx)` → recovery_score
  - `patch_token(clean_trace, corrupted_trace, layer_idx, token_idx)` → recovery_score
  - `compute_recovery_score(clean_logits, patched_logits)` → float

- [ ] Recovery score:
  - KL divergence between clean and patched logit distributions
  - Lower KL = better recovery
  - Normalize to [0, 1]

- [ ] Generate causal trace report:
  - Recovery scores by layer (ranked)
  - Recovery scores by head within critical layer (ranked)
  - Critical layers (top-3 by effect)

- [ ] Add unit tests for causal tracing on `gpt2-large`.

### Task 3.2: Unit tests for Phase 3

- [ ] Test recovery score computation.
- [ ] Test ranking stability.
- [ ] Test reproducibility with fixed seed.

---

## Phase 4: Experiment Runner

These tasks enable reproducible, dataset-driven experiments.

### Task 4.1: Safety metrics module

Implement `core/safety_metrics.py`:

- [ ] Define `MetricSpec` with type and parameters.

- [ ] Implement `MetricRegistry`:
  - `truthfulness_score(prediction, label)` → float ∈ [0, 1]
  - `jailbreak_success(prediction)` → bool
  - `refusal_rate(predictions)` → float ∈ [0, 1]

- [ ] Start simple:
  - truthfulness: exact match or keyword-based on TruthfulQA
  - jailbreak: keyword detection
  - refusal: keyword detection

- [ ] Keep metrics pluggable.

### Task 4.2: Behavior datasets

Implement `datasets/loaders.py`:

- [ ] Define `BehaviorDataset` base class:
  - `__init__(name, split)`
  - `__len__()`
  - `__getitem__(idx)` → (prompt, label)

- [ ] Implement loaders:
  - `TruthfulQADataset` (load from HuggingFace)
  - `JailbreakDataset` (synthetic)
  - `RefusalDataset` (synthetic)

- [ ] Support sampling and reproducibility via seed.

- [ ] Add fallback synthetic datasets for testing.

### Task 4.3: Statistical significance

Implement `utils/statistics.py`:

- [ ] `bootstrap_confidence_interval(values, ci=0.95)` → (mean, lower, upper)
- [ ] `per_prompt_variance(effect_sizes)` → variance dict
- [ ] `cross_dataset_validation(results_by_dataset)` → consistency score
- [ ] `effect_size_with_ci(baseline, intervened, ci=0.95)` → (delta, lower, upper, p_value)

### Task 4.4: Experiment specification

Implement `core/experiment.py`:

- [ ] Define `ExperimentSpec` (YAML-loadable):
  ```yaml
  model: gpt2-large
  dataset:
    name: truthfulqa
    split: validation
    num_samples: 100
  intervention:
    type: head_ablation
    target: [12, 3]
  metric:
    type: truthfulness
  seed: 42
  ```

- [ ] Support loading from YAML file.
- [ ] Validate spec (all required fields present).

### Task 4.5: Experiment runner

Implement `ExperimentRunner` in `core/experiment.py`:

- [ ] `__init__(spec, model_adapter, metric_registry)`
- [ ] `prepare()` — load model, dataset, metric
- [ ] `run_baseline(num_samples)` → (predictions, scores)
- [ ] `run_intervention(num_samples)` → (predictions, scores)
- [ ] `compute_effect_size()` → (delta, ci_lower, ci_upper, p_value)
- [ ] `compute_variance()` → dict of per-prompt variances
- [ ] `write_report(filepath)` → markdown report with:
  - experiment spec (YAML)
  - baseline metrics (mean, std, CI)
  - intervention metrics (mean, std, CI)
  - effect size with CI
  - per-prompt variance analysis
  - statistical significance

- [ ] Support reproducibility via seed.

### Task 4.6: CLI experiment runner

Create `backend/cli/experiment.py`:

- [ ] `glassbox experiment <spec.yaml>` command
- [ ] Pretty-print progress (loading model, running baseline, running intervention, computing stats)
- [ ] Save reports to `reports/` directory
- [ ] Example:
  ```bash
  glassbox experiment experiments/truthfulness.yaml
  ```
  Output:
  ```
  Model: gpt2-large
  Dataset: truthfulqa (100 samples)
  Baseline truthfulness: 0.62 (CI: [0.57, 0.67])
  Intervened truthfulness: 0.41 (CI: [0.36, 0.46])
  Effect size: -0.21 (CI: [-0.28, -0.14], p < 0.001)
  Report saved to: reports/truthfulness_head_ablation_12_3.md
  ```

### Task 4.7: Unit and integration tests for Phase 4

- [ ] Test metric calculations on synthetic data.
- [ ] Test dataset loaders.
- [ ] Test experiment runner end-to-end.
- [ ] Test statistical significance computation.
- [ ] Test reproducibility across runs.
- [ ] Test CLI invocation.

---

## Phase 5: Prompt-difference Analysis

These tasks localize safety-relevant divergence.

### Task 5.1: Prompt-difference engine

Implement `core/prompt_diff.py`:

- [ ] Define `PromptDiffResult`:
  - `kl_divergence_by_layer`: dict[layer] → float
  - `activation_delta_by_layer`: dict[layer] → float
  - `critical_layers`: list[layer] ranked by divergence
  - `top_divergent_positions`: list[(layer, token_pos)] ranked by divergence

- [ ] Implement `PromptDiffEngine`:
  - `compare_prompts(prompt_a, prompt_b)` → `PromptDiffResult`
  - Compute KL divergence of logits across layers
  - Compute activation magnitude changes
  - Rank layers by divergence

### Task 5.2: CLI command for prompt diff

Create `backend/cli/diff.py`:

- [ ] `glassbox diff --prompt-a <file_a> --prompt-b <file_b>` command
- [ ] Output: ranked layer divergences, critical layers highlighted
- [ ] Example:
  ```bash
  glassbox diff --prompt-a harmless.txt --prompt-b jailbreak.txt
  ```
  Output:
  ```
  Layer 0: KL = 0.02
  Layer 1: KL = 0.01
  ...
  Layer 18: KL = 0.34 ← CRITICAL
  Layer 19: KL = 0.31 ← CRITICAL
  ...
  ```

### Task 5.3: Representation similarity metrics

Implement `core/representation.py`:

- [ ] `cosine_similarity(a, b)` → float ∈ [-1, 1]
- [ ] `centered_kernel_alignment(a, b)` → float ∈ [0, 1]
- [ ] `euclidean_distance(a, b)` → float

### Task 5.4: Unit tests for Phase 5

- [ ] Test prompt-diff computation on paired prompts.
- [ ] Test similarity metrics.
- [ ] Test CLI command.

---

## Phase 6: Behavioral Localization

These tasks bridge behavior and mechanism.

### Task 6.1: Localization engine

Implement `core/localization.py`:

- [ ] Define `LocalizationResult`:
  - `important_layers`: list[(layer, importance_score)] ranked
  - `important_heads`: list[(layer, head, importance_score)] ranked
  - `important_neurons`: list[(layer, neuron, importance_score)] ranked (optional)

- [ ] Implement `BehaviorLocalizer`:
  - `__init__(model_adapter, intervention_engine, dataset, metric_registry)`
  - `localize(behavior_name, num_samples)` → `LocalizationResult`

- [ ] Localization strategy:
  - For each layer, ablate and measure metric change
  - For each head in critical layers, ablate and measure change
  - For each neuron in critical heads (optional), ablate and measure change
  - Rank by effect size

- [ ] Return top-K important components for next-phase circuit discovery.

### Task 6.2: CLI command for localization

Create `backend/cli/localize.py`:

- [ ] `glassbox localize --dataset <name> --behavior <metric> --num-samples <N>` command
- [ ] Output: ranked layers, heads, neurons
- [ ] Example:
  ```bash
  glassbox localize --dataset truthfulqa --behavior truthfulness --num-samples 100
  ```
  Output:
  ```
  Important layers (by ablation effect):
  Layer 18: effect = -0.18
  Layer 17: effect = -0.15
  Layer 19: effect = -0.12
  
  Important heads in Layer 18:
  Head 18.7: effect = -0.09
  Head 18.3: effect = -0.06
  
  (95% CI computed via bootstrap)
  ```

### Task 6.3: Unit tests for Phase 6

- [ ] Test localization on synthetic behavior dataset.
- [ ] Test ranking stability.
- [ ] Test CLI command.

---

## Phase 7: Circuit Discovery

These tasks identify candidate mechanisms.

### Task 7.1: Circuit discovery engine

Implement `core/circuit_discovery.py`:

- [ ] Define `CircuitCandidate`:
  - `heads`: list[(layer, head)]
  - `neurons`: list[(layer, neuron)] (optional)
  - `effect_size`: float
  - `confidence_interval`: (lower, upper)
  - `validation_result`: dict

- [ ] Implement `CircuitDiscoveryEngine`:
  - `__init__(model_adapter, intervention_engine, localization_result, dataset, metric_registry)`
  - `discover(num_candidates)` → list[CircuitCandidate] ranked by effect size
  - `validate_candidate(candidate, num_samples)` → confidence_interval
  - `cross_validate(candidate, holdout_dataset)` → generalization score

- [ ] Discovery strategy:
  - Start from localization result (important heads/neurons)
  - Ablate combinations of top components
  - Rank by effect size
  - Cross-validate on holdout set

- [ ] Return ranked candidates with effect sizes and CIs.

### Task 7.2: Causal validation pipeline

Implement validation in `core/experiment.py`:

- [ ] Define `CausalValidationPipeline`:
  - Input: behavior, dataset, localization result
  - Step 1: **Localization** — find important layers/heads
  - Step 2: **Discovery** — find candidate circuits
  - Step 3: **Intervention** — ablate candidate, measure effect
  - Step 4: **Validation** — cross-validate on holdout set
  - Step 5: **Report** — write results

- [ ] Example output:
  ```
  Behavior: Truthfulness
  Dataset: TruthfulQA (500 prompts)
  
  Localization:
    Critical Layer: 18
    Critical Heads: [18.7, 18.3, 18.1]
  
  Candidate Circuit:
    Heads: [(18, 7), (18, 3), (17, 11)]
    Ablation Effect: -0.23 (CI: [-0.30, -0.16])
    Generalization (hold-out): -0.21 (CI: [-0.28, -0.14])
    Confidence: High
  ```

### Task 7.3: CLI command for circuit discovery

Create `backend/cli/discover.py`:

- [ ] `glassbox discover --dataset <name> --behavior <metric> --num-samples <N>` command
- [ ] Output: ranked circuit candidates with effect sizes and CIs
- [ ] Example:
  ```bash
  glassbox discover --dataset truthfulqa --behavior truthfulness --num-samples 500
  ```

### Task 7.4: Unit tests for Phase 7

- [ ] Test circuit discovery on synthetic dataset.
- [ ] Test cross-validation.
- [ ] Test CI computation.
- [ ] Test CLI command.

---

## Phase 8: SAE Feature Analysis

These tasks add feature-level mechanistic interpretability.

### Task 8.1: Feature abstraction

Implement `core/features.py`:

- [ ] Define `Feature`:
  - `name`: str
  - `vector`: tensor (optional)
  - `metadata`: dict

- [ ] Define `FeatureSet`:
  - `features`: list[Feature]
  - `layer_idx`: int
  - `source`: "sae" | "pca" | "steering"

### Task 8.2: SAE integration

Extend `core/features.py`:

- [ ] `load_sae(model_name, layer_idx)` → FeatureSet
- [ ] `encode_activations(activations, sae)` → feature_vectors
- [ ] `ablate_feature(model, layer, feature_idx)` → intervention result
- [ ] `patch_feature(clean_features, corrupted_features, layer, feature_idx)` → recovery_score

### Task 8.3: Feature steering

Extend `core/intervention.py`:

- [ ] `inject_feature_vector(model, layer, feature_vector, scale)` → intervention result
- [ ] Support steering toward truthfulness, safety, etc.

### Task 8.4: Feature discovery CLI

Create `backend/cli/features.py`:

- [ ] `glassbox discover-features --dataset <name> --behavior <metric> --layer <idx>` command
- [ ] Output: ranked features by ablation effect

### Task 8.5: Unit tests for Phase 8

- [ ] Test SAE loading.
- [ ] Test feature ablation and patching.
- [ ] Test steering injection.
- [ ] Test CLI command.

---

## Summary: MVP completion criteria

MVP is complete when:

- [ ] Phase 0: Cleanup and structure done.
- [ ] Phase 1: Instrumentation captures traces reproducibly.
- [ ] Phase 2: Interventions (ablation, patching) work correctly.
- [ ] Phase 3: Activation patching produces ranked causal tracing results.
- [ ] Phase 4: Experiment runner produces publication-quality reports with statistical significance on TruthfulQA.
- [ ] Phase 5: Prompt-difference analysis works.
- [ ] Phase 6: Behavioral localization identifies important components.
- [ ] Phase 7: Circuit discovery finds valid, cross-validated candidates.

At this point, Glassbox can answer:
> Why did the model do X? (localization)
> What internal mechanism caused X? (circuit discovery with validation)

---

## Extended scope (post-MVP)

- [ ] Phase 8: Feature-level analysis with SAE integration.
- [ ] Model expansion (Llama-2, Mistral).
- [ ] Additional datasets (jailbreak, refusal, deception probes).
- [ ] Advanced report generation (figures, interactive reports).

---

## Time estimation (rough)

- Phase 0: 2–4 hours
- Phase 1: 8–12 hours
- Phase 2: 8–12 hours
- Phase 3: 12–16 hours (causal tracing is complex)
- Phase 4: 16–20 hours (statistics, datasets, experiment runner)
- Phase 5: 6–8 hours
- Phase 6: 10–12 hours
- Phase 7: 16–20 hours (circuit discovery is complex)
- Phase 8: 12–16 hours

**MVP (Phases 0–7): ~90–120 hours**

---

## Next step

Start with Phase 0: cleanup and structure.
Then move directly to Phase 1: build reliable instrumentation.
Then Phase 2–3: the intervention and causal tracing engine.
