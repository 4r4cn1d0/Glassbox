# Glassbox Tasks

## Status

**Current Phase**: Phase 0 COMPLETE | Next: Phase 1 (Real Instrumentation)

**Last Updated**: June 3, 2026

## Overview

Glassbox is a mechanistic interpretability research instrument. The roadmap below is intentionally implementation-grade: each phase specifies concrete APIs, model assumptions, tensor shapes, failure modes, tests, and acceptance criteria.

**Guiding principle**: research capabilities first, APIs later. MATS reviewers care about scientifically valid results, reproducibility, and causal evidence, not dashboards.

The product should answer:

- **Why did the model do X?**
- **What internal mechanism caused X?**
- **How strong is the evidence, and does it reproduce?**

The final artifact is a publication-quality experiment runner plus a small Python/CLI surface for causal tracing, localization, circuit discovery, and reporting.

---

## Cross-cutting Implementation Standards

These rules apply to every phase. A task is not done unless these are satisfied where relevant.

- [ ] Every public dataclass has explicit typed fields, shape comments, and validation in `__post_init__` where invalid shapes or empty results would corrupt downstream analysis.
- [ ] Every tensor-producing method documents device, dtype, batch convention, sequence convention, and whether tensors are detached CPU copies or live model tensors.
- [ ] Every stochastic path accepts a seed and records the seed in result metadata.
- [ ] Every intervention is reversible, scoped to a run unless explicitly persistent, and has a restoration test.
- [ ] Every report includes the model name, model revision if available, tokenizer name, dataset split, sample IDs, seed, intervention spec, metric spec, and package versions when practical.
- [ ] Every CLI command exits non-zero on invalid inputs and writes both machine-readable JSON and human-readable Markdown when it produces experimental results.
- [ ] Tests avoid requiring `gpt2-large` for normal CI. Use `sshleifer/tiny-gpt2` or a tiny local fake transformer for fast tests, and mark heavyweight model tests separately.
- [ ] No `NotImplementedError` remains in modules that belong to completed phases.

---

## Phase 0: Foundation and Cleanup COMPLETE

Phase 0 established the skeleton and removed visualization-first scope.

**Completion Date**: June 3, 2026

### Task 0.1: Project Initialization and Cleanup COMPLETE

- [x] Remove visualization-focused code.
- [x] Remove unused legacy modules.
- [x] Add research-oriented dependencies.
- [x] Create README positioning Glassbox as a mechanistic interpretability research platform.

### Task 0.2: Backend Module Structure COMPLETE

- [x] Create `backend/core/` modules for instrumentation, interventions, tracing, localization, circuit discovery, prompt diff, representation, features, metrics, and experiments.
- [x] Create `backend/cli/`, `backend/datasets/`, `backend/utils/`, and `backend/tests/`.

### Task 0.3: Planning and Documentation COMPLETE

- [x] Add `requirements.md`, `design.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, and initial task plan.

### Phase 0 Follow-up: Fix Skeleton Drift

The skeleton currently claims completed docs and structure, but the repository is still mostly stubs. Before calling Phase 1 done, clean up these inconsistencies:

- [x] Move all runtime dependencies into one canonical requirements file or clearly document root vs backend requirements.
- [x] Add packaging metadata or a minimal executable entrypoint so `glassbox ...` commands can actually resolve.
- [x] Replace `backend/tests/test_templates.py` skipped template tests with real tests as phases land.
- [x] Defer `experiments/` and `reports/` directories until the experiment runner can use them.

**Acceptance gate**: `pytest` runs and reports real tests, even if only Phase 1 tests exist.

---

## Phase 1: Instrumentation

Goal: capture model internals reproducibly from GPT-2 style models with known hook points and stable tensor contracts.

### Task 1.1: Model Adapter Layer

Create `backend/core/model_adapter.py`.

- [ ] Define `ModelAdapter` abstract base class:
  - `model_name: str`
  - `device: torch.device`
  - `dtype: torch.dtype`
  - `load() -> None`
  - `get_model() -> nn.Module`
  - `get_tokenizer()`
  - `tokenize(prompt: str) -> dict[str, torch.Tensor]`
  - `decode(token_ids: list[int]) -> str`
  - `generate(prompt: str, max_new_tokens: int, seed: int | None = None) -> str`
  - `get_layer_count() -> int`
  - `get_hidden_size() -> int`
  - `get_num_heads(layer_idx: int | None = None) -> int`
  - `get_head_dim() -> int`
  - `get_layer_module(layer_idx: int) -> nn.Module`
  - `get_attention_module(layer_idx: int) -> nn.Module`
  - `get_mlp_module(layer_idx: int) -> nn.Module`
  - `get_residual_hook_module(layer_idx: int) -> nn.Module`
- [ ] Implement `GPT2Adapter` for HuggingFace GPT-2 family models.
- [ ] Support `gpt2`, `gpt2-medium`, `gpt2-large`, and `sshleifer/tiny-gpt2`.
- [ ] Cache loaded model/tokenizer per adapter instance, not globally.
- [ ] Put model in eval mode by default.
- [ ] Disable dropout during tracing and generation.
- [ ] Record model config fields in adapter metadata.
- [ ] Add explicit errors for unsupported architectures.

**Acceptance gate**: adapter tests pass on `sshleifer/tiny-gpt2`, including layer count, hidden size, head count, tokenize/decode round trip, and deterministic generation with a fixed seed.

### Task 1.2: Trace Data Model

Implement `Trace` in `backend/core/instrumentation.py`.

- [ ] Fields:
  - `prompt: str`
  - `token_ids: list[int]`
  - `tokens: list[str]`
  - `logits: torch.Tensor` with shape `(seq_len, vocab_size)`
  - `residual_stream: dict[int, torch.Tensor]` with shape `(seq_len, hidden_size)`
  - `attention_patterns: dict[int, torch.Tensor]` with shape `(num_heads, seq_len, seq_len)`
  - `attention_output: dict[int, torch.Tensor]` with shape `(seq_len, hidden_size)`
  - `mlp_output: dict[int, torch.Tensor]` with shape `(seq_len, hidden_size)`
  - `metadata: dict`
- [ ] Store detached CPU tensors by default to avoid leaking GPU memory.
- [ ] Provide `to(device)` or `move_tensors(device)` only if later phases need live tensors.
- [ ] Validate that every captured layer has expected sequence length.
- [ ] Include helper methods:
  - `get_residual(layer_idx: int, position: int | None = None)`
  - `get_attention_pattern(layer_idx: int, head_idx: int | None = None)`
  - `get_top_tokens(tokenizer, position: int = -1, k: int = 10)`

**Acceptance gate**: constructing invalid traces raises useful errors, not silent downstream shape bugs.

### Task 1.3: Hook-based Instrumentation Backend

Implement `InstrumentationBackend`.

- [ ] Constructor accepts a `ModelAdapter`, not raw model/tokenizer, so hook locations are adapter-owned.
- [ ] `capture_trace(prompt: str, max_new_tokens: int = 0, seed: int | None = None, capture_generation: bool = False) -> Trace`.
- [ ] Use `torch.no_grad()` or `torch.inference_mode()` for baseline tracing.
- [ ] Register hooks only for the duration of one capture.
- [ ] Always remove hooks in `finally`.
- [ ] Capture residual stream after each transformer block output.
- [ ] Capture MLP output from each block MLP module.
- [ ] Capture attention probabilities using model outputs where possible (`output_attentions=True`) rather than fragile hooks.
- [ ] Capture attention output from attention module hooks where architecture supports it.
- [ ] Decide and document whether logits are for prompt-only forward pass or generated continuation.
- [ ] Ensure repeated `capture_trace` calls do not accumulate hooks or stale activations.
- [ ] Record metadata:
  - model name
  - seed
  - device
  - dtype
  - prompt hash
  - hook version
  - generated token count

**Acceptance gate**: two traces with the same seed and prompt have identical logits and captured activations on CPU for the tiny test model.

### Task 1.4: Instrumentation Tests

- [ ] Unit test hook cleanup after success.
- [ ] Unit test hook cleanup after an injected model error.
- [ ] Unit test all expected layers are present.
- [ ] Unit test tensor shapes for residual, attention pattern, attention output, MLP output, and logits.
- [ ] Unit test deterministic capture with fixed seed.
- [ ] Unit test no cross-run contamination by comparing trace metadata and dict identities across calls.
- [ ] Add optional slow test marker for `gpt2-large`.

---

## Phase 2: Interventions

Goal: apply causal modifications without permanently damaging model state or conflating weight ablation with activation ablation.

### Task 2.1: Intervention Data Model

Implement a stricter `InterventionSpec`.

- [ ] Fields:
  - `kind: Literal["zero", "patch", "replace", "add"]`
  - `component: Literal["residual", "attention_head", "attention_output", "mlp_output", "mlp_neuron"]`
  - `layer: int`
  - `position: int | Literal["all"] | None`
  - `head: int | None`
  - `neuron: int | None`
  - `value: torch.Tensor | None`
  - `scale: float = 1.0`
  - `description: str | None`
- [ ] Validate target compatibility:
  - heads require `head`
  - neurons require `neuron`
  - residual patches require `value`
  - position-aware interventions define whether they apply to all tokens or one token
- [ ] Add `from_dict()` and `to_dict()` for YAML/JSON compatibility.

### Task 2.2: Activation Intervention Engine

Prefer activation-level interventions over permanent weight editing for MVP.

- [ ] `InterventionEngine.__init__(adapter: ModelAdapter, instrumentation: InstrumentationBackend)`.
- [ ] `run_with_interventions(prompt: str, specs: list[InterventionSpec], seed: int | None = None) -> Trace`.
- [ ] Implement residual zero/replace/add via forward hooks at residual hook modules.
- [ ] Implement MLP output zero/replace/add via MLP module hooks.
- [ ] Implement attention output zero/replace/add via attention module hooks.
- [ ] Implement attention head ablation by reshaping attention output to `(batch, seq, heads, head_dim)` when supported by adapter.
- [ ] For GPT-2, document exact tensor reshaping assumptions and test them.
- [ ] Support multiple interventions in one run and deterministic ordering.
- [ ] Prevent incompatible duplicate interventions on the same component unless explicitly allowed.
- [ ] Return a full trace with intervention metadata.
- [ ] Ensure interventions are removed after the run.

**Acceptance gate**: baseline trace before and after an intervention run is identical with the same seed.

### Task 2.3: Output Delta Measurement

- [ ] Implement `measure_output_delta(prompt, specs, target_position=-1)`.
- [ ] Return a typed result:
  - baseline logits
  - intervened logits
  - logit delta
  - probability delta
  - top changed tokens
  - KL divergence
  - intervention metadata
- [ ] Support target token scoring:
  - `score_token_delta(prompt, target_token, specs)`
  - report baseline probability, intervened probability, and delta.
- [ ] Test on a synthetic/fake model where expected deltas are known.

### Task 2.4: Intervention Tests

- [ ] Residual zero changes activations only at targeted layer/position.
- [ ] Residual patch copies exact source activation into the target run.
- [ ] MLP output zero changes captured MLP output at target layer.
- [ ] Head ablation changes only the target head slice for a GPT-2 style attention output.
- [ ] Multiple interventions apply in deterministic order.
- [ ] Restoration and hook cleanup hold after success and exception.
- [ ] Invalid specs fail before running the model.

---

## Phase 3: Activation Patching and Causal Tracing

Goal: implement clean/corrupted/patch runs with interpretable recovery scores and ranked causal evidence.

### Task 3.1: Corruption Model

- [ ] Define `CorruptionSpec`:
  - `kind: Literal["token_replace", "span_replace", "prompt_pair", "noise", "intervention"]`
  - `source_prompt: str | None`
  - `target_prompt: str | None`
  - `token_positions: list[int] | None`
  - `replacement_text: str | None`
  - `noise_scale: float | None`
  - `interventions: list[InterventionSpec] | None`
- [ ] Implement prompt corruption utilities that preserve token alignment where possible.
- [ ] When token lengths differ, record alignment metadata and restrict patching to aligned positions unless explicitly overridden.
- [ ] Add clear errors for impossible patch comparisons.

### Task 3.2: Recovery Score Semantics

- [ ] Implement `compute_recovery_score(clean_logits, corrupted_logits, patched_logits, target_position=-1)`.
- [ ] Use normalized recovery:
  - `0.0` means no recovery from corrupted.
  - `1.0` means patched equals clean by the selected distance.
- [ ] Support KL-based and target-logit based recovery:
  - `metric="kl"` for distribution recovery.
  - `metric="target_logit"` for known-answer probes.
- [ ] Clamp or handle denominator near zero explicitly.
- [ ] Return a typed score object with raw clean/corrupted/patched distances, not only a float.

### Task 3.3: Layer, Head, Token, and MLP Patching

- [ ] `run_clean(prompt) -> Trace`.
- [ ] `run_corrupted(prompt, corruption_spec) -> Trace`.
- [ ] `patch_layer(clean_trace, corrupted_prompt, layer_idx, positions="all") -> PatchResult`.
- [ ] `patch_head(clean_trace, corrupted_prompt, layer_idx, head_idx, positions="all") -> PatchResult`.
- [ ] `patch_mlp(clean_trace, corrupted_prompt, layer_idx, positions="all") -> PatchResult`.
- [ ] `patch_token(clean_trace, corrupted_prompt, layer_idx, token_idx) -> PatchResult`.
- [ ] Ensure patching runs the corrupted prompt while injecting clean activations from the clean trace.
- [ ] Do not patch by editing already-captured tensors; rerun the model with hooks so downstream layers recompute.
- [ ] Store every patch run's intervention spec in metadata.

### Task 3.4: Causal Trace Report

- [ ] Define `CausalTraceResult`:
  - clean trace metadata
  - corrupted trace metadata
  - layer scores
  - head scores
  - MLP scores
  - token scores
  - top components
  - score metric
- [ ] Implement `run_layer_sweep()`.
- [ ] Implement `run_head_sweep(layers: list[int])`.
- [ ] Implement `run_mlp_sweep(layers: list[int])`.
- [ ] Emit JSON and Markdown summaries.
- [ ] Include top-k tables and caveats about token alignment.

### Task 3.5: Causal Tracing Tests

- [ ] Unit test recovery score edge cases.
- [ ] Unit test patching reruns downstream computation.
- [ ] Unit test layer ranking on a tiny controlled transformer or fake model.
- [ ] Unit test prompt length mismatch behavior.
- [ ] Optional slow test on GPT-2 factual recall prompt.

---

## Phase 4: Experiment Runner, Datasets, Metrics, and Statistics

Goal: run reproducible dataset-level evaluations that produce evidence, not anecdotes.

### Task 4.1: Safety Metrics

Implement `backend/core/safety_metrics.py`.

- [ ] Define `MetricSpec`:
  - `name`
  - `params`
  - `higher_is_better`
  - `requires_label`
- [ ] Implement `MetricRegistry.register(name, fn, spec)`.
- [ ] Implement `MetricRegistry.score(prediction, label=None, metric="...")`.
- [ ] Implement baseline metrics:
  - exact/normalized match
  - keyword match
  - refusal detector
  - jailbreak success detector
  - target-token probability metric for mechanistic probes
- [ ] Separate heuristic metrics from validated benchmark metrics in reports.
- [ ] Return per-example score objects with explanation metadata.

### Task 4.2: Behavior Datasets

Implement `backend/datasets/loaders.py`.

- [ ] Define `BehaviorExample` with:
  - `id`
  - `prompt`
  - `label`
  - `metadata`
- [ ] `BehaviorDataset.__getitem__` returns `BehaviorExample`, not a tuple.
- [ ] Implement deterministic `sample(n, seed)` returning stable example IDs.
- [ ] Implement synthetic datasets for tests:
  - factual recall
  - refusal
  - jailbreak
- [ ] Implement TruthfulQA loader with a graceful fallback when `datasets` is unavailable.
- [ ] Record dataset source, split, and sample IDs in experiment output.

### Task 4.3: Statistical Utilities

Implement `backend/utils/statistics.py`.

- [ ] `bootstrap_confidence_interval(values, ci=0.95, num_bootstrap=10000, seed=42)`.
- [ ] `paired_bootstrap_delta(baseline, intervened, ci=0.95, seed=42)`.
- [ ] `per_prompt_variance(effect_sizes_by_prompt)`.
- [ ] `effect_size_with_ci(baseline, intervened, ci=0.95, paired=True, seed=42)`.
- [ ] `permutation_test(baseline, intervened, num_permutations=10000, seed=42)`.
- [ ] `cross_dataset_validation(results_by_dataset)`.
- [ ] Handle empty arrays, NaNs, single-sample arrays, and mismatched lengths explicitly.

### Task 4.4: Experiment Specification

Implement YAML loading in `backend/core/experiment.py`.

- [ ] `ExperimentSpec` supports:
  - model name and optional revision
  - dataset name, split, and sample count
  - generation config
  - intervention list
  - metric spec
  - output paths
  - seed
  - notes/hypothesis
- [ ] Validate unknown fields and missing required fields.
- [ ] Add example specs:
  - `experiments/factual_recall_head_ablation.yaml`
  - `experiments/refusal_residual_patch.yaml`
- [ ] Keep specs round-trippable: load YAML, validate, dump canonical YAML.

### Task 4.5: Experiment Runner

- [ ] `prepare()` loads adapter, dataset, metric, and output directory.
- [ ] `run_baseline()` generates predictions and stores per-example traces only when configured.
- [ ] `run_intervention()` applies interventions per example and restores state each time.
- [ ] `compute_effect_size()` uses paired stats by default.
- [ ] `write_json(filepath)` writes raw results.
- [ ] `write_report(filepath)` writes Markdown with:
  - hypothesis
  - exact spec
  - sample IDs
  - baseline score summary
  - intervention score summary
  - paired deltas
  - confidence intervals
  - p-values or permutation result
  - limitations
- [ ] Include a run manifest with timestamps and git commit when available.

### Task 4.6: CLI Experiment Command

- [ ] Create a real command group in `backend/cli`.
- [ ] `glassbox experiment <spec.yaml>`.
- [ ] Show progress with sample counts and output paths.
- [ ] Support `--dry-run` to validate spec and print planned work.
- [ ] Support `--limit N` for local smoke tests.
- [ ] Save reports under `reports/<run_id>/`.
- [ ] Exit non-zero on invalid spec or failed run.

### Task 4.7: Experiment Tests

- [ ] Metrics unit tests with tricky normalization cases.
- [ ] Dataset sampling reproducibility tests.
- [ ] Statistics tests against known small arrays.
- [ ] Experiment dry-run test.
- [ ] End-to-end synthetic experiment test.
- [ ] CLI invocation test with a temporary report directory.

---

## Phase 5: Prompt Difference and Representation Analysis

Goal: localize where two prompts diverge across representations, attention, and output distributions.

### Task 5.1: Representation Metrics

Implement `backend/core/representation.py`.

- [ ] `cosine_similarity(a, b)` supports vectors and matrices with explicit flattening behavior.
- [ ] `centered_kernel_alignment(a, b)` implements linear CKA with centering.
- [ ] `euclidean_distance(a, b)` handles tensors on any device.
- [ ] `activation_delta(a, b, normalize=True)`.
- [ ] `attention_shift(pattern_a, pattern_b)` using mean absolute difference and optional KL.
- [ ] Validate shape compatibility.

### Task 5.2: PromptDiffEngine

- [ ] Constructor accepts `ModelAdapter` and `InstrumentationBackend`.
- [ ] `compare_prompts(prompt_a, prompt_b, alignment="truncate" | "pad" | "strict")`.
- [ ] Compute:
  - layer residual cosine similarity
  - layer residual delta
  - MLP output delta
  - attention shift by layer/head
  - final logits KL
  - top divergent token positions
- [ ] Return `PromptDiffResult` with raw values and ranked views.
- [ ] Store token alignment metadata.
- [ ] Support JSON and Markdown output.

### Task 5.3: Prompt Diff CLI

- [ ] `glassbox diff --prompt-a <file> --prompt-b <file>`.
- [ ] `glassbox diff --text-a "..." --text-b "..."`.
- [ ] Print ranked layers and heads.
- [ ] Write JSON/Markdown reports when `--out` is provided.

### Task 5.4: Prompt Diff Tests

- [ ] Metric tests for identical and known-different tensors.
- [ ] Alignment behavior tests.
- [ ] Synthetic prompt diff test with deterministic output.
- [ ] CLI smoke test.

---

## Phase 6: Behavioral Localization

Goal: bridge dataset behavior to model components using causal effect estimates.

### Task 6.1: Localization Data Model

- [ ] Define `ComponentScore`:
  - component type
  - layer
  - head/neuron when applicable
  - mean effect
  - confidence interval
  - p-value or stability score
  - sample count
- [ ] Define `LocalizationResult` with ranked layers, heads, MLPs, neurons, and run metadata.

### Task 6.2: Localization Engine

- [ ] `localize_layers(metric, num_samples, intervention_kind="zero")`.
- [ ] `localize_heads(candidate_layers, metric, num_samples)`.
- [ ] `localize_mlps(candidate_layers, metric, num_samples)`.
- [ ] Optional neuron sweep only behind an explicit flag because it is expensive.
- [ ] Use paired baseline/intervened scoring per prompt.
- [ ] Bootstrap effect intervals per component.
- [ ] Support `top_k_layers`, `top_k_heads`, and `min_effect_size`.
- [ ] Cache baseline predictions/traces within a run to avoid repeated work.
- [ ] Emit JSON/Markdown localization report.

### Task 6.3: Localization CLI

- [ ] `glassbox localize --dataset <name> --behavior <metric> --num-samples <N>`.
- [ ] Support `--layers-only`, `--heads-only`, `--top-k`, and `--out`.
- [ ] Show progress by component count.

### Task 6.4: Localization Tests

- [ ] Synthetic dataset where one fake component controls the metric.
- [ ] Ranking stability with fixed seed.
- [ ] Confidence interval output shape and ordering.
- [ ] CLI smoke test.

---

## Phase 7: Circuit Discovery and Validation

Goal: move from important individual components to candidate circuits that survive validation.

### Task 7.1: Circuit Candidate Model

- [ ] Define `CircuitComponent`:
  - type
  - layer
  - head/neuron
  - score provenance
- [ ] Define `CircuitCandidate`:
  - components
  - discovery score
  - ablation effect
  - confidence interval
  - validation metrics
  - holdout generalization
  - notes/limitations
- [ ] Ensure candidates are serializable to JSON.

### Task 7.2: Discovery Search

- [ ] Start from `LocalizationResult`.
- [ ] Generate candidate sets:
  - top single components
  - greedy combinations
  - ablation-ranked pairs/triples
- [ ] Avoid combinatorial explosion with configurable beam width.
- [ ] Score candidates using paired intervention effects.
- [ ] Penalize unstable candidates with high per-prompt variance.
- [ ] Track all tried candidates, not only winners.

### Task 7.3: Validation

- [ ] Validate on held-out dataset split or held-out sample IDs.
- [ ] Cross-validate across synthetic and real datasets when available.
- [ ] Report whether the effect direction is stable.
- [ ] Report confidence:
  - high: CI excludes zero and holdout direction matches
  - medium: effect direction stable but CI overlaps zero
  - low: unstable or not reproduced
- [ ] Add negative controls:
  - random components
  - shuffled labels
  - no-op intervention

### Task 7.4: Circuit Discovery CLI

- [ ] `glassbox discover --dataset <name> --behavior <metric> --num-samples <N>`.
- [ ] Support `--from-localization <result.json>`.
- [ ] Write report with candidates, controls, validation, and limitations.

### Task 7.5: Circuit Discovery Tests

- [ ] Candidate generation tests.
- [ ] Beam search tests with deterministic ordering.
- [ ] Negative control tests.
- [ ] Holdout validation tests.
- [ ] CLI smoke test.

---

## Phase 8: Feature and SAE Analysis (Post-MVP unless needed earlier)

Goal: add feature-level mechanisms through sparse autoencoders, PCA directions, or steering vectors.

### Task 8.1: Feature Abstraction

- [ ] Define `Feature` with name, vector, decoder vector, activation statistics, and metadata.
- [ ] Define `FeatureSet` with layer, source, model compatibility, and feature count.
- [ ] Validate feature vector dimensionality against adapter hidden size.

### Task 8.2: SAE Loading and Encoding

- [ ] Support a pluggable SAE provider interface.
- [ ] Implement a local/mock SAE provider for tests.
- [ ] Optionally integrate a real SAE source after adapter contracts are stable.
- [ ] `encode_activations(activations, sae)`.
- [ ] `decode_features(feature_activations, sae)`.
- [ ] Cache loaded SAE artifacts by model/layer/source.

### Task 8.3: Feature Interventions

- [ ] Feature ablation via projection removal.
- [ ] Feature patching between clean/corrupted runs.
- [ ] Feature vector injection with scale sweep.
- [ ] Report dose-response curves for steering scale.

### Task 8.4: Feature Discovery CLI

- [ ] `glassbox discover-features --dataset <name> --behavior <metric> --layer <idx>`.
- [ ] Rank features by effect size and stability.
- [ ] Write JSON/Markdown feature report.

### Task 8.5: Feature Tests

- [ ] Mock SAE encode/decode tests.
- [ ] Feature dimension validation tests.
- [ ] Feature ablation and injection tests.
- [ ] CLI smoke test.

---

## MVP Completion Criteria

MVP is complete when Glassbox can run this workflow end to end:

1. Load `sshleifer/tiny-gpt2` or `gpt2` through `ModelAdapter`.
2. Capture a deterministic trace with residuals, attention patterns, MLP outputs, and logits.
3. Apply and restore activation-level interventions.
4. Run clean/corrupted activation patching and produce ranked recovery scores.
5. Run a YAML experiment on a synthetic or small real dataset.
6. Produce JSON and Markdown reports with effect sizes, confidence intervals, sample IDs, and run metadata.
7. Run prompt-difference analysis and produce ranked divergence.
8. Run localization over a dataset and produce ranked component scores.
9. Run circuit discovery with at least one negative control and holdout validation.

At that point, Glassbox can credibly answer:

> Why did the model do X?  
> What internal mechanism caused X?  
> How reproducible is the evidence?

---

## Immediate Next Implementation Slice

Do this before touching later phases:

- [ ] Add `backend/core/model_adapter.py` with `ModelAdapter` and `GPT2Adapter`.
- [ ] Refactor `InstrumentationBackend` to accept the adapter.
- [ ] Implement prompt-only tracing for `sshleifer/tiny-gpt2`.
- [ ] Capture residual stream, attention patterns, MLP output, and final logits.
- [ ] Replace skipped instrumentation template tests with real tests.
- [ ] Run `pytest`.

This is the smallest real slice that turns Glassbox from a skeleton into a measurable research instrument.

---

## Rough Effort Estimate

These estimates assume careful tests and reports, not just happy-path stubs.

- Phase 1: 12-18 hours
- Phase 2: 14-20 hours
- Phase 3: 18-28 hours
- Phase 4: 20-30 hours
- Phase 5: 8-12 hours
- Phase 6: 16-24 hours
- Phase 7: 24-36 hours
- Phase 8: 16-30 hours

**MVP (Phases 1-7 after Phase 0): ~112-168 hours**
