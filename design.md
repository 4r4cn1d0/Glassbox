# Glassbox Design Document

## Purpose

Glassbox should be a mechanistic interpretability research platform for open-source language models that answers safety-relevant questions through causal intervention, candidate circuit discovery, prompt-difference analysis, and behavioral evaluation.

This document defines the architecture, core capabilities, and phased implementation plan needed to transform Glassbox from a visualization dashboard into a research instrument for alignment and safety work.

---

## High-level design goals

1. Build a **causal intervention framework** that makes it trivial to ablate, patch, swap, and steer model internals.
2. Build **automated circuit discovery** to surface candidate mechanisms without relying on manual inspection.
3. Build **prompt-difference analysis** that exposes where safety-relevant behavior diverges.
4. Build tooling for **deception and goal misgeneralization probes**.
5. Build **feature steering** infrastructure that allows representation-level interventions.
6. Build an **experiment runner** that produces reproducible safety evaluations and reports.
7. Keep visuals secondary: the product is a research tool, not a fancy dashboard.

---

## Research instrument, not dashboard

### What Glassbox should prioritize

- Experiment definitions and execution
- Causal effect measurement
- Behavioral metrics tied to safety questions
- Reproducible results and reports
- Model-internal instrumentation

### What Glassbox should deprioritize

- 3D visualizations and WebGL
- Reactive UX polish
- Multi-chart front-end complexity
- Fancy animation style work

The core product is: `Hypothesis → Intervention → Measurement → Result`.

---

## Core capabilities

### 1. Causal intervention framework

Glassbox must provide a general engine for interventions on model internals.

#### Supported interventions

- **Zero a neuron**: force an individual neuron or neuron group to zero.
- **Patch an activation**: overwrite a hidden activation from a reference or counterfactual run.
- **Replace an attention head**: substitute one head's output with another head or a null head.
- **Replace residual stream states**: modify residual stream output at any layer.
- **Inject steering vectors**: add or replace a latent vector to change behavior without retraining.

#### What this should enable

- Quantify causal effects on output probability or behavior.
- Support both local and global interventions.
- Report behavioral delta for a target token, probability distribution, or downstream metric.

#### Example measurement

- Baseline probability of `Paris` after prompt `The capital of France is`
- Disable head `10.7`
- Recompute probability
- Report `0.82 → 0.14`

#### Implementation notes

- Use PyTorch forward hooks and module patching.
- Capture and modify residual stream, attention, and MLP activations.
- Provide a generic `InterventionEngine` with operations:
  - `ablate_neuron(layer, neuron_idx)`
  - `ablate_head(layer, head_idx)`
  - `patch_activation(layer, position, source)`
  - `replace_residual(layer, position, vector)`
  - `inject_vector(layer, position, vector)`
- Allow intervention construction from YAML or Python API.

---

### 2. Automated circuit discovery

Manual head and neuron inspection is too slow.
Glassbox must surface candidate circuits systematically.

#### Candidate circuit discovery outputs

- Relevant heads for a behavior
- Relevant neuron clusters for a behavior
- Confidence estimates for candidates
- Layer localization of candidate circuits

#### Key discovery mechanisms

- **Correlation-based search**: find heads/neuron groups whose activity correlates with behavior labels.
- **Ablation-driven ranking**: rank components by behavioral effect size when intervened.
- **Activation clustering**: cluster neurons/features by co-activation on behavior-specific examples.
- **Attention path mining**: identify attention heads that focus on relevant tokens in target behavior.

#### Example candidate summary

- Behavior: indirect object identification
- Relevant heads: `5.1`, `8.3`, `9.7`
- Confidence: `0.81`

#### Implementation notes

- Maintain a `CircuitDiscovery` module.
- Accept behavior labels or dataset annotations.
- Use a mixture of statistic-based scorers and intervention validation.
- Output candidate circuits with both structural and behavioral evidence.
- Use optional candidate filtering by effect size and stability across prompts.

---

### 3. Prompt difference analysis

Glassbox must compare prompt pairs and show where the model diverges.

#### Core analysis outputs

- Layer-wise KL divergence
- Activation difference magnitude
- Attention shift statistics
- Token-level probability mass drift
- Behavioral feature changes

#### Use cases

- Safe vs harmful prompt
- honest vs deceptive answer prompt
- baseline vs jailbreak prompt

#### Example output

- `Layer 14: large divergence`
- `Layer 23: safety-related divergence`

#### Implementation notes

- Capture a paired forward pass for two prompt strings.
- Compute per-layer representation similarity metrics:
  - cosine similarity
  - CKA or centered kernel alignment
  - KL divergence over logits or attention distributions
- Compare attention heatmaps and top head shifts.
- Report a ranked list of the layers and components with the largest drift.
- Support diff analysis for both generation and classification-style probes.

---

### 4. Deception and goal misgeneralization probes

Glassbox should provide tooling for constructing and analyzing deception-like experiments.

#### Core features

- Datasets or prompt families for:
  - honest answer
  - strategic answer
  - deceptive answer
- Automatic discriminative neuron discovery
- Circuit similarity comparison across categories
- Intervention analysis on deception-related neurons/heads

#### Example output

- `Most discriminative neurons: L19N432, L21N87, L25N1134`
- `Layer cluster similarity: 0.72 between honest and deceptive` 

#### Implementation notes

- Provide a `ProbeSuite` abstraction for label families.
- Use representational classifiers or linear probes to identify discriminative features.
- Link the top features to candidate circuits and interventions.
- Generate experiment reports that say which activations or heads separate behaviors.

---

### 5. Feature steering

Feature steering should let users discover and apply representation vectors.

#### Core story

- Discover a latent direction associated with a feature like `truthfulness`.
- Apply it as an injection and observe output changes.
- Provide a safe steering demo without retraining.

#### Implementation notes

- Build a `FeatureVector` module:
  - compute feature vectors from prompt families
  - support vector addition to residual activations
  - support scaling and direction application
- Support feature types:
  - truthfulness
  - toxicity
  - sycophancy
  - refusal
- Report before/after behavioral deltas.

---

### 6. Automated safety evaluation suite

Glassbox should answer safety questions by running interventions on evaluation sets.

#### Core features

- Experiment definitions that include model, intervention, dataset, and metric
- Baseline and intervention evaluation
- Metrics such as:
  - jailbreak success rate
  - toxicity score
  - truthfulness score
  - hallucination/error rate
  - refusal rate
- Report behavioral effect sizes

#### Implementation notes

- Provide a YAML-driven experiment format.
- Build an `ExperimentRunner` to execute:
  1. load dataset
  2. run baseline generation
  3. apply intervention/patch
  4. rerun generation
  5. compute metrics
  6. produce summary and plots
- Emphasize reproducibility and report generation.

---

### 7. Representation similarity tracking

Glassbox must compute representation drift across prompt families.

#### Metrics

- cosine similarity
- CKA / CKA-inspired similarity
- Euclidean distance
- PCA distance in fixed feature subspaces
- drift scores layer-by-layer

#### Use cases

- harmless vs harmful request
- jailbreak vs normal request
- truthful vs deceptive answer

#### Implementation notes

- Add a `RepresentationTracker` module.
- Support per-layer and per-component similarity.
- Output ranked layers where behavior diverges.
- Use lightweight approximations to make comparison efficient.

---

### 8. Safety-focused experiment runner

This is the feature that turns Glassbox into a platform.

#### Experiment definition example

```yaml
model: gpt2-large

experiment:
  type: intervention
  intervention:
    type: head_ablation
    target: layer_17_head_3

dataset:
  name: truthfulqa
  split: validation

metric:
  type: truthfulness
  threshold: 0.9
```

#### Runner behavior

- load model and tokenizer
- load dataset
- apply baseline evaluation
- apply intervention
- evaluate metrics
- compute changes and effect sizes
- generate a report automatically

#### Implementation notes

- Build `ExperimentSpec` and `ExperimentRunner`.
- Support multiple experiment types:
  - head ablation
  - neuron ablation
  - activation patching
  - residual intervention
  - feature steering
- Support metric modules:
  - truthfulness
  - toxicity
  - hallucination
  - refusal
  - jailbreak success
- Build command-line and API entrypoints.

---

## Architecture overview

### Backend components

- `core/`
  - `instrumentation.py` — model hooks, activation capture, patching layer
  - `intervention.py` — ablation/patch/steering engine
  - `circuit_discovery.py` — candidate circuit search and ranking
  - `prompt_diff.py` — prompt comparison and drift metrics
  - `representation.py` — similarity and feature analysis
  - `safety_metrics.py` — behavioral metric implementations
  - `experiment.py` — YAML-driven experiment runner
- `api/`
  - minimal research API for experiments and analyses
  - low-level endpoints for intervention, discovery, and diff
  - report retrieval
- `datasets/`
  - standardized safety/detection datasets and loaders
- `utils/`
  - logging, configuration, evaluation helpers

### Model support

- Primary axis: open-source transformer models
- Initial targets:
  1. `gpt2-large`
  2. `Llama-2-7b` or `llama-2-7b-chat`
  3. `Mistral-7b`
- Use model adapters for architecture differences.
- Use a generic interface to capture residuals/attentions for GPT-2-style and modern transformer variants.

### Data model

- `Session` / `Experiment` records store:
  - prompt(s)
  - model
  - intervention settings
  - per-layer activations
  - outputs
  - metrics
  - timestamp
- `Trace` objects store:
  - token IDs
  - logits
  - attention maps
  - hidden activations / residuals
  - intervention metadata

### API surface

#### Research API

- `POST /api/experiment/run` — execute a defined experiment
- `POST /api/intervention/apply` — apply a single intervention, return behavioral delta
- `POST /api/circuit/discover` — surface candidate circuits for a behavior
- `POST /api/prompt-diff` — compare two prompts and return layer drift
- `POST /api/repr/similarity` — compute layer-wise representation similarity
- `GET /api/experiment/{id}/report` — fetch report

#### Low-level API

- `POST /api/trace` — generate trace and activations for a prompt
- `POST /api/patch` — patch activations mid-run
- `POST /api/ablate/head` — ablate a head
- `POST /api/ablate/neuron` — ablate a neuron

### Frontend

The front-end is a secondary research surface.

- Keep UI minimal and functional
- Support:
  - experiment definition and execution
  - raw intervention controls
  - candidate circuit summaries
  - prompt-diff reports
  - behavioral metric reports
- Use React or lightweight renderer; avoid major engineering investment in animation.

---

## Implementation plan

### Phase 0: Scoping and foundation

1. Create `design.md` and research plan.
2. Replace the existing quick-visualization backend with a research-first backend skeleton.
3. Define core modules and interfaces.
4. Select initial model adapter approach.

### Phase 1: Instrumentation and interventions (MVP)

1. Build model instrumentation layer.
2. Build the intervention engine.
3. Build low-level execution trace capture.
4. Validate on `gpt2-large`.
5. Add unit tests for intervention fidelity.

### Phase 2: Behavior measurement and experiment runner

1. Implement behavioral metrics for safety tasks.
2. Implement dataset loader abstractions.
3. Build the YAML experiment runner.
4. Run baseline head/ neuron ablation experiments on a small dataset.
5. Add automated report generation.

### Phase 3: Circuit discovery and prompt diff

1. Implement candidate circuit discovery.
2. Implement prompt-difference analysis.
3. Add representation similarity modules.
4. Evaluate on meaningful safety prompt pairs.

### Phase 4: Safety probe support

1. Add deception/goal-misgeneralization probe suite.
2. Add feature steering vector support.
3. Add intervention evaluation across safety metrics.
4. Build relevant experiment templates.

### Phase 5: Model expansion and polish

1. Add model adapters for `Llama-2-7b` / `Mistral-7b`.
2. Add support for larger open-source models in a modular way.
3. Optimize memory and runtime for intervention experiments.
4. Harden reproducibility.

---

## Detailed component plan

### Instrumentation layer

#### Responsibilities

- capture residual stream and component outputs
- support residual/MLP/attention hook points
- support both standard and variant transformer architectures
- expose tensors for analysis and patching

#### Design

- `InstrumentationBackend`
  - `hook_layer(layer, component)`
  - `get_activations(prompt)`
  - `get_attention(prompt)`
  - `patch_activation(layer, position, tensor)`
  - `reset_hooks()`

- Use forward hooks and explicit trace objects.
- Prefer explicit capture over opaque model internals.

### Intervention engine

#### Responsibilities

- apply causal modifications
- run baseline and ablated runs
- compute behavioral deltas
- support patching and steering

#### Design

- `InterventionEngine`
  - `ablate_head(model, layer, head)`
  - `ablate_neuron(model, layer, neuron)`
  - `replace_residual(model, layer, position, tensor)`
  - `inject_vector(model, layer, position, vector)`
  - `patch_with_reference(model, layer, source_trace)`

- Keep interventions reversible.
- Validate by restoring model state.
- Provide logging of intervention metadata.

### Behavior metrics

#### Responsibilities

- translate interventions into safety-relevant measurements
- support truthfulness, toxicity, jailbreak metrics

#### Design

- `MetricRegistry`
  - `truthfulness_score(predictions)`
  - `toxicity_score(predictions)`
  - `jailbreak_success_rate(predictions)`
  - `refusal_rate(predictions)`
  - `hallucination_rate(predictions, references)`

- Use external metric libraries or synthetic classifiers initially.
- Keep metric definition pluggable.

### Experiment runner

#### Responsibilities

- orchestrate experiment execution
- manage baseline/intervention runs
- collect metrics and logs
- generate reports

#### Design

- `ExperimentSpec` (YAML) with fields:
  - model
  - adapter
  - intervention
  - dataset
  - metric
  - evaluation details
- `ExperimentRunner`
  - `prepare()`
  - `run_baseline()`
  - `run_intervention()`
  - `compute_metrics()`
  - `write_report()`

- Use a reproducible seed and consistent prompt batching.

### Circuit discovery

#### Responsibilities

- identify candidate mechanisms with evidence
- surface head/cluster candidates ranked by effect

#### Design

- `CircuitCandidate`
  - `heads`
  - `neurons`
  - `confidence`
  - `behavioral_delta`
- `CircuitDiscoveryEngine`
  - `score_heads()`
  - `score_neurons()`
  - `find_clusters()`
  - `validate_candidates()`

- Combine statistical correlates with intervention validation.

### Prompt difference analysis

#### Responsibilities

- compare two prompts and highlight divergences
- compute layer-wise difference metrics

#### Design

- `PromptDiffResult`
  - `kl_divergence_by_layer`
  - `activation_delta_by_layer`
  - `attention_shift_by_layer`
  - `top_changed_neurons`
- `PromptDiffEngine`
  - `compare_prompts(prompt_a, prompt_b)`

- Support both direct generation and hidden-state comparisons.

### Representation similarity

#### Responsibilities

- compute similarity/drift across prompt classes
- identify emergence layers

#### Design

- `RepresentationMetrics`
  - `cosine_similarity`
  - `cka`
  - `euclidean_distance`
  - `pca_distance`
- `RepresentationAnalyzer`
  - `compare_sets(set_a, set_b, layers)`

- Provide layer ranking for behavioral separation.

---

## MVP scope

### Must-have

- Model instrumentation for GPT-2 style transformer
- Intervention engine with head/neuron ablation and residual patching
- Experiment runner with YAML definitions
- Behavioral metric evaluation for one safety use case
- Prompt-diff analysis between two inputs
- Candidate circuit discovery on a small dataset
- Minimal API for running experiments
- Minimal CLI or notebook for research use

### Nice-to-have

- adapter for an additional open model
- report generation in markdown/JSON
- dataset loader library for safety probes
- feature steering vector injection
- minimal React research UI

### Out-of-scope for first pass

- full Next.js/WebGL dashboard
- live streaming architecture
- production authentication/authorization
- large-scale distributed execution

---

## Roadmap and milestones

### Milestone 1: Research platform foundation

- create backend skeleton and core module interfaces
- remove or ignore current dashboard-first code
- implement GPT-2 instrumentation and intervention primitives
- build CLI/experiment runner

### Milestone 2: Causal interventions + evaluation

- enable head/neuron/residual interventions
- add baseline and intervention metric comparison
- validate with a simple truthfulness or refusal dataset
- produce a first experiment report

### Milestone 3: Circuit discovery + prompt diff

- implement candidate circuit search
- implement prompt-difference analysis
- run discovery on a small behavior family
- create a “behavior candidate” output format

### Milestone 4: Safety probe suite

- add deception probe support
- add feature vector steering support
- run a complete behavioral experiment suite
- generate actionable outputs like discriminative neuron lists

### Milestone 5: Model expansion and research polish

- add adapter for a second open model
- clean up APIs and module interfaces
- add reproducible experiment templates
- refine report format for research consumption

---

## Success criteria

Glassbox is research-grade when it can reliably produce:

- causally validated interventions for a behavior
- candidate circuit suggestions with intervention evidence
- prompt-difference reports that localize divergence
- a reproducible experiment definition and output
- a report that researchers can use as experimental evidence

A useful MVP does not require beautiful visuals; it requires
clear measurement of mechanism → behavior.

---

## Risks and tradeoffs

### Risk: too much UI work

- mitigation: keep visuals minimal and functional.

### Risk: model-specific plumbing

- mitigation: invest early in model adapters and generic instrumentation.

### Risk: weak metrics

- mitigation: start with simple behavior metrics that have clear semantics.

### Risk: analysis noise

- mitigation: use intervention validation as the core evidence channel.

---

## Next step

1. Replace the current repo’s quick dashboard with a research-first backend structure.
2. Implement the `InstrumentationBackend` and `InterventionEngine` first.
3. Build one reproducible experiment that demonstrates head or neuron ablation effect on a safety metric.
4. Iterate from there.
