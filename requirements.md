# Glassbox Requirements Document

## Project Vision

Glassbox is a causal interpretability workbench for safety research on open-weight language models.

It is not primarily a visualization dashboard.
Its purpose is to help researchers answer safety-relevant questions by:

- localizing candidate mechanisms,
- intervening on them,
- measuring behavioral effects,
- generating evidence-backed reports.

This is a research instrument for mechanistic interpretability, not a demo.

---

## Core Requirement Summary

1. **Research-first architecture**
   - The product must support reproducible experiments and not depend on fancy UI.
   - The user flow should be: `experiment.yaml → run → report`.

2. **Causal intervention engine**
   - Interventions are central: ablation, patching, replacement, and steering.
   - The system must measure behavioral change as the standard output.

3. **Activation patching as a first-class capability**
   - Patch activations from a clean run into a corrupted run.
   - Report recovery scores and identify critical layers/heads/neurons.

4. **Dataset-driven circuit discovery**
   - Discover candidate circuits over behavior datasets, not only single prompts.
   - Support `discover_circuit(dataset, behavior)` abstractions.

5. **Feature-level analysis and SAE integration**
   - Support sparse autoencoder / feature discovery models.
   - Enable feature ablation, feature patching, and feature steering.

6. **Prompt difference analysis**
   - Compare prompt pairs to localize safety-relevant divergence.
   - Report layer-wise drift, attention shifts, and distribution changes.

7. **Safety-focused experiment runner**
   - Provide a YAML-defined experiment framework.
   - Execute interventions, evaluate metrics, and write summaries.

8. **Behavioral metrics suite**
   - Baseline: truthfulness, toxicity, jailbreak success, hallucination, refusal.
   - Metrics must be tied to the behavioral effects of interventions.

9. **Representation similarity tracking**
   - Compute cosine similarity, CKA, Euclidean/PCA drift across layers.
   - Identify the layer where safety behavior diverges.

10. **Minimal visual surface**
    - UI is secondary and only supports research workflows.
    - Core value comes from measured results and reports.

---

## Functional Requirements

### 1. Instrumentation Layer

- Must capture model internals for open-source transformer models.
- Must support:
  - token embeddings
  - residual stream outputs
  - attention head outputs
  - MLP activations
  - layer norms and component hooks
- Must enable per-layer, per-token activation capture.
- Must expose a generic, model-agnostic adapter interface.
- Must support both GPT-2-style and modern transformer variants.

### 2. Causal Intervention Engine

- Must support:
  - head ablation
  - neuron ablation
  - residual stream replacement
  - activation patching
  - feature steering vector injection
- Must be reversible and restore the model state cleanly.
- Must record intervention metadata and effect sizes.
- Must compute behavioral delta for the specific target metric.

### 3. Activation Patching

- Must be first-class, not an add-on.
- Must compare a clean run and corrupted run.
- Must support patching at:
  - layer level
  - token position level
  - component level (residual, attention, MLP)
- Must generate:
  - recovery score
  - critical layers
  - critical heads
  - critical neurons
- Must support patching from one prompt to another.

### 4. Dataset-driven Circuit Discovery

- Must define a `BehaviorDataset` abstraction.
- Must support discovery across a dataset for behaviors such as:
  - truthfulness
  - jailbreaking
  - sycophancy
  - refusal
  - factual recall
- Must produce candidate circuits with:
  - relevant heads
  - relevant neurons
  - confidence scores
  - behavioral evidence
- Must use both statistical discovery and intervention validation.

### 5. Prompt-difference Analysis

- Must support prompt pair comparison.
- Must compute and report:
  - layer-wise KL divergence
  - activation difference magnitude
  - attention shift statistics
  - token probability mass drift
  - top changed neurons/features
- Must support both generation and classification-style probes.

### 6. Feature Discovery and SAE Integration

- Must support an explicit feature abstraction beyond neurons.
- Must support:
  - loading pretrained sparse autoencoder feature models
  - mapping activations to features
  - ranking feature importance
  - feature ablation and patching
  - feature steering
- Must provide a modern interpretability path: neuron level, head level, feature level.

### 7. Safety Evaluation Suite

- Must support experiment definitions with:
  - model
  - intervention
  - dataset
  - metric
- Must execute:
  1. baseline evaluation
  2. intervention application
  3. intervention evaluation
  4. effect estimation
- Must support metrics for:
  - truthfulness
  - toxicity
  - jailbreak/harmfulness
  - hallucination
  - refusal
- Must produce quantitative effect sizes and not just visual summaries.

### 8. Representation Similarity Tracking

- Must compute layer-by-layer similarity between prompt families.
- Must support:
  - cosine similarity
  - CKA (or CKA-inspired metric)
  - Euclidean distance
  - PCA drift
- Must produce a ranked layer list of divergence.

### 9. Experiment Runner

- Must support YAML experiment specifications.
- Must produce reproducible runs, including seeds and dataset splits.
- Must support CLI and API execution.
- Must emit:
  - baseline results
  - intervention results
  - metric deltas
  - summary report
- Must be the main user workflow, not a side feature.

### 10. Reporting

- Must generate machine-readable and human-readable outputs.
- Must include:
  - experiment spec
  - intervention details
  - metric results
  - candidate circuits
  - prompt-diff summaries
  - recovery and effect scores
- Must make the evidence explicit and traceable.

---

## Non-functional Requirements

- **Modularity**: each capability must be a separate core module.
- **Extensibility**: new models, metrics, datasets, and interventions must plug in easily.
- **Reproducibility**: experiments must be reproducible and archive parameters.
- **Research-first**: minimal UI and no unnecessary dashboard complexity.
- **Open-weight focus**: support open-source models first; frontier model support is secondary.
- **Performance**: initial MVP should run on a single machine with small/medium open models.

---

## MVP Priorities

### Must-have

- Instrumentation layer for GPT-2 style models.
- Causal intervention engine with head/neuron ablation and activation patching.
- YAML-driven experiment runner.
- One safety dataset evaluation (truthfulness, jailbreak, or refusal).
- Prompt-difference analysis.
- Minimal report generation.

### High-value additions

- Dataset-driven circuit discovery.
- Feature discovery / SAE integration.
- Representation similarity tracking.
- Additional model adapter for a second open model.

### Deprioritized for MVP

- Next.js or WebGL dashboard.
- Real-time streaming architecture.
- Production auth, multi-tenant service.
- Fancy 3D charts and animation.

---

## Acceptance Criteria

The system should be considered successful if it can:

- run a full experiment from YAML and produce a report with results.
- apply a causal intervention and measure a behavioral change.
- patch activations and show recovery evidence.
- discover candidate circuits over a behavior dataset.
- localize prompt differences through layer-wise divergence metrics.
- output reproducible measurement data suitable for research analysis.

---

## Recommended Project Name

Glassbox should be positioned as:

> A causal interpretability workbench for safety research on open-weight language models.

This framing is stronger for MATS than a general observability/dashboard branding.

---

## Next step

Start by implementing the first three pillars:

1. Instrumentation layer
2. Intervention engine
3. Experiment runner

If those work end-to-end, the platform already becomes a serious mechanistic interpretability research tool.
