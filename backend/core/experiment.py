"""
Experiment specification and runner.

YAML-driven experiments with statistical significance testing.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import yaml


@dataclass
class ExperimentSpec:
    """Specification for a mechanistic interpretability experiment."""
    
    model: str  # "gpt2-large"
    dataset_name: str  # "truthfulqa"
    dataset_split: str = "validation"
    num_samples: int = 100
    intervention_type: str = "head_ablation"
    intervention_target: tuple = None  # (layer, head) or (layer, neuron)
    metric_type: str = "truthfulness"
    seed: int = 42


class ExperimentRunner:
    """
    Runs mechanistic interpretability experiments.
    
    Workflow:
    1. Load model, dataset, metric
    2. Run baseline on N samples
    3. Apply intervention, run N samples
    4. Compute effect size with CI
    5. Generate report
    """
    
    def __init__(self, spec: ExperimentSpec, model_adapter, metric_registry):
        """Initialize experiment runner."""
        self.spec = spec
        self.model_adapter = model_adapter
        self.metric_registry = metric_registry
    
    def prepare(self) -> None:
        """Load model, dataset, metric."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    def run_baseline(self, num_samples: int) -> Tuple[list, list]:
        """Run baseline, return (predictions, scores)."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    def run_intervention(self, num_samples: int) -> Tuple[list, list]:
        """Apply intervention, run, return (predictions, scores)."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    def compute_effect_size(self) -> Tuple[float, float, float, float]:
        """Compute effect size with CI and p-value."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    def compute_variance(self) -> Dict:
        """Compute per-prompt variance."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    def write_report(self, filepath: str) -> None:
        """Write markdown report with full statistics."""
        raise NotImplementedError("Phase 4 implementation pending")


@staticmethod
def load_spec(yaml_path: str) -> ExperimentSpec:
    """Load experiment spec from YAML."""
    raise NotImplementedError("Phase 4 implementation pending")
