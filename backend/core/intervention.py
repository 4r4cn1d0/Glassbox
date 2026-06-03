"""
Intervention engine for applying causal modifications.

Supports head ablation, neuron ablation, activation patching, and vector injection.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch


@dataclass
class InterventionSpec:
    """Specification for an intervention."""
    
    type: str  # "ablate_head", "ablate_neuron", "ablate_residual", "patch_residual"
    target: Tuple[int, ...]  # (layer, position, component) or similar
    value: Optional[torch.Tensor] = None  # For patches/injections


class InterventionEngine:
    """
    Applies causal interventions to models.
    
    Supports:
    - Head ablation (zero out attention head weights)
    - Neuron ablation (zero out MLP neuron weights)
    - Residual ablation (zero out residual stream)
    - Residual patching (replace residual with value from source run)
    - Vector injection (add steering vector to activation)
    """
    
    def __init__(self, model, instrumentation_backend):
        """Initialize intervention engine."""
        self.model = model
        self.instrumentation_backend = instrumentation_backend
        self.original_state = None
    
    def apply_ablation(self, spec: InterventionSpec) -> None:
        """Apply ablation intervention (modifies model in-place)."""
        raise NotImplementedError("Phase 2 implementation pending")
    
    def apply_patch(self, spec: InterventionSpec, source_value: torch.Tensor) -> None:
        """Apply activation patch (modifies model in-place)."""
        raise NotImplementedError("Phase 2 implementation pending")
    
    def apply_injection(self, spec: InterventionSpec, vector: torch.Tensor, scale: float = 1.0) -> None:
        """Apply vector injection (modifies model in-place)."""
        raise NotImplementedError("Phase 2 implementation pending")
    
    def restore_baseline(self) -> None:
        """Restore original model state."""
        raise NotImplementedError("Phase 2 implementation pending")
    
    def measure_output_delta(self, prompt: str, spec: InterventionSpec) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Measure output changes from intervention.
        
        Returns:
            (baseline_logits, intervened_logits, difference)
        """
        raise NotImplementedError("Phase 2 implementation pending")
