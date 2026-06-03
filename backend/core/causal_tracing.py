"""
Causal tracing system (activation patching).

Implements the core mechanistic interpretability technique for identifying
causally important components via clean/corrupted runs.
"""

from dataclasses import dataclass
from typing import Tuple
import torch


@dataclass
class CausalTraceResult:
    """Result of a causal trace analysis."""
    
    recovery_scores_by_layer: dict  # dict[layer_idx] -> float
    recovery_scores_by_head: dict  # dict[(layer, head)] -> float
    critical_layers: list  # Ranked list of critical layers
    

class CausalTracer:
    """
    Performs activation patching (causal tracing) to identify causally
    important components.
    
    Supports patching at layer, head, neuron, and token levels.
    Recovery scores use KL divergence between clean and patched logits.
    """
    
    def __init__(self, model_adapter, intervention_engine, instrumentation_backend):
        """Initialize causal tracer."""
        self.model_adapter = model_adapter
        self.intervention_engine = intervention_engine
        self.instrumentation_backend = instrumentation_backend
    
    def run_clean(self, prompt: str) -> 'Trace':
        """Capture trace on clean (original) run."""
        raise NotImplementedError("Phase 3 implementation pending")
    
    def run_corrupted(self, prompt: str, corruption_spec: dict) -> 'Trace':
        """Capture trace on corrupted run (with intervention)."""
        raise NotImplementedError("Phase 3 implementation pending")
    
    def patch_layer(self, clean_trace: 'Trace', corrupted_trace: 'Trace', layer_idx: int) -> float:
        """
        Patch layer in corrupted run with clean activation.
        
        Returns:
            Recovery score (float in [0, 1], lower = better recovery)
        """
        raise NotImplementedError("Phase 3 implementation pending")
    
    def patch_head(self, clean_trace: 'Trace', corrupted_trace: 'Trace', 
                   layer_idx: int, head_idx: int) -> float:
        """Patch specific attention head."""
        raise NotImplementedError("Phase 3 implementation pending")
    
    def patch_neuron(self, clean_trace: 'Trace', corrupted_trace: 'Trace',
                     layer_idx: int, neuron_idx: int) -> float:
        """Patch specific MLP neuron."""
        raise NotImplementedError("Phase 3 implementation pending")
    
    def patch_token(self, clean_trace: 'Trace', corrupted_trace: 'Trace',
                    layer_idx: int, token_idx: int) -> float:
        """Patch specific token position at layer."""
        raise NotImplementedError("Phase 3 implementation pending")
    
    @staticmethod
    def compute_recovery_score(clean_logits: torch.Tensor, patched_logits: torch.Tensor) -> float:
        """
        Compute recovery score using KL divergence.
        
        Returns:
            float in [0, 1]: 0 = perfect recovery, 1 = complete divergence
        """
        raise NotImplementedError("Phase 3 implementation pending")
