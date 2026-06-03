"""
Prompt-difference analysis engine.

Identifies layers where two prompts produce divergent representations.
Used for localizing safety-relevant changes.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class PromptDiffResult:
    """Result of prompt comparison."""
    
    kl_divergence_by_layer: Dict[int, float]  # dict[layer] -> KL divergence
    activation_delta_by_layer: Dict[int, float]  # dict[layer] -> activation change
    critical_layers: List[int]  # Ranked by divergence
    top_divergent_positions: List[Tuple[int, int]]  # [(layer, token_pos), ...]


class PromptDiffEngine:
    """
    Compares representations across prompts to localize divergence.
    
    Computes:
    - KL divergence of logits per layer
    - Activation magnitude changes
    - Attention head shifts
    """
    
    def compare_prompts(self, prompt_a: str, prompt_b: str) -> PromptDiffResult:
        """
        Compare representations for two prompts.
        
        Returns:
            PromptDiffResult with layer-wise divergence
        """
        raise NotImplementedError("Phase 5 implementation pending")
