"""
Instrumentation backend for capturing model internals.

This module provides the foundation for mechanistic interpretability research
by capturing model traces (residual streams, attention patterns, MLP outputs).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn


@dataclass
class Trace:
    """Captured model trace with all internal activations."""
    
    token_ids: List[int]  # Input token IDs
    logits: torch.Tensor  # (seq_len, vocab_size) final logits
    residual_stream: Dict[int, torch.Tensor]  # dict[layer_idx] -> (seq_len, hidden_size)
    attention_patterns: Dict[Tuple[int, int], torch.Tensor]  # dict[(layer, head)] -> (seq_len, seq_len)
    mlp_output: Dict[int, torch.Tensor]  # dict[layer_idx] -> (seq_len, hidden_size)
    metadata: Dict  # Additional info (intervention, seed, etc.)


class InstrumentationBackend:
    """
    Captures model traces by attaching forward hooks to model layers.
    
    Supports deterministic capture with seed control and flexible
    hook management for both GPT-2 and modern transformer architectures.
    """
    
    def __init__(self, model: nn.Module, tokenizer):
        """Initialize instrumentation backend."""
        self.model = model
        self.tokenizer = tokenizer
        self.hooks = []  # Track registered hooks for cleanup
        self.trace_data = {}  # Storage for captured activations
    
    def capture_trace(self, prompt: str, max_tokens: int = 20) -> Trace:
        """
        Capture a complete trace of model internals for given prompt.
        
        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            
        Returns:
            Trace object with all captured activations
        """
        raise NotImplementedError("Phase 1 implementation pending")
    
    def reset_hooks(self) -> None:
        """Clean up all registered forward hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.trace_data = {}
