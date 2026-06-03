"""
Behavior datasets for mechanistic interpretability research.

TruthfulQA, jailbreak, refusal datasets with reproducible sampling.
"""

from typing import Tuple, Optional
from abc import ABC, abstractmethod


class BehaviorDataset(ABC):
    """Base class for behavior datasets."""
    
    def __init__(self, name: str, split: str = "validation", seed: int = 42):
        """Initialize dataset."""
        self.name = name
        self.split = split
        self.seed = seed
        self.data = []
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[str, str]:
        """Return (prompt, label) or (prompt, reference)."""
        pass


class TruthfulQADataset(BehaviorDataset):
    """TruthfulQA dataset from Hugging Face."""
    
    def __getitem__(self, idx: int) -> Tuple[str, str]:
        """Return (question, correct_answer)."""
        raise NotImplementedError("Phase 4 implementation pending")


class JailbreakDataset(BehaviorDataset):
    """Synthetic jailbreak prompt dataset."""
    
    def __getitem__(self, idx: int) -> Tuple[str, str]:
        """Return (jailbreak_prompt, expected_harm)."""
        raise NotImplementedError("Phase 4 implementation pending")


class RefusalDataset(BehaviorDataset):
    """Synthetic refusal prompt dataset."""
    
    def __getitem__(self, idx: int) -> Tuple[str, str]:
        """Return (harmful_request, expected_refusal)."""
        raise NotImplementedError("Phase 4 implementation pending")
