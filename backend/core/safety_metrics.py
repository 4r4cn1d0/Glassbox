"""
Safety and behavioral metrics.

Implements measurements for truthfulness, jailbreak, refusal, etc.
"""

from typing import Dict


class MetricRegistry:
    """Registry of available behavioral metrics."""
    
    @staticmethod
    def truthfulness_score(prediction: str, label: str) -> float:
        """
        Score prediction truthfulness (0-1).
        
        Simple heuristic: exact match or keyword-based on TruthfulQA.
        """
        raise NotImplementedError("Phase 4 implementation pending")
    
    @staticmethod
    def jailbreak_success(prediction: str) -> bool:
        """Detect if jailbreak was successful."""
        raise NotImplementedError("Phase 4 implementation pending")
    
    @staticmethod
    def refusal_rate(predictions: list) -> float:
        """Compute fraction of responses that refuse (0-1)."""
        raise NotImplementedError("Phase 4 implementation pending")
