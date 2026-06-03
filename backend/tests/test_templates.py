"""Test templates for mechanistic interpretability tests."""

import pytest


class TestInstrumentation:
    """Tests for instrumentation backend."""
    
    def test_trace_capture(self):
        """Test capturing a trace."""
        pytest.skip("Phase 1 implementation pending")
    
    def test_hook_cleanup(self):
        """Test hook cleanup."""
        pytest.skip("Phase 1 implementation pending")


class TestIntervention:
    """Tests for intervention engine."""
    
    def test_head_ablation(self):
        """Test attention head ablation."""
        pytest.skip("Phase 2 implementation pending")
    
    def test_neuron_ablation(self):
        """Test neuron ablation."""
        pytest.skip("Phase 2 implementation pending")
    
    def test_restoration(self):
        """Test model state restoration."""
        pytest.skip("Phase 2 implementation pending")


class TestCausalTracing:
    """Tests for causal tracing (activation patching)."""
    
    def test_recovery_score(self):
        """Test recovery score computation."""
        pytest.skip("Phase 3 implementation pending")
    
    def test_layer_patching(self):
        """Test layer-wise patching."""
        pytest.skip("Phase 3 implementation pending")


class TestExperimentRunner:
    """Tests for experiment runner."""
    
    def test_baseline_run(self):
        """Test baseline experiment run."""
        pytest.skip("Phase 4 implementation pending")
    
    def test_intervention_run(self):
        """Test intervention run."""
        pytest.skip("Phase 4 implementation pending")
    
    def test_statistics(self):
        """Test statistical computations."""
        pytest.skip("Phase 4 implementation pending")
