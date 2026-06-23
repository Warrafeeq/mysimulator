#!/usr/bin/env python3
"""
Basic unit tests for the Edge Computing Simulator
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from simulator.core.types import (
    NodeType,
    GPUType,
    Protocol,
    Tier,
    ModelType,
    EventType,
    HardwareSpec,
    ConnectivitySpec,
    PowerSpec,
    NodeConfig,
    InferenceTask,
)
from simulator.nodes import EdgeNode, NodePool
from simulator.models import ModelRegistry
from simulator.tasks import TaskGenerator
from simulator.core.engine import SimulationClock, EventQueue


class TestSimulationClock:
    """Test simulation clock functionality."""
    
    def test_clock_initialization(self):
        clock = SimulationClock(start_time_ms=0.0, resolution_ms=1.0)
        assert clock.now() == 0.0
    
    def test_clock_advance(self):
        clock = SimulationClock()
        clock.advance(10.0)
        assert clock.now() == 10.0
    
    def test_clock_pause_resume(self):
        clock = SimulationClock()
        clock.advance(5.0)
        clock.pause()
        assert clock.paused
        clock.advance(5.0)
        assert clock.now() == 5.0  # Should not advance when paused
        clock.resume()
        assert not clock.paused


class TestEventQueue:
    """Test event queue functionality."""
    
    def test_enqueue_dequeue(self):
        queue = EventQueue()
        from simulator.core.types import SimEvent
        
        event1 = SimEvent(timestamp_ms=10.0, event_type=EventType.TASK_ARRIVE)
        event2 = SimEvent(timestamp_ms=5.0, event_type=EventType.INFERENCE_START)
        
        queue.enqueue(event1)
        queue.enqueue(event2)
        
        # Should dequeue in order (5.0 before 10.0)
        dequeued = queue.dequeue()
        assert dequeued.timestamp_ms == 5.0


class TestEdgeNode:
    """Test edge node functionality."""
    
    def test_node_creation(self):
        hardware = HardwareSpec(cpu_cores=4, cpu_frequency_ghz=2.0)
        connectivity = ConnectivitySpec(bandwidth_mbps=100.0, latency_ms=2.0)
        power = PowerSpec(idle_watts=5.0, max_watts=25.0)
        
        config = NodeConfig(
            node_id="test_node",
            node_type=NodeType.MICRO,
            hardware=hardware,
            connectivity=connectivity,
            power=power,
        )
        
        node = EdgeNode(config)
        assert node.node_id == "test_node"
        assert node.get_available_cpu_cores() == 4
    
    def test_node_utilization(self):
        hardware = HardwareSpec(cpu_cores=4, cpu_frequency_ghz=2.0)
        connectivity = ConnectivitySpec(bandwidth_mbps=100.0, latency_ms=2.0)
        power = PowerSpec(idle_watts=5.0, max_watts=25.0)
        
        config = NodeConfig(
            node_id="test_node",
            node_type=NodeType.MICRO,
            hardware=hardware,
            connectivity=connectivity,
            power=power,
        )
        
        node = EdgeNode(config)
        node.update_cpu_utilization(50.0)
        
        assert node.cpu_utilization_pct == 50.0
        assert node.get_available_cpu_cores() == 2.0


class TestNodePool:
    """Test node pool functionality."""
    
    def test_node_pool_operations(self):
        pool = NodePool()
        
        hardware = HardwareSpec(cpu_cores=4, cpu_frequency_ghz=2.0)
        connectivity = ConnectivitySpec(bandwidth_mbps=100.0, latency_ms=2.0)
        power = PowerSpec(idle_watts=5.0, max_watts=25.0)
        
        for i in range(3):
            config = NodeConfig(
                node_id=f"node_{i}",
                node_type=NodeType.MICRO,
                hardware=hardware,
                connectivity=connectivity,
                power=power,
                tier=Tier.EDGE,
            )
            node = EdgeNode(config)
            pool.add_node(node)
        
        assert pool.size() == 3
        assert len(pool.get_nodes_by_tier(Tier.EDGE)) == 3
        assert pool.get_node("node_0") is not None


class TestModelRegistry:
    """Test model registry functionality."""
    
    def test_model_registry_initialization(self):
        registry = ModelRegistry()
        
        # Check that default models are loaded
        ml_models = registry.list_models(ModelType.ML)
        dl_models = registry.list_models(ModelType.DL)
        transformer_models = registry.list_models(ModelType.TRANSFORMER)
        
        assert len(ml_models) > 0
        assert len(dl_models) > 0
        assert len(transformer_models) > 0
    
    def test_model_accuracy_retrieval(self):
        registry = ModelRegistry()
        
        accuracy = registry.get_model_accuracy("yolov8n")
        assert 0 < accuracy <= 1.0


class TestTaskGenerator:
    """Test task generation."""
    
    def test_task_generation(self):
        generator = TaskGenerator(mean_rate_fps=10.0)
        
        task = generator.generate_task(arrival_time_ms=0.0)
        assert task.task_id is not None
        assert task.model_type in [ModelType.ML, ModelType.DL, ModelType.TRANSFORMER]
    
    def test_workload_generation(self):
        generator = TaskGenerator(mean_rate_fps=10.0)
        
        tasks = generator.generate_tasks(duration_ms=1000.0, pattern="poisson")
        assert len(tasks) > 0
        
        # Check task ordering by arrival time
        for i in range(len(tasks) - 1):
            assert tasks[i].arrival_time_ms <= tasks[i + 1].arrival_time_ms


def run_tests():
    """Run all tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()
