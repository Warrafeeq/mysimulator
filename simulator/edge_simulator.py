"""
Comprehensive Edge Computing Simulator that integrates all modules.
"""

from typing import Dict, Optional, List, Any
import numpy as np
import json
from pathlib import Path

from simulator.core import SimulationConfig, EdgeSimulator
from simulator.core.types import (
    EventType,
    NodeConfig,
    HardwareSpec,
    ConnectivitySpec,
    PowerSpec,
    SimEvent,
    TaskMetrics,
    NodeMetrics,
    OffloadDecision,
)
from simulator.nodes import EdgeNode, NodePool
from simulator.nodes.network import NetworkTopology, NetworkLink
from simulator.tasks import InferenceTask, TaskGenerator
from simulator.models import ModelRegistry
from simulator.metrics import MetricsCollector
from simulator.scheduling import (
    FIFOScheduler,
    EDFScheduler,
    PriorityQueueScheduler,
    HEFTScheduler,
    DVFSAwareScheduler,
    AdaptiveOffloadScheduler,
)


class EdgeComputingSimulator(EdgeSimulator):
    """
    Full-featured Edge Computing Simulator integrating all components.
    """
    
    def __init__(self, config: SimulationConfig, random_seed: int = 42):
        """Initialize the comprehensive simulator."""
        super().__init__(config, random_seed)
        
        # Initialize all components
        self._initialize_components()
        
        # Register event handlers
        self._register_event_handlers()
    
    def _initialize_components(self) -> None:
        """Initialize all simulator components."""
        
        # Create node pool
        self.node_pool = NodePool()
        self._create_nodes_from_config()
        
        # Create network topology
        self.topology = NetworkTopology(self.node_pool, self.rng)
        self._create_topology_from_config()
        
        # Create model registry
        self.model_registry = ModelRegistry()
        
        # Create scheduler
        self.scheduler = self._create_scheduler(self.config.scheduler.algorithm)
        
        # Create task generator
        self.task_generator = TaskGenerator(
            mean_rate_fps=self.config.workload.mean_rate_fps,
            model_distribution={
                "ML": self.config.workload.task_distribution.get("ML", 0.1),
                "DL": self.config.workload.task_distribution.get("DL", 0.7),
                "Transformer": self.config.workload.task_distribution.get("Transformer", 0.2),
            },
            rng=self.rng,
        )
        
        # Create metrics collector
        self.metrics_collector = MetricsCollector()
        
        # Initialize task tracking
        self.tasks: Dict[str, InferenceTask] = {}
        self.task_node_map: Dict[str, str] = {}  # task_id -> node_id
    
    def _create_nodes_from_config(self) -> None:
        """Create nodes from configuration."""
        for node_config in self.config.topology.nodes:
            hardware = HardwareSpec(
                cpu_cores=node_config.hardware.cpu_cores,
                cpu_frequency_ghz=node_config.hardware.cpu_frequency_ghz,
                gpu_cores=node_config.hardware.gpu_cores,
                gpu_type=node_config.hardware.gpu_type,
                ram_gb=node_config.hardware.ram_gb,
                storage_gb=node_config.hardware.storage_gb,
            )
            
            connectivity = ConnectivitySpec(
                bandwidth_mbps=node_config.connectivity.bandwidth_mbps,
                latency_ms=node_config.connectivity.latency_ms,
                protocol=node_config.connectivity.protocol,
                packet_loss_rate=node_config.connectivity.packet_loss_rate,
                jitter_ms=node_config.connectivity.jitter_ms,
            )
            
            power = PowerSpec(
                idle_watts=node_config.power.idle_watts,
                max_watts=node_config.power.max_watts,
                battery_capacity_mah=node_config.power.battery_capacity_mah,
            )
            
            config = NodeConfig(
                node_id=node_config.node_id,
                node_type=node_config.node_type,
                hardware=hardware,
                connectivity=connectivity,
                power=power,
                location_zone=node_config.location_zone,
                tier=node_config.tier,
            )
            
            node = EdgeNode(config, initial_time_ms=0.0)
            self.node_pool.add_node(node)
    
    def _create_topology_from_config(self) -> None:
        """Create network topology from configuration."""
        for link_config in self.config.topology.links:
            link = NetworkLink(
                from_node_id=link_config.from_node,
                to_node_id=link_config.to_node,
                latency_ms=link_config.latency_ms,
                bandwidth_mbps=link_config.bandwidth_mbps,
                protocol=link_config.protocol,
            )
            self.topology.add_link(link)
    
    def _create_scheduler(self, algorithm: str):
        """Create scheduler instance based on algorithm name."""
        schedulers = {
            "fifo": FIFOScheduler,
            "edf": EDFScheduler,
            "priority_queue": PriorityQueueScheduler,
            "heft": HEFTScheduler,
            "dvfs": DVFSAwareScheduler,
            "adaptive": AdaptiveOffloadScheduler,
        }
        
        scheduler_class = schedulers.get(algorithm, FIFOScheduler)
        return scheduler_class(self.node_pool, self.topology, self.rng)
    
    def _register_event_handlers(self) -> None:
        """Register event handlers for all event types."""
        self.register_event_handler(EventType.TASK_ARRIVE, self._handle_task_arrive)
        self.register_event_handler(EventType.TASK_SCHEDULE, self._handle_task_schedule)
        self.register_event_handler(EventType.INFERENCE_START, self._handle_inference_start)
        self.register_event_handler(EventType.INFERENCE_END, self._handle_inference_end)
    
    def _handle_task_arrive(self, event: SimEvent) -> None:
        """Handle task arrival event."""
        task = event.payload["task"]
        task.arrival_time_ms = self.clock.now()
        
        self.tasks[task.task_id] = task
        self.scheduler.enqueue_task(task)
        
        # Schedule task scheduling decision
        self.schedule_event(
            delay_ms=1.0,  # Process immediately
            event_type=EventType.TASK_SCHEDULE,
            task_id=task.task_id,
        )
    
    def _handle_task_schedule(self, event: SimEvent) -> None:
        """Handle task scheduling decision."""
        task_id = event.task_id
        
        if task_id not in self.tasks:
            return
        
        task = self.tasks[task_id]
        
        # Make scheduling decision
        try:
            target_node, offload_decision = self.scheduler.schedule(task, self.clock.now())
        except RuntimeError:
            print(f"Scheduling failed for task {task_id}")
            return
        
        self.task_node_map[task_id] = target_node.node_id
        target_node.add_task(task_id)
        
        # Determine when inference can start
        if offload_decision == OffloadDecision.LOCAL:
            inference_delay_ms = 1.0  # Immediate on local node
        else:
            # Model offloading transfer time
            inference_delay_ms = self.topology.calculate_transfer_time_ms(
                target_node.node_id,  # Assuming we're on a source node
                target_node.node_id,  # Simplified
                task.data_size_kb,
            )
        
        # Schedule inference start
        self.schedule_event(
            delay_ms=inference_delay_ms,
            event_type=EventType.INFERENCE_START,
            node_id=target_node.node_id,
            task_id=task_id,
        )
    
    def _handle_inference_start(self, event: SimEvent) -> None:
        """Handle inference start event."""
        task_id = event.task_id
        node_id = event.node_id
        
        if task_id not in self.tasks:
            return
        
        task = self.tasks[task_id]
        node = self.node_pool.get_node(node_id)
        
        if not node:
            return
        
        # Get inference latency from model registry
        inference_latency_ms = self.model_registry.get_inference_latency(
            task.model_name,
            node.node_type.value,
        )
        
        # Update node utilization
        node.update_cpu_utilization(node.cpu_utilization_pct + 25.0)
        if node.hardware.gpu_cores > 0:
            node.update_gpu_utilization(node.gpu_utilization_pct + 50.0)
        
        # Schedule inference end
        self.schedule_event(
            delay_ms=inference_latency_ms,
            event_type=EventType.INFERENCE_END,
            node_id=node_id,
            task_id=task_id,
            payload={"inference_latency_ms": inference_latency_ms},
        )
    
    def _handle_inference_end(self, event: SimEvent) -> None:
        """Handle inference completion event."""
        task_id = event.task_id
        node_id = event.node_id
        
        if task_id not in self.tasks:
            return
        
        task = self.tasks[task_id]
        node = self.node_pool.get_node(node_id)
        
        if not node:
            return
        
        # Record task metrics
        inference_latency_ms = event.payload.get("inference_latency_ms", 50.0)
        
        # Get model accuracy
        accuracy = self.model_registry.get_model_accuracy(task.model_name)
        
        # Create task metrics
        metrics = TaskMetrics(
            task_id=task_id,
            arrival_time_ms=task.arrival_time_ms,
            inference_ms=inference_latency_ms,
            total_e2e_latency_ms=self.clock.now() - task.arrival_time_ms,
            inference_accuracy_map=accuracy,
            node_executed_on=node_id,
            model_variant_used=task.model_name,
            deadline_met=self.clock.now() - task.arrival_time_ms <= task.deadline_ms,
            energy_consumed_mj=inference_latency_ms * (node.power.idle_watts + node.power.max_watts) / 2.0,
        )
        
        self.metrics_collector.record_task_metrics(metrics)
        
        # Clean up
        node.remove_task(task_id)
        node.completed_tasks.append(task_id)
        node.update_cpu_utilization(max(0, node.cpu_utilization_pct - 25.0))
        if node.hardware.gpu_cores > 0:
            node.update_gpu_utilization(max(0, node.gpu_utilization_pct - 50.0))
    
    def inject_workload(self, num_tasks: int = 100) -> None:
        """Inject synthetic workload."""
        tasks = self.task_generator.generate_tasks(
            duration_ms=self.config.duration_ms,
            pattern=self.config.workload.arrival_pattern,
        )
        
        # Schedule task arrivals
        for task in tasks[:num_tasks]:
            self.schedule_event(
                delay_ms=task.arrival_time_ms,
                event_type=EventType.TASK_ARRIVE,
                task_id=task.task_id,
                payload={"task": task},
            )
    
    def run_simulation(self) -> Dict[str, Any]:
        """Run complete simulation."""
        print(f"Starting simulation for {self.config.duration_ms} ms...")
        
        # Inject workload
        self.inject_workload(num_tasks=100)
        
        # Run simulation
        report = self.run(duration_ms=self.config.duration_ms)
        
        # Collect final metrics
        system_metrics = self.metrics_collector.compute_system_metrics(
            duration_ms=self.config.duration_ms,
            num_nodes=self.node_pool.size(),
        )
        
        report["system_metrics"] = system_metrics.__dict__
        report["task_count"] = len(self.tasks)
        report["completed_tasks"] = sum(1 for m in self.metrics_collector.task_metrics.values() if m.total_e2e_latency_ms > 0)
        
        return report
    
    def export_results(self, output_dir: str = "./results/") -> None:
        """Export simulation results."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export task metrics
        task_metrics_file = output_path / "task_metrics.json"
        with open(task_metrics_file, 'w') as f:
            json.dump(self.metrics_collector.export_task_metrics_to_dict(), f, indent=2)
        
        # Export node metrics
        node_metrics_file = output_path / "node_metrics.json"
        with open(node_metrics_file, 'w') as f:
            json.dump(self.metrics_collector.export_node_metrics_to_dict(), f, indent=2)
        
        print(f"Results exported to {output_dir}")


if __name__ == "__main__":
    # Example usage
    print("Edge Computing Simulator initialized successfully!")
