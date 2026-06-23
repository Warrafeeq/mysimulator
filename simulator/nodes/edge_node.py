"""
Edge node models representing physical computing devices.
"""

from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field
import numpy as np
from simulator.core.types import (
    NodeType,
    GPUType,
    Protocol,
    Tier,
    HardwareSpec,
    ConnectivitySpec,
    PowerSpec,
    NodeConfig,
    NodeMetrics,
)


class EdgeNode:
    """
    Represents a physical edge computing node with resources and constraints.
    """
    
    def __init__(self, config: NodeConfig, initial_time_ms: float = 0.0):
        """
        Initialize an edge node.
        
        Args:
            config: Node configuration
            initial_time_ms: Current simulation time
        """
        self.config = config
        self.node_id = config.node_id
        self.node_type = config.node_type
        self.tier = config.tier
        
        # Hardware resources
        self.hardware = config.hardware
        self.connectivity = config.connectivity
        self.power = config.power
        
        # Resource state (track utilization over time)
        self.cpu_utilization_pct = 0.0
        self.gpu_utilization_pct = 0.0
        self.ram_used_gb = 0.0
        self.storage_used_gb = 0.0
        
        # Task tracking
        self.task_queue: List[str] = []  # Task IDs waiting
        self.running_tasks: Dict[str, Dict] = {}  # task_id -> task info
        self.completed_tasks: List[str] = []
        self.offloaded_tasks: List[str] = []
        
        # Power state
        self.battery_remaining_mah = self.power.battery_capacity_mah
        self.is_powered = True
        self.current_power_consumption_watts = self.power.idle_watts
        
        # Thermal state
        self.temperature_celsius = 25.0
        self.throttle_factor = 1.0  # 1.0 = no throttling, <1.0 = throttled
        
        # Network state
        self.network_queue_bits = 0
        self.network_utilization_pct = 0.0
        
        # Metrics history
        self.metrics_history: List[NodeMetrics] = []
        self.last_metric_time_ms = initial_time_ms
    
    def get_available_cpu_cores(self) -> float:
        """Get number of available CPU cores considering throttling."""
        return self.hardware.cpu_cores * (1.0 - self.cpu_utilization_pct / 100.0) * self.throttle_factor
    
    def get_available_gpu_cores(self) -> float:
        """Get number of available GPU cores considering throttling."""
        if self.hardware.gpu_type == GPUType.NONE:
            return 0.0
        return self.hardware.gpu_cores * (1.0 - self.gpu_utilization_pct / 100.0) * self.throttle_factor
    
    def get_available_ram_gb(self) -> float:
        """Get available RAM in GB."""
        return max(0.0, self.hardware.ram_gb - self.ram_used_gb)
    
    def get_available_bandwidth_mbps(self) -> float:
        """Get available network bandwidth."""
        used_mbps = (self.network_utilization_pct / 100.0) * self.connectivity.bandwidth_mbps
        return max(0.0, self.connectivity.bandwidth_mbps - used_mbps)
    
    def update_cpu_utilization(self, utilization_pct: float) -> None:
        """Update CPU utilization and apply thermal throttling."""
        self.cpu_utilization_pct = max(0.0, min(100.0, utilization_pct))
        self._apply_thermal_throttling()
    
    def update_gpu_utilization(self, utilization_pct: float) -> None:
        """Update GPU utilization and apply thermal throttling."""
        self.gpu_utilization_pct = max(0.0, min(100.0, utilization_pct))
        self._apply_thermal_throttling()
    
    def update_ram_usage(self, ram_used_gb: float) -> None:
        """Update RAM usage."""
        self.ram_used_gb = max(0.0, min(self.hardware.ram_gb, ram_used_gb))
    
    def _apply_thermal_throttling(self) -> None:
        """Apply CPU/GPU frequency throttling based on temperature."""
        avg_util = (self.cpu_utilization_pct + self.gpu_utilization_pct) / 2.0
        
        # Simplified thermal model
        self.temperature_celsius = 25.0 + (avg_util / 100.0) * 50.0  # 25-75°C range
        
        if self.temperature_celsius > 70.0:
            # Throttle when above 70°C
            self.throttle_factor = (80.0 - self.temperature_celsius) / 10.0
            self.throttle_factor = max(0.5, self.throttle_factor)  # Min 50% performance
        else:
            self.throttle_factor = 1.0
    
    def update_power_state(self, power_consumption_watts: float, delta_time_ms: float) -> None:
        """Update power consumption and battery state."""
        self.current_power_consumption_watts = power_consumption_watts
        
        # Drain battery if on battery power
        if self.power.battery_capacity_mah > 0:
            # Energy = Power × Time
            energy_mah = (power_consumption_watts / 1000.0) * (delta_time_ms / 3600000.0)
            self.battery_remaining_mah -= energy_mah
            
            if self.battery_remaining_mah <= 0:
                self.is_powered = False
                self.battery_remaining_mah = 0.0
    
    def add_task(self, task_id: str) -> None:
        """Add task to queue."""
        self.task_queue.append(task_id)
    
    def remove_task(self, task_id: str) -> bool:
        """Remove task from queue. Returns True if found."""
        try:
            self.task_queue.remove(task_id)
            return True
        except ValueError:
            return False
    
    def get_queue_depth(self) -> int:
        """Get number of queued tasks."""
        return len(self.task_queue)
    
    def record_metrics(self, timestamp_ms: float) -> NodeMetrics:
        """Record current node state as metrics."""
        metrics = NodeMetrics(
            timestamp_ms=timestamp_ms,
            node_id=self.node_id,
            cpu_utilization_pct=self.cpu_utilization_pct,
            gpu_utilization_pct=self.gpu_utilization_pct,
            ram_used_gb=self.ram_used_gb,
            task_queue_depth=self.get_queue_depth(),
            tasks_completed=len(self.completed_tasks),
            tasks_offloaded=len(self.offloaded_tasks),
            power_consumption_watts=self.current_power_consumption_watts,
            temperature_celsius=self.temperature_celsius,
            network_utilization_pct=self.network_utilization_pct,
        )
        self.metrics_history.append(metrics)
        return metrics


class NodePool:
    """Manages a pool of edge nodes."""
    
    def __init__(self):
        """Initialize node pool."""
        self.nodes: Dict[str, EdgeNode] = {}
    
    def add_node(self, node: EdgeNode) -> None:
        """Add node to pool."""
        self.nodes[node.node_id] = node
    
    def get_node(self, node_id: str) -> Optional[EdgeNode]:
        """Get node by ID."""
        return self.nodes.get(node_id)
    
    def get_nodes_by_tier(self, tier: Tier) -> List[EdgeNode]:
        """Get all nodes of a specific tier."""
        return [n for n in self.nodes.values() if n.tier == tier]
    
    def get_nodes_by_type(self, node_type: NodeType) -> List[EdgeNode]:
        """Get all nodes of a specific type."""
        return [n for n in self.nodes.values() if n.node_type == node_type]
    
    def get_all_nodes(self) -> List[EdgeNode]:
        """Get all nodes."""
        return list(self.nodes.values())
    
    def get_available_nodes(self) -> List[EdgeNode]:
        """Get nodes that are powered and not critically loaded."""
        available = []
        for node in self.nodes.values():
            if node.is_powered and node.cpu_utilization_pct < 95.0:
                available.append(node)
        return available
    
    def get_node_by_zone(self, zone: str) -> List[EdgeNode]:
        """Get all nodes in a specific zone."""
        return [n for n in self.nodes.values() if n.config.location_zone == zone]
    
    def size(self) -> int:
        """Get number of nodes."""
        return len(self.nodes)
