"""
Scheduling algorithms for task offloading and execution.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Tuple, TYPE_CHECKING
from queue import PriorityQueue
import heapq
import numpy as np

from simulator.core.types import OffloadDecision, Tier
from simulator.tasks import InferenceTask

if TYPE_CHECKING:
    from simulator.nodes import EdgeNode, NodePool
    from simulator.nodes.network import NetworkTopology


class BaseScheduler(ABC):
    """Abstract base class for scheduling algorithms."""
    
    def __init__(
        self,
        node_pool,
        topology,
        rng: np.random.RandomState,
    ):
        """
        Initialize scheduler.
        
        Args:
            node_pool: Pool of available nodes
            topology: Network topology
            rng: Random number generator
        """
        self.node_pool = node_pool
        self.topology = topology
        self.rng = rng
        self.decision_count = 0
        self.task_queue: List[InferenceTask] = []
    
    @abstractmethod
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        Make scheduling decision for a task.
        
        Args:
            task: Task to schedule
            current_time_ms: Current simulation time
        
        Returns:
            Tuple of (target_node, offload_decision)
        """
        pass
    
    def enqueue_task(self, task: InferenceTask) -> None:
        """Add task to scheduler queue."""
        self.task_queue.append(task)
    
    def dequeue_task(self) -> Optional[InferenceTask]:
        """Remove and return next task."""
        if self.task_queue:
            return self.task_queue.pop(0)
        return None
    
    def queue_size(self) -> int:
        """Get number of queued tasks."""
        return len(self.task_queue)


class FIFOScheduler(BaseScheduler):
    """First-In-First-Out scheduler (baseline)."""
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        FIFO scheduling: assign to first available node.
        """
        self.decision_count += 1
        
        # Try to find a local node with available resources
        available_nodes = self.node_pool.get_available_nodes()
        
        if available_nodes:
            # Select node with least utilization
            best_node = min(
                available_nodes,
                key=lambda n: n.cpu_utilization_pct + n.gpu_utilization_pct
            )
            return best_node, OffloadDecision.LOCAL
        
        # Fallback to cloud if no local nodes available
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            return cloud_nodes[0], OffloadDecision.CLOUD_OFFLOAD
        
        # Fallback to any node
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")


class EDFScheduler(BaseScheduler):
    """Earliest Deadline First scheduler."""
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        EDF scheduling: prioritize tasks with earlier deadlines.
        """
        self.decision_count += 1
        
        # Sort queue by deadline
        sorted_queue = sorted(self.task_queue, key=lambda t: t.deadline_ms)
        
        # Assign to node capable of meeting deadline
        available_nodes = self.node_pool.get_available_nodes()
        
        best_node = None
        best_slack = float('inf')
        
        for node in available_nodes:
            # Estimate execution time on this node
            # (simplified - would need model profiler in real implementation)
            estimated_exec_ms = 50.0 / (1.0 + node.cpu_utilization_pct / 100.0)
            slack = task.deadline_ms - estimated_exec_ms
            
            if slack < best_slack:
                best_slack = slack
                best_node = node
        
        if best_node:
            return best_node, OffloadDecision.LOCAL
        
        # Offload to cloud
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            return cloud_nodes[0], OffloadDecision.CLOUD_OFFLOAD
        
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")


class PriorityQueueScheduler(BaseScheduler):
    """Priority-weighted scheduling."""
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        Priority Queue scheduling: prioritize high-priority tasks.
        """
        self.decision_count += 1
        
        # Sort by priority (higher first) then deadline
        sorted_queue = sorted(
            self.task_queue,
            key=lambda t: (-t.priority, t.deadline_ms)
        )
        
        available_nodes = self.node_pool.get_available_nodes()
        
        if available_nodes:
            # For high-priority tasks, use best node
            if task.priority >= 4:
                best_node = min(
                    available_nodes,
                    key=lambda n: n.cpu_utilization_pct
                )
            else:
                # For lower-priority, use any available
                best_node = available_nodes[0]
            
            return best_node, OffloadDecision.LOCAL
        
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            return cloud_nodes[0], OffloadDecision.CLOUD_OFFLOAD
        
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")


class HEFTScheduler(BaseScheduler):
    """
    Heterogeneous Earliest Finish Time scheduler.
    Estimates finish time on each node and selects the one with earliest finish.
    """
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        HEFT scheduling: select node with earliest estimated finish time.
        """
        self.decision_count += 1
        
        best_node = None
        best_finish_time = float('inf')
        
        available_nodes = self.node_pool.get_available_nodes()
        
        for node in available_nodes:
            # Estimate when task would finish on this node
            # Include queue wait time
            queue_time = node.get_queue_depth() * 50.0 / (node.hardware.cpu_cores + 1)
            
            # Execution time depends on node capability
            cpu_factor = node.hardware.cpu_cores / 4.0  # Normalize to 4-core baseline
            gpu_factor = 1.0 + (node.hardware.gpu_cores / 128.0)  # Bonus for GPU
            
            base_exec_time = 50.0
            exec_time = base_exec_time / (cpu_factor * gpu_factor)
            
            finish_time = current_time_ms + queue_time + exec_time
            
            if finish_time < best_finish_time:
                best_finish_time = finish_time
                best_node = node
        
        if best_node:
            return best_node, OffloadDecision.LOCAL
        
        # Try fog nodes
        fog_nodes = self.node_pool.get_nodes_by_tier(Tier.FOG)
        if fog_nodes:
            return fog_nodes[0], OffloadDecision.FOG_OFFLOAD
        
        # Fallback to cloud
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            return cloud_nodes[0], OffloadDecision.CLOUD_OFFLOAD
        
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")


class DVFSAwareScheduler(BaseScheduler):
    """
    Dynamic Voltage and Frequency Scaling (DVFS) aware scheduler.
    Considers energy efficiency in scheduling decisions.
    """
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        DVFS-aware scheduling: balance deadline and energy.
        """
        self.decision_count += 1
        
        best_node = None
        best_score = float('inf')
        
        available_nodes = self.node_pool.get_available_nodes()
        
        for node in available_nodes:
            # Score: weighted combination of energy and latency
            energy_available_ratio = node.battery_remaining_mah / max(node.power.battery_capacity_mah, 1.0)
            utilization_ratio = (node.cpu_utilization_pct + node.gpu_utilization_pct) / 200.0
            
            # Higher score = worse (more constrained)
            energy_score = max(0, 1.0 - energy_available_ratio)
            latency_score = utilization_ratio
            
            combined_score = 0.7 * energy_score + 0.3 * latency_score
            
            if combined_score < best_score:
                best_score = combined_score
                best_node = node
        
        if best_node:
            return best_node, OffloadDecision.LOCAL
        
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            return cloud_nodes[0], OffloadDecision.CLOUD_OFFLOAD
        
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")


class AdaptiveOffloadScheduler(BaseScheduler):
    """
    Adaptive offloading scheduler that decides between local and cloud execution
    based on network state and deadline requirements.
    """
    
    def schedule(self, task: InferenceTask, current_time_ms: float) -> Tuple:
        """
        Adaptive scheduling: choose local or cloud based on constraints.
        """
        self.decision_count += 1
        
        if not task.offload_allowed:
            # Must execute locally
            available_nodes = self.node_pool.get_available_nodes()
            if available_nodes:
                best_node = min(available_nodes, key=lambda n: n.cpu_utilization_pct)
                return best_node, OffloadDecision.LOCAL
        
        # Evaluate local execution
        available_edge_nodes = self.node_pool.get_nodes_by_tier(Tier.EDGE)
        available_edge_nodes = [n for n in available_edge_nodes if n.is_powered]
        
        local_feasible = False
        best_local_node = None
        local_exec_time = float('inf')
        
        if available_edge_nodes:
            # Check if any edge node can meet deadline
            for node in available_edge_nodes:
                # Simplified execution time estimate
                exec_time = 50.0 / (1.0 + node.get_available_cpu_cores() / 4.0)
                if exec_time <= task.deadline_ms:
                    local_feasible = True
                    if exec_time < local_exec_time:
                        local_exec_time = exec_time
                        best_local_node = node
        
        if local_feasible and best_local_node:
            return best_local_node, OffloadDecision.LOCAL
        
        # Evaluate cloud offload
        cloud_nodes = self.node_pool.get_nodes_by_tier(Tier.CLOUD)
        if cloud_nodes:
            cloud_node = cloud_nodes[0]
            # Cloud typically has low execution latency but high network latency
            if task.offload_allowed:
                return cloud_node, OffloadDecision.CLOUD_OFFLOAD
        
        # Fallback to local
        if available_edge_nodes:
            return available_edge_nodes[0], OffloadDecision.LOCAL
        
        all_nodes = self.node_pool.get_all_nodes()
        if all_nodes:
            return all_nodes[0], OffloadDecision.LOCAL
        
        raise RuntimeError("No nodes available for scheduling")
