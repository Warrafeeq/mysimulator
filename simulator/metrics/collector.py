"""
Metrics collection and aggregation engine.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, field
import numpy as np
from simulator.core.types import TaskMetrics, NodeMetrics, SystemMetrics
from scipy import stats


class MetricsCollector:
    """Collects and aggregates simulation metrics."""
    
    def __init__(self):
        """Initialize metrics collector."""
        self.task_metrics: Dict[str, TaskMetrics] = {}
        self.node_metrics_history: Dict[str, List[NodeMetrics]] = {}
        self.system_events: List[Dict] = []
        self.current_time_ms = 0.0
    
    def record_task_metrics(self, metrics: TaskMetrics) -> None:
        """Record metrics for a completed task."""
        self.task_metrics[metrics.task_id] = metrics
    
    def record_node_metrics(self, metrics: NodeMetrics) -> None:
        """Record metrics for a node at a point in time."""
        node_id = metrics.node_id
        if node_id not in self.node_metrics_history:
            self.node_metrics_history[node_id] = []
        self.node_metrics_history[node_id].append(metrics)
    
    def log_event(self, event_type: str, **kwargs) -> None:
        """Log a significant event."""
        self.system_events.append({
            "timestamp_ms": self.current_time_ms,
            "event_type": event_type,
            **kwargs,
        })
    
    def get_task_statistics(self) -> Dict[str, float]:
        """Compute task-level statistics."""
        if not self.task_metrics:
            return {}
        
        latencies = [m.total_e2e_latency_ms for m in self.task_metrics.values()]
        deadlines_met = [m.deadline_met for m in self.task_metrics.values()]
        accuracies = [m.inference_accuracy_map for m in self.task_metrics.values() if m.inference_accuracy_map > 0]
        energies = [m.energy_consumed_mj for m in self.task_metrics.values()]
        
        sla_violations = sum(1 for m in self.task_metrics.values() if m.sla_violated)
        
        return {
            "total_tasks": len(self.task_metrics),
            "completed_tasks": sum(1 for m in self.task_metrics.values() if m.total_e2e_latency_ms > 0),
            "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
            "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
            "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "p99_latency_ms": float(np.percentile(latencies, 99)) if latencies else 0.0,
            "min_latency_ms": float(np.min(latencies)) if latencies else 0.0,
            "max_latency_ms": float(np.max(latencies)) if latencies else 0.0,
            "std_latency_ms": float(np.std(latencies)) if latencies else 0.0,
            "deadline_met_rate": float(np.mean(deadlines_met)) if deadlines_met else 0.0,
            "sla_violations": sla_violations,
            "sla_violation_rate": float(sla_violations / len(self.task_metrics)) if self.task_metrics else 0.0,
            "mean_accuracy_map": float(np.mean(accuracies)) if accuracies else 0.0,
            "mean_energy_mj": float(np.mean(energies)) if energies else 0.0,
            "total_energy_joules": float(np.sum(energies)) / 1000.0 if energies else 0.0,
        }
    
    def get_node_statistics(self, node_id: str) -> Dict[str, float]:
        """Compute per-node statistics."""
        if node_id not in self.node_metrics_history:
            return {}
        
        metrics = self.node_metrics_history[node_id]
        
        cpu_utils = [m.cpu_utilization_pct for m in metrics]
        gpu_utils = [m.gpu_utilization_pct for m in metrics]
        ram_usages = [m.ram_used_gb for m in metrics]
        powers = [m.power_consumption_watts for m in metrics]
        temps = [m.temperature_celsius for m in metrics]
        
        return {
            "mean_cpu_utilization_pct": float(np.mean(cpu_utils)) if cpu_utils else 0.0,
            "peak_cpu_utilization_pct": float(np.max(cpu_utils)) if cpu_utils else 0.0,
            "mean_gpu_utilization_pct": float(np.mean(gpu_utils)) if gpu_utils else 0.0,
            "peak_gpu_utilization_pct": float(np.max(gpu_utils)) if gpu_utils else 0.0,
            "mean_ram_usage_gb": float(np.mean(ram_usages)) if ram_usages else 0.0,
            "peak_ram_usage_gb": float(np.max(ram_usages)) if ram_usages else 0.0,
            "mean_power_watts": float(np.mean(powers)) if powers else 0.0,
            "peak_power_watts": float(np.max(powers)) if powers else 0.0,
            "mean_temperature_celsius": float(np.mean(temps)) if temps else 0.0,
            "peak_temperature_celsius": float(np.max(temps)) if temps else 0.0,
        }
    
    def compute_system_metrics(self, duration_ms: float, num_nodes: int) -> SystemMetrics:
        """Compute overall system-level metrics."""
        task_stats = self.get_task_statistics()
        
        # Throughput
        total_tasks = task_stats.get("total_tasks", 0)
        mean_throughput_fps = (total_tasks / duration_ms * 1000.0) if duration_ms > 0 else 0.0
        
        # Load balancing (Jain's Fairness Index)
        node_tasks = {}
        for metrics in self.task_metrics.values():
            node_id = metrics.node_executed_on
            if node_id:
                node_tasks[node_id] = node_tasks.get(node_id, 0) + 1
        
        if node_tasks and num_nodes > 0:
            x = list(node_tasks.values())
            jain_index = (sum(x) ** 2) / (len(x) * sum(xi ** 2 for xi in x)) if sum(xi ** 2 for xi in x) > 0 else 0.0
        else:
            jain_index = 1.0
        
        # Offload rates
        offload_count = sum(1 for m in self.task_metrics.values() if "offload" in m.node_executed_on.lower())
        cloud_offload_count = sum(1 for m in self.task_metrics.values() if "cloud" in m.node_executed_on.lower())
        
        system_metrics = SystemMetrics(
            total_tasks=task_stats.get("total_tasks", 0),
            completed_tasks=task_stats.get("completed_tasks", 0),
            sla_violations=task_stats.get("sla_violations", 0),
            sla_violation_rate=task_stats.get("sla_violation_rate", 0.0),
            mean_e2e_latency_ms=task_stats.get("mean_latency_ms", 0.0),
            p50_latency_ms=task_stats.get("median_latency_ms", 0.0),
            p95_latency_ms=task_stats.get("p95_latency_ms", 0.0),
            p99_latency_ms=task_stats.get("p99_latency_ms", 0.0),
            mean_throughput_fps=mean_throughput_fps,
            peak_throughput_fps=mean_throughput_fps * 1.5,  # Rough estimate
            mean_accuracy_map=task_stats.get("mean_accuracy_map", 0.0),
            total_energy_joules=task_stats.get("total_energy_joules", 0.0),
            energy_efficiency_tasks_per_joule=total_tasks / task_stats.get("total_energy_joules", 1.0),
            load_balance_index=float(jain_index),
            offload_rate=offload_count / total_tasks if total_tasks > 0 else 0.0,
            cloud_offload_rate=cloud_offload_count / total_tasks if total_tasks > 0 else 0.0,
            timestamp_ms=self.current_time_ms,
        )
        
        return system_metrics
    
    def export_task_metrics_to_dict(self) -> List[Dict]:
        """Export all task metrics as dictionaries."""
        result = []
        for m in self.task_metrics.values():
            result.append({
                "task_id": str(m.task_id),
                "model_name": str(m.model_variant_used),
                "arrival_time_ms": float(m.arrival_time_ms),
                "total_e2e_latency_ms": float(m.total_e2e_latency_ms),
                "deadline_met": bool(m.deadline_met),
                "energy_consumed_mj": float(m.energy_consumed_mj),
                "accuracy_map": float(m.inference_accuracy_map),
                "node": str(m.node_executed_on),
                "sla_violated": bool(m.sla_violated),
            })
        return result
    
    def export_node_metrics_to_dict(self) -> Dict[str, List[Dict]]:
        """Export node metrics history as dictionaries."""
        result = {}
        
        for node_id, metrics_list in self.node_metrics_history.items():
            result[str(node_id)] = [
                {
                    "timestamp_ms": float(m.timestamp_ms),
                    "cpu_utilization_pct": float(m.cpu_utilization_pct),
                    "gpu_utilization_pct": float(m.gpu_utilization_pct),
                    "ram_used_gb": float(m.ram_used_gb),
                    "queue_depth": int(m.task_queue_depth),
                    "power_consumption_watts": float(m.power_consumption_watts),
                    "temperature_celsius": float(m.temperature_celsius),
                }
                for m in metrics_list
            ]
        
        return result
