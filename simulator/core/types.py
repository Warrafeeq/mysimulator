"""
Core type definitions for the Edge Computing Simulator.
"""

from enum import Enum
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime


class NodeType(Enum):
    """Edge node types based on capability."""
    NANO = "nano"              # IoT devices, minimal resources
    MICRO = "micro"            # Resource-constrained edge
    STANDARD = "standard"      # General-purpose edge/fog
    ACCELERATED = "accelerated"  # GPU/NPU accelerated edge


class GPUType(Enum):
    """GPU/Accelerator types available."""
    NONE = "none"
    MALI = "mali"              # ARM Mali (mobile)
    NVIDIA_JETSON = "nvidia_jetson"  # NVIDIA Jetson series
    INTEL_XE = "intel_xe"      # Intel Xe GPU
    NVIDIA_V100 = "nvidia_v100"  # Data center GPU
    NVIDIA_A100 = "nvidia_a100"  # High-end data center GPU


class Protocol(Enum):
    """Network protocols."""
    WIFI6 = "wifi6"
    WIFI5 = "wifi5"
    ETHERNET = "ethernet"
    FIVEG = "5g"
    LORA = "lora"
    BLUETOOTH = "bluetooth"


class Tier(Enum):
    """Network tier in hierarchical topology."""
    IOT = "iot"
    EDGE = "edge"
    FOG = "fog"
    CLOUD = "cloud"


class ModelType(Enum):
    """Model architecture categories."""
    ML = "ML"                  # Traditional ML (HOG, Haar, etc.)
    DL = "DL"                  # Deep Learning (CNN-based: YOLO, SSD, etc.)
    TRANSFORMER = "Transformer"  # Transformer-based (DETR, DINO, RT-DETR, etc.)


class OptimizationMode(Enum):
    """Model optimization/quantization modes."""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"
    PRUNED = "pruned"
    DISTILLED = "distilled"
    TRT_OPTIMIZED = "trt_optimized"


class EventType(Enum):
    """Simulation event types."""
    TASK_ARRIVE = "task_arrive"
    TASK_QUEUE = "task_queue"
    TASK_SCHEDULE = "task_schedule"
    TASK_PREEMPT = "task_preempt"
    TASK_OFFLOAD_START = "task_offload_start"
    TASK_OFFLOAD_END = "task_offload_end"
    INFERENCE_START = "inference_start"
    INFERENCE_END = "inference_end"
    SLA_VIOLATION = "sla_violation"
    NODE_OVERLOAD = "node_overload"
    NETWORK_DEGRADE = "network_degrade"
    MODEL_SWAP = "model_swap"
    ENERGY_CRITICAL = "energy_critical"
    RESULT_RETURN = "result_return"


class TaskStatus(Enum):
    """Task execution status."""
    CREATED = "created"
    QUEUED = "queued"
    SCHEDULED = "scheduled"
    OFFLOADING = "offloading"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    SLA_VIOLATED = "sla_violated"


class OffloadDecision(Enum):
    """Offloading decision outcomes."""
    LOCAL = "local"            # Execute on current node
    EDGE_OFFLOAD = "edge_offload"  # Transfer to peer edge
    FOG_OFFLOAD = "fog_offload"    # Transfer to fog node
    CLOUD_OFFLOAD = "cloud_offload"  # Transfer to cloud


# Data Classes

@dataclass
class HardwareSpec:
    """Hardware specification for an edge node."""
    cpu_cores: int
    cpu_frequency_ghz: float
    gpu_cores: int = 0
    gpu_type: GPUType = GPUType.NONE
    ram_gb: float = 4.0
    storage_gb: float = 32.0
    npu_tflops: float = 0.0


@dataclass
class ConnectivitySpec:
    """Network connectivity specification."""
    bandwidth_mbps: float
    latency_ms: float
    protocol: Protocol = Protocol.ETHERNET
    packet_loss_rate: float = 0.0
    jitter_ms: float = 0.0


@dataclass
class PowerSpec:
    """Power consumption specification."""
    idle_watts: float
    max_watts: float
    battery_capacity_mah: float = 0.0  # 0 = always powered


@dataclass
class NodeConfig:
    """Complete node configuration."""
    node_id: str
    node_type: NodeType
    hardware: HardwareSpec
    connectivity: ConnectivitySpec
    power: PowerSpec
    location_zone: str = "default"
    tier: Tier = Tier.EDGE


@dataclass
class TaskMetrics:
    """Per-task metrics collection."""
    task_id: str
    arrival_time_ms: float
    queue_wait_ms: float = 0.0
    offload_transfer_ms: float = 0.0
    preprocessing_ms: float = 0.0
    inference_ms: float = 0.0
    postprocessing_ms: float = 0.0
    total_e2e_latency_ms: float = 0.0
    deadline_met: bool = False
    deadline_miss_ms: float = 0.0
    energy_consumed_mj: float = 0.0
    inference_accuracy_map: float = 0.0
    node_executed_on: str = ""
    model_variant_used: str = ""
    status: TaskStatus = TaskStatus.CREATED
    sla_violated: bool = False


@dataclass
class NodeMetrics:
    """Per-node metrics at a specific timestamp."""
    timestamp_ms: float
    node_id: str
    cpu_utilization_pct: float = 0.0
    gpu_utilization_pct: float = 0.0
    ram_used_gb: float = 0.0
    task_queue_depth: int = 0
    tasks_completed: int = 0
    tasks_offloaded: int = 0
    power_consumption_watts: float = 0.0
    temperature_celsius: float = 25.0
    network_utilization_pct: float = 0.0


@dataclass
class SystemMetrics:
    """System-level aggregated metrics."""
    total_tasks: int = 0
    completed_tasks: int = 0
    sla_violations: int = 0
    sla_violation_rate: float = 0.0
    mean_e2e_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    mean_throughput_fps: float = 0.0
    peak_throughput_fps: float = 0.0
    mean_accuracy_map: float = 0.0
    total_energy_joules: float = 0.0
    energy_efficiency_tasks_per_joule: float = 0.0
    load_balance_index: float = 0.0  # Jain's Fairness Index
    offload_rate: float = 0.0
    cloud_offload_rate: float = 0.0
    timestamp_ms: float = 0.0


@dataclass
class SimEvent:
    """Discrete simulation event."""
    timestamp_ms: float
    event_type: EventType
    node_id: Optional[str] = None
    task_id: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None

    def __lt__(self, other: 'SimEvent') -> bool:
        """Priority queue ordering: earlier events first."""
        if self.timestamp_ms != other.timestamp_ms:
            return self.timestamp_ms < other.timestamp_ms
        return self.event_type.value < other.event_type.value


@dataclass
class SLAPolicy:
    """Service Level Agreement policy."""
    max_latency_ms: float
    min_throughput_fps: float = 10.0
    min_accuracy_map: float = 0.3
    max_energy_per_inference_mj: float = 100.0
    max_sla_violation_rate: float = 0.02  # 2% allowed


@dataclass
class ModelProfile:
    """Base model profile."""
    model_name: str
    model_type: ModelType
    input_resolution: Tuple[int, int]
    map_coco: float
    model_size_mb: float
    parameters_m: float


@dataclass
class Frame:
    """Video frame for inference."""
    frame_id: str
    data: Optional[Any] = None  # numpy array or tensor
    height: int = 0
    width: int = 0
    channels: int = 3
