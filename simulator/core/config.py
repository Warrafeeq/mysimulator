"""
Configuration management for the Edge Computing Simulator.
"""

from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, validator
from .types import NodeType, GPUType, Protocol, Tier, ModelType, OptimizationMode


class HardwareConfig(BaseModel):
    """Hardware configuration."""
    cpu_cores: int = 4
    cpu_frequency_ghz: float = 1.8
    gpu_cores: int = 0
    gpu_type: GPUType = GPUType.NONE
    ram_gb: float = 4.0
    storage_gb: float = 32.0
    npu_tflops: float = 0.0


class ConnectivityConfig(BaseModel):
    """Network connectivity configuration."""
    bandwidth_mbps: float = 100.0
    latency_ms: float = 5.0
    protocol: Protocol = Protocol.ETHERNET
    packet_loss_rate: float = 0.0
    jitter_ms: float = 0.0

    @validator('packet_loss_rate', 'jitter_ms')
    def validate_positive(cls, v):
        if v < 0:
            raise ValueError("Must be non-negative")
        return v


class PowerConfig(BaseModel):
    """Power consumption configuration."""
    idle_watts: float = 5.0
    max_watts: float = 50.0
    battery_capacity_mah: float = 0.0  # 0 = always powered


class EdgeNodeConfig(BaseModel):
    """Single edge node configuration."""
    node_id: str
    node_type: NodeType
    hardware: HardwareConfig
    connectivity: ConnectivityConfig
    power: PowerConfig
    location_zone: str = "default"
    tier: Tier = Tier.EDGE


class NetworkLinkConfig(BaseModel):
    """Network link configuration."""
    from_node: str
    to_node: str
    latency_ms: float = 5.0
    bandwidth_mbps: float = 100.0
    protocol: Protocol = Protocol.ETHERNET


class TopologyConfig(BaseModel):
    """Network topology configuration."""
    nodes: List[EdgeNodeConfig]
    links: List[NetworkLinkConfig] = []


class SchedulerConfig(BaseModel):
    """Scheduler configuration."""
    algorithm: Literal[
        "fifo",
        "edf",
        "priority_queue",
        "heft",
        "dvfs",
        "rl_dqn",
        "mcts",
        "lyapunov",
    ] = "fifo"
    offload_strategy: Literal["never", "always", "adaptive"] = "adaptive"
    preemption_enabled: bool = False
    energy_aware: bool = False
    
    max_latency_ms: float = 150.0
    min_throughput_fps: float = 10.0
    min_accuracy_map: float = 0.3
    max_energy_per_task_mj: float = 100.0
    max_sla_violation_rate: float = 0.02


class ModelActiveConfig(BaseModel):
    """Active model configuration."""
    name: str
    model_type: ModelType
    optimization: OptimizationMode = OptimizationMode.FP32


class ModelsConfig(BaseModel):
    """Models configuration."""
    active: List[ModelActiveConfig]


class WorkloadConfig(BaseModel):
    """Workload generation configuration."""
    arrival_pattern: Literal["poisson", "bursty", "markovian"] = "poisson"
    mean_rate_fps: float = 30.0
    task_distribution: Dict[str, float] = Field(
        default_factory=lambda: {"ML": 0.2, "DL": 0.6, "Transformer": 0.2}
    )
    dataset: str = "coco_val_2017"
    input_resolution: List[int] = [640, 640]


class MetricsConfig(BaseModel):
    """Metrics collection configuration."""
    collect_interval_ms: float = 100.0
    export_format: Literal["json", "csv", "parquet", "hdf5"] = "parquet"
    output_dir: str = "./results/"


class SimulationConfig(BaseModel):
    """Main simulation configuration."""
    mode: Literal["trace_driven", "synthetic", "live_feed", "monte_carlo"] = "synthetic"
    duration_ms: float = 60000.0
    time_resolution_ms: float = 1.0
    random_seed: int = 42
    num_trials: int = 1

    topology: TopologyConfig
    scheduler: SchedulerConfig
    models: ModelsConfig
    workload: WorkloadConfig
    metrics: MetricsConfig

    class Config:
        use_enum_values = False


def load_config_from_yaml(config_path: str) -> SimulationConfig:
    """Load configuration from YAML file."""
    import yaml
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return SimulationConfig(**config_dict)


def save_config_to_yaml(config: SimulationConfig, output_path: str) -> None:
    """Save configuration to YAML file."""
    import yaml
    
    config_dict = config.dict()
    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)
