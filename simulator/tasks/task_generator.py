"""
Task definitions and inference workload generation.
"""

from typing import Optional, List, Dict
from dataclasses import dataclass, field
from simulator.core.types import ModelType, Frame
import uuid
import numpy as np


@dataclass
class InferenceTask:
    """Represents an inference task in the system."""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    model_type: ModelType = ModelType.DL
    model_name: str = "yolov8n"
    input_frame: Optional[Frame] = None
    priority: int = 3  # 1-5, higher is more critical
    deadline_ms: float = 100.0
    min_accuracy_map: float = 0.3
    max_latency_ms: float = 100.0
    max_energy_mj: float = 100.0
    offload_allowed: bool = True
    data_size_kb: float = 200.0  # Model weights + input data
    arrival_time_ms: float = 0.0
    
    def __post_init__(self):
        """Validate task constraints."""
        self.priority = max(1, min(5, self.priority))
    
    def __lt__(self, other: 'InferenceTask') -> bool:
        """Compare tasks by priority for queue ordering."""
        if self.priority != other.priority:
            return self.priority > other.priority  # Higher priority first
        return self.deadline_ms < other.deadline_ms  # Earlier deadline first


class TaskGenerator:
    """Generates synthetic inference workloads."""
    
    def __init__(
        self,
        mean_rate_fps: float = 30.0,
        model_distribution: Optional[Dict[ModelType, float]] = None,
        priority_distribution: Optional[List[float]] = None,
        rng: Optional[np.random.RandomState] = None,
    ):
        """
        Initialize task generator.
        
        Args:
            mean_rate_fps: Average task arrival rate in frames per second
            model_distribution: Distribution over model types
            priority_distribution: Distribution over priorities (1-5)
            rng: Random number generator
        """
        self.mean_rate_fps = mean_rate_fps
        self.rng = rng or np.random.RandomState(42)
        
        # Default model distribution
        if model_distribution is None:
            model_distribution = {
                "ML": 0.1,
                "DL": 0.7,
                "Transformer": 0.2,
            }
        self.model_distribution = model_distribution
        
        # Default priority distribution
        if priority_distribution is None:
            priority_distribution = [0.1, 0.2, 0.4, 0.2, 0.1]  # Uniform-ish
        self.priority_distribution = priority_distribution
        
        # Available models per type
        self.available_models = {
            "ML": ["hog_svm", "haar_cascade"],
            "DL": ["yolov5n", "yolov8n", "yolov8s", "mobilenetv2_ssd", "efficientdet_d0"],
            "Transformer": ["detr_r50", "dino_r50", "rtdetr_r50"],
        }
        
        self.task_count = 0
    
    def generate_poisson_arrival(self, duration_ms: float) -> List[float]:
        """
        Generate Poisson arrival times.
        
        Args:
            duration_ms: Simulation duration in ms
        
        Returns:
            List of arrival times in ms
        """
        arrivals = []
        mean_inter_arrival_ms = 1000.0 / self.mean_rate_fps
        
        current_time = 0.0
        while current_time < duration_ms:
            inter_arrival = self.rng.exponential(mean_inter_arrival_ms)
            current_time += inter_arrival
            if current_time < duration_ms:
                arrivals.append(current_time)
        
        return arrivals
    
    def generate_bursty_arrival(
        self,
        duration_ms: float,
        burst_duration_ms: float = 1000.0,
        on_probability: float = 0.5,
    ) -> List[float]:
        """
        Generate bursty (ON/OFF) arrival pattern.
        
        Args:
            duration_ms: Simulation duration
            burst_duration_ms: Duration of ON/OFF periods
            on_probability: Probability of being in ON state
        
        Returns:
            List of arrival times
        """
        arrivals = []
        mean_inter_arrival_ms = 1000.0 / self.mean_rate_fps
        
        current_time = 0.0
        is_on = self.rng.rand() < on_probability
        last_switch = 0.0
        
        while current_time < duration_ms:
            # Check if we should switch state
            if current_time - last_switch > burst_duration_ms:
                is_on = self.rng.rand() < on_probability
                last_switch = current_time
            
            if is_on:
                inter_arrival = self.rng.exponential(mean_inter_arrival_ms)
            else:
                inter_arrival = self.rng.exponential(mean_inter_arrival_ms) * 5  # Sparser
            
            current_time += inter_arrival
            if current_time < duration_ms:
                arrivals.append(current_time)
        
        return arrivals
    
    def generate_task(self, arrival_time_ms: float) -> InferenceTask:
        """
        Generate a single inference task.
        
        Args:
            arrival_time_ms: Task arrival time
        
        Returns:
            Generated InferenceTask
        """
        # Select model type
        model_type = self.rng.choice(
            list(self.model_distribution.keys()),
            p=list(self.model_distribution.values()),
        )
        # Convert numpy string to regular string
        model_type = str(model_type)
        
        # Select specific model
        model_name = self.rng.choice(self.available_models[model_type])
        
        # Select priority
        priority = self.rng.choice(
            range(1, 6),
            p=self.priority_distribution,
        )
        
        # Generate deadline (varies by priority)
        deadline_factor = 1.0 + (5 - priority) * 0.2  # 1.0 to 1.8x
        deadline_ms = 50.0 + 50.0 * deadline_factor
        
        # Create task
        task = InferenceTask(
            task_id=f"task_{self.task_count:08d}",
            model_type=model_type,
            model_name=model_name,
            priority=priority,
            deadline_ms=deadline_ms,
            max_latency_ms=deadline_ms,
            arrival_time_ms=arrival_time_ms,
            offload_allowed=True,
            data_size_kb=200.0 + self.rng.randn() * 50.0,
        )
        
        self.task_count += 1
        return task
    
    def generate_tasks(
        self,
        duration_ms: float,
        pattern: str = "poisson",
    ) -> List[InferenceTask]:
        """
        Generate a workload of tasks.
        
        Args:
            duration_ms: Simulation duration
            pattern: Arrival pattern ("poisson", "bursty", "markovian")
        
        Returns:
            List of generated tasks
        """
        if pattern == "poisson":
            arrival_times = self.generate_poisson_arrival(duration_ms)
        elif pattern == "bursty":
            arrival_times = self.generate_bursty_arrival(duration_ms)
        else:
            arrival_times = self.generate_poisson_arrival(duration_ms)
        
        tasks = []
        for arrival_time in arrival_times:
            task = self.generate_task(arrival_time)
            tasks.append(task)
        
        return tasks
