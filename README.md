# Edge Computing Simulator

A comprehensive simulation framework for ML/DL/Transformer-based object detection workloads on heterogeneous edge computing infrastructures.

## Overview

This simulator models:
- **Heterogeneous edge infrastructure** with resource-constrained nodes (IoT, edge, fog, cloud)
- **Intelligent task scheduling** across multi-tier architectures
- **Object detection inference** workloads using ML, Deep Learning, and Transformer models
- **Real-time metrics collection** including latency, energy, throughput, and accuracy
- **Multiple scheduling algorithms** from simple (FIFO) to advanced (reinforcement learning, MCTS, Lyapunov)

## Project Structure

```
Mysimulator/
├── simulator/                       # Main simulator package
│   ├── core/                       # Core simulation engine
│   │   ├── types.py               # Type definitions and enums
│   │   ├── config.py              # Configuration management (Pydantic)
│   │   ├── engine.py              # Discrete-event simulation core
│   │   └── __init__.py
│   ├── nodes/                     # Edge node models
│   │   ├── edge_node.py           # EdgeNode class
│   │   ├── network.py             # NetworkTopology and routing
│   │   └── __init__.py
│   ├── tasks/                     # Task definitions and generation
│   │   ├── task_generator.py      # InferenceTask and TaskGenerator
│   │   └── __init__.py
│   ├── models/                    # Model registry and profiles
│   │   ├── model_registry.py      # Model profiling and registry
│   │   └── __init__.py
│   ├── scheduling/                # Scheduling algorithms
│   │   ├── schedulers.py          # FIFO, EDF, HEFT, DVFS, Adaptive, etc.
│   │   └── __init__.py
│   ├── metrics/                   # Metrics collection
│   │   ├── collector.py           # MetricsCollector
│   │   └── __init__.py
│   ├── visualization/             # Dashboard (future)
│   │   └── __init__.py
│   ├── edge_simulator.py          # Main integrated simulator
│   └── __init__.py
├── configs/                        # Configuration files
│   └── default_config.yaml        # Default simulation configuration
├── data/                           # Input data and traces
├── results/                        # Simulation results
├── tests/                          # Unit and integration tests
├── main.py                         # Main entry point
├── requirements.txt               # Python dependencies
└── README.md                       # This file
```

## Core Components

### 1. **Discrete-Event Simulation Engine** (`simulator/core/engine.py`)

- **SimulationClock**: Manages simulation time
- **EventQueue**: Priority queue for simulation events  
- **EdgeSimulator**: Base class for simulation
- **EdgeComputingSimulator**: Full-featured integrated simulator

Key Features:
- Event-driven architecture
- Configurable time resolution
- Event logging and replay capability
- Pause/resume/reset functionality

### 2. **Edge Node Model** (`simulator/nodes/edge_node.py`)

Represents physical computing devices with:
- Hardware specifications (CPU cores, GPU, RAM, storage)
- Network connectivity (bandwidth, latency, protocol)
- Power management (idle/max watts, battery)
- Resource tracking (utilization, thermal throttling)
- Task queuing and execution

### 3. **Network Topology** (`simulator/nodes/network.py`)

Implements:
- Hierarchical multi-tier model (IoT → Edge → Fog → Cloud)
- Mesh topology support
- Link state management
- Shortest path routing (hop count or latency optimized)
- Network degradation simulation
- Transfer time calculation

### 4. **Model Registry** (`simulator/models/model_registry.py`)

Catalogs three model families:

**ML Models** (Traditional):
- HOG+SVM, Haar Cascade, Random Forest, ACF

**DL Models** (CNN-based):
- YOLOv5n, YOLOv8n/s, SSD MobileNetV2, EfficientDet-D0/D3, Faster R-CNN

**Transformer Models** (Attention-based):
- DETR, DINO, RT-DETR, ViT-Det, Co-DETR

Each model profile includes:
- Architecture details
- Accuracy metrics (mAP COCO)
- FLOPs/latency for different devices
- Optimization modes (FP32 → FP16 → INT8 → Pruned → Distilled)

### 5. **Scheduling Framework** (`simulator/scheduling/schedulers.py`)

Implemented Schedulers:

| Algorithm | Type | Description |
|-----------|------|-------------|
| FIFO | Static | First-in-first-out baseline |
| EDF | Static | Earliest deadline first |
| Priority Queue | Static | Priority-weighted scheduling |
| HEFT | Heuristic | Heterogeneous earliest finish time |
| DVFS | Dynamic | Energy-aware scheduling |
| Adaptive | Heuristic | Network-aware offloading |

Additional schedulers can be implemented:
- RL-Scheduler (Deep Q-Network based)
- MCTS-Scheduler (Monte Carlo Tree Search)
- Lyapunov (Online optimization)

### 6. **Task Generator** (`simulator/tasks/task_generator.py`)

Generates synthetic workloads with configurable:
- Arrival patterns: Poisson, Bursty (ON/OFF), Markovian
- Task distribution: ML, DL, Transformer mix
- Priority levels: 1-5 (critical to low)
- Deadlines and SLA requirements

### 7. **Metrics Collection** (`simulator/metrics/collector.py`)

Tracks:
- **Per-task metrics**: latency, accuracy, energy, deadline compliance
- **Per-node metrics**: CPU/GPU utilization, memory, temperature, power
- **System aggregates**: throughput, SLA violations, load balance (Jain index)

## Configuration

Simulations are configured via YAML. See `configs/default_config.yaml` for a complete example.

### Key Configuration Sections

**Simulation Mode**:
```yaml
simulation:
  mode: synthetic          # trace_driven | synthetic | live_feed | monte_carlo
  duration_ms: 60000
  time_resolution_ms: 1.0
  num_trials: 1
```

**Topology**:
```yaml
topology:
  nodes:
    - node_id: edge_01
      node_type: accelerated
      tier: edge
      hardware:
        cpu_cores: 4
        gpu_cores: 128
        ram_gb: 8.0
      ...
  links:
    - from_node: edge_01
      to_node: fog_01
      latency_ms: 5.0
      bandwidth_mbps: 100.0
```

**Scheduler**:
```yaml
scheduler:
  algorithm: adaptive      # fifo | edf | heft | dvfs | adaptive
  offload_strategy: adaptive
  energy_aware: false
```

**Workload**:
```yaml
workload:
  arrival_pattern: poisson
  mean_rate_fps: 30.0
  task_distribution:
    ML: 0.1
    DL: 0.7
    Transformer: 0.2
```

## Usage

### Installation

```bash
cd Mysimulator
pip install -r requirements.txt
```

### Run Simulation

```bash
# Using default configuration
python main.py

# Using custom configuration
python main.py --config configs/my_config.yaml --output results/my_experiment/

# Or programmatically
from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator

config = load_config_from_yaml("configs/default_config.yaml")
sim = EdgeComputingSimulator(config)
report = sim.run_simulation()
sim.export_results()
```

## Example Scenarios

### Scenario 1: Scheduler Comparison

Compare all schedulers under increasing load:
```python
for scheduler_algo in ["fifo", "edf", "heft", "dvfs", "adaptive"]:
    config.scheduler.algorithm = scheduler_algo
    sim = EdgeComputingSimulator(config)
    report = sim.run_simulation()
    # Analyze results
```

### Scenario 2: Model Trade-offs

Evaluate latency vs. accuracy across model families:
```python
models = ["yolov8n", "efficientdet_d0", "rtdetr_r50"]
for model in models:
    config.models.active[0].name = model
    sim = EdgeComputingSimulator(config)
    # Measure latency and accuracy
```

### Scenario 3: Energy Constraints

Simulate battery-powered edge devices:
```python
config.topology.nodes[0].power.battery_capacity_mah = 5000
sim = EdgeComputingSimulator(config)
# Compare energy-aware vs. standard scheduler
```

## Output and Analysis

Simulation results are exported as JSON/CSV in the specified output directory:

- `task_metrics.json` - Per-task statistics
- `node_metrics.json` - Per-node time-series data
- `simulation_report.json` - Aggregated system metrics

### Key Metrics

- **Latency**: End-to-end (arrival → completion)
- **Throughput**: Tasks per second
- **Accuracy**: Mean Average Precision (mAP)
- **Energy**: Total joules consumed
- **SLA Compliance**: % tasks meeting deadline
- **Load Balance**: Jain's Fairness Index (0-1)

## Architecture Decisions

### Event-Driven Design

Uses discrete-event simulation (SimPy-inspired) for:
- Efficiency: Only processes relevant events
- Determinism: Reproducible with same seed
- Scalability: Handles millions of events

### Modular Components

Each subsystem is independent:
- Easy to extend (add new schedulers, models, topologies)
- Easy to test (unit tests per module)
- Easy to integrate (clean interfaces)

### Type Safety

Uses Pydantic for configuration validation and Python dataclasses for type hints:
- Configuration errors caught early
- IDE autocompletion support
- Self-documenting code

## Future Enhancements

- [ ] Interactive Streamlit/Dash dashboard
- [ ] RL-based scheduler (DQN, PPO)
- [ ] MCTS scheduler for offload optimization
- [ ] Lyapunov drift-plus-penalty implementation
- [ ] Real YOLO/Transformer model integration
- [ ] GPU profiling and benchmarking
- [ ] Multi-tenant scheduling
- [ ] QoS-aware scheduling
- [ ] Fault tolerance and recovery
- [ ] Distributed simulation support

## References

Key Papers and Resources:

- HEFT Scheduling: "Performance-effective and low-complexity task scheduling" (Topcuoglu et al., 2002)
- DETR: "End-to-End Object Detection with Transformers" (Carion et al., 2020)
- RT-DETR: "DETRs Beat YOLOs on Real-time Object Detection" (Lv et al., 2023)
- Edge Computing: "Fog Computing and Its Role in the Internet of Things" (Bonomi et al., 2012)

## License

MIT License

## Contributing

Contributions welcome! Please:
1. Create a new branch for your feature
2. Add unit tests
3. Update documentation
4. Submit a pull request

## Authors

Edge Computing Research Team

---

**For questions or issues**, please open an issue on the project repository.
