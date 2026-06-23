# Architecture Design Document

## System Overview

The Edge Computing Simulator is a comprehensive discrete-event simulation framework for modeling and analyzing edge computing deployments with heterogeneous ML/DL/Transformer workloads.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    EDGE COMPUTING SIMULATOR                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │         Discrete-Event Simulation Engine                 │   │
│  │  (Clock, EventQueue, EventLogger, EdgeSimulator)         │   │
│  └──────────────────────────────────────────────────────────┘   │
│         ↓              ↓               ↓              ↓          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌──────────┐  │
│  │   Topology │  │  Scheduler │  │   Metrics  │  │  Models  │  │
│  │  (Nodes,   │  │ (Algorithms│  │(Collector, │  │(Registry,│  │
│  │  Network)  │  │ Offloading)│  │ Analyzer)  │  │Profiling)│  │
│  └────────────┘  └────────────┘  └────────────┘  └──────────┘  │
│         ↓              ↓               ↓              ↓          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │         Configuration Management (Pydantic/YAML)         │   │
│  └──────────────────────────────────────────────────────────┘   │
│         ↓              ↓               ↓              ↓          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌──────────┐  │
│  │Task        │  │Edge        │  │Network     │  │Metrics   │  │
│  │Generator   │  │Nodes       │  │Topology    │  │Storage   │  │
│  │(Synthetic/ │  │(Resource   │  │(Links,     │  │(JSON,    │  │
│  │ Trace)     │  │ Management)│  │ Routing)   │  │ CSV)     │  │
│  └────────────┘  └────────────┘  └────────────┘  └──────────┘  │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │    Visualization Dashboard (Streamlit/Plotly)            │   │
│  │  (Real-time metrics, topology view, experiment compare)  │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Discrete-Event Simulation Engine

**Files**: `simulator/core/engine.py`

**Components**:
- **SimulationClock**: Manages virtual time with pause/resume
- **EventQueue**: Priority queue sorted by timestamp
- **EventLogger**: Records all events for replay and analysis
- **EdgeSimulator**: Base class providing core simulation loop

**Design Patterns**:
- Event-driven architecture (SimPy-inspired)
- Observable pattern for event handlers
- Strategy pattern for schedulers

**Key Functions**:
```
step() → Process one event
run(duration) → Run simulation to completion
schedule_event() → Queue future event
trigger_event() → Execute event and handlers
```

### 2. Network Topology & Nodes

**Files**: 
- `simulator/nodes/edge_node.py` - Node resource model
- `simulator/nodes/network.py` - Topology and routing

**Edge Node Model**:
```
EdgeNode
├── Hardware (CPU, GPU, RAM, Storage)
├── Connectivity (Bandwidth, Latency, Protocol)
├── Power Management (Idle/Max Watts, Battery)
├── Resource State (Utilization, Temperature, Throttling)
├── Task Tracking (Queue, Running, Completed)
└── Thermal Management (Throttling based on temperature)
```

**Network Topology**:
- Hierarchical multi-tier (IoT → Edge → Fog → Cloud)
- Mesh topology support between zones
- Shortest-path routing (Dijkstra for latency, BFS for hops)
- Dynamic link degradation simulation

**Key Algorithms**:
- `find_shortest_path()` - Dijkstra/BFS routing
- `calculate_transfer_time_ms()` - Network latency + transmission
- `create_mesh_topology()` - Zone-based mesh connectivity

### 3. Model Registry & Profiling

**Files**: `simulator/models/model_registry.py`

**Model Families**:

1. **ML Models** (Traditional)
   - HOG+SVM, Haar Cascade
   - Profile: CPU FPS, mAP, model size

2. **DL Models** (CNN-based)
   - YOLOv5/v8, SSD, EfficientDet
   - Profile: CPU/GPU FPS, mAP, GFLOPs, memory

3. **Transformer Models** (Attention-based)
   - DETR, DINO, RT-DETR
   - Profile: FLOPs, attention complexity, KV cache

**Optimization Modes**:
```
FP32 (100%) → FP16 (70% latency, 100% accuracy)
           → INT8 (50% latency, 98.5% accuracy)
           → Pruned (30% latency, 95% accuracy)
           → TensorRT (40% latency)
```

### 4. Task Generation & Workloads

**Files**: `simulator/tasks/task_generator.py`

**Task Definition**:
```
InferenceTask
├── Identity (task_id, arrival_time)
├── Model (type, name, optimization mode)
├── SLA (deadline, accuracy requirement, energy budget)
├── Priority (1-5, critical to low)
└── Offload Policy (local/edge/cloud allowed)
```

**Arrival Patterns**:
- **Poisson**: λ-parameterized inter-arrival times
- **Bursty (ON/OFF)**: Markovian state switching
- **Markovian**: Configurable transition probabilities

**Task Distribution**:
- Configurable mix of ML/DL/Transformer models
- Priority and deadline distributions
- Heterogeneous data sizes

### 5. Scheduling Framework

**Files**: `simulator/scheduling/schedulers.py`

**Implemented Schedulers**:

| Scheduler | Algorithm | Complexity | Use Case |
|-----------|-----------|-----------|----------|
| FIFO | Queue order | O(n) | Baseline |
| EDF | Deadline-aware | O(n log n) | Real-time |
| Priority Queue | Priority+deadline | O(n log n) | Mixed priorities |
| HEFT | Heterogeneous finish time | O(n·m) | Diverse hardware |
| DVFS | Energy-aware | O(n) | Battery devices |
| Adaptive | Network-aware | O(n·m) | Offload decisions |

**Offloading Decision Framework**:
```
Decision Engine
├── Input: Task, Node State, Network State
├── Evaluate: LOCAL | EDGE_OFFLOAD | CLOUD_OFFLOAD
└── Output: Target Node + Offload Decision
```

**Factors**:
- CPU/GPU utilization
- Deadline vs. estimated latency
- Network bandwidth to offload targets
- Energy budget
- Model accuracy requirement

### 6. Metrics Collection & Analysis

**Files**: `simulator/metrics/collector.py`

**Collected Metrics**:

**Per-Task**:
- Latency breakdown (queue → offload → execution → result)
- Accuracy maintained vs. baseline
- Energy consumed
- SLA compliance (deadline met, accuracy met)
- Node executed on

**Per-Node** (time-series):
- CPU/GPU utilization
- Memory usage
- Temperature
- Power consumption
- Queue depth

**System-Level**:
- Throughput (mean, peak)
- Latency percentiles (p50, p95, p99)
- SLA violation rate
- Jain's Fairness Index (load balance)
- Energy efficiency (tasks/joule)
- Offload rates (edge, cloud)

**Analysis Functions**:
```
compute_task_statistics() → latency, accuracy, energy stats
compute_node_statistics() → utilization, thermal, power trends
compute_system_metrics() → aggregated KPIs
```

### 7. Visualization Dashboard

**Files**: `simulator/visualization/dashboard.py`

**Streamlit-based Panels**:

1. **Topology View**: Interactive node map with utilization heatmap
2. **Scheduler Timeline**: Gantt chart of task execution
3. **Real-time Metrics**: Live graphs of throughput, latency, SLA violations
4. **Model Performance**: Heatmaps and bubble charts
5. **Experiment Comparison**: Multi-run comparative analysis
6. **Event Log**: Filterable event history with replay

## Data Flow

### Simulation Lifecycle

```
1. INITIALIZATION
   ├─ Load configuration (YAML)
   ├─ Create nodes from topology config
   ├─ Build network topology and links
   ├─ Initialize scheduler
   ├─ Initialize task generator
   └─ Create metrics collector

2. TASK INJECTION
   ├─ Generate synthetic workload (or load trace)
   ├─ Schedule TASK_ARRIVE events
   └─ Queue events by timestamp

3. EVENT PROCESSING LOOP
   ├─ Clock: Advance to next event time
   ├─ EventQueue: Get highest-priority event
   ├─ EventLogger: Log event
   ├─ Handlers: Execute event-specific logic
   └─ Repeat until duration exceeded or queue empty

4. METRICS COLLECTION
   ├─ At each event, update node metrics
   ├─ Track task state transitions
   ├─ Record SLA compliance
   └─ Aggregate statistics

5. RESULT EXPORT
   ├─ Compute system metrics
   ├─ Export task metrics (JSON/CSV)
   ├─ Export node metrics (time-series)
   ├─ Generate report
   └─ Optional: Visualize in dashboard
```

### Event Flow Example: Task Arrival → Completion

```
TASK_ARRIVE(t=10ms)
    ↓
    └─→ Scheduler.enqueue_task()
    └─→ Schedule TASK_SCHEDULE(t=11ms)

TASK_SCHEDULE(t=11ms)
    ↓
    └─→ Scheduler.schedule(task)
    └─→ Offload decision: LOCAL / EDGE / CLOUD
    └─→ Calculate transfer time if offloading
    └─→ Schedule INFERENCE_START(t=t+transfer_time)

INFERENCE_START(t=t_transfer)
    ↓
    └─→ ModelRegistry.get_inference_latency()
    └─→ Update node utilization
    └─→ Schedule INFERENCE_END(t=t+inference_time)

INFERENCE_END(t=t_inference)
    ↓
    └─→ Record TaskMetrics
    └─→ Update node resources
    └─→ Schedule RESULT_RETURN (if offloaded)
    └─→ Metrics collected
```

## Configuration Schema

```yaml
simulation:
  mode: synthetic|trace_driven|live_feed|monte_carlo
  duration_ms: int
  time_resolution_ms: float
  random_seed: int
  num_trials: int

topology:
  nodes:
    - node_id: str
      node_type: nano|micro|standard|accelerated
      tier: iot|edge|fog|cloud
      hardware: {cpu_cores, gpu_cores, ram_gb, ...}
      connectivity: {bandwidth_mbps, latency_ms, ...}
      power: {idle_watts, max_watts, battery_mah}
  links:
    - from_node: str
      to_node: str
      latency_ms: float
      bandwidth_mbps: float

scheduler:
  algorithm: fifo|edf|priority_queue|heft|dvfs|adaptive
  offload_strategy: never|always|adaptive
  preemption_enabled: bool
  energy_aware: bool
  sla_policy: {...}

models:
  active:
    - name: str
      model_type: ML|DL|Transformer
      optimization: fp32|fp16|int8|pruned|distilled

workload:
  arrival_pattern: poisson|bursty|markovian
  mean_rate_fps: float
  task_distribution: {ML, DL, Transformer}

metrics:
  collect_interval_ms: float
  export_format: json|csv|parquet
  output_dir: str
```

## Design Principles

### 1. **Modularity**
Each component is independent:
- Schedulers implement common interface
- Models extend base profile classes
- Easy to add new implementations

### 2. **Extensibility**
Support for custom:
- Scheduling algorithms (inherit `BaseScheduler`)
- Node types and hardware profiles
- Network topologies and routing algorithms
- Workload patterns and task generators
- Visualization panels

### 3. **Determinism**
- Fixed random seed for reproducibility
- Event-driven architecture (no thread synchronization)
- Timestep resolution

### 4. **Scalability**
- Event processing scales with task count O(n log n)
- Sparse topology representation (adjacency list)
- Lazy evaluation of metrics

### 5. **Type Safety**
- Pydantic for configuration validation
- Type hints throughout codebase
- IDE support and early error detection

## Performance Characteristics

### Time Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Enqueue event | O(log n) | Priority queue |
| Find shortest path | O(n+m) | Dijkstra |
| Calculate transfer time | O(1) | Direct link lookup |
| Schedule task | O(n) to O(n·m) | Depends on scheduler |
| Update metrics | O(1) | Constant-time record |

### Space Complexity

| Component | Complexity | Notes |
|-----------|-----------|-------|
| Events | O(n) | Total events in simulation |
| Nodes | O(m) | Constant per node |
| Links | O(m) | Sparse adjacency list |
| Metrics history | O(m·t) | Time-series per node |

### Typical Performance

- 1000 tasks on 10 nodes: < 1 second
- 10,000 tasks on 50 nodes: < 10 seconds
- 100,000 tasks on 100 nodes: < 100 seconds

(Measured on modern CPU with metrics collection)

## Future Extensions

### Short-term
- RL-based scheduler (DQN, PPO)
- MCTS scheduler for offload optimization
- Lyapunov drift-plus-penalty framework
- Real YOLO/Transformer model execution

### Medium-term
- Multi-tenant support (resource isolation)
- Fault tolerance (node failures, network partitions)
- Mobile network simulation (5G, LTE)
- Cost modeling (electricity, data transfer)

### Long-term
- Distributed simulation (federated nodes)
- Hardware-in-the-loop integration
- Digital twin for real deployments
- Reinforcement learning optimization

## References

### Academic Papers
- HEFT: Topcuoglu et al., "Performance-effective and low-complexity task scheduling for heterogeneous computing," 2002
- DETR: Carion et al., "End-to-End Object Detection with Transformers," 2020
- RT-DETR: Lv et al., "DETRs Beat YOLOs on Real-time Object Detection," 2023

### Tools & Frameworks
- SimPy: Discrete-event simulation library
- Pydantic: Data validation framework
- Plotly/Streamlit: Visualization

---

*Last updated: 2024*
*Version: 0.1.0*
