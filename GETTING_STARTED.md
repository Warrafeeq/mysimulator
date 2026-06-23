# Getting Started with Edge Computing Simulator

## Quick Start (5 minutes)

### 1. Installation

```bash
# Clone or navigate to project
cd Mysimulator

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Default Simulation

```bash
# Run with default configuration
python main.py

# Or with custom config
python main.py --config configs/default_config.yaml --output results/my_run/
```

### 3. View Results

Results are saved in the specified output directory:
- `task_metrics.json` - Detailed per-task statistics
- `node_metrics.json` - Per-node time-series data
- `simulation_report.json` - Aggregate system metrics

### 4. Launch Interactive Dashboard

```bash
streamlit run simulator/visualization/dashboard.py
```

Open http://localhost:8501 in your browser.

---

## Configuration Guide

### Basic Configuration Structure

All simulations are configured via YAML. Here's the minimal config:

```yaml
simulation:
  mode: synthetic
  duration_ms: 60000
  random_seed: 42

topology:
  nodes:
    - node_id: edge_01
      node_type: micro
      tier: edge
      hardware:
        cpu_cores: 4
        gpu_cores: 0
        ram_gb: 4.0
      connectivity:
        bandwidth_mbps: 100.0
        latency_ms: 5.0
      power:
        idle_watts: 5.0
        max_watts: 25.0

scheduler:
  algorithm: adaptive

models:
  active:
    - name: yolov8n
      model_type: DL
      optimization: fp32

workload:
  arrival_pattern: poisson
  mean_rate_fps: 30.0
```

### Detailed Configuration Options

#### Simulation Settings

```yaml
simulation:
  mode: synthetic              # synthetic, trace_driven, live_feed, monte_carlo
  duration_ms: 60000         # Simulation duration in milliseconds
  time_resolution_ms: 1.0    # Minimum time increment
  random_seed: 42            # Reproducibility
  num_trials: 1              # For monte_carlo mode
```

#### Node Configuration

```yaml
topology:
  nodes:
    - node_id: unique_id
      node_type: nano|micro|standard|accelerated
      tier: iot|edge|fog|cloud
      location_zone: zone_a
      hardware:
        cpu_cores: 4
        cpu_frequency_ghz: 2.0
        gpu_cores: 128
        gpu_type: none|mali|nvidia_jetson|intel_xe|nvidia_v100|nvidia_a100
        ram_gb: 4.0
        storage_gb: 32.0
        npu_tflops: 0.0
      connectivity:
        bandwidth_mbps: 100.0
        latency_ms: 5.0
        protocol: wifi6|wifi5|ethernet|5g|lora|bluetooth
        packet_loss_rate: 0.0
        jitter_ms: 0.0
      power:
        idle_watts: 5.0
        max_watts: 25.0
        battery_capacity_mah: 0.0  # 0 = always powered
```

#### Network Links

```yaml
topology:
  links:
    - from_node: edge_01
      to_node: fog_01
      latency_ms: 5.0
      bandwidth_mbps: 100.0
      protocol: ethernet
```

#### Scheduler Settings

```yaml
scheduler:
  algorithm: fifo|edf|priority_queue|heft|dvfs|adaptive
  offload_strategy: never|always|adaptive
  preemption_enabled: false
  energy_aware: false
  max_latency_ms: 150.0
  min_accuracy_map: 0.3
  max_energy_per_task_mj: 100.0
```

#### Workload Configuration

```yaml
workload:
  arrival_pattern: poisson|bursty|markovian
  mean_rate_fps: 30.0
  task_distribution:
    ML: 0.1
    DL: 0.7
    Transformer: 0.2
  input_resolution: [640, 640]
```

---

## Running Experiments

### Scenario 1: Basic Single Simulation

```python
from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator

# Load configuration
config = load_config_from_yaml("configs/default_config.yaml")

# Create and run simulator
simulator = EdgeComputingSimulator(config)
report = simulator.run_simulation()

# Export results
simulator.export_results(output_dir="./results/experiment1/")

# Access metrics
metrics = report["system_metrics"]
print(f"Mean Latency: {metrics['mean_e2e_latency_ms']:.2f} ms")
print(f"SLA Violations: {metrics['sla_violations']}")
```

### Scenario 2: Scheduler Comparison

```bash
python experiments/scenario2_scheduler_comparison.py \
  --config configs/default_config.yaml \
  --output results/scheduler_comparison/
```

This runs all schedulers at multiple load levels and generates comparison charts.

### Scenario 3: Model Performance Comparison

```python
from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator

config = load_config_from_yaml("configs/default_config.yaml")

models = ["yolov8n", "efficientdet_d0", "rtdetr_r50"]
results = {}

for model in models:
    config.models.active[0].name = model
    simulator = EdgeComputingSimulator(config)
    report = simulator.run_simulation()
    results[model] = report["system_metrics"]
    
# Compare results
for model, metrics in results.items():
    print(f"{model}: {metrics['mean_e2e_latency_ms']:.2f} ms")
```

### Scenario 4: Energy Analysis

```python
config = load_config_from_yaml("configs/default_config.yaml")

# Configure energy-aware settings
config.scheduler.energy_aware = True
config.topology.nodes[0].power.battery_capacity_mah = 5000

simulator = EdgeComputingSimulator(config)
report = simulator.run_simulation()

metrics = report["system_metrics"]
print(f"Total Energy: {metrics['total_energy_joules']:.2f} J")
print(f"Efficiency: {metrics['energy_efficiency_tasks_per_joule']:.4f} tasks/J")
```

### Scenario 5: Load Stress Testing

```python
for load_factor in [1.0, 2.0, 5.0, 10.0]:
    config = load_config_from_yaml("configs/default_config.yaml")
    config.workload.mean_rate_fps *= load_factor
    
    simulator = EdgeComputingSimulator(config)
    report = simulator.run_simulation()
    
    metrics = report["system_metrics"]
    print(f"\nLoad {load_factor}x:")
    print(f"  Latency: {metrics['mean_e2e_latency_ms']:.2f} ms")
    print(f"  SLA Violations: {metrics['sla_violation_rate']*100:.2f}%")
```

---

## Available Models

### ML Models
- `hog_svm` - Histogram of Gradients + SVM
- `haar_cascade` - Haar Cascade detector

### DL Models (CNN-based)
- `yolov5n` - YOLOv5 nano
- `yolov8n` - YOLOv8 nano
- `yolov8s` - YOLOv8 small
- `mobilenetv2_ssd` - SSD with MobileNetV2
- `efficientdet_d0` - EfficientDet-D0

### Transformer Models
- `detr_r50` - DETR with ResNet-50
- `dino_r50` - DINO detector
- `rtdetr_r50` - RT-DETR with ResNet-50

---

## Available Schedulers

| Scheduler | Type | Best For |
|-----------|------|----------|
| **FIFO** | Static | Baseline comparison |
| **EDF** | Static | Deadline-sensitive tasks |
| **Priority Queue** | Static | Mixed priorities |
| **HEFT** | Heuristic | Heterogeneous resources |
| **DVFS** | Dynamic | Energy optimization |
| **Adaptive** | Heuristic | Network-aware offloading |

---

## Understanding Output Metrics

### Task-Level Metrics
- **total_e2e_latency_ms**: End-to-end latency from task arrival to completion
- **deadline_met**: Whether task finished before deadline
- **inference_accuracy_map**: Mean Average Precision of inference
- **energy_consumed_mj**: Energy used for task execution
- **node_executed_on**: Which node executed the task

### System-Level Metrics
- **mean_e2e_latency_ms**: Average task latency
- **p95_latency_ms, p99_latency_ms**: Tail latencies
- **sla_violation_rate**: Percentage of tasks missing deadline
- **mean_throughput_fps**: Average frames per second processed
- **mean_accuracy_map**: Average model accuracy
- **total_energy_joules**: Total system energy consumed
- **load_balance_index**: Jain fairness index (0-1, higher is better)

---

## Troubleshooting

### Installation Issues

**Issue**: ImportError when running
```bash
# Solution: Ensure dependencies are installed
pip install -r requirements.txt

# Or install specific packages
pip install pydantic pyyaml numpy scipy pandas matplotlib plotly streamlit
```

**Issue**: CUDA/GPU errors
```bash
# The simulator works with CPU only
# GPU acceleration is optional
pip install torch  # Only if you have CUDA-capable GPU
```

### Configuration Issues

**Issue**: YAML parsing error
```bash
# Ensure proper indentation (use spaces, not tabs)
# Validate YAML syntax at https://www.yamllint.com/
```

**Issue**: File not found
```bash
# Use absolute paths or ensure working directory is correct
python main.py --config $(pwd)/configs/default_config.yaml
```

### Simulation Issues

**Issue**: Simulation runs very slowly
```bash
# Reduce simulation duration
config.duration_ms = 10000  # 10 seconds instead of 60

# Reduce number of tasks
# Or increase time resolution (less granular but faster)
config.time_resolution_ms = 10.0
```

**Issue**: Out of memory
```bash
# Reduce metrics collection frequency
config.metrics.collect_interval_ms = 1000.0

# Reduce simulation duration
```

---

## Next Steps

1. **Modify Configuration**: Customize `configs/default_config.yaml` for your scenario
2. **Run Experiments**: Use scenario scripts in `experiments/` folder
3. **Analyze Results**: Open results in dashboard or analyze JSON files
4. **Extend Simulator**: Add custom schedulers, models, or node types
5. **Benchmark**: Compare with real-world deployment results

---

## Additional Resources

- [HEFT Scheduling Paper](https://doi.org/10.1109/TPDS.2002.1011184)
- [YOLO Detection Models](https://github.com/ultralytics/ultralytics)
- [Transformer Object Detection](https://github.com/facebookresearch/detr)
- [Edge Computing Survey](https://doi.org/10.1016/j.future.2019.04.020)

---

## Support

For issues or questions:
1. Check the README.md for architecture overview
2. Review configuration examples in `configs/`
3. Run test suite: `python -m pytest tests/`
4. Open an issue with:
   - Configuration file
   - Error traceback
   - Expected vs. actual behavior

Happy simulating! 🚀
