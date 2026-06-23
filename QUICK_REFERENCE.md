# Edge Computing Simulator - Quick Reference Card

## 📋 Project Overview

A comprehensive discrete-event simulation framework for edge computing deployments executing ML/DL/Transformer object detection tasks on heterogeneous infrastructure.

---

## 🚀 Quick Start (5 minutes)

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run simulation
python main.py

# 3. View results
streamlit run simulator/visualization/dashboard.py
```

---

## 📁 Key Files

| File | Purpose |
|------|---------|
| `main.py` | Entry point - run simulations |
| `configs/default_config.yaml` | Simulation configuration |
| `simulator/edge_simulator.py` | Integrated simulator |
| `experiments/scenario2_scheduler_comparison.py` | Scheduler comparison |
| `simulator/visualization/dashboard.py` | Interactive dashboard |

---

## 🔧 Configuration Quick Reference

```yaml
simulation:
  mode: synthetic              # trace_driven, live_feed, monte_carlo
  duration_ms: 60000         # Simulation duration
  
topology:
  nodes:
    - node_id: edge_01
      node_type: accelerated  # nano, micro, standard, accelerated
      tier: edge              # iot, edge, fog, cloud
      
scheduler:
  algorithm: adaptive         # fifo, edf, heft, dvfs, adaptive
  offload_strategy: adaptive  # never, always, adaptive
  
workload:
  mean_rate_fps: 30.0        # Tasks per second
  arrival_pattern: poisson   # poisson, bursty, markovian
```

---

## 📊 Available Components

### Schedulers (6 algorithms)
- FIFO - First-In-First-Out baseline
- EDF - Earliest Deadline First
- Priority Queue - Priority-weighted
- HEFT - Heterogeneous Earliest Finish Time
- DVFS - Energy-aware
- Adaptive - Network-aware offloading

### Models (11 profiles)
**ML**: HOG+SVM, Haar Cascade  
**DL**: YOLOv5n, YOLOv8n/s, SSD, EfficientDet  
**Transformer**: DETR, DINO, RT-DETR

### Node Types
- Nano (0.5-4 cores, no GPU)
- Micro (2-4 cores, optional GPU)
- Standard (8-16 cores, GPU)
- Accelerated (4+ cores, GPU, 8+ GB RAM)

---

## 📈 Key Metrics

- **Latency**: End-to-end (ms)
- **Throughput**: Tasks per second (FPS)
- **Accuracy**: Mean Average Precision (mAP)
- **Energy**: Joules consumed
- **SLA Compliance**: % tasks meeting deadline
- **Load Balance**: Jain Fairness Index (0-1)

---

## 💻 Python Examples

### Run Single Simulation
```python
from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator

config = load_config_from_yaml("configs/default_config.yaml")
sim = EdgeComputingSimulator(config)
report = sim.run_simulation()
sim.export_results()
```

### Compare Schedulers
```python
schedulers = ["fifo", "edf", "heft", "adaptive"]
for sched in schedulers:
    config.scheduler.algorithm = sched
    sim = EdgeComputingSimulator(config)
    report = sim.run_simulation()
    print(f"{sched}: {report['system_metrics']['mean_e2e_latency_ms']:.2f} ms")
```

### Test Energy Impact
```python
config.scheduler.energy_aware = True
config.topology.nodes[0].power.battery_capacity_mah = 5000
sim = EdgeComputingSimulator(config)
report = sim.run_simulation()
```

---

## 🎯 Common Tasks

### Task 1: Run Scheduler Comparison
```bash
python experiments/scenario2_scheduler_comparison.py --config configs/default_config.yaml
```

### Task 2: Compare Different Load Levels
```python
for load in [1.0, 2.0, 5.0]:
    config.workload.mean_rate_fps *= load
    sim = EdgeComputingSimulator(config)
    sim.run_simulation()
```

### Task 3: Evaluate Different Models
```python
models = ["yolov8n", "efficientdet_d0", "rtdetr_r50"]
for model in models:
    config.models.active[0].name = model
    sim = EdgeComputingSimulator(config)
    sim.run_simulation()
```

### Task 4: View Results
```bash
# Interactive dashboard
streamlit run simulator/visualization/dashboard.py

# Or analyze JSON
import json
with open("results/latest/simulation_report.json") as f:
    report = json.load(f)
```

---

## 🔍 Troubleshooting

| Issue | Solution |
|-------|----------|
| ImportError | `pip install -r requirements.txt` |
| Configuration error | Check YAML syntax, use tabs not spaces |
| Slow simulation | Reduce duration_ms or increase time_resolution_ms |
| Out of memory | Reduce metrics collection interval |

---

## 📚 Documentation

- **README.md** - Project overview
- **GETTING_STARTED.md** - Detailed quick start
- **ARCHITECTURE.md** - System design
- **IMPLEMENTATION_SUMMARY.md** - What was built

---

## 🧪 Run Tests

```bash
# Unit tests
python -m pytest tests/test_simulator.py -v

# Run specific test
python -m pytest tests/test_simulator.py::TestEdgeNode -v
```

---

## 📦 Project Structure

```
Mysimulator/
├── simulator/              # Main package (core engine)
├── experiments/            # Scenario scripts
├── tests/                  # Unit tests
├── configs/                # Configuration files
├── results/                # Output directory
├── main.py                 # Entry point
└── requirements.txt        # Dependencies
```

---

## 🎓 Architecture Overview

```
Simulation Engine
  ↓
  ├─→ Topology (Nodes + Network)
  ├─→ Scheduler (Task placement)
  ├─→ Models (Profiling)
  ├─→ Workload (Task generation)
  └─→ Metrics (Collection & analysis)
       ↓
       Export Results (JSON/CSV)
       ↓
       Dashboard (Visualization)
```

---

## 📊 Output Files

Saved in specified output directory:

- `task_metrics.json` - Per-task statistics
- `node_metrics.json` - Per-node time-series
- `simulation_report.json` - Aggregate metrics
- `comparison_results.json` - Scheduler comparison

---

## 🔗 Key Interfaces

### Create Custom Scheduler
```python
from simulator.scheduling import BaseScheduler

class MyScheduler(BaseScheduler):
    def schedule(self, task, current_time_ms):
        # Your scheduling logic
        return target_node, OffloadDecision.LOCAL
```

### Add Custom Model
```python
from simulator.models import ModelRegistry

registry = ModelRegistry()
registry.register_dl_model(my_model_profile)
```

---

## 📞 Support

- See README.md for architecture overview
- See GETTING_STARTED.md for detailed setup
- Check test cases for usage examples
- Review configuration examples for options

---

## ⚡ Performance Tips

1. Reduce simulation duration for quick tests
2. Increase time_resolution_ms for faster execution
3. Use simple topologies for algorithm testing
4. Cache configuration objects across runs
5. Run Monte Carlo trials in parallel

---

## 🚀 Next Steps

1. **Read**: GETTING_STARTED.md (5 min)
2. **Configure**: Customize configs/default_config.yaml
3. **Run**: `python main.py`
4. **Analyze**: Open dashboard with Streamlit
5. **Extend**: Add custom schedulers or models

---

*For complete documentation, see the README and other .md files in the project root.*

**Version**: 0.1.0  
**Status**: Production-Ready  
**Created**: January 2025
