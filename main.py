#!/usr/bin/env python3
"""
Main script to run the Edge Computing Simulator.
"""

import argparse
import json
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator


def run_simulation(config_path: str, output_dir: str = "./results/") -> None:
    """
    Run a single simulation.
    
    Args:
        config_path: Path to YAML configuration file
        output_dir: Output directory for results
    """
    print(f"Loading configuration from {config_path}...")
    
    # Load configuration
    config = load_config_from_yaml(config_path)
    
    print(f"Simulation Configuration:")
    print(f"  Mode: {config.mode}")
    print(f"  Duration: {config.duration_ms} ms")
    print(f"  Scheduler: {config.scheduler.algorithm}")
    print(f"  Nodes: {len(config.topology.nodes)}")
    print()
    
    # Create simulator
    print("Initializing simulator...")
    simulator = EdgeComputingSimulator(config, random_seed=config.random_seed)
    
    # Print topology info
    print(f"Network Topology:")
    for node_config in config.topology.nodes:
        print(f"  {node_config.node_id}: {node_config.node_type.value} ({node_config.tier.value})")
    print()
    
    # Run simulation
    print("Running simulation...")
    report = simulator.run_simulation()
    
    # Print results
    print("\n" + "="*60)
    print("SIMULATION RESULTS")
    print("="*60)
    
    metrics = report.get("system_metrics", {})
    
    print(f"\nTotal Tasks: {metrics.get('total_tasks', 0)}")
    print(f"Completed Tasks: {metrics.get('completed_tasks', 0)}")
    print(f"SLA Violations: {metrics.get('sla_violations', 0)} ({metrics.get('sla_violation_rate', 0)*100:.2f}%)")
    
    print(f"\nLatency Statistics (ms):")
    print(f"  Mean: {metrics.get('mean_e2e_latency_ms', 0):.2f}")
    print(f"  P50: {metrics.get('p50_latency_ms', 0):.2f}")
    print(f"  P95: {metrics.get('p95_latency_ms', 0):.2f}")
    print(f"  P99: {metrics.get('p99_latency_ms', 0):.2f}")
    
    print(f"\nThroughput:")
    print(f"  Mean: {metrics.get('mean_throughput_fps', 0):.2f} FPS")
    print(f"  Peak: {metrics.get('peak_throughput_fps', 0):.2f} FPS")
    
    print(f"\nAccuracy:")
    print(f"  Mean mAP: {metrics.get('mean_accuracy_map', 0):.4f}")
    
    print(f"\nEnergy:")
    print(f"  Total: {metrics.get('total_energy_joules', 0):.2f} J")
    print(f"  Efficiency: {metrics.get('energy_efficiency_tasks_per_joule', 0):.4f} tasks/J")
    
    print(f"\nLoad Balance:")
    print(f"  Jain Index: {metrics.get('load_balance_index', 0):.4f}")
    print(f"  Offload Rate: {metrics.get('offload_rate', 0)*100:.2f}%")
    print(f"  Cloud Offload Rate: {metrics.get('cloud_offload_rate', 0)*100:.2f}%")
    
    print("\n" + "="*60)
    
    # Export results
    print(f"\nExporting results to {output_dir}...")
    simulator.export_results(output_dir=output_dir)
    
    # Save report
    report_path = Path(output_dir) / "simulation_report.json"
    with open(report_path, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, (dict, list)):
                return {k: convert_types(v) if isinstance(v, dict) else v for k, v in (obj.items() if isinstance(obj, dict) else enumerate(obj))}
            try:
                import numpy as np
                if isinstance(obj, (np.integer, np.floating)):
                    return obj.item()
            except:
                pass
            return obj
        
        json.dump(convert_types(report), f, indent=2, default=str)
    
    print(f"Report saved to {report_path}")
    print("\nSimulation complete!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Edge Computing Simulator for ML/DL/Transformer Object Detection"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/",
        help="Output directory for results",
    )
    
    args = parser.parse_args()
    
    # Check if config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    try:
        run_simulation(str(config_path), output_dir=args.output)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
