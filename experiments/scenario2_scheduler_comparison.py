#!/usr/bin/env python3
"""
Experiment runner for Scenario 2: Scheduler Comparison Under Load
"""

import sys
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.core.config import load_config_from_yaml, SimulationConfig
from simulator.edge_simulator import EdgeComputingSimulator


def run_scheduler_comparison(
    base_config_path: str,
    output_dir: str = "./results/scheduler_comparison/",
    schedulers: List[str] = None,
    load_levels: List[float] = None,
) -> Dict:
    """
    Compare multiple schedulers under varying load levels.
    
    Args:
        base_config_path: Path to base configuration
        output_dir: Output directory for results
        schedulers: List of scheduler names to compare
        load_levels: List of relative load levels (1.0 = base, 2.0 = 2x base)
    
    Returns:
        Comparison results dictionary
    """
    
    if schedulers is None:
        schedulers = ["fifo", "edf", "priority_queue", "heft", "dvfs"]
    
    if load_levels is None:
        load_levels = [1.0, 2.0, 3.0]
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load base configuration
    base_config = load_config_from_yaml(base_config_path)
    
    results = {
        "schedulers": schedulers,
        "load_levels": load_levels,
        "results": {},
    }
    
    print("="*70)
    print("SCHEDULER COMPARISON EXPERIMENT")
    print("="*70)
    print(f"\nSchedulers: {', '.join(schedulers)}")
    print(f"Load Levels: {load_levels}")
    print()
    
    # Run experiments
    for load_level in load_levels:
        print(f"\n{'='*70}")
        print(f"LOAD LEVEL: {load_level}x")
        print(f"{'='*70}\n")
        
        results["results"][f"load_{load_level}x"] = {}
        
        # Adjust task arrival rate based on load level
        base_rate = base_config.workload.mean_rate_fps
        adjusted_rate = base_rate * load_level
        
        for scheduler_name in schedulers:
            print(f"Running {scheduler_name} scheduler at {load_level}x load...")
            
            # Create modified config
            config = base_config.model_copy(deep=True)
            config.scheduler.algorithm = scheduler_name
            config.workload.mean_rate_fps = adjusted_rate
            
            try:
                # Run simulation
                simulator = EdgeComputingSimulator(config, random_seed=42)
                report = simulator.run_simulation()
                
                metrics = report.get("system_metrics", {})
                
                # Store results
                results["results"][f"load_{load_level}x"][scheduler_name] = {
                    "mean_latency_ms": metrics.get("mean_e2e_latency_ms", 0),
                    "p95_latency_ms": metrics.get("p95_latency_ms", 0),
                    "p99_latency_ms": metrics.get("p99_latency_ms", 0),
                    "sla_violation_rate": metrics.get("sla_violation_rate", 0),
                    "sla_violations": metrics.get("sla_violations", 0),
                    "mean_throughput_fps": metrics.get("mean_throughput_fps", 0),
                    "total_energy_joules": metrics.get("total_energy_joules", 0),
                    "energy_efficiency": metrics.get("energy_efficiency_tasks_per_joule", 0),
                    "load_balance_index": metrics.get("load_balance_index", 0),
                    "completed_tasks": metrics.get("completed_tasks", 0),
                }
                
                print(f"  [OK] Mean Latency: {metrics.get('mean_e2e_latency_ms', 0):.2f} ms")
                print(f"  [OK] SLA Violations: {metrics.get('sla_violations', 0)} ({metrics.get('sla_violation_rate', 0)*100:.2f}%)")
                print(f"  [OK] Completed: {metrics.get('completed_tasks', 0)} tasks\n")
                
            except Exception as e:
                print(f"  [ERROR] {e}\n")
                results["results"][f"load_{load_level}x"][scheduler_name] = {
                    "error": str(e)
                }
    
    # Save results
    results_file = output_path / "comparison_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("RESULTS SAVED")
    print(f"{'='*70}")
    print(f"\nResults saved to: {results_file}")
    
    # Generate summary
    print_summary(results)
    
    return results


def print_summary(results: Dict) -> None:
    """Print summary of comparison results."""
    
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}\n")
    
    for load_key in results["results"]:
        load_level = load_key.replace("load_", "").replace("x", "")
        print(f"\nLoad Level: {load_level}x")
        print("-" * 70)
        print(f"{'Scheduler':<20} {'Mean Lat (ms)':<15} {'SLA Viol %':<15} {'Throughput':<15}")
        print("-" * 70)
        
        load_results = results["results"][load_key]
        
        for scheduler, metrics in sorted(load_results.items()):
            if "error" in metrics:
                print(f"{scheduler:<20} {'ERROR':<15} {'':<15} {'':<15}")
            else:
                mean_lat = metrics.get("mean_latency_ms", 0)
                sla_viol = metrics.get("sla_violation_rate", 0) * 100
                throughput = metrics.get("mean_throughput_fps", 0)
                
                print(f"{scheduler:<20} {mean_lat:<15.2f} {sla_viol:<15.2f} {throughput:<15.2f}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run scheduler comparison experiment"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/default_config.yaml",
        help="Base configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/scheduler_comparison/",
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    run_scheduler_comparison(args.config, output_dir=args.output)


if __name__ == "__main__":
    main()
