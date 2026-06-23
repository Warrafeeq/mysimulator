"""
Streamlit-based interactive visualization dashboard for Edge Computing Simulator
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
import sys

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.core.config import load_config_from_yaml
from simulator.edge_simulator import EdgeComputingSimulator


def load_results(results_dir: str):
    """Load simulation results from directory."""
    results_path = Path(results_dir)
    
    results = {}
    
    # Load task metrics
    task_metrics_file = results_path / "task_metrics.json"
    if task_metrics_file.exists():
        with open(task_metrics_file) as f:
            results['task_metrics'] = json.load(f)
    
    # Load node metrics
    node_metrics_file = results_path / "node_metrics.json"
    if node_metrics_file.exists():
        with open(node_metrics_file) as f:
            results['node_metrics'] = json.load(f)
    
    # Load report
    report_file = results_path / "simulation_report.json"
    if report_file.exists():
        with open(report_file) as f:
            results['report'] = json.load(f)
    
    return results


def main():
    st.set_page_config(
        page_title="Edge Computing Simulator",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    st.title("🌐 Edge Computing Simulator Dashboard")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        mode = st.radio(
            "Select Mode:",
            ("Run Simulation", "View Results", "Compare Experiments")
        )
    
    # Main content
    if mode == "Run Simulation":
        run_simulation_page()
    elif mode == "View Results":
        view_results_page()
    else:
        compare_experiments_page()


def run_simulation_page():
    """Page for running simulations."""
    st.header("Run New Simulation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Configuration")
        config_file = st.file_uploader("Upload YAML config", type=["yaml", "yml"])
        
        if config_file:
            # Save uploaded file temporarily
            with open("temp_config.yaml", "wb") as f:
                f.write(config_file.getbuffer())
            
            try:
                config = load_config_from_yaml("temp_config.yaml")
                st.success("✓ Configuration loaded successfully")
                
                # Show configuration summary
                st.subheader("Configuration Summary")
                st.write(f"**Simulation Duration:** {config.duration_ms} ms")
                st.write(f"**Scheduler:** {config.scheduler.algorithm}")
                st.write(f"**Workload Rate:** {config.workload.mean_rate_fps} FPS")
                st.write(f"**Number of Nodes:** {len(config.topology.nodes)}")
                
            except Exception as e:
                st.error(f"Error loading configuration: {e}")
                return
    
    with col2:
        st.subheader("Simulation Parameters")
        
        duration_override = st.number_input(
            "Duration (ms)",
            value=60000,
            step=10000,
        )
        
        seed = st.number_input(
            "Random Seed",
            value=42,
            step=1,
        )
        
        if st.button("▶ Run Simulation", key="run_sim"):
            with st.spinner("Running simulation..."):
                try:
                    config.duration_ms = duration_override
                    simulator = EdgeComputingSimulator(config, random_seed=seed)
                    report = simulator.run_simulation()
                    simulator.export_results(output_dir="./results/latest/")
                    
                    st.success("✓ Simulation completed successfully!")
                    
                    # Display results
                    metrics = report.get("system_metrics", {})
                    
                    col_metrics = st.columns(4)
                    with col_metrics[0]:
                        st.metric("SLA Violations", f"{metrics.get('sla_violations', 0)}")
                    with col_metrics[1]:
                        st.metric("Mean Latency (ms)", f"{metrics.get('mean_e2e_latency_ms', 0):.2f}")
                    with col_metrics[2]:
                        st.metric("Throughput (FPS)", f"{metrics.get('mean_throughput_fps', 0):.2f}")
                    with col_metrics[3]:
                        st.metric("Mean mAP", f"{metrics.get('mean_accuracy_map', 0):.4f}")
                    
                except Exception as e:
                    st.error(f"Error running simulation: {e}")


def view_results_page():
    """Page for viewing simulation results."""
    st.header("View Simulation Results")
    
    results_dir = st.text_input(
        "Results Directory",
        value="./results/latest/",
    )
    
    if st.button("Load Results"):
        try:
            results = load_results(results_dir)
            
            if not results:
                st.warning("No results found in directory")
                return
            
            # Display metrics
            if 'report' in results:
                report = results['report']
                metrics = report.get('system_metrics', {})
                
                st.subheader("System Metrics Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Total Tasks",
                        metrics.get('total_tasks', 0),
                    )
                
                with col2:
                    st.metric(
                        "SLA Violations",
                        f"{metrics.get('sla_violations', 0)}",
                    )
                
                with col3:
                    st.metric(
                        "Violation Rate",
                        f"{metrics.get('sla_violation_rate', 0)*100:.2f}%",
                    )
                
                with col4:
                    st.metric(
                        "Load Balance",
                        f"{metrics.get('load_balance_index', 0):.4f}",
                    )
            
            # Task metrics chart
            if 'task_metrics' in results:
                st.subheader("Task Metrics")
                
                task_df = pd.DataFrame(results['task_metrics'])
                
                # Latency distribution
                fig_latency = go.Figure()
                fig_latency.add_trace(go.Histogram(
                    x=task_df['total_e2e_latency_ms'],
                    nbinsx=50,
                    name='Latency',
                ))
                fig_latency.update_layout(
                    title="Latency Distribution",
                    xaxis_title="End-to-End Latency (ms)",
                    yaxis_title="Count",
                    height=400,
                )
                st.plotly_chart(fig_latency, use_container_width=True)
                
                # Accuracy vs Latency scatter
                fig_scatter = px.scatter(
                    task_df,
                    x='total_e2e_latency_ms',
                    y='accuracy_map',
                    color='model_name',
                    title="Accuracy vs Latency",
                    labels={
                        'total_e2e_latency_ms': 'Latency (ms)',
                        'accuracy_map': 'mAP',
                    },
                    height=400,
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            # Node metrics timeline
            if 'node_metrics' in results:
                st.subheader("Node Metrics Over Time")
                
                node_data = results['node_metrics']
                
                for node_id, metrics_list in node_data.items():
                    df = pd.DataFrame(metrics_list)
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=df['timestamp_ms'],
                        y=df['cpu_utilization_pct'],
                        mode='lines',
                        name='CPU %',
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=df['timestamp_ms'],
                        y=df['gpu_utilization_pct'],
                        mode='lines',
                        name='GPU %',
                        yaxis='y2',
                    ))
                    
                    fig.update_layout(
                        title=f"Node {node_id} Utilization",
                        xaxis_title="Time (ms)",
                        yaxis_title="CPU Utilization (%)",
                        yaxis2=dict(title="GPU Utilization (%)", overlaying="y", side="right"),
                        height=400,
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"Error loading results: {e}")


def compare_experiments_page():
    """Page for comparing multiple experiments."""
    st.header("Compare Experiments")
    
    st.info("Upload multiple simulation results to compare performance across different configurations.")
    
    uploaded_files = st.file_uploader(
        "Upload simulation reports",
        type=["json"],
        accept_multiple_files=True,
    )
    
    if uploaded_files and st.button("Compare"):
        comparison_data = []
        
        for uploaded_file in uploaded_files:
            try:
                report = json.load(uploaded_file)
                metrics = report.get('system_metrics', {})
                metrics['experiment'] = uploaded_file.name
                comparison_data.append(metrics)
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {e}")
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            
            # Metrics comparison
            st.subheader("Metrics Comparison")
            st.dataframe(df[['experiment', 'mean_e2e_latency_ms', 'sla_violation_rate', 'mean_throughput_fps']], use_container_width=True)
            
            # Bar chart comparison
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=df['experiment'],
                y=df['mean_e2e_latency_ms'],
                name='Mean Latency (ms)',
            ))
            
            fig.update_layout(
                title="Latency Comparison",
                yaxis_title="Latency (ms)",
                height=400,
            )
            
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
