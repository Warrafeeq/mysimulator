#!/usr/bin/env python3
"""
Setup script for Edge Computing Simulator
"""

import os
import sys
from pathlib import Path
import subprocess

def check_python_version():
    """Check if Python 3.11+ is installed."""
    if sys.version_info < (3, 11):
        print(f"❌ Python 3.11+ required, but you have {sys.version}")
        sys.exit(1)
    print(f"✓ Python {sys.version.split()[0]} detected")

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        sys.exit(1)

def create_directories():
    """Create necessary directories."""
    print("\n📁 Creating project directories...")
    
    dirs = [
        "results",
        "data",
        "configs",
        "logs",
    ]
    
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"  ✓ {dir_name}/")

def verify_installation():
    """Verify that all components are installed correctly."""
    print("\n🔍 Verifying installation...")
    
    try:
        import simulator
        import yaml
        import numpy as np
        import pandas as pd
        import plotly
        import streamlit
        
        print("✓ All core packages imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    """Run setup process."""
    print("=" * 60)
    print("Edge Computing Simulator - Setup")
    print("=" * 60)
    
    # Check Python version
    check_python_version()
    
    # Install dependencies
    install_dependencies()
    
    # Create directories
    create_directories()
    
    # Verify installation
    if not verify_installation():
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✅ Setup completed successfully!")
    print("=" * 60)
    
    print("\n📚 Next steps:")
    print("  1. Read GETTING_STARTED.md for a quick introduction")
    print("  2. Review configs/default_config.yaml for configuration options")
    print("  3. Run: python main.py")
    print("  4. View results in: ./results/")
    print("\n  For interactive dashboard:")
    print("  streamlit run simulator/visualization/dashboard.py")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
