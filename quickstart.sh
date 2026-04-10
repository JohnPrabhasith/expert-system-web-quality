#!/bin/bash

# Quick Start Script for RL-Based Website Quality Optimization
# This script demonstrates the complete workflow

set -e  # Exit on error

echo "=================================================="
echo "RL-Based Website Quality Optimization"
echo "Quick Start Demo"
echo "=================================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please run:"
    echo "   python -m venv .venv"
    echo "   source .venv/bin/activate"
    echo "   pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
source .venv/bin/activate

echo "✓ Virtual environment activated"
echo ""

# Check if data exists
if [ ! -f "data/interim/websites_with_counts_and_quality.csv" ]; then
    echo "⚠️  Training data not found. Skipping data extraction..."
    echo "   To generate data, run:"
    echo "   python scripts/01_build_csv1_from_urls.py --input-csv data/raw/urls.csv --output-csv data/interim/websites_with_counts_and_quality.csv"
    echo ""
fi

# Set Python path
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"

# Step 1: Train MLP (if not exists)
if [ ! -f "models/mlp.keras" ]; then
    echo "📊 Step 1: Training MLP Classifier..."
    python scripts/02_build_csv2_for_mlp.py
    python scripts/03_train_mlp.py
    echo "✓ MLP trained and saved to models/mlp.keras"
    echo ""
else
    echo "✓ MLP model already exists at models/mlp.keras"
    echo ""
fi

# Step 2: Train RL Agent
echo "🤖 Step 2: Training RL Agent (DQN)..."
echo "This will train for 300 episodes and compare against baselines..."
echo ""

python scripts/05_train_rl_agent.py \
    --data-csv data/interim/websites_with_counts_and_quality.csv \
    --agent-type dqn \
    --num-episodes 300 \
    --max-steps 100 \
    --test-split 0.2 \
    --output-dir models/rl

echo ""
echo "✓ RL agent trained and saved to models/rl/"
echo ""

# Step 3: Run Interactive Demo
echo "🎮 Step 3: Running Interactive Demo..."
echo ""

# Example with predefined counts
PYTHONPATH=src python scripts/06_rl_demo.py \
    --agent-path models/rl/dqn_agent \
    --agent-type dqn

echo ""
echo "=================================================="
echo "✅ Quick Start Complete!"
echo "=================================================="
echo ""
echo "Next Steps:"
echo ""
echo "1. View training results:"
echo "   - Check models/rl/results_dqn.json"
echo "   - View training plots in models/rl/"
echo ""
echo "2. Start web interface:"
echo "   ./run_app.sh"
echo "   (or: PYTHONPATH=src python app.py)"
echo "   Then open http://localhost:5001"
echo ""
echo "3. Analyze a specific website:"
echo "   python scripts/06_rl_demo.py \\"
echo "       --agent-path models/rl/dqn_agent \\"
echo "       --agent-type dqn \\"
echo "       --url https://example.com"
echo ""
echo "4. Train Q-Learning agent (alternative):"
echo "   python scripts/05_train_rl_agent.py \\"
echo "       --data-csv data/interim/websites_with_counts_and_quality.csv \\"
echo "       --agent-type qlearning \\"
echo "       --num-episodes 300"
echo ""
echo "=================================================="
