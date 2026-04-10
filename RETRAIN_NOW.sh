#!/bin/bash

# Quick Re-train Script with All Fixes Applied
# Run this to re-train the RL agent with improved reward function

set -e

echo "=========================================="
echo "RL Agent Re-training (With Fixes)"
echo "=========================================="
echo ""

cd "$(dirname "$0")"

# Check if virtual environment is activated
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "⚠️  Activating virtual environment..."
    source .venv/bin/activate
fi

echo "✓ Virtual environment active"
echo ""

# Prompt for degradation factor
echo "Select training mode:"
echo "  1) Quick test (100 episodes, no degradation) - ~1 hour"
echo "  2) Standard (200 episodes, moderate degradation) - ~2 hours ⭐ RECOMMENDED"
echo "  3) Full (300 episodes, moderate degradation) - ~3 hours"
echo "  4) Advanced (300 episodes, heavy degradation) - ~3 hours"
echo ""
read -p "Enter choice [1-4] (default: 2): " choice
choice=${choice:-2}

case $choice in
    1)
        EPISODES=100
        DEGRADE=0.0
        MODE="Quick Test"
        ;;
    2)
        EPISODES=200
        DEGRADE=0.5
        MODE="Standard (Recommended)"
        ;;
    3)
        EPISODES=300
        DEGRADE=0.5
        MODE="Full Training"
        ;;
    4)
        EPISODES=300
        DEGRADE=1.0
        MODE="Advanced (Heavy Degradation)"
        ;;
    *)
        echo "Invalid choice. Using default (2)."
        EPISODES=200
        DEGRADE=0.5
        MODE="Standard (Recommended)"
        ;;
esac

echo ""
echo "=========================================="
echo "Training Configuration:"
echo "=========================================="
echo "Mode:              $MODE"
echo "Episodes:          $EPISODES"
echo "Degradation:       $DEGRADE"
echo "Agent Type:        DQN"
echo "Output:            models/rl/"
echo ""
echo "Expected time:     ~$((EPISODES * 40 / 60)) minutes"
echo "=========================================="
echo ""

read -p "Start training? [Y/n]: " confirm
confirm=${confirm:-Y}

if [[ $confirm != [Yy]* ]]; then
    echo "Training cancelled."
    exit 0
fi

echo ""
echo "🚀 Starting training..."
echo ""

# Run training with fixes
python scripts/05_train_rl_agent.py \
    --data-csv data/interim/websites_with_counts_and_quality.csv \
    --agent-type dqn \
    --num-episodes $EPISODES \
    --degrade-states $DEGRADE \
    --max-steps 100 \
    --test-split 0.2 \
    --output-dir models/rl

echo ""
echo "=========================================="
echo "✅ Training Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Check results: cat models/rl/results_dqn.json"
echo "  2. View plots: open models/rl/training_curves_dqn.png"
echo "  3. Restart Flask: ./run_app.sh"
echo ""
echo "Generate publication plots:"
echo "  python scripts/07_visualize_results.py \\"
echo "      --results-json models/rl/results_dqn.json \\"
echo "      --output-dir reports/rl"
echo ""
echo "=========================================="
