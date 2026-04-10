"""
Flask web application for Website Quality Analysis and RL-Based Optimization
"""
from __future__ import annotations

import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from website_quality_analyzer.features.extract_counts import (
    extract_subfactor_counts,
    ExtractConfig,
)
from website_quality_analyzer.labeling.expert_model import (
    SubfactorCounts,
    compute_q_web_and_grade,
)
from website_quality_analyzer.ml.model import build_paper_mlp
from website_quality_analyzer.rl.environment import WebsiteEnvironment, Action
from website_quality_analyzer.rl.agent import DQNAgent

app = Flask(__name__, template_folder="templates", static_folder="static")

# Global model holders
mlp_model = None
rl_agent = None


def load_models():
    """Load MLP and RL models."""
    global mlp_model, rl_agent
    
    # Load MLP model
    mlp_path = ROOT / "models" / "mlp.keras"
    if mlp_path.exists():
        mlp_model = build_paper_mlp()
        mlp_model.load_weights(str(mlp_path))
        print("✓ MLP model loaded")
    
    # Load RL agent
    rl_path = ROOT / "models" / "rl" / "dqn_agent"
    rl_meta_path = ROOT / "models" / "rl" / "dqn_agent_meta.npz"
    if rl_meta_path.exists():
        rl_agent = DQNAgent(state_dim=7, action_dim=8)
        rl_agent.load(str(rl_path))
        print("✓ RL agent loaded")


@app.route("/")
def index():
    """Main page."""
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """Analyze website quality."""
    data = request.json
    url = data.get("url", "").strip()
    
    if not url:
        return jsonify({"error": "URL is required"}), 400
    
    try:
        # Extract counts
        cfg = ExtractConfig(
            max_pages=10,
            max_links_per_page=80,
            timeout_seconds=20,
            check_assets=True,
            check_image_dimensions=False,
            max_seconds_per_site=30,
        )
        
        counts, debug = extract_subfactor_counts(url, cfg)
        
        if not debug.get("start_fetch_ok", False):
            return jsonify({"error": "Failed to fetch website"}), 400
        
        # Compute quality
        q_web, grade, per = compute_q_web_and_grade(counts)
        
        # Prepare response
        response = {
            "url": url,
            "counts": counts.as_feature_dict(),
            "quality": {
                "score": round(float(q_web), 4),
                "grade": grade.value,
                "subfactors": {k: round(v, 4) for k, v in per.items()},
            },
            "debug": debug,
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/optimize", methods=["POST"])
def optimize():
    """Get RL-based optimization recommendations."""
    data = request.json
    counts_dict = data.get("counts", {})
    
    if not counts_dict:
        return jsonify({"error": "Counts are required"}), 400
    
    try:
        # Parse counts
        counts = SubfactorCounts(
            missing_urls=int(counts_dict.get("missing_urls", 0)),
            missing_internal_hrefs=int(counts_dict.get("missing_internal_hrefs", 0)),
            missing_images=int(counts_dict.get("missing_images", 0)),
            missing_videos=int(counts_dict.get("missing_videos", 0)),
            missing_pdfs=int(counts_dict.get("missing_pdfs", 0)),
            missing_tables=int(counts_dict.get("missing_tables", 0)),
            missing_forms=int(counts_dict.get("missing_forms", 0)),
        )
        
        if rl_agent is None:
            # Demo mode: Use greedy heuristic instead
            print("⚠️  RL agent not loaded, using greedy heuristic for demo")
            
            # Greedy strategy: fix issues with highest count first
            env = WebsiteEnvironment(counts, max_steps=100)
            state = env.reset()
            initial_quality = env.current_quality
            steps = []
            
            while not env.done:
                # Greedy action: fix the issue with highest count
                state_array = env._state_to_array()
                if np.sum(state_array) == 0:
                    action = 7  # No-op
                else:
                    action = int(np.argmax(state_array))
                
                next_state, reward, done, info = env.step(action)
                
                steps.append({
                    "step": len(steps) + 1,
                    "action": Action.get_name(action),
                    "action_id": int(action),
                    "reward": round(float(reward), 4),
                    "quality": round(info["quality"], 4),
                    "grade": info["grade"],
                    "valid": info["valid_action"],
                    "state": env.current_state.as_feature_dict(),
                })
                
                state = next_state
            
            response = {
                "initial_quality": round(float(initial_quality), 4),
                "final_quality": round(float(env.current_quality), 4),
                "improvement": round(float(env.current_quality - initial_quality), 4),
                "total_reward": round(float(env.total_reward), 4),
                "num_steps": len(steps),
                "steps": steps,
                "mode": "demo",
                "note": "Using greedy heuristic. Train RL agent for better results: PYTHONPATH=src python scripts/05_train_rl_agent.py --data-csv data/interim/websites_with_counts_and_quality.csv --agent-type dqn --num-episodes 300"
            }
            
            return jsonify(response)
        
        # Simulate optimization
        env = WebsiteEnvironment(counts, max_steps=100)
        state = env.reset()
        
        initial_quality = env.current_quality
        steps = []
        
        while not env.done:
            action = rl_agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            
            steps.append({
                "step": len(steps) + 1,
                "action": Action.get_name(action),
                "action_id": int(action),
                "reward": round(float(reward), 4),
                "quality": round(info["quality"], 4),
                "grade": info["grade"],
                "valid": info["valid_action"],
                "state": env.current_state.as_feature_dict(),
            })
            
            state = next_state
        
        response = {
            "initial_quality": round(float(initial_quality), 4),
            "final_quality": round(float(env.current_quality), 4),
            "improvement": round(float(env.current_quality - initial_quality), 4),
            "total_reward": round(float(env.total_reward), 4),
            "num_steps": len(steps),
            "steps": steps,
        }
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        error_details = {
            "error": str(e),
            "type": type(e).__name__,
            "traceback": traceback.format_exc()
        }
        print(f"Error in /optimize endpoint: {error_details}")
        return jsonify({"error": str(e), "details": "Check server logs for more information"}), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "mlp_loaded": mlp_model is not None,
        "rl_loaded": rl_agent is not None,
    })


@app.route("/api/reports", methods=["GET"])
def get_reports():
    import json
    reports_dir = ROOT / "reports"
    
    metrics = {}
    if (reports_dir / "metrics.json").exists():
        with open(reports_dir / "metrics.json", "r") as f:
            metrics = json.load(f)
            
    clf_report = ""
    if (reports_dir / "classification_report.txt").exists():
        with open(reports_dir / "classification_report.txt", "r") as f:
            clf_report = f.read()
            
    return jsonify({
        "metrics": metrics,
        "classification_report": clf_report,
        "images": {
            "confusion_matrix": "/static/reports/confusion_matrix.png",
            "action_distribution": "/static/reports/action_distribution.png",
            "baseline_comparison": "/static/reports/baseline_comparison.png",
            "training_convergence": "/static/reports/training_convergence.png"
        }
    })

if __name__ == "__main__":
    print("Loading models...")
    load_models()
    print("\nStarting Flask server...")
    app.run(host="0.0.0.0", port=5001, debug=True)
