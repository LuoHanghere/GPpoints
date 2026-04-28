
import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add current directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Try importing from optimize package
try:
    from optimize.select_points_dopt import (
        load_nodes,
        select_interior_candidates,
        dopt_select,
        ensure_cov_feather,
        DEVICE,
        DTYPE
    )
except ImportError:
    # Fallback if running from src root
    sys.path.append(os.path.join(current_dir, 'optimize'))
    from optimize.select_points_dopt import (
        load_nodes,
        select_interior_candidates,
        dopt_select,
        ensure_cov_feather,
        DEVICE,
        DTYPE
    )

def main():
    print("Initializing infadd.py...")
    
    # --- Configuration ---
    PROJECT_ROOT = os.path.dirname(current_dir)
    NODES_PATH = os.path.join(PROJECT_ROOT, "nodes.csv")
    COV_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields_cov.feather")
    
    NOISE_VAR = 0.01
    MAX_POINTS = 10
    MARGIN = 0.2
    
    print(f"Loading nodes from: {NODES_PATH}")
    try:
        nodes = load_nodes(NODES_PATH)
    except Exception as e:
        print(f"Error loading nodes: {e}")
        return

    # Ensure Cov Feather
    cov_path = ensure_cov_feather(COV_PATH)
    
    # Select Candidates
    candidate_idx = select_interior_candidates(nodes, margin=MARGIN)
    print(f"Candidates found: {len(candidate_idx)}")
    
    # --- D-opt Selection ---
    print("Running D-opt selection...")
    sel_D, gains_D, total_D = dopt_select(
        nodes=nodes,
        candidate_idx=candidate_idx,
        num_points=MAX_POINTS,
        noise_var=NOISE_VAR,
        cov_path=cov_path,
        criterion='D'
    )
    
    # --- A-opt Selection ---
    print("Running A-opt selection...")
    sel_A, gains_A, total_A = dopt_select(
        nodes=nodes,
        candidate_idx=candidate_idx,
        num_points=MAX_POINTS,
        noise_var=NOISE_VAR,
        cov_path=cov_path,
        criterion='A'
    )

    # Prepare results
    results = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "noise_variance": NOISE_VAR,
        "max_points": MAX_POINTS,
        "d_opt": {
            "selected_indices": sel_D.cpu().tolist(),
            "info_gains": gains_D,
            "total_info_gain": total_D
        },
        "a_opt": {
            "selected_indices": sel_A.cpu().tolist(),
            "info_gains": gains_A,
            "total_info_gain": total_A
        }
    }
    
    # Save to JSON
    output_dir = os.path.join(current_dir, "infadd_output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    json_path = os.path.join(output_dir, "infadd_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}")
    
    # --- Plotting ---
    # Plot Info Gain vs Steps
    # Using paper style
    try:
        from plot_npoints import setup_paper_style
        setup_paper_style()
    except ImportError:
        # Fallback minimal style
        pass
        
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    
    steps = range(1, MAX_POINTS + 1)
    
    ax.plot(steps, gains_D, 'r-o', markersize=4, linewidth=1, label='D-opt 增益')
    ax.plot(steps, gains_A, 'g-s', markersize=4, linewidth=1, label='A-opt 增益')
    
    ax.set_xlabel("选点步骤 / 步")
    ax.set_ylabel("信息增益 / nats")
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False)
    ax.set_xticks(steps)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "info_gain_vs_steps.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Plot saved to {plot_path}")
    plt.close()

if __name__ == "__main__":
    main()
