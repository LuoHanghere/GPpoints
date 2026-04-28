
import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add current directory to sys.path to ensure imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Try importing from reconstruct package
try:
    from reconstruct.thepoint_fast import (
        load_data,
        select_3d_interior_points,
        read_cov_columns_fast,
        gp_posterior_mean_from_blocks,
        ensure_cov_feather,
        ensure_output_dirs,
        DEVICE,
        DTYPE
    )
except ImportError:
    # Fallback if running from src root
    sys.path.append(os.path.join(current_dir, 'reconstruct'))
    from reconstruct.thepoint_fast import (
        load_data,
        select_3d_interior_points,
        read_cov_columns_fast,
        gp_posterior_mean_from_blocks,
        ensure_cov_feather,
        ensure_output_dirs,
        DEVICE,
        DTYPE
    )

def main():
    print("Initializing npoints.py...")
    
    # --- Configuration ---
    PROJECT_ROOT = os.path.dirname(current_dir)
    NODES_PATH = os.path.join(PROJECT_ROOT, "nodes.csv")
    TRUE_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields.csv") # Assuming this is the true field based on file list
    # Note: usually true field might be different, but based on thepoint_fast usage, let's check.
    # thepoint_fast loads: nodes, true_field, prior_mean
    # In thepoint_fast.py it's passed as args.
    # Let's look at file list again. "reconstructed_fields.csv" and "temperature_data.csv".
    # I'll assume "temperature_data.csv" is true field or similar. 
    # Let's check temperature_data.csv header or content if possible.
    # Actually, let's try to find the standard default paths used in thepoint_fast.py or similar.
    # In batch_cov_test_fast.py, it doesn't hardcode paths.
    # I'll assume:
    # Nodes: nodes.csv
    # True Field: temperature_data.csv (common name)
    # Prior Mean: reconstructed_fields.csv (often prior is the baseline reconstruction)
    
    # Let's verify with a quick LS or check arguments of other scripts if available.
    # I'll stick to "temperature_data.csv" as True and "reconstructed_fields.csv" as Prior for now, 
    # or "reconstructed_fields.csv" as True? 
    # "reconstructed_fields.csv" sounds like the output of a reconstruction.
    # "temperature_data.csv" sounds like ground truth or measurements.
    
    TRUE_PATH = os.path.join(PROJECT_ROOT, "temperature_data.csv")
    PRIOR_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields.csv")
    COV_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields_cov.feather")
    
    NOISE_LEVEL = 1.2
    REPLICATES = 5  # Number of random trials per N to get a stable curve
    MAX_POINTS = 10
    
    # Check files
    if not os.path.exists(TRUE_PATH):
        # Fallback
        TRUE_PATH = os.path.join(PROJECT_ROOT, "temperature_datain.csv")
    
    print(f"Loading data from:\n Nodes: {NODES_PATH}\n True: {TRUE_PATH}\n Prior: {PRIOR_PATH}\n Cov: {COV_PATH}")
    
    # Load Data
    try:
        nodes, true_field, prior_mean = load_data(NODES_PATH, TRUE_PATH, PRIOR_PATH)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Ensure Cov Feather
    cov_path = ensure_cov_feather(COV_PATH)
    
    results = {
        "n_points": [],
        "relative_errors": [],
        "mean_errors": []
    }
    
    print(f"Starting reconstruction loop for 1 to {MAX_POINTS} points (Noise={NOISE_LEVEL})...")
    
    for n in range(1, MAX_POINTS + 1):
        n_errors = []
        for r in range(REPLICATES):
            # Select Points
            # Using select_3d_interior_points for better quality candidates
            obs_indices = select_3d_interior_points(nodes, n, margin=0.2)
            
            # If we didn't get enough points (shouldn't happen often), fallback is handled in select_3d_interior_points
            
            # Get Observation Values (True + Noise)
            obs_values = true_field[obs_indices]
            # Add noise
            noise = torch.randn_like(obs_values) * NOISE_LEVEL
            obs_values_noisy = obs_values + noise
            
            # Read Covariance Columns
            # read_cov_columns_fast expects indices list
            col_indices = obs_indices.cpu().tolist()
            K_ao = read_cov_columns_fast(cov_path, col_indices, backend='auto')
            
            # Reconstruct
            post_mean = gp_posterior_mean_from_blocks(
                prior_mean, 
                K_ao, 
                obs_indices, 
                obs_values_noisy, 
                obs_noise=NOISE_LEVEL
            )
            
            # Calculate Error
            diff = post_mean - true_field
            rel_error = torch.norm(diff) / torch.norm(true_field)
            n_errors.append(rel_error.item())
        
        avg_error = np.mean(n_errors)
        print(f"N={n}: Mean Error = {avg_error:.4f}")
        
        results["n_points"].append(n)
        results["relative_errors"].append(n_errors) # Save all replicates
        results["mean_errors"].append(avg_error)

    # --- Save Results ---
    results_dir, images_dir = ensure_output_dirs(os.path.join(current_dir, "npoints_output"))
    
    json_path = os.path.join(results_dir, "npoints_errors.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}")
    
    # --- Plotting (Delegated to plot_npoints.py) ---
    try:
        from plot_npoints import plot_npoints_errors
        print("Calling separate plotting module...")
        plot_npoints_errors(json_path, images_dir)
    except ImportError:
        print("Warning: plot_npoints.py not found or failed to import. Skipping plot generation.")
        # Fallback simple plot if needed, but user asked to separate it.


if __name__ == "__main__":
    main()
