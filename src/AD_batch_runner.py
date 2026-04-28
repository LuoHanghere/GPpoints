
import os
import sys

# Fix for OpenMP - Set before any other imports that might use OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Import Torch FIRST to avoid DLL conflicts with NumPy/Pandas
try:
    import torch
except ImportError as e:
    print(f"Error importing Torch at startup: {e}")
    sys.exit(1)
except OSError as e:
    print(f"OSError importing Torch at startup (DLL failed): {e}")
    sys.exit(1)

import json
import numpy as np
import pandas as pd
import time
import argparse

def main():
    print("Initializing Batch Analysis (Torch Process)...")
    
    # Configuration
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    nodes_path = os.path.join(project_root, "nodes.csv")
    true_path = os.path.join(project_root, "temperature_data.csv")
    prior_path = os.path.join(project_root, "reconstructed_fields.csv")
    cov_path = os.path.join(project_root, "reconstructed_fields_cov.feather")
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--output", type=str, default=os.path.join(current_dir, "AD_batch_results.json"))
    args = parser.parse_args()
    
    # Imports
    try:
        import torch
        from optimize.select_points_dopt import (
            load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
        )
    except ImportError as e:
        # Try appending path
        sys.path.append(os.path.join(current_dir, "optimize"))
        import torch
        from optimize.select_points_dopt import (
            load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
        )
    except OSError as e:
        print(f"Error importing Torch: {e}")
        sys.exit(1)

    print("Loading Data...")
    df_nodes = pd.read_csv(nodes_path, header=None)
    nodes_np = df_nodes.values[:, :3]
    n_nodes = nodes_np.shape[0]
    
    if os.path.exists(true_path):
        true_field = pd.read_csv(true_path, header=None).values.flatten()
    else:
        print("Warning: True field not found, using Prior.")
        true_field = pd.read_csv(prior_path, header=None).values.flatten()
        
    prior_mean = pd.read_csv(prior_path, header=None).values.flatten()
    
    # Load Prior Variance
    print("Loading Prior Variance...")
    prior_var = np.zeros(n_nodes, dtype=np.float32)
    chunk_size = 5000
    try:
        for start_col in range(0, n_nodes, chunk_size):
            end_col = min(start_col + chunk_size, n_nodes)
            cols = [str(i) for i in range(start_col, end_col)]
            df_chunk = pd.read_feather(cov_path, columns=cols)
            chunk_vals = df_chunk.values
            for j in range(end_col - start_col):
                prior_var[start_col + j] = chunk_vals[start_col + j, j]
    except Exception as e:
        print(f"Error loading diagonal: {e}")
        sys.exit(1)

    # Parameters
    NUM_POINTS = 5
    NOISE_VAR = 0.01
    MARGIN = float(args.margin)
    NUM_RUNS = 10
    
    print(f"Running Selection (Margin={MARGIN})...")
    nodes_tensor = load_nodes(nodes_path)
    candidate_idx = select_interior_candidates(nodes_tensor, margin=MARGIN)
    cov_feather = ensure_cov_feather(cov_path)
    
    print("  D-opt...")
    sel_D_tensor, _, _ = dopt_select(
        nodes=nodes_tensor, candidate_idx=candidate_idx, num_points=NUM_POINTS,
        noise_var=NOISE_VAR, cov_path=cov_feather, criterion='D'
    )
    sel_D = sel_D_tensor.cpu().numpy()
    
    print("  A-opt...")
    sel_A_tensor, _, _ = dopt_select(
        nodes=nodes_tensor, candidate_idx=candidate_idx, num_points=NUM_POINTS,
        noise_var=NOISE_VAR, cov_path=cov_feather, criterion='A'
    )
    sel_A = sel_A_tensor.cpu().numpy()
    
    # Reconstruction Loop
    def run_optimization_loop(method_name, criterion):
        print(f"Running 10 optimization runs for {method_name}...")
        results = []
        
        # Load covariance feather path once
        cov_feather = ensure_cov_feather(cov_path)
        
        for i in range(NUM_RUNS):
            print(f"  Run {i+1}/{NUM_RUNS}...")
            
            # Set seed for reproducibility of selection (random tie-break) AND noise
            # We want different selections, so we use the loop index as seed
            seed = i
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            # 1. Select Points (using random tie-break to explore different layouts)
            # Note: We use tie_break='random' to generate varied layouts as requested
            sel_tensor, _, _ = dopt_select(
                nodes=nodes_tensor, 
                candidate_idx=candidate_idx, 
                num_points=NUM_POINTS,
                noise_var=NOISE_VAR, 
                cov_path=cov_feather, 
                criterion=criterion,
                tie_break='random'
            )
            indices = sel_tensor.cpu().numpy().astype(int)
            
            # Get Coordinates
            coords = nodes_np[indices].tolist()
            
            # 2. Reconstruct (Evaluate)
            col_names = [str(idx) for idx in indices]
            
            # Read covariance sub-matrix
            # We need to handle the feather reading carefully
            try:
                df_K = pd.read_feather(cov_path, columns=col_names)
                if pd.api.types.is_integer_dtype(df_K.columns):
                    df_K = df_K[indices]
                else:
                    df_K = df_K[col_names]
                K_ao = df_K.values
                K_oo = K_ao[indices, :]
            except Exception as e:
                print(f"    Error reading covariance for indices {indices}: {e}")
                continue

            K_oo_noise = K_oo + NOISE_VAR * np.eye(len(indices))
            
            try:
                L = np.linalg.cholesky(K_oo_noise)
            except np.linalg.LinAlgError:
                print(f"    Error: Cholesky failed for run {i+1}")
                results.append({
                    "run_id": i + 1,
                    "error": "Cholesky failed"
                })
                continue

            obs_values = true_field[indices]
            noise_std = np.sqrt(NOISE_VAR)
            
            # Generate noisy observations
            y_obs = obs_values + np.random.randn(len(indices)) * noise_std
            
            y_tilde = y_obs - prior_mean[indices]
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tilde))
            post_mean = prior_mean + K_ao @ alpha
            
            abs_err = np.abs(post_mean - true_field)
            rel_err = np.mean(abs_err / (np.abs(true_field) + 1e-6))
            
            results.append({
                "run_id": i + 1,
                "selected_indices": indices.tolist(),
                "selected_coords": coords,
                "relative_error": float(rel_err)
            })
            
        return results

    d_runs = run_optimization_loop("D-opt", 'D')
    a_runs = run_optimization_loop("A-opt", 'A')
    
    output_data = {
        "d_opt": d_runs,
        "a_opt": a_runs
    }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Batch analysis saved to {args.output}")

if __name__ == "__main__":
    main()
