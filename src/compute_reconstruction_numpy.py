
import os
import json
import numpy as np
import pandas as pd
import sys

def compute_reconstruction():
    print("Initializing reconstruction (NumPy)...")
    
    # --- Configuration ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(current_dir)
    
    NODES_PATH = os.path.join(PROJECT_ROOT, "nodes.csv")
    TRUE_PATH = os.path.join(PROJECT_ROOT, "temperature_data.csv")
    PRIOR_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields.csv")
    COV_PATH = os.path.join(PROJECT_ROOT, "reconstructed_fields_cov.feather")
    JSON_PATH = os.path.join(current_dir, "infadd_output", "infadd_results.json")
    
    OUTPUT_FILE = os.path.join(current_dir, "reconstruction_data.npz")
    
    # Params
    NUM_POINTS = 5
    NOISE_VAR = 0.01 # From infadd.py
    NOISE_STD = np.sqrt(NOISE_VAR)
    
    # --- Load Data ---
    print("Loading data...")
    # Nodes
    nodes = pd.read_csv(NODES_PATH, header=None).values[:, :3]
    N = nodes.shape[0]
    print(f"Nodes: {N}")
    
    # True Field
    if not os.path.exists(TRUE_PATH):
        print(f"Warning: True field not found at {TRUE_PATH}, using Prior as dummy True.")
        true_field = pd.read_csv(PRIOR_PATH, header=None).values.flatten()
    else:
        true_field = pd.read_csv(TRUE_PATH, header=None).values.flatten()
        
    # Prior Mean
    prior_mean = pd.read_csv(PRIOR_PATH, header=None).values.flatten()
    
    # Selected Indices
    if not os.path.exists(JSON_PATH):
        print(f"Error: JSON results not found at {JSON_PATH}")
        return
        
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        res_data = json.load(f)
        
    sel_indices = res_data.get("d_opt", {}).get("selected_indices", [])
    if len(sel_indices) < NUM_POINTS:
        print(f"Warning: Found {len(sel_indices)} points, requested {NUM_POINTS}.")
        obs_indices = np.array(sel_indices, dtype=int)
    else:
        obs_indices = np.array(sel_indices[:NUM_POINTS], dtype=int)
        
    print(f"Selected Indices: {obs_indices}")
    
    # --- Load Covariance Parts ---
    print("Loading Covariance (K_ao)...")
    # Load columns corresponding to obs_indices
    col_names = [str(i) for i in obs_indices]
    print(f"Requesting columns: {col_names}")
    try:
        df_K_ao = pd.read_feather(COV_PATH, columns=col_names)
        print(f"Loaded DF shape: {df_K_ao.shape}")
        print(f"Loaded DF columns: {df_K_ao.columns.tolist()}")
    except Exception as e:
        print(f"Error reading feather columns: {e}")
        # Fallback: read all and select? No, too big.
        return

    # Reorder columns to match obs_indices order
    # Note: read_feather might return columns in file order, or unsorted.
    # We need them exactly in order of col_names (which matches obs_indices)
    try:
        # Check if columns are integers
        if pd.api.types.is_integer_dtype(df_K_ao.columns):
            # Use integer indices
            df_K_ao = df_K_ao[obs_indices]
        else:
            # Use string indices
            df_K_ao = df_K_ao[col_names]
    except KeyError as e:
        print(f"Re-indexing failed: {e}")
        print("Available columns:", df_K_ao.columns)
        return
        
    K_ao = df_K_ao.values # (N, m)
    
    print("Loading Prior Variance (Diagonal of K)...")
    # Read diagonal in chunks to save memory
    prior_var = np.zeros(N)
    chunk_size = 2000
    
    for start_col in range(0, N, chunk_size):
        end_col = min(start_col + chunk_size, N)
        cols = [str(i) for i in range(start_col, end_col)]
        
        # Read chunk
        df_chunk = pd.read_feather(COV_PATH, columns=cols)
        chunk_vals = df_chunk.values # (N, chunk_size)
        
        # Extract diagonal elements for this chunk
        for j in range(end_col - start_col):
            global_idx = start_col + j
            prior_var[global_idx] = chunk_vals[global_idx, j]
            
        if start_col % 10000 == 0:
            print(f"  Processed diagonal up to {start_col}...")
            
    print("Prior Variance loaded.")
    
    # --- Compute Reconstruction ---
    print("Computing GP Posterior...")
    
    # Observations
    obs_values = true_field[obs_indices]
    # Add noise? Usually we reconstruct from noisy observations.
    # Let's add random noise to simulate real scenario
    np.random.seed(42)
    noise = np.random.randn(len(obs_values)) * NOISE_STD
    y_obs = obs_values + noise
    
    # K_oo (m, m)
    # We can extract it from K_ao (rows corresponding to obs_indices)
    # K_ao is already (N, m) with columns corresponding to obs_indices in order.
    K_oo = K_ao[obs_indices, :] # (m, m)
    
    # Add noise to diagonal
    K_oo_noise = K_oo + (NOISE_VAR * np.eye(len(obs_indices)))
    
    # Cholesky
    try:
        L = np.linalg.cholesky(K_oo_noise)
        # Alpha
        y_tilde = y_obs - prior_mean[obs_indices]
        # Solve L * z = y_tilde
        z = np.linalg.solve(L, y_tilde)
        # Solve L.T * alpha = z
        alpha = np.linalg.solve(L.T, z)
        
        # Posterior Mean
        post_mean = prior_mean + K_ao @ alpha
        
        # Posterior Variance
        # Var = Prior_Var - sum( (L^-1 K_ao.T)^2 )
        # Compute V = L^-1 K_ao.T
        # K_ao.T is (m, N)
        # Solve L * V = K_ao.T
        V = np.linalg.solve(L, K_ao.T) # (m, N)
        
        # Sum of squares of columns of V
        # V is (m, N), we sum over axis 0 (m)
        reduced_var = np.sum(V**2, axis=0) # (N,)
        
        post_var = prior_var - reduced_var
        
        # Sanity check: Variance shouldn't be negative
        post_var = np.maximum(post_var, 0)
        post_std = np.sqrt(post_var)
        
    except np.linalg.LinAlgError:
        print("Error: Cholesky decomposition failed. Matrix might not be positive definite.")
        return

    # --- Save Results ---
    print(f"Saving results to {OUTPUT_FILE}...")
    np.savez(OUTPUT_FILE, 
             nodes=nodes,
             true_field=true_field,
             post_mean=post_mean,
             post_std=post_std,
             obs_indices=obs_indices,
             obs_values=y_obs
             )
    print("Done.")

if __name__ == "__main__":
    compute_reconstruction()
