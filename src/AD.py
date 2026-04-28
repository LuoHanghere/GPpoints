
import sys
import os
import subprocess
import json
import time

# Fix for OpenMP conflict (often causes WinError 1114 with Torch/Numpy)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add current directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
project_root = os.path.dirname(current_dir)

TEMP_DATA_PATH = os.path.join(current_dir, "temp_AD_data.npz")
OUTPUT_DIR = os.path.join(current_dir, "vtk_output")

def main():
    # If no args, run the full pipeline
    if len(sys.argv) == 1:
        print("=== AD.py: Optimal Sensor Placement & Reconstruction Analysis ===")
        
        # Step 1: Calculation (uses Torch)
        print("\n--- Step 1: Calculation (Torch) ---")
        ret = subprocess.call([sys.executable, __file__, "--calc"])
        if ret != 0:
            print("Calculation failed.")
            sys.exit(ret)
            
        # Step 2: Export (uses PyVista)
        print("\n--- Step 2: Export (PyVista) ---")
        ret = subprocess.call([sys.executable, __file__, "--export"])
        if ret != 0:
            print("Export failed.")
            sys.exit(ret)
            
        print("\nPipeline completed successfully.")
        # Optional: Cleanup temp file? 
        # os.remove(TEMP_DATA_PATH)
        return

    mode = sys.argv[1]
    
    if mode == "--calc":
        run_calculation()
    elif mode == "--export":
        run_export()
    elif mode == "--batch":
        run_batch_analysis()

# ==========================================
# Step 3: Batch Analysis (Run 10 times)
# ==========================================
def run_batch_analysis():
    import numpy as np
    import pandas as pd
    import json
    import torch
    
    # Setup paths
    nodes_path = os.path.join(project_root, "nodes.csv")
    true_path = os.path.join(project_root, "temperature_data.csv")
    prior_path = os.path.join(project_root, "reconstructed_fields.csv")
    cov_path = os.path.join(project_root, "reconstructed_fields_cov.feather")
    output_json = os.path.join(current_dir, "AD_batch_results.json")
    
    # Imports
    try:
        from optimize.select_points_dopt import (
            load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
        )
    except ImportError:
        sys.path.append(os.path.join(current_dir, "optimize"))
        from optimize.select_points_dopt import (
            load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
        )

    print("Loading Data for Batch Analysis...")
    df_nodes = pd.read_csv(nodes_path, header=None)
    nodes_np = df_nodes.values[:, :3]
    n_nodes = nodes_np.shape[0]
    
    if os.path.exists(true_path):
        true_field = pd.read_csv(true_path, header=None).values.flatten()
    else:
        print("Warning: True field not found, using Prior.")
        true_field = pd.read_csv(prior_path, header=None).values.flatten()
        
    prior_mean = pd.read_csv(prior_path, header=None).values.flatten()
    
    # Load Prior Variance (Diagonal)
    print("Loading Prior Variance (Diagonal)...")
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

    # Selection (Margin=0)
    NUM_POINTS = 5
    NOISE_VAR = 0.01
    MARGIN = 0.0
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
    
    # Helper to run reconstruction N times
    def run_recon_loop(indices, method_name):
        print(f"Running {NUM_RUNS} evaluations for {method_name}...")
        # Load K_ao
        col_names = [str(i) for i in indices]
        df_K = pd.read_feather(cov_path, columns=col_names)
        if pd.api.types.is_integer_dtype(df_K.columns):
            df_K = df_K[indices]
        else:
            df_K = df_K[col_names]
        K_ao = df_K.values
        K_oo = K_ao[indices, :]
        K_oo_noise = K_oo + NOISE_VAR * np.eye(len(indices))
        
        try:
            L = np.linalg.cholesky(K_oo_noise)
        except np.linalg.LinAlgError:
            print(f"Error: Cholesky failed for {method_name}")
            return []

        results = []
        obs_values = true_field[indices]
        noise_std = np.sqrt(NOISE_VAR)
        
        for i in range(NUM_RUNS):
            # Random noise
            np.random.seed(i) # Deterministic seed for reproducibility of each run
            y_obs = obs_values + np.random.randn(len(indices)) * noise_std
            
            # Mean
            y_tilde = y_obs - prior_mean[indices]
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tilde))
            post_mean = prior_mean + K_ao @ alpha
            
            # Error
            abs_err = np.abs(post_mean - true_field)
            rel_err = np.mean(abs_err / (np.abs(true_field) + 1e-6))
            
            results.append({
                "run_id": i + 1,
                "relative_error": float(rel_err)
            })
            
        return results

    d_runs = run_recon_loop(sel_D, "D-opt")
    a_runs = run_recon_loop(sel_A, "A-opt")
    
    output_data = {
        "d_opt": {
            "selected_indices": sel_D.tolist(),
            "runs": d_runs,
            "mean_relative_error": float(np.mean([r["relative_error"] for r in d_runs]))
        },
        "a_opt": {
            "selected_indices": sel_A.tolist(),
            "runs": a_runs,
            "mean_relative_error": float(np.mean([r["relative_error"] for r in a_runs]))
        }
    }
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Batch analysis saved to {output_json}")

# ==========================================
# Step 1: Calculation (Torch + Numpy)
# ==========================================
def run_calculation():
    import numpy as np
    import pandas as pd
    # import torch # Deferred
    
    # Setup paths
    nodes_path = os.path.join(project_root, "nodes.csv")
    true_path = os.path.join(project_root, "temperature_data.csv")
    prior_path = os.path.join(project_root, "reconstructed_fields.csv")
    cov_path = os.path.join(project_root, "reconstructed_fields_cov.feather")
    
    # Imports from local modules
    # Only import torch if needed
    # try:
    #     from optimize.select_points_dopt import (
    #         load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
    #     )
    # except ImportError:
    #     sys.path.append(os.path.join(current_dir, "optimize"))
    #     from optimize.select_points_dopt import (
    #         load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
    #     )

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
    
    # Load Prior Variance (Diagonal)
    print("Loading Prior Variance (Diagonal)...")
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
        
    # Selection
    NUM_POINTS = 5
    NOISE_VAR = 0.01
    
    sel_D = None
    sel_A = None
    
    # Try to load existing results first to avoid Torch import if possible
    json_path = os.path.join(current_dir, "infadd_output", "infadd_results.json")
    if os.path.exists(json_path):
        print(f"Loading pre-computed indices from {json_path}...")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                res_data = json.load(f)
            
            d_indices = res_data.get("d_opt", {}).get("selected_indices", [])
            a_indices = res_data.get("a_opt", {}).get("selected_indices", [])
            
            if len(d_indices) >= NUM_POINTS and len(a_indices) >= NUM_POINTS:
                sel_D = np.array(d_indices[:NUM_POINTS], dtype=int)
                sel_A = np.array(a_indices[:NUM_POINTS], dtype=int)
                print("Loaded indices successfully.")
        except Exception as e:
            print(f"Error reading JSON: {e}")

    if sel_D is None or sel_A is None:
        print("Running Selection from scratch (Torch)...")
        try:
            import torch
            from optimize.select_points_dopt import (
                load_nodes, select_interior_candidates, dopt_select, ensure_cov_feather
            )
            
            nodes_tensor = load_nodes(nodes_path)
            candidate_idx = select_interior_candidates(nodes_tensor, margin=0.2)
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
            
        except ImportError as e:
            print(f"Failed to import Torch for selection: {e}")
            print("Cannot proceed without Torch or pre-computed JSON results.")
            sys.exit(1)
        except Exception as e:
            print(f"Selection failed: {e}")
            sys.exit(1)
    
    # Reconstruction Function
    def compute_recon(indices):
        # Load K_ao columns
        col_names = [str(i) for i in indices]
        # Read feather
        df_K = pd.read_feather(cov_path, columns=col_names)
        # Ensure order
        if pd.api.types.is_integer_dtype(df_K.columns):
            df_K = df_K[indices]
        else:
            df_K = df_K[col_names]
        K_ao = df_K.values
        
        # Observations
        obs_values = true_field[indices]
        noise_std = np.sqrt(NOISE_VAR)
        np.random.seed(42)
        y_obs = obs_values + np.random.randn(len(indices)) * noise_std
        
        # K_oo
        K_oo = K_ao[indices, :]
        K_oo_noise = K_oo + NOISE_VAR * np.eye(len(indices))
        
        # Solve
        L = np.linalg.cholesky(K_oo_noise)
        y_tilde = y_obs - prior_mean[indices]
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tilde))
        post_mean = prior_mean + K_ao @ alpha
        
        # Variance
        V = np.linalg.solve(L, K_ao.T)
        reduced_var = np.sum(V**2, axis=0)
        post_var = np.maximum(prior_var - reduced_var, 0)
        post_std = np.sqrt(post_var)
        
        return post_mean, post_std, y_obs
    
    print("Computing D-opt Reconstruction...")
    mean_D, std_D, obs_D = compute_recon(sel_D)
    
    print("Computing A-opt Reconstruction...")
    mean_A, std_A, obs_A = compute_recon(sel_A)
    
    # Save to NPZ
    print(f"Saving to {TEMP_DATA_PATH}...")
    np.savez(TEMP_DATA_PATH,
             nodes=nodes_np,
             true_field=true_field,
             prior_mean=prior_mean,
             prior_std=np.sqrt(prior_var),
             sel_D=sel_D, obs_D=obs_D, mean_D=mean_D, std_D=std_D,
             sel_A=sel_A, obs_A=obs_A, mean_A=mean_A, std_A=std_A
             )
    print("Calculation Done.")

# ==========================================
# Step 2: Export (PyVista)
# ==========================================
def run_export():
    import numpy as np
    import pyvista as pv
    import pandas as pd
    
    if not os.path.exists(TEMP_DATA_PATH):
        print(f"Error: Temp data not found at {TEMP_DATA_PATH}")
        sys.exit(1)
        
    print("Loading Temp Data...")
    data = np.load(TEMP_DATA_PATH)
    
    nodes = data['nodes']
    true_field = data['true_field']
    prior_mean = data['prior_mean']
    prior_std = data['prior_std']
    
    sel_D = data['sel_D']
    mean_D = data['mean_D']
    std_D = data['std_D']
    obs_D = data['obs_D']
    
    sel_A = data['sel_A']
    mean_A = data['mean_A']
    std_A = data['std_A']
    obs_A = data['obs_A']
    
    # Ensure Output Dir
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print("Creating VTU Grid...")
    
    # Try to load template mesh for connectivity
    template_path = os.path.join(project_root, "src", "reconstruct", "outputs", "vtk", "bc-3.5-363-343-temp-reconstruction.vtu")
    grid = None
    
    if os.path.exists(template_path):
        print(f"Using template mesh from: {template_path}")
        try:
            template_mesh = pv.read(template_path)
            if template_mesh.n_points == len(nodes):
                grid = template_mesh
                print("Template mesh matches node count. Preserving connectivity.")
            else:
                print(f"Warning: Template points ({template_mesh.n_points}) != Nodes ({len(nodes)}). Ignoring template.")
        except Exception as e:
            print(f"Error reading template: {e}")
            
    if grid is None:
        print("Falling back to point cloud (no cells).")
        grid = pv.PolyData(nodes).cast_to_unstructured_grid()
    
    # Clear existing point data to avoid confusion
    grid.clear_point_data()
    
    # Add Fields
    grid.point_data["True_Temperature"] = true_field
    grid.point_data["Prior_Mean"] = prior_mean
    grid.point_data["Prior_Uncertainty"] = prior_std
    
    # D-opt Fields
    grid.point_data["Reconstructed_D"] = mean_D
    grid.point_data["Uncertainty_D"] = std_D
    rel_err_D = np.abs(mean_D - true_field) / (np.abs(true_field) + 1e-6)
    grid.point_data["Relative_Error_D"] = rel_err_D
    
    # A-opt Fields
    grid.point_data["Reconstructed_A"] = mean_A
    grid.point_data["Uncertainty_A"] = std_A
    rel_err_A = np.abs(mean_A - true_field) / (np.abs(true_field) + 1e-6)
    grid.point_data["Relative_Error_A"] = rel_err_A
    
    # Mark Sensors
    mask_D = np.zeros(len(nodes), dtype=int)
    mask_D[sel_D] = 1
    grid.point_data["Is_Sensor_D"] = mask_D
    
    mask_A = np.zeros(len(nodes), dtype=int)
    mask_A[sel_A] = 1
    grid.point_data["Is_Sensor_A"] = mask_A
    
    # Save
    out_path = os.path.join(OUTPUT_DIR, "AD_results.vtu")
    grid.save(out_path)
    print(f"Saved main results to {out_path}")
    
    # Save Sensors as Separate Files
    d_cloud = pv.PolyData(nodes[sel_D]).cast_to_unstructured_grid()
    d_cloud.point_data["Observed_Value"] = obs_D
    d_cloud.save(os.path.join(OUTPUT_DIR, "AD_sensors_D.vtu"))
    
    a_cloud = pv.PolyData(nodes[sel_A]).cast_to_unstructured_grid()
    a_cloud.point_data["Observed_Value"] = obs_A
    a_cloud.save(os.path.join(OUTPUT_DIR, "AD_sensors_A.vtu"))
    
    # --- Combined Sensors Export ---
    print("Exporting Combined Sensors to VTP and CSV...")
    
    # 1. CSV Export (Coordinates & Indices)
    # Create a DataFrame for easy saving
    # We'll list all 5 D-points and all 5 A-points
    
    d_coords = nodes[sel_D]
    a_coords = nodes[sel_A]
    
    # Structure: Method | Index | X | Y | Z
    data_list = []
    for i, idx in enumerate(sel_D):
        data_list.append({
            "Method": "D-opt",
            "Point_Index": idx,
            "X": d_coords[i, 0],
            "Y": d_coords[i, 1],
            "Z": d_coords[i, 2],
            "Value": obs_D[i]
        })
        
    for i, idx in enumerate(sel_A):
        data_list.append({
            "Method": "A-opt",
            "Point_Index": idx,
            "X": a_coords[i, 0],
            "Y": a_coords[i, 1],
            "Z": a_coords[i, 2],
            "Value": obs_A[i]
        })
        
    df_combined = pd.DataFrame(data_list)
    csv_path = os.path.join(OUTPUT_DIR, "optimal_sensors_combined.csv")
    df_combined.to_csv(csv_path, index=False)
    print(f"Saved CSV to {csv_path}")
    
    # 2. Combined VTK (VTP)
    # Union of unique indices
    all_indices = np.unique(np.concatenate([sel_D, sel_A]))
    combined_nodes = nodes[all_indices]
    
    combined_cloud = pv.PolyData(combined_nodes)
    
    # Add Type Flag: 1=D-opt, 2=A-opt, 3=Both
    types = np.zeros(len(all_indices), dtype=int)
    
    # Map global index to local position in combined_cloud
    idx_map = {global_idx: local_idx for local_idx, global_idx in enumerate(all_indices)}
    
    for idx in sel_D:
        types[idx_map[idx]] |= 1
    for idx in sel_A:
        types[idx_map[idx]] |= 2
        
    combined_cloud.point_data["Sensor_Type_Bitmask"] = types
    
    # Add readable labels (PyVista/VTK support string arrays)
    labels = []
    for t in types:
        if t == 3: labels.append("Both")
        elif t == 1: labels.append("D-opt")
        elif t == 2: labels.append("A-opt")
        else: labels.append("None")
    combined_cloud.point_data["Label"] = labels
    
    combined_cloud.point_data["Global_Index"] = all_indices
    combined_cloud.point_data["True_Value"] = true_field[all_indices]
    
    vtp_path = os.path.join(OUTPUT_DIR, "optimal_sensors_combined.vtp")
    combined_cloud.save(vtp_path)
    print(f"Saved Combined VTK to {vtp_path}")
    
    print("Export Done.")

if __name__ == "__main__":
    main()
