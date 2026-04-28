
import os
import sys
import json
import pandas as pd
import numpy as np
import pyvista as pv

# Add current directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

def main():
    print("Initializing VTK generation from JSON...")
    
    # --- Configuration ---
    PROJECT_ROOT = os.path.dirname(current_dir)
    NODES_PATH = os.path.join(PROJECT_ROOT, "nodes.csv")
    JSON_PATH = os.path.join(current_dir, "infadd_output", "infadd_results.json")
    OUTPUT_DIR = os.path.join(current_dir, "vtk_output")
    
    NUM_POINTS = 5
    
    # Check files
    if not os.path.exists(NODES_PATH):
        print(f"Error: Nodes file not found at {NODES_PATH}")
        return
    if not os.path.exists(JSON_PATH):
        print(f"Error: Results JSON not found at {JSON_PATH}")
        return
        
    # Ensure output dir
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # --- Load Nodes ---
    print(f"Loading nodes from: {NODES_PATH}")
    # Read as headerless CSV
    try:
        df_nodes = pd.read_csv(NODES_PATH, header=None)
        nodes_np = df_nodes.iloc[:, :3].values
        print(f"Loaded {len(nodes_np)} nodes.")
    except Exception as e:
        print(f"Error loading nodes: {e}")
        return

    # --- Load Selected Indices ---
    print(f"Loading indices from: {JSON_PATH}")
    try:
        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Get D-opt indices
        d_opt_indices = data.get("d_opt", {}).get("selected_indices", [])
        
        if not d_opt_indices:
            print("Error: No D-opt selected indices found in JSON.")
            return
            
        # Take first NUM_POINTS
        if len(d_opt_indices) < NUM_POINTS:
            print(f"Warning: Only {len(d_opt_indices)} points available, but requested {NUM_POINTS}.")
            sel_indices = d_opt_indices
        else:
            sel_indices = d_opt_indices[:NUM_POINTS]
            
        print(f"Selected Indices for {NUM_POINTS} points: {sel_indices}")
        
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return

    # --- Generate VTK ---
    print("Generating VTK files...")
    
    # 1. Background Mesh (All Nodes)
    cloud = pv.PolyData(nodes_np)
    
    # 2. Optimal Sensors
    selected_points_np = nodes_np[sel_indices]
    selected_cloud = pv.PolyData(selected_points_np)
    
    # Add attributes
    selected_cloud["PointID"] = sel_indices
    selected_cloud["Type"] = ["Optimal_Sensor"] * len(sel_indices)
    # Add rank/step (1-based)
    selected_cloud["Rank"] = np.arange(1, len(sel_indices) + 1)
    
    # Save
    bg_path = os.path.join(OUTPUT_DIR, "all_nodes.vtp")
    sel_path = os.path.join(OUTPUT_DIR, f"optimal_sensors_{NUM_POINTS}pts.vtp")
    
    print(f"Saving background mesh to {bg_path}...")
    cloud.save(bg_path)
    
    print(f"Saving optimal sensors to {sel_path}...")
    selected_cloud.save(sel_path)
    
    print("\nSuccess! Files generated:")
    print(f"1. {bg_path}")
    print(f"2. {sel_path}")

if __name__ == "__main__":
    main()
