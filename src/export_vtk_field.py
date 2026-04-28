
import os
import numpy as np
import pyvista as pv

def export_vtk():
    print("Initializing VTK export...")
    
    # --- Configuration ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    NPZ_PATH = os.path.join(current_dir, "reconstruction_data.npz")
    OUTPUT_DIR = os.path.join(current_dir, "vtk_output")
    
    if not os.path.exists(NPZ_PATH):
        print(f"Error: Data file not found at {NPZ_PATH}")
        return
        
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # --- Load Data ---
    print(f"Loading data from {NPZ_PATH}...")
    data = np.load(NPZ_PATH)
    nodes = data['nodes']
    true_field = data['true_field']
    post_mean = data['post_mean']
    post_std = data['post_std']
    obs_indices = data['obs_indices']
    obs_values = data['obs_values']
    
    print(f"Nodes: {nodes.shape[0]}")
    print(f"Reconstructed Mean Range: {post_mean.min():.4f} to {post_mean.max():.4f}")
    print(f"Uncertainty Range: {post_std.min():.4f} to {post_std.max():.4f}")
    
    # --- Create Full Field VTK ---
    print("Creating Field VTK...")
    cloud = pv.PolyData(nodes)
    
    cloud["Reconstructed_Temperature"] = post_mean
    cloud["Uncertainty"] = post_std
    cloud["True_Temperature"] = true_field
    cloud["Absolute_Error"] = np.abs(post_mean - true_field)
    cloud["Relative_Error"] = np.abs(post_mean - true_field) / (np.abs(true_field) + 1e-6)
    
    # Try to generate surface (Delaunay 2D if it's a surface, or just points)
    # Since nodes are 3D but likely a surface (blade/plate), we can try Delaunay2D if it's 2D-manifold.
    # But if it's complex 3D, points are safer.
    # Let's stick to points (PolyData) to avoid topological errors, user can filter in ParaView (e.g. Point Gaussian or Delaunay2D filter).
    # Actually, if we want a surface, we need connectivity.
    # If the nodes come from a mesh, we don't have the cells here.
    # So we export as Points.
    
    field_path = os.path.join(OUTPUT_DIR, "reconstructed_field.vtp")
    cloud.save(field_path)
    print(f"Saved field to {field_path}")
    
    # --- Create Sensors VTK ---
    print("Creating Sensors VTK...")
    sensor_coords = nodes[obs_indices]
    sensors = pv.PolyData(sensor_coords)
    
    sensors["Observation_Value"] = obs_values
    sensors["Sensor_ID"] = obs_indices
    # Also add the reconstructed value at these points for comparison
    sensors["Reconstructed_Value"] = post_mean[obs_indices]
    sensors["True_Value"] = true_field[obs_indices]
    
    sensor_path = os.path.join(OUTPUT_DIR, "sensors.vtp")
    sensors.save(sensor_path)
    print(f"Saved sensors to {sensor_path}")
    
    print("\nDone! You can open these files in ParaView.")
    print("Visualization Tips:")
    print("1. Open reconstructed_field.vtp")
    print("   - Apply 'Point Gaussian' for nice points, or 'Delaunay 2D' if it's a surface.")
    print("   - Color by 'Reconstructed_Temperature' or 'Uncertainty'.")
    print("2. Open sensors.vtp")
    print("   - Style as Spheres (Points), Color red, larger size.")

if __name__ == "__main__":
    export_vtk()
