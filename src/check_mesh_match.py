
import pyvista as pv
import pandas as pd
import os

def check_mesh():
    vtu_path = r"e:\LH\work\Thecode\point\src\reconstruct\outputs\vtk\BladeTemp-reconstruction.vtu"
    nodes_path = r"e:\LH\work\Thecode\point\nodes.csv"
    
    print(f"Checking VTU: {vtu_path}")
    if not os.path.exists(vtu_path):
        print("VTU file not found.")
        return

    try:
        mesh = pv.read(vtu_path)
        print(f"VTU Points: {mesh.n_points}")
        print(f"VTU Cells: {mesh.n_cells}")
    except Exception as e:
        print(f"Error reading VTU: {e}")
        return

    print(f"Checking Nodes: {nodes_path}")
    if not os.path.exists(nodes_path):
        print("Nodes file not found.")
        return
        
    try:
        df = pd.read_csv(nodes_path, header=None)
        print(f"CSV Nodes: {len(df)}")
        
        if mesh.n_points == len(df):
            print("SUCCESS: Point counts match!")
        else:
            print("WARNING: Point counts do NOT match.")
            
    except Exception as e:
        print(f"Error reading Nodes: {e}")

if __name__ == "__main__":
    check_mesh()
