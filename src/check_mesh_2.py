
import pyvista as pv
import os

def check_other_mesh():
    vtu_path = r"e:\LH\work\Thecode\point\src\reconstruct\outputs\vtk\bc-3.5-363-343-temp-reconstruction.vtu"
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

if __name__ == "__main__":
    check_other_mesh()
