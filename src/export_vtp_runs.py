import os
import json
import numpy as np
import pandas as pd
import pyvista as pv
import argparse

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    nodes_path = os.path.join(project_root, "nodes.csv")
    default_json = os.path.join(current_dir, "AD_batch_results.json")
    default_out = os.path.join(current_dir, "vtk_output", "ad_runs")
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, default=default_json)
    parser.add_argument("--out-dir", type=str, default=default_out)
    args = parser.parse_args()
    results_path = args.json
    out_dir = args.out_dir
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    nodes = pd.read_csv(nodes_path, header=None).values[:, :3]
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    def save_runs(runs, method):
        for r in runs:
            run_id = int(r["run_id"])
            indices = np.array(r["selected_indices"], dtype=int)
            if "selected_coords" in r and len(r["selected_coords"]) == len(indices):
                coords = np.array(r["selected_coords"], dtype=float)
            else:
                coords = nodes[indices]
            rel_err = float(r["relative_error"]) if "relative_error" in r else 0.0
            cloud = pv.PolyData(coords)
            cloud["PointID"] = indices
            cloud["Rank"] = np.arange(1, len(indices) + 1)
            cloud["Method"] = np.array([method] * len(indices))
            cloud["RunID"] = np.array([run_id] * len(indices))
            cloud["RelativeError"] = np.array([rel_err] * len(indices))
            fname = f"{method}_run{run_id:02d}_err{rel_err:.6f}.vtp"
            cloud.save(os.path.join(out_dir, fname))
    save_runs(results["d_opt"], "D-opt")
    save_runs(results["a_opt"], "A-opt")

if __name__ == "__main__":
    main()
