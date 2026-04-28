import os
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pyvista as pv

base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sum_path = os.path.join(base, 'src', 'reconstruct', 'outputs', 'results', 'test_summary_fast.json')
vtk_path = os.path.join(base, 'src', 'reconstruct', 'outputs', 'vtk', 'bc-3.5-363-343-temp-reconstruction.vtu')
true_path = os.path.join(base, 'temperature_data.csv')

errs = []
runs = []
for i in range(10):
    subprocess.run([sys.executable, os.path.join(base, 'src', 'reconstruct', 'thepoint_fast.py'), '--use_cov_blocks', '--num_obs', '5'], check=True)
    with open(sum_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    pts = data.get('points', [])
    mesh = pv.read(vtk_path)
    pred = np.array(mesh.point_data['Predicted_Temperature'], dtype=float)
    true = pd.read_csv(true_path, header=None).values.flatten().astype(float)
    are = float(np.mean(np.abs(pred - true) / np.maximum(np.abs(true), 1e-12)))
    errs.append(are)
    runs.append({'run': i + 1, 'avg_rel_error': are, 'points': pts})
mean_are = float(np.mean(errs))
out = {'mean_avg_relative_error': mean_are, 'runs': runs}
print(json.dumps(out, ensure_ascii=False, indent=2))
