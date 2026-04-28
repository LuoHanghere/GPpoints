import os
import json
import numpy as np
import pandas as pd
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import zipfile

def load_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    nodes = pd.read_csv(os.path.join(project_root, "nodes.csv"), header=None).values[:, :3]
    field_path_true = os.path.join(project_root, "temperature_data.csv")
    field_path_prior = os.path.join(project_root, "reconstructed_fields.csv")
    if os.path.exists(field_path_true):
        field = pd.read_csv(field_path_true, header=None).values.flatten()
    else:
        field = pd.read_csv(field_path_prior, header=None).values.flatten()
    with open(os.path.join(current_dir, "AD_batch_results.json"), 'r', encoding='utf-8') as f:
        results = json.load(f)
    return nodes, field, results

def pairwise_metrics(coords):
    arr = np.array(coords, dtype=np.float64)
    d = arr[:, None, :] - arr[None, :, :]
    dist = np.linalg.norm(d, axis=2)
    mask = ~np.eye(len(arr), dtype=bool)
    dist_no_diag = dist[mask]
    min_dist = float(dist_no_diag.min())
    mean_dist = float(dist_no_diag.mean())
    centroid = arr.mean(axis=0)
    mean_radius = float(np.linalg.norm(arr - centroid, axis=1).mean())
    spans = (arr.max(axis=0) - arr.min(axis=0)).tolist()
    return min_dist, mean_dist, mean_radius, spans

def local_grad_at_index(idx, nodes, field, k=30):
    p = nodes[idx]
    diffs = nodes - p
    d2 = np.sum(diffs * diffs, axis=1)
    d2[idx] = np.inf
    k = int(min(k, len(nodes) - 1))
    nn_idx = np.argpartition(d2, k)[:k]
    y0 = field[idx]
    y = field[nn_idx]
    vecs = nodes[nn_idx] - p
    dist = np.linalg.norm(vecs, axis=1)
    dist = np.where(dist < 1e-12, 1e-12, dist)
    d = np.abs(y - y0) / dist
    return float(np.mean(d))

def analyze_runs(runs, nodes, field):
    mins = []
    means = []
    radii = []
    spans_all = []
    deltas = []
    edge_count = 0
    mins_xyz = nodes.min(axis=0)
    maxs_xyz = nodes.max(axis=0)
    z_low = mins_xyz[2] + 0.02 * (maxs_xyz[2] - mins_xyz[2])
    z_high = maxs_xyz[2] - 0.02 * (maxs_xyz[2] - mins_xyz[2])
    for run in runs:
        coords = run["selected_coords"]
        indices = run["selected_indices"]
        min_d, mean_d, radius, spans = pairwise_metrics(coords)
        mins.append(min_d)
        means.append(mean_d)
        radii.append(radius)
        spans_all.append(spans)
        for idx in indices:
            deltas.append(local_grad_at_index(idx, nodes, field, k=30))
            z = nodes[idx, 2]
            if z <= z_low or z >= z_high:
                edge_count += 1
    spans_mean = np.mean(np.array(spans_all), axis=0).tolist()
    return {
        "avg_min_dist": float(np.mean(mins)),
        "avg_mean_dist": float(np.mean(means)),
        "avg_radius": float(np.mean(radii)),
        "avg_axis_spans": spans_mean,
        "avg_local_grad": float(np.mean(deltas)),
        "local_grad_std": float(np.std(deltas)),
        "points_on_z_edges_ratio": float(edge_count / (len(runs) * len(runs[0]["selected_indices"])))
    }

def mean_relative_error(runs):
    return float(np.mean([r["relative_error"] for r in runs]))

def generate_plots(d_runs, a_runs, nodes, field, out_dir):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    def collect_scatter_data(runs):
        xs = []
        ys = []
        cs = []
        for run in runs:
            indices = run["selected_indices"]
            coords = np.array(run["selected_coords"], dtype=np.float64)
            xs.extend(coords[:,0].tolist())
            ys.extend(coords[:,1].tolist())
            for idx in indices:
                cs.append(local_grad_at_index(idx, nodes, field, k=30))
        return np.array(xs), np.array(ys), np.array(cs)
    dx, dy, dc = collect_scatter_data(d_runs)
    ax, ay, ac = collect_scatter_data(a_runs)
    mins_xyz = nodes.min(axis=0)
    maxs_xyz = nodes.max(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    set_cn_style(axes[0]); set_cn_style(axes[1])
    sc0 = axes[0].scatter(dx, dy, c=dc, cmap="viridis", s=30)
    axes[0].set_title("D-opt XY")
    axes[0].set_xlim(mins_xyz[0], maxs_xyz[0])
    axes[0].set_ylim(mins_xyz[1], maxs_xyz[1])
    sc1 = axes[1].scatter(ax, ay, c=ac, cmap="viridis", s=30)
    axes[1].set_title("A-opt XY")
    axes[1].set_xlim(mins_xyz[0], maxs_xyz[0])
    axes[1].set_ylim(mins_xyz[1], maxs_xyz[1])
    fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ad_scatter_xy.png"))
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    set_cn_style(axes[0]); set_cn_style(axes[1])
    hb0 = axes[0].hexbin(dx, dy, gridsize=30, cmap="plasma")
    axes[0].set_title("D-opt density XY")
    axes[0].set_xlim(mins_xyz[0], maxs_xyz[0])
    axes[0].set_ylim(mins_xyz[1], maxs_xyz[1])
    hb1 = axes[1].hexbin(ax, ay, gridsize=30, cmap="plasma")
    axes[1].set_title("A-opt density XY")
    axes[1].set_xlim(mins_xyz[0], maxs_xyz[0])
    axes[1].set_ylim(mins_xyz[1], maxs_xyz[1])
    fig.colorbar(hb0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(hb1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ad_density_hexbin.png"))
    plt.close(fig)
    def collect_pairwise(runs):
        vals = []
        mins = []
        for run in runs:
            coords = np.array(run["selected_coords"], dtype=np.float64)
            d = coords[:, None, :] - coords[None, :, :]
            dist = np.linalg.norm(d, axis=2)
            mask = ~np.eye(len(coords), dtype=bool)
            vals.extend(dist[mask].tolist())
            m = dist[mask].min() if len(coords) >= 2 else 0.0
            mins.append(m)
        return np.array(vals), np.array(mins)
    d_all, d_mins = collect_pairwise(d_runs)
    a_all, a_mins = collect_pairwise(a_runs)
    fig, ax = plt.subplots(figsize=(6,4), dpi=150)
    set_cn_style(ax)
    bins = 20
    ax.hist(d_all, bins=bins, alpha=0.6, label="D-opt")
    ax.hist(a_all, bins=bins, alpha=0.6, label="A-opt")
    ax.set_title("Pairwise distance distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ad_pairwise_hist.png"))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4), dpi=150)
    set_cn_style(ax)
    ax.boxplot([d_mins, a_mins], labels=["D-opt", "A-opt"])
    ax.set_title("Min distance per run")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ad_min_dist_box.png"))
    plt.close(fig)

def set_cn_style(ax):
    plt.rcParams['font.sans-serif'] = ['SimSun']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 9
    ax.tick_params(direction='in')
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

def compute_nn_dists(runs):
    vals_d = []
    for run in runs:
        coords = np.array(run["selected_coords"], dtype=np.float64)
        if len(coords) < 2:
            continue
        d = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(d, axis=2)
        for i in range(len(coords)):
            mask = np.ones(len(coords), dtype=bool)
            mask[i] = False
            nn = dist[i][mask].min()
            vals_d.append(nn)
    return np.array(vals_d, dtype=np.float64)

def boxplot_from_json(json_path, nodes, out_dir, tag):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    d_runs = data['d_opt']
    a_runs = data['a_opt']
    d_nn = compute_nn_dists(d_runs)
    a_nn = compute_nn_dists(a_runs)
    fig, ax = plt.subplots(figsize=(6,4), dpi=200)
    set_cn_style(ax)
    ax.boxplot([d_nn, a_nn], labels=['D-opt', 'A-opt'])
    ax.set_title(f"最近邻距离箱图（{tag}）")
    ax.set_ylabel("最近邻距离/米")
    fig.tight_layout()
    fname = os.path.join(out_dir, f"ad_nn_dist_box_{tag}.png")
    fig.savefig(fname)
    plt.close(fig)
    return fname

def xyz_scatter_from_json(json_path, nodes, out_dir, tag):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    def collect(runs):
        xs, ys, zs = [], [], []
        for run in runs:
            coords = np.array(run['selected_coords'], dtype=np.float64)
            xs.extend(coords[:,0].tolist()); ys.extend(coords[:,1].tolist()); zs.extend(coords[:,2].tolist())
        return np.array(xs), np.array(ys), np.array(zs)
    dx, dy, dz = collect(data['d_opt'])
    axx, ayy, azz = collect(data['a_opt'])
    mins_xyz = nodes.min(axis=0); maxs_xyz = nodes.max(axis=0)
    figs = []
    for name, xs, ys, zs in [(f"D-opt_{tag}", dx, dy, dz), (f"A-opt_{tag}", axx, ayy, azz)]:
        fig = plt.figure(figsize=(6,4), dpi=200)
        ax = fig.add_subplot(111, projection='3d')
        set_cn_style(ax)
        ax.scatter(xs, ys, zs, s=12)
        ax.set_xlabel("X/米"); ax.set_ylabel("Y/米"); ax.set_zlabel("Z/米")
        ax.set_title(f"三维点位分布（{name}）")
        ax.set_xlim(mins_xyz[0], maxs_xyz[0]); ax.set_ylim(mins_xyz[1], maxs_xyz[1]); ax.set_zlim(mins_xyz[2], maxs_xyz[2])
        fig.tight_layout()
        fname = os.path.join(out_dir, f"ad_xyz_scatter_{name}.png")
        fig.savefig(fname)
        plt.close(fig)
        figs.append(fname)
    return figs

def package_images(image_paths, zip_path):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in image_paths:
            zf.write(p, arcname=os.path.basename(p))

def write_rtf_with_images(image_paths, rtf_path):
    def png_to_hex(path):
        with open(path, 'rb') as f:
            b = f.read()
        return b.hex()
    with open(rtf_path, 'w', encoding='utf-8') as f:
        f.write('{\rtf1\ansi\deff0{\fonttbl{\f0 SimSun;}}\fs18 ')
        for p in image_paths:
            hexdata = png_to_hex(p)
            f.write(f'\par {os.path.basename(p)}\par ')
            f.write('{\pict\pngblip ')
            f.write(hexdata)
            f.write('}\par ')
        f.write('}')

def main():
    nodes, field, results = load_data()
    d_runs = results["d_opt"]
    a_runs = results["a_opt"]
    d_metrics = analyze_runs(d_runs, nodes, field)
    a_metrics = analyze_runs(a_runs, nodes, field)
    d_rel = mean_relative_error(d_runs)
    a_rel = mean_relative_error(a_runs)
    print("D-opt metrics:")
    print(d_metrics)
    print("D-opt mean_relative_error:")
    print(d_rel)
    print("A-opt metrics:")
    print(a_metrics)
    print("A-opt mean_relative_error:")
    print(a_rel)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
    generate_plots(d_runs, a_runs, nodes, field, out_dir)
    print("Saved figures to:")
    print(out_dir)
    m0_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'AD_batch_results.json')
    m02_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'AD_batch_results_margin0p2.json')
    paths = []
    if os.path.exists(m0_json):
        paths.append(boxplot_from_json(m0_json, nodes, out_dir, 'margin=0.0'))
        paths.extend(xyz_scatter_from_json(m0_json, nodes, out_dir, 'margin=0.0'))
    if os.path.exists(m02_json):
        paths.append(boxplot_from_json(m02_json, nodes, out_dir, 'margin=0.2'))
        paths.extend(xyz_scatter_from_json(m02_json, nodes, out_dir, 'margin=0.2'))
    zip_path = os.path.join(out_dir, 'ad_plots_package.zip')
    package_images(paths, zip_path)
    rtf_path = os.path.join(out_dir, 'ad_plots_word.rtf')
    write_rtf_with_images(paths, rtf_path)
    print('Packaged to:')
    print(zip_path)
    print('RTF for Word saved to:')
    print(rtf_path)

if __name__ == "__main__":
    main()
