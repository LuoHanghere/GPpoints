import os
import json
import argparse
import numpy as np
import matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def ensure_dirs(base_dir):
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    return images_dir

def plot_iqr_meanstd(name, margins, arrs, images_dir):
    if len(arrs) == 0:
        return None
    meds = np.array([np.median(a) if isinstance(a, (list, np.ndarray)) and len(a) > 0 else np.nan for a in arrs], dtype=np.float64)
    q25s = np.array([np.quantile(a, 0.25) if isinstance(a, (list, np.ndarray)) and len(a) > 0 else np.nan for a in arrs], dtype=np.float64)
    q75s = np.array([np.quantile(a, 0.75) if isinstance(a, (list, np.ndarray)) and len(a) > 0 else np.nan for a in arrs], dtype=np.float64)
    means = np.array([np.mean(a) if isinstance(a, (list, np.ndarray)) and len(a) > 0 else np.nan for a in arrs], dtype=np.float64)
    stds = np.array([np.std(a, ddof=0) if isinstance(a, (list, np.ndarray)) and len(a) > 0 else np.nan for a in arrs], dtype=np.float64)
    fig = plt.figure(figsize=(10,6))
    ax = fig.add_subplot(111)
    ax.plot(margins, meds, color='C0', marker='o', label='Median')
    ax.fill_between(margins, q25s, q75s, color='C0', alpha=0.2, label='IQR (25–75%)')
    ax.errorbar(margins, means, yerr=stds, fmt='s-', color='C1', capsize=4, label='Mean ± Std')
    ax.set_xlabel('margin')
    ax.set_ylabel('Relative Error')
    ax.set_title(f'{name} errors')
    ax.legend()
    fname = f"{name.lower().replace(' ','')}_errors_vs_margin_iqr_meanstd.png"
    p = os.path.join(images_dir, fname)
    fig.savefig(p, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return p

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json_path', default=r"E:\LH\work\Thecode\point\src\reconstruct\outputs\results\batch_cov_random_margin_stats.json")
    parser.add_argument('--show_opt', choices=['none','a','d','both'], default='both')
    args = parser.parse_args()
    with open(args.json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    margins = list(map(float, data["margins"]))
    stats = data["stats"]
    means = np.array([s["mean"] for s in stats], dtype=np.float64)
    stds = np.array([s["std"] for s in stats], dtype=np.float64)
    medians = np.array([s["median"] for s in stats], dtype=np.float64)
    q25s = np.array([s["q25"] for s in stats], dtype=np.float64)
    q75s = np.array([s["q75"] for s in stats], dtype=np.float64)
    mins = np.array([s["min"] for s in stats], dtype=np.float64)
    maxs = np.array([s["max"] for s in stats], dtype=np.float64)
    aopt = np.array([s.get("aopt_error", np.nan) for s in stats], dtype=np.float64)
    dopt = np.array([s.get("dopt_error", np.nan) for s in stats], dtype=np.float64)
    aopt_arrs = [s.get("aopt_errors", []) for s in stats]
    dopt_arrs = [s.get("dopt_errors", []) for s in stats]
    base_dir = os.path.join(os.path.dirname(__file__), 'outputs')
    images_dir = ensure_dirs(base_dir)
    fig1 = plt.figure(figsize=(10,6))
    ax1 = fig1.add_subplot(111)
    ax1.plot(margins, medians, color='C0', marker='o', label='Median')
    ax1.fill_between(margins, q25s, q75s, color='C0', alpha=0.2, label='IQR (25–75%)')
    ax1.errorbar(margins, means, yerr=stds, fmt='s-', color='C1', capsize=4, label='Mean ± Std')
    ax1.set_xlabel('margin')
    ax1.set_ylabel('Relative Error')
    if args.show_opt in ('a','both') and not np.all(np.isnan(aopt)):
        ax1.plot(margins, aopt, color='C3', marker='^', label='A-opt error')
    if args.show_opt in ('d','both') and not np.all(np.isnan(dopt)):
        ax1.plot(margins, dopt, color='C4', marker='v', label='D-opt error')
    ax1.set_title('Random 5-point posterior error ')
    ax1.legend()
    p1 = os.path.join(images_dir, 'errors_vs_margin_iqr_meanstd.png')
    fig1.savefig(p1, dpi=200, bbox_inches='tight')
    plt.close(fig1)
    fig2 = plt.figure(figsize=(10,6))
    ax2 = fig2.add_subplot(111)
    ax2.plot(margins, medians, 'o-', color='black', label='Median')
    for i, m in enumerate(margins):
        ax2.vlines(m, mins[i], maxs[i], colors='C2', linewidth=2, label='Min–Max' if i==0 else None)
        ax2.hlines([q25s[i], q75s[i]], m-0.02, m+0.02, colors='C2', linewidth=6, label='Quartiles' if i==0 else None)
    ax2.set_xlabel('margin')
    ax2.set_ylabel('Relative Error')
    if args.show_opt in ('a','both') and not np.all(np.isnan(aopt)):
        ax2.plot(margins, aopt, color='C3', marker='^', label='A-opt error')
    if args.show_opt in ('d','both') and not np.all(np.isnan(dopt)):
        ax2.plot(margins, dopt, color='C4', marker='v', label='D-opt error')
    ax2.set_title('Random errors summary + A/D-opt vs margin')
    ax2.legend()
    p2 = os.path.join(images_dir, 'errors_whisker_vs_margin.png')
    fig2.savefig(p2, dpi=200, bbox_inches='tight')
    plt.close(fig2)
    p3 = None
    p4 = None
    if any(len(a) > 0 for a in aopt_arrs):
        p3 = plot_iqr_meanstd('A-opt', margins, aopt_arrs, images_dir)
    if any(len(a) > 0 for a in dopt_arrs):
        p4 = plot_iqr_meanstd('D-opt', margins, dopt_arrs, images_dir)
    print(p1)
    print(p2)
    if p3:
        print(p3)
    if p4:
        print(p4)

if __name__ == '__main__':
    main()