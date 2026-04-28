import os
import matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

def ensure_image_dir():
    base_dir = os.path.join(os.path.dirname(__file__), "outputs")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    return images_dir

def draw_box(ax, x, y, w, h, text):
    ax.add_patch(Rectangle((x, y), w, h, linewidth=1.5, edgecolor='black', facecolor='white'))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=10)

def draw_arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', mutation_scale=12, linewidth=1.2, color='black'))

def build_main_flow(images_dir):
    fig, ax = plt.subplots(figsize=(10, 14))
    ax.axis('off')
    w, h = 3.8, 1.0
    x = 3.1
    y = 12.5
    draw_box(ax, x, y, w, h, "Start & Args Parsing")
    draw_box(ax, x, y-1.8, w, h, "Load Nodes (nodes.csv)")
    draw_arrow(ax, x+w/2, y-0.2, x+w/2, y-1.8+1.2)
    draw_box(ax, x, y-3.6, w, h, "Select Interior Candidates (margin)")
    draw_arrow(ax, x+w/2, y-1.8-0.2, x+w/2, y-3.6+1.2)
    draw_box(ax, x, y-5.4, w, h, "Run A/D Greedy Selection")
    draw_arrow(ax, x+w/2, y-3.6-0.2, x+w/2, y-5.4+1.2)
    draw_box(ax, x, y-7.2, w, h, "Posterior: Kernel or Covariance Blocks")
    draw_arrow(ax, x+w/2, y-5.4-0.2, x+w/2, y-7.2+1.2)
    draw_box(ax, x, y-9.0, w, h, "Compute Errors & Info Gain")
    draw_arrow(ax, x+w/2, y-7.2-0.2, x+w/2, y-9.0+1.2)
    draw_box(ax, x, y-10.8, w, h, "Export JSON & Figures")
    draw_arrow(ax, x+w/2, y-9.0-0.2, x+w/2, y-10.8+1.2)
    out = os.path.join(images_dir, "select_points_main_flow.png")
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out

def build_dopt_internal(images_dir):
    fig, ax = plt.subplots(figsize=(12, 16))
    ax.axis('off')
    w, h = 4.8, 0.9
    x = 3.2
    y = 14.5
    draw_box(ax, x, y, w, h, "Init: S, L, sigma^2, centroid")
    draw_box(ax, x, y-1.6, w, h, "First point: farthest-from-centroid or random")
    draw_arrow(ax, x+w/2, y-0.2, x+w/2, y-1.6+1.1)
    draw_box(ax, x, y-3.2, w, h, "Build remaining candidates")
    draw_arrow(ax, x+w/2, y-1.6-0.2, x+w/2, y-3.2+1.1)
    draw_box(ax, x, y-4.8, w, h, "Compute tau vector")
    draw_arrow(ax, x+w/2, y-3.2-0.2, x+w/2, y-4.8+1.1)
    draw_box(ax, x, y-6.4, w, h, "Top-k refine or direct select")
    draw_arrow(ax, x+w/2, y-4.8-0.2, x+w/2, y-6.4+1.1)
    draw_box(ax, x, y-8.0, w, h, "Read new column or kernel block (k_vec, kcc)")
    draw_arrow(ax, x+w/2, y-6.4-0.2, x+w/2, y-8.0+1.1)
    draw_box(ax, x, y-9.6, w, h, "w = L^{-1} k, compute beta")
    draw_arrow(ax, x+w/2, y-8.0-0.2, x+w/2, y-9.6+1.1)
    draw_box(ax, x, y-11.2, w, h, "Extend Block-Cholesky L")
    draw_arrow(ax, x+w/2, y-9.6-0.2, x+w/2, y-11.2+1.1)
    draw_box(ax, x, y-12.8, w, h, "Record per-step info gain")
    draw_arrow(ax, x+w/2, y-11.2-0.2, x+w/2, y-12.8+1.1)
    draw_box(ax, x, y-14.4, w, h, "Iterate until num_points")
    draw_arrow(ax, x+w/2, y-12.8-0.2, x+w/2, y-14.4+1.1)
    draw_box(ax, x, y-16.0, w, h, "Total info gain via L diagonal (logdet)")
    draw_arrow(ax, x+w/2, y-14.4-0.2, x+w/2, y-16.0+1.1)
    out = os.path.join(images_dir, "dopt_select_internal_flow.png")
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out

def build_combined_paths(images_dir):
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.axis('off')
    w, h = 4.6, 0.9
    x = 4.7
    y = 11.0
    draw_box(ax, x, y, w, h, "Start & Args")
    draw_box(ax, x, y-1.6, w, h, "Load Nodes (nodes.csv)")
    draw_arrow(ax, x+w/2, y-0.2, x+w/2, y-1.6+1.1)
    draw_box(ax, x, y-3.2, w, h, "Select Interior Candidates (margin)")
    draw_arrow(ax, x+w/2, y-1.6-0.2, x+w/2, y-3.2+1.1)
    draw_box(ax, x, y-4.8, w, h, "Run A/D Greedy Selection (indices)")
    draw_arrow(ax, x+w/2, y-3.2-0.2, x+w/2, y-4.8+1.1)
    draw_box(ax, x, y-6.4, w, h, "Generate Observations (true+noise)")
    draw_arrow(ax, x+w/2, y-4.8-0.2, x+w/2, y-6.4+1.1)
    xl = 0.8
    xr = 8.6
    yp = 8.0
    draw_box(ax, xl, yp-2.0, w, h, "Kernel Posterior\n(gp_posterior_mean_diagvar)")
    draw_box(ax, xr, yp-2.0, w, h, "Covariance Blocks Posterior\n(gp_posterior_mean_from_blocks)")
    draw_arrow(ax, x+w/2-2.3, y-6.4-0.4, xl+w/2, yp-2.0+1.2)
    draw_arrow(ax, x+w/2+2.3, y-6.4-0.4, xr+w/2, yp-2.0+1.2)
    draw_box(ax, xl, yp-3.6, w, h, "Build K_oo + noise, Cholesky")
    draw_box(ax, xr, yp-3.6, w, h, "Read K_ao columns, robust solve")
    draw_arrow(ax, xl+w/2, yp-2.0-0.2, xl+w/2, yp-3.6+1.1)
    draw_arrow(ax, xr+w/2, yp-2.0-0.2, xr+w/2, yp-3.6+1.1)
    draw_box(ax, xl, yp-5.2, w, h, "Posterior mean + variance diag")
    draw_box(ax, xr, yp-5.2, w, h, "Posterior mean")
    draw_arrow(ax, xl+w/2, yp-3.6-0.2, xl+w/2, yp-5.2+1.1)
    draw_arrow(ax, xr+w/2, yp-3.6-0.2, xr+w/2, yp-5.2+1.1)
    draw_box(ax, x, 3.0, w, h, "Compute RMSE & Relative Error")
    draw_arrow(ax, xl+w/2+3.9, yp-5.2-0.6, x+w/2, 3.0+1.1)
    draw_arrow(ax, xr+w/2-3.9, yp-5.2-0.6, x+w/2, 3.0+1.1)
    draw_box(ax, x, 1.4, w, h, "Export JSON & Figures")
    draw_arrow(ax, x+w/2, 3.0-0.2, x+w/2, 1.4+1.1)
    out = os.path.join(images_dir, "select_points_combined_paths.png")
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out

def main():
    images_dir = ensure_image_dir()
    p1 = build_main_flow(images_dir)
    p2 = build_dopt_internal(images_dir)
    p3 = build_combined_paths(images_dir)
    print(p1)
    print(p2)
    print(p3)

if __name__ == "__main__":
    main()
