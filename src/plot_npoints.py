
import os
import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

def setup_paper_style():
    """
    Configures Matplotlib to meet the specified paper requirements:
    - Font: SimSun (宋体) for Chinese, Times New Roman for numbers/English ideally.
    - Size: 9pt (approx "Little 5").
    - Ticks: Inward.
    """
    # Reset defaults first to avoid pollution
    plt.rcParams.update(plt.rcParamsDefault)
    
    # Font Settings
    # Note: 'SimSun' is standard on Windows. 
    # We try to set a composite font preference: SimSun for CJK, Times New Roman for others if possible.
    # Matplotlib doesn't strictly support mixed fonts easily without font_manager tweaks, 
    # but setting the list usually works for fallback.
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['SimSun', 'Times New Roman']
    plt.rcParams['font.size'] = 9  # 小5号 approx 9pt
    
    # Ticks pointing inwards
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    
    # Tick parameters (length/width) - optional but good for "paper" look
    plt.rcParams['xtick.major.size'] = 4
    plt.rcParams['ytick.major.size'] = 4
    
    # Unicode minus support
    plt.rcParams['axes.unicode_minus'] = False

def plot_npoints_errors(json_path, output_dir):
    """
    Reads the errors JSON and produces a paper-quality plot.
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    n_points = data["n_points"]
    mean_errors = data["mean_errors"]
    # Convert to replicates list of lists if needed, or just plot scatter
    # In the json, "relative_errors" is a list of lists
    replicates = data.get("relative_errors", [])

    # Setup Style
    setup_paper_style()
    
    # Create Figure
    # Width/Height: A standard column width in journals is often ~8cm or ~16cm.
    # Let's use a reasonable size, e.g., 4x3 inches or similar.
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    
    # Plot Replicates (Scatter) with variable transparency
    # "散点颜色离中心越远越透明" (Farther from center -> More transparent)
    # Using Light Blue
    base_rgb = matplotlib.colors.to_rgb('deepskyblue') # Using deepskyblue to be visible but "light-ish"
    
    for i, n in enumerate(n_points):
        if i < len(replicates):
            reps = np.array(replicates[i])
            if len(reps) > 0:
                mu = mean_errors[i]
                dists = np.abs(reps - mu)
                
                # Normalize transparency: 
                # 0 distance -> alpha 1.0
                # Max distance -> alpha 0.2
                max_d = np.max(dists)
                if max_d < 1e-12:
                    alphas = np.ones_like(dists) * 0.8
                else:
                    # Linear mapping: alpha = 1.0 - (dist/max_d) * 0.8
                    # So max dist has alpha 0.2
                    alphas = 1.0 - (dists / max_d) * 0.8
                    alphas = np.clip(alphas, 0.1, 1.0)
                
                # Construct RGBA colors
                colors = np.zeros((len(reps), 4))
                colors[:, 0:3] = base_rgb
                colors[:, 3] = alphas
                
                ax.scatter([n] * len(reps), reps, c=colors, s=15, marker='o', edgecolors='none', label='重复试验' if i == 0 else "")
            
    # Plot Mean Curve
    # Line with markers, Blue
    ax.plot(n_points, mean_errors, 'b-o', markersize=4, linewidth=1, label='平均相对误差')
    
    # Labels with "Quantity / Unit" format
    ax.set_xlabel("测点数量 / 个")
    ax.set_ylabel("相对误差 ")
    
    # Grid (Optional, but often helpful, can be removed if strict "paper" style forbids it)
    # User didn't strictly forbid grid, but usually "Coordinate graph" implies axes are main. 
    # I'll add a light grid.
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
    
    # Legend
    # Add legend as requested
    ax.legend(loc='best', frameon=False, prop={'size': 9})
    
    # Ensure integer ticks for X axis since it's discrete points
    ax.set_xticks(n_points)
    
    # Layout tight
    plt.tight_layout()
    
    # Save
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    out_png = os.path.join(output_dir, "npoints_error_paper.png")
    # Also save as PDF or EPS for "Word/Vector" requirements usually
    out_pdf = os.path.join(output_dir, "npoints_error_paper.pdf")
    
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    
    print(f"Plots saved to:\n {out_png}\n {out_pdf}")
    plt.close(fig)

if __name__ == "__main__":
    # Default paths based on previous run
    current_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(current_dir, "npoints_output", "results")
    images_dir = os.path.join(current_dir, "npoints_output", "images")
    
    json_file = os.path.join(results_dir, "npoints_errors.json")
    
    plot_npoints_errors(json_file, images_dir)
