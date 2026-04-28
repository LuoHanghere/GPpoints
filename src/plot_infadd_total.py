
import os
import json
import matplotlib.pyplot as plt
import numpy as np
from plot_npoints import setup_paper_style

def plot_cumulative_info_gain(json_path, output_dir):
    """
    Reads the infadd results and plots Cumulative Information Gain vs Steps.
    D-opt: Red, A-opt: Green
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract data
    d_opt = data.get("d_opt", {})
    a_opt = data.get("a_opt", {})
    
    gains_d = d_opt.get("info_gains", [])
    gains_a = a_opt.get("info_gains", [])
    
    # Calculate cumulative gains
    # "每步信息增益" is usually the conditional MI: I(y_t; f | y_{1:t-1})
    # Total Info Gain at step t is sum of conditional gains up to t.
    # So we use np.cumsum
    cum_d = np.cumsum(gains_d)
    cum_a = np.cumsum(gains_a)
    
    steps = range(1, len(cum_d) + 1)
    
    # Setup Style
    setup_paper_style()
    
    # Create Figure
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    
    # Plot
    # D-opt: Red
    ax.plot(steps, cum_d, 'r-o', markersize=4, linewidth=1, label='D-opt 总增益')
    # A-opt: Green
    ax.plot(steps, cum_a, 'g-s', markersize=4, linewidth=1, label='A-opt 总增益')
    
    # Labels
    ax.set_xlabel("选点步骤 / 步")
    ax.set_ylabel("总信息增益 / nats")
    
    # Grid
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.7)
    
    # Legend
    ax.legend(loc='best', frameon=False, prop={'size': 9})
    
    # Ticks
    ax.set_xticks(steps)
    
    # Layout
    plt.tight_layout()
    
    # Save
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    out_png = os.path.join(output_dir, "total_info_gain_vs_steps.png")
    out_pdf = os.path.join(output_dir, "total_info_gain_vs_steps.pdf")
    
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    
    print(f"Plots saved to:\n {out_png}\n {out_pdf}")
    plt.close(fig)

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_dir, "infadd_output")
    json_file = os.path.join(output_dir, "infadd_results.json")
    
    plot_cumulative_info_gain(json_file, output_dir)
