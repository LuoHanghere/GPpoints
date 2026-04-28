import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _load_module(module_name, file_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _boxplot(errors_list, labels, title):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(errors_list, labels=labels, showmeans=True)
    ax.set_title(title)
    ax.set_ylabel('Relative Error')
    return fig

def _lineplot(x, ys, labels, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 6))
    for y, lab in zip(ys, labels):
        ax.plot(x, y, marker='o', label=lab)
    ax.set_title(title)
    ax.set_xlabel('margin')
    ax.set_ylabel(ylabel)
    ax.legend()
    return fig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_obs', type=int, default=5)
    parser.add_argument('--margins', type=str, default='0.0,0.1,0.2,0.3,0.4')
    parser.add_argument('--replicates', type=int, default=10)
    parser.add_argument('--obs_noise', type=float, default=0.01)
    parser.add_argument('--backend', choices=['kernel','cov'], default='kernel')
    parser.add_argument('--reader', choices=['auto','pyarrow','polars','pandas'], default='pyarrow')
    parser.add_argument('--refine_top_k', type=int, default=5)
    args = parser.parse_args()

    margins = [float(s) for s in args.margins.split(',') if s.strip() != '']
    num_obs = args.num_obs
    replicates = args.replicates
    obs_noise = args.obs_noise

    thepoint_path = os.path.join(os.path.dirname(__file__), '..', 'reconstruct', 'thepoint_fast.py')
    dopt_path = os.path.join(os.path.dirname(__file__), 'select_points_dopt.py')
    thepoint = _load_module('thepoint_fast_mod', os.path.abspath(thepoint_path))
    dopt = _load_module('select_points_dopt_mod', os.path.abspath(dopt_path))

    nodes_path = r"E:\LH\work\Thecode\point\nodes.csv"
    true_path = r"E:\LH\work\Thecode\point\temperature_data.csv"
    prior_path = r"E:\LH\work\Thecode\point\reconstructed_fields.csv"
    nodes, true_field, prior_mean = thepoint.load_data(nodes_path, true_path, prior_path)

    results_dir, images_dir = thepoint.ensure_output_dirs(os.path.join(os.path.dirname(__file__), 'outputs'))

    stats = []
    med_random = []
    med_A = []
    med_D = []
    imp_A = []
    imp_D = []
    info_A = []
    info_D = []

    for margin in margins:
        cand_idx = dopt.select_interior_candidates(nodes, margin=margin)
        if cand_idx.shape[0] < num_obs:
            cand_idx = torch.arange(nodes.shape[0], dtype=torch.long, device=nodes.device)

        rel_errors_random = []
        rel_errors_A = []
        rel_errors_D = []

        for r in range(replicates):
            perm = torch.randperm(cand_idx.shape[0], device=nodes.device)
            obs_indices = cand_idx[perm[:num_obs]]
            obs_values = true_field[obs_indices] + torch.randn(num_obs, dtype=prior_mean.dtype, device=prior_mean.device) * obs_noise
            if args.backend == 'cov':
                cov_path = thepoint.ensure_cov_feather(r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv")
                K_ao = thepoint.read_cov_columns_fast(cov_path, [int(i) for i in obs_indices.detach().cpu().numpy().tolist()], backend=args.reader)
                post_mean = thepoint.gp_posterior_mean_from_blocks(prior_mean, K_ao, obs_indices, obs_values, obs_noise=obs_noise)
            else:
                post_mean, _ = thepoint.gp_posterior_mean_diagvar(nodes, prior_mean, obs_indices, obs_values, alpha=0.3, obs_noise=obs_noise, sigma_f=1.0)
            rel_err = (torch.norm(post_mean - true_field) / torch.norm(true_field)).item()
            rel_errors_random.append(rel_err)

        sel_A, igs_A, ig_total_A = dopt.dopt_select(
            nodes, cand_idx, num_points=num_obs, alpha=0.3, sigma_f=1.0, noise_var=obs_noise, tie_break="centroid",
            cov_path=dopt.ensure_cov_feather(r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv"), reader=args.reader,
            refine_top_k=args.refine_top_k, repel_weight=0.0, criterion='A'
        )
        sel_D, igs_D, ig_total_D = dopt.dopt_select(
            nodes, cand_idx, num_points=num_obs, alpha=0.3, sigma_f=1.0, noise_var=obs_noise, tie_break="centroid",
            cov_path=dopt.ensure_cov_feather(r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv"), reader=args.reader,
            refine_top_k=args.refine_top_k, repel_weight=0.0, criterion='D'
        )

        if args.backend == 'cov':
            cov_path = thepoint.ensure_cov_feather(r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv")
            K_ao_A = thepoint.read_cov_columns_fast(cov_path, [int(i) for i in sel_A.detach().cpu().numpy().tolist()], backend=args.reader)
            K_ao_D = thepoint.read_cov_columns_fast(cov_path, [int(i) for i in sel_D.detach().cpu().numpy().tolist()], backend=args.reader)
        else:
            K_ao_A = None
            K_ao_D = None

        for r in range(replicates):
            obs_values_A = true_field[sel_A] + torch.randn(num_obs, dtype=prior_mean.dtype, device=prior_mean.device) * obs_noise
            if args.backend == 'cov':
                post_mean_A = thepoint.gp_posterior_mean_from_blocks(prior_mean, K_ao_A, sel_A, obs_values_A, obs_noise=obs_noise)
            else:
                post_mean_A, _ = thepoint.gp_posterior_mean_diagvar(nodes, prior_mean, sel_A, obs_values_A, alpha=0.3, obs_noise=obs_noise, sigma_f=1.0)
            rel_err_A = (torch.norm(post_mean_A - true_field) / torch.norm(true_field)).item()
            rel_errors_A.append(rel_err_A)

            obs_values_D = true_field[sel_D] + torch.randn(num_obs, dtype=prior_mean.dtype, device=prior_mean.device) * obs_noise
            if args.backend == 'cov':
                post_mean_D = thepoint.gp_posterior_mean_from_blocks(prior_mean, K_ao_D, sel_D, obs_values_D, obs_noise=obs_noise)
            else:
                post_mean_D, _ = thepoint.gp_posterior_mean_diagvar(nodes, prior_mean, sel_D, obs_values_D, alpha=0.3, obs_noise=obs_noise, sigma_f=1.0)
            rel_err_D = (torch.norm(post_mean_D - true_field) / torch.norm(true_field)).item()
            rel_errors_D.append(rel_err_D)

        med_r = float(np.median(rel_errors_random))
        med_a = float(np.median(rel_errors_A))
        med_d = float(np.median(rel_errors_D))
        imp_a_val = float((med_r - med_a) / med_r) if med_r > 0 else 0.0
        imp_d_val = float((med_r - med_d) / med_r) if med_r > 0 else 0.0

        title = f"Errors @ margin={margin} | A imp={imp_a_val:.2%}, D imp={imp_d_val:.2%}"
        fig = _boxplot([rel_errors_random, rel_errors_A, rel_errors_D], ['Random','A-opt','D-opt'], title)
        fpath = os.path.join(images_dir, f"errors_box_margin_{margin}.png")
        fig.savefig(fpath, dpi=200, bbox_inches='tight')
        plt.close(fig)

        figA = thepoint.plot_3d_field(nodes, prior_mean, f"A-opt points @ margin={margin}", obs_indices=sel_A)
        fA = os.path.join(images_dir, f"selected_points_A_margin_{margin}.png")
        figA.savefig(fA, dpi=200, bbox_inches='tight')
        plt.close(figA)
        figD = thepoint.plot_3d_field(nodes, prior_mean, f"D-opt points @ margin={margin}", obs_indices=sel_D)
        fD = os.path.join(images_dir, f"selected_points_D_margin_{margin}.png")
        figD.savefig(fD, dpi=200, bbox_inches='tight')
        plt.close(figD)

        stats.append({
            "margin": margin,
            "random_rel_errors": [float(x) for x in rel_errors_random],
            "A_rel_errors": [float(x) for x in rel_errors_A],
            "D_rel_errors": [float(x) for x in rel_errors_D],
            "median_random": med_r,
            "median_A": med_a,
            "median_D": med_d,
            "improvement_A": imp_a_val,
            "improvement_D": imp_d_val,
            "info_gain_total_A": float(ig_total_A),
            "info_gain_total_D": float(ig_total_D),
            "no_improve_A": bool(med_a >= med_r),
            "no_improve_D": bool(med_d >= med_r)
        })

        med_random.append(med_r)
        med_A.append(med_a)
        med_D.append(med_d)
        imp_A.append(imp_a_val)
        imp_D.append(imp_d_val)
        info_A.append(float(ig_total_A))
        info_D.append(float(ig_total_D))

    fig1 = _lineplot(margins, [med_random, med_A, med_D], ['Random','A-opt','D-opt'], 'Median Relative Error vs margin', 'Median Relative Error')
    fig1.savefig(os.path.join(images_dir, "median_error_vs_margin.png"), dpi=200, bbox_inches='tight')
    plt.close(fig1)

    fig2 = _lineplot(margins, [imp_A, imp_D], ['A-opt','D-opt'], 'Improvement vs margin', 'Improvement')
    fig2.savefig(os.path.join(images_dir, "improvement_vs_margin.png"), dpi=200, bbox_inches='tight')
    plt.close(fig2)

    fig3 = _lineplot(margins, [info_A, info_D], ['A-opt','D-opt'], 'Info Gain vs margin', 'Mutual Information')
    fig3.savefig(os.path.join(images_dir, "info_gain_vs_margin.png"), dpi=200, bbox_inches='tight')
    plt.close(fig3)

    out_json = os.path.join(results_dir, "margin_scan_stats.json")
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({"margins": margins, "stats": stats}, f, ensure_ascii=False, indent=2)
    print(out_json)

if __name__ == '__main__':
    main()

