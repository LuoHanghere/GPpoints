import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _load_mod(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("thepoint_fast_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _ensure_dirs(mod):
    return mod.ensure_output_dirs()

def _errors_hist(arr, images_dir, margin, name='Random'):
    fig = plt.figure(figsize=(9,6))
    ax = fig.add_subplot(111)
    ax.hist(arr, bins=20, color='steelblue', alpha=0.85)
    ax.set_title(f"{name} errors @ margin={margin}")
    ax.set_xlabel('Relative Error')
    ax.set_ylabel('Count')
    base = name.lower().replace(' ', '_')
    fpath = os.path.join(images_dir, f"{base}_error_hist_margin_{margin}.png")
    fig.savefig(fpath, dpi=200, bbox_inches='tight')
    plt.close(fig)

def _boxplot(all_errors, labels, images_dir, name='Random'):
    fig = plt.figure(figsize=(9,6))
    ax = fig.add_subplot(111)
    ax.boxplot(all_errors, labels=labels, showmeans=True)
    ax.set_title(f'{name} errors vs margin')
    ax.set_ylabel('Relative Error')
    base = name.lower().replace(' ', '_')
    f2 = os.path.join(images_dir, f"{base}_errors_box_vs_margin.png")
    fig.savefig(f2, dpi=200, bbox_inches='tight')
    plt.close(fig)

def _read_cov_columns_np_fast(cov_path, col_indices, backend='auto'):
    usecols = [int(i) for i in col_indices]
    p = cov_path.lower()
    if p.endswith('.feather'):
        try:
            cols = [str(i) for i in usecols]
            df = pd.read_feather(cov_path, columns=cols)
            return df.values.astype(np.float32)
        except Exception:
            df_all = pd.read_feather(cov_path)
            df = df_all.iloc[:, usecols]
            return df.values.astype(np.float32)
    if backend in ('auto','polars'):
        try:
            import polars as pl
            df = pl.read_csv(cov_path, has_header=False, columns=usecols)
            return df.to_numpy().astype(np.float32)
        except Exception:
            pass
    if backend in ('auto','pyarrow'):
        try:
            df = pd.read_csv(cov_path, header=None, usecols=usecols, engine='pyarrow')
            return df.values.astype(np.float32)
        except Exception:
            pass
    df = pd.read_csv(cov_path, header=None, usecols=usecols)
    return df.values.astype(np.float32)

def _ensure_cov_feather_np(cov_path):
    p = cov_path.lower()
    if p.endswith('.feather'):
        return cov_path
    if p.endswith('.csv'):
        fp = cov_path[:-4] + '.feather'
        if os.path.exists(fp):
            return fp
    return cov_path

def _a_d_opt_replicates_np(cov_path, nodes, true_field, prior_mean, margins, replicates, num_obs, obs_noise, reader, images_dir, pool_size=400):
    aopt_all = []
    dopt_all = []
    a_last = []
    d_last = []
    labels = []
    cp = _ensure_cov_feather_np(cov_path)
    for margin in margins:
        mins = nodes.min(axis=0)
        maxs = nodes.max(axis=0)
        inner_mins = mins.copy()
        inner_maxs = maxs.copy()
        inner_mins[0] = mins[0] + (maxs[0] - mins[0]) * margin
        inner_maxs[0] = maxs[0] - (maxs[0] - mins[0]) * margin
        inner_mins[1] = mins[1] + (maxs[1] - mins[1]) * margin
        inner_maxs[1] = maxs[1] - (maxs[1] - mins[1]) * margin
        mask_x = (nodes[:, 0] >= inner_mins[0]) & (nodes[:, 0] <= inner_maxs[0])
        mask_y = (nodes[:, 1] >= inner_mins[1]) & (nodes[:, 1] <= inner_maxs[1])
        cand_idx = np.where(mask_x & mask_y)[0]
        if cand_idx.shape[0] < num_obs:
            cand_idx = np.arange(nodes.shape[0], dtype=np.int64)
        aerrs = []
        derrs = []
        last_a_idx = None
        last_d_idx = None
        for _ in range(replicates):
            if cand_idx.shape[0] <= pool_size:
                pool_idx = cand_idx.copy()
            else:
                pool_idx = cand_idx[np.random.permutation(cand_idx.shape[0])[:pool_size]]
            K_pool = _read_cov_columns_np_fast(cp, [int(i) for i in pool_idx.tolist()], backend=reader)
            S_d = []
            remaining = set(range(pool_idx.shape[0]))
            for _k in range(num_obs):
                best_j = None
                best_score = -np.inf
                for j in list(remaining)[:min(200, len(remaining))]:
                    sel_pos = [pool_idx[x] for x in (S_d + [j])]
                    cols_sel = K_pool[:, S_d + [j]]
                    K_oo_n = cols_sel[sel_pos, :]
                    K_oo_n = 0.5 * (K_oo_n + K_oo_n.T)
                    if obs_noise > 0:
                        for i in range(K_oo_n.shape[0]):
                            K_oo_n[i, i] += (obs_noise ** 2)
                    try:
                        sign, logdet = np.linalg.slogdet(K_oo_n)
                        score = logdet if sign > 0 else -1e9
                    except np.linalg.LinAlgError:
                        score = -1e9
                    if score > best_score:
                        best_score = score
                        best_j = j
                S_d.append(best_j)
                remaining.discard(best_j)
            dopt_indices = pool_idx[S_d]
            cols_d = K_pool[:, S_d]
            y_d = true_field[dopt_indices] + (np.random.randn(num_obs).astype(np.float32) * (obs_noise if obs_noise > 0 else 0.0))
            K_oo_d = cols_d[dopt_indices, :]
            K_oo_d = 0.5 * (K_oo_d + K_oo_d.T)
            if obs_noise > 0:
                for i in range(K_oo_d.shape[0]):
                    K_oo_d[i, i] += (obs_noise ** 2)
            y_tilde_d = y_d - prior_mean[dopt_indices]
            try:
                alpha_d = np.linalg.solve(K_oo_d, y_tilde_d)
            except np.linalg.LinAlgError:
                w, V = np.linalg.eigh(K_oo_d)
                w = np.maximum(w, max(1e-3, float(w.max()) * 1e-6))
                K_oo_psd = V @ np.diag(w) @ V.T
                alpha_d = np.linalg.solve(K_oo_psd, y_tilde_d)
            post_mean_d = prior_mean + cols_d @ alpha_d
            derrs.append(float(np.linalg.norm(post_mean_d - true_field) / np.linalg.norm(true_field)))
            last_d_idx = dopt_indices
            S_a = []
            remaining = set(range(pool_idx.shape[0]))
            for _k in range(num_obs):
                best_j = None
                best_score = np.inf
                for j in list(remaining)[:min(200, len(remaining))]:
                    sel_pos = [pool_idx[x] for x in (S_a + [j])]
                    cols_sel = K_pool[:, S_a + [j]]
                    K_oo_n = cols_sel[sel_pos, :]
                    K_oo_n = 0.5 * (K_oo_n + K_oo_n.T)
                    if obs_noise > 0:
                        for i in range(K_oo_n.shape[0]):
                            K_oo_n[i, i] += (obs_noise ** 2)
                    try:
                        invK = np.linalg.inv(K_oo_n)
                        score = float(np.trace(invK))
                    except np.linalg.LinAlgError:
                        score = np.inf
                    if score < best_score:
                        best_score = score
                        best_j = j
                S_a.append(best_j)
                remaining.discard(best_j)
            aopt_indices = pool_idx[S_a]
            cols_a = K_pool[:, S_a]
            y_a = true_field[aopt_indices] + (np.random.randn(num_obs).astype(np.float32) * (obs_noise if obs_noise > 0 else 0.0))
            K_oo_a = cols_a[aopt_indices, :]
            K_oo_a = 0.5 * (K_oo_a + K_oo_a.T)
            if obs_noise > 0:
                for i in range(K_oo_a.shape[0]):
                    K_oo_a[i, i] += (obs_noise ** 2)
            y_tilde_a = y_a - prior_mean[aopt_indices]
            try:
                alpha_a = np.linalg.solve(K_oo_a, y_tilde_a)
            except np.linalg.LinAlgError:
                w, V = np.linalg.eigh(K_oo_a)
                w = np.maximum(w, max(1e-3, float(w.max()) * 1e-6))
                K_oo_psd = V @ np.diag(w) @ V.T
                alpha_a = np.linalg.solve(K_oo_psd, y_tilde_a)
            post_mean_a = prior_mean + cols_a @ alpha_a
            aerrs.append(float(np.linalg.norm(post_mean_a - true_field) / np.linalg.norm(true_field)))
            last_a_idx = aopt_indices
        arr_a = np.array(aerrs, dtype=np.float64)
        arr_d = np.array(derrs, dtype=np.float64)
        _errors_hist(arr_a, images_dir, margin, name='A-opt')
        _errors_hist(arr_d, images_dir, margin, name='D-opt')
        aopt_all.append(arr_a)
        dopt_all.append(arr_d)
        a_last.append([int(x) for x in last_a_idx.tolist()])
        d_last.append([int(x) for x in last_d_idx.tolist()])
        labels.append(f"m={margin}")
    _boxplot(aopt_all, labels, images_dir, name='A-opt')
    _boxplot(dopt_all, labels, images_dir, name='D-opt')
    return aopt_all, dopt_all, a_last, d_last

def _numpy_fallback(cov_path, nodes_path, true_path, prior_path, margins, replicates, num_obs, obs_noise, reader='auto', opt_replicates=10):
    nodes = pd.read_csv(nodes_path, header=None).values[:, :3].astype(np.float32)
    true_field = pd.read_csv(true_path, header=None).values.astype(np.float32).reshape(-1)
    prior_mean = pd.read_csv(prior_path, header=None).values.astype(np.float32).reshape(-1)
    results_dir = os.path.join(os.path.dirname(__file__), "outputs", "results")
    images_dir = os.path.join(os.path.dirname(__file__), "outputs", "images")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    summary = {"margins": [], "stats": []}
    all_errors = []
    labels = []
    for margin in margins:
        mins = nodes.min(axis=0)
        maxs = nodes.max(axis=0)
        inner_mins = mins.copy()
        inner_maxs = maxs.copy()
        inner_mins[0] = mins[0] + (maxs[0] - mins[0]) * margin
        inner_maxs[0] = maxs[0] - (maxs[0] - mins[0]) * margin
        inner_mins[1] = mins[1] + (maxs[1] - mins[1]) * margin
        inner_maxs[1] = maxs[1] - (maxs[1] - mins[1]) * margin
        mask_x = (nodes[:, 0] >= inner_mins[0]) & (nodes[:, 0] <= inner_maxs[0])
        mask_y = (nodes[:, 1] >= inner_mins[1]) & (nodes[:, 1] <= inner_maxs[1])
        cand_idx = np.where(mask_x & mask_y)[0]
        if cand_idx.shape[0] < num_obs:
            cand_idx = np.arange(nodes.shape[0], dtype=np.int64)
        rel_errors = []
        for _ in range(replicates):
            perm = np.random.permutation(cand_idx.shape[0])
            obs_indices = cand_idx[perm[:num_obs]]
            noise = np.random.randn(num_obs).astype(np.float32) * (obs_noise if obs_noise > 0 else 0.0)
            obs_values = true_field[obs_indices] + noise
            cp = _ensure_cov_feather_np(cov_path)
            K_ao = _read_cov_columns_np_fast(cp, [int(i) for i in obs_indices.tolist()], backend=reader)
            K_oo = K_ao[obs_indices, :].copy()
            K_oo = (0.5 * (K_oo + K_oo.T)).astype(np.float32)
            if obs_noise > 0:
                for i in range(num_obs):
                    K_oo[i, i] += (obs_noise ** 2)
            y_tilde = obs_values - prior_mean[obs_indices]
            try:
                alpha = np.linalg.solve(K_oo, y_tilde)
            except np.linalg.LinAlgError:
                jitter = 1e-8
                solved = False
                for _j in range(8):
                    try:
                        alpha = np.linalg.solve(K_oo + jitter * np.eye(num_obs, dtype=np.float32), y_tilde)
                        solved = True
                        break
                    except np.linalg.LinAlgError:
                        jitter *= 10.0
                if not solved:
                    w, V = np.linalg.eigh(K_oo)
                    w = np.maximum(w, max(1e-3, float(w.max()) * 1e-6))
                    K_oo_psd = V @ np.diag(w) @ V.T
                    alpha = np.linalg.solve(K_oo_psd, y_tilde)
            post_mean = prior_mean + K_ao @ alpha
            rel = float(np.linalg.norm(post_mean - true_field) / np.linalg.norm(true_field))
            rel_errors.append(rel)
        # A/D-opt greedy selection on a pooled candidate subset
        pool_size = 400
        if cand_idx.shape[0] <= pool_size:
            pool_idx = cand_idx.copy()
        else:
            pool_idx = cand_idx[np.random.permutation(cand_idx.shape[0])[:pool_size]]
        cp = _ensure_cov_feather_np(cov_path)
        K_pool = _read_cov_columns_np_fast(cp, [int(i) for i in pool_idx.tolist()], backend=reader)  # (N, P)
        def _build_K_oo_noise(cols_mat, sel_pos, noise):
            K_oo = cols_mat[sel_pos, :]  # (k, k)
            K_oo = 0.5 * (K_oo + K_oo.T)
            if noise > 0:
                for i in range(K_oo.shape[0]):
                    K_oo[i, i] += (noise ** 2)
            return K_oo.astype(np.float32)
        # D-opt: maximize logdet(K_oo_noise)
        S_d = []
        remaining = set(range(pool_idx.shape[0]))
        for _ in range(num_obs):
            best_j = None
            best_score = -np.inf
            for j in list(remaining)[:min(200, len(remaining))]:
                sel_pos = [pool_idx[x] for x in (S_d + [j])]  # actual node indices for rows
                cols_sel = K_pool[:, S_d + [j]]
                K_oo_n = _build_K_oo_noise(cols_sel, sel_pos, obs_noise)
                try:
                    sign, logdet = np.linalg.slogdet(K_oo_n)
                    score = logdet if sign > 0 else -1e9
                except np.linalg.LinAlgError:
                    score = -1e9
                if score > best_score:
                    best_score = score
                    best_j = j
            S_d.append(best_j)
            remaining.discard(best_j)
        dopt_indices = pool_idx[S_d]
        cols_d = K_pool[:, S_d]
        y_d = true_field[dopt_indices] + (np.random.randn(num_obs).astype(np.float32) * (obs_noise if obs_noise > 0 else 0.0))
        K_oo_d = _build_K_oo_noise(cols_d, list(dopt_indices.tolist()), obs_noise)
        y_tilde_d = y_d - prior_mean[dopt_indices]
        try:
            alpha_d = np.linalg.solve(K_oo_d, y_tilde_d)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(K_oo_d)
            w = np.maximum(w, max(1e-3, float(w.max()) * 1e-6))
            K_oo_psd = V @ np.diag(w) @ V.T
            alpha_d = np.linalg.solve(K_oo_psd, y_tilde_d)
        post_mean_d = prior_mean + cols_d @ alpha_d
        dopt_err = float(np.linalg.norm(post_mean_d - true_field) / np.linalg.norm(true_field))
        # A-opt: minimize trace(inv(K_oo_noise))
        S_a = []
        remaining = set(range(pool_idx.shape[0]))
        for _ in range(num_obs):
            best_j = None
            best_score = np.inf
            for j in list(remaining)[:min(200, len(remaining))]:
                sel_pos = [pool_idx[x] for x in (S_a + [j])]
                cols_sel = K_pool[:, S_a + [j]]
                K_oo_n = _build_K_oo_noise(cols_sel, sel_pos, obs_noise)
                try:
                    invK = np.linalg.inv(K_oo_n)
                    score = float(np.trace(invK))
                except np.linalg.LinAlgError:
                    score = np.inf
                if score < best_score:
                    best_score = score
                    best_j = j
            S_a.append(best_j)
            remaining.discard(best_j)
        aopt_indices = pool_idx[S_a]
        cols_a = K_pool[:, S_a]
        y_a = true_field[aopt_indices] + (np.random.randn(num_obs).astype(np.float32) * (obs_noise if obs_noise > 0 else 0.0))
        K_oo_a = _build_K_oo_noise(cols_a, list(aopt_indices.tolist()), obs_noise)
        y_tilde_a = y_a - prior_mean[aopt_indices]
        try:
            alpha_a = np.linalg.solve(K_oo_a, y_tilde_a)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(K_oo_a)
            w = np.maximum(w, max(1e-3, float(w.max()) * 1e-6))
            K_oo_psd = V @ np.diag(w) @ V.T
            alpha_a = np.linalg.solve(K_oo_psd, y_tilde_a)
        post_mean_a = prior_mean + cols_a @ alpha_a
        aopt_err = float(np.linalg.norm(post_mean_a - true_field) / np.linalg.norm(true_field))
        arr = np.array(rel_errors, dtype=np.float64)
        _errors_hist(arr, images_dir, margin, name='Random')
        all_errors.append(arr)
        labels.append(f"m={margin}")
        summary["margins"].append(margin)
        summary["stats"].append({
            "margin": margin,
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "median": float(np.median(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "q75": float(np.quantile(arr, 0.75))
        })
    aopt_all, dopt_all, a_last, d_last = _a_d_opt_replicates_np(cov_path, nodes, true_field, prior_mean, margins, opt_replicates, num_obs, obs_noise, reader, images_dir)
    for i in range(len(margins)):
        s = summary["stats"][i]
        arr_a = aopt_all[i]
        arr_d = dopt_all[i]
        s.update({
            "aopt_error": float(arr_a.mean()),
            "dopt_error": float(arr_d.mean()),
            "aopt_errors": [float(x) for x in arr_a.tolist()],
            "dopt_errors": [float(x) for x in arr_d.tolist()],
            "aopt_indices": a_last[i],
            "dopt_indices": d_last[i]
        })
    _boxplot(all_errors, labels, images_dir, name='Random')
    out_json = os.path.join(results_dir, "batch_cov_random_margin_stats.json")
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(out_json)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--margins', type=float, nargs='+', default=[0.0,0.1,0.2,0.3,0.4])
    parser.add_argument('--replicates', type=int, default=30)
    parser.add_argument('--opt_replicates', type=int, default=10)
    parser.add_argument('--num_obs', type=int, default=5)
    parser.add_argument('--obs_noise', type=float, default=0.4)
    parser.add_argument('--reader', choices=['auto','polars','pyarrow','pandas'], default='auto')
    parser.add_argument('--cov_path', default=r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv")
    parser.add_argument('--nodes_path', default=r"E:\LH\work\Thecode\point\nodes.csv")
    parser.add_argument('--true_path', default=r"E:\LH\work\Thecode\point\temperature_data.csv")
    parser.add_argument('--prior_path', default=r"E:\LH\work\Thecode\point\reconstructed_fields.csv")
    args = parser.parse_args()
    mod_path = os.path.join(os.path.dirname(__file__), 'thepoint_fast.py')
    try:
        mod = _load_mod(mod_path)
        nodes, true_field, prior_mean = mod.load_data(args.nodes_path, args.true_path, args.prior_path)
        results_dir, images_dir = _ensure_dirs(mod)
        cov_path = mod.ensure_cov_feather(args.cov_path)
        summary = {"margins": [], "stats": []}
        all_errors = []
        labels = []
        for margin in args.margins:
            rel_errors = []
            for _ in range(args.replicates):
                obs_indices = mod.select_3d_interior_points(nodes, args.num_obs, margin=margin)
                obs_values = true_field[obs_indices] + (mod.torch.randn(args.num_obs, dtype=mod.DTYPE, device=mod.DEVICE) * args.obs_noise if args.obs_noise > 0 else mod.torch.zeros(args.num_obs, dtype=mod.DTYPE, device=mod.DEVICE))
                K_ao = mod.read_cov_columns_fast(cov_path, [int(i) for i in obs_indices.detach().cpu().numpy().tolist()], backend=args.reader)
                post_mean = mod.gp_posterior_mean_from_blocks(prior_mean, K_ao, obs_indices, obs_values, obs_noise=args.obs_noise, jitter_start=1e-8)
                rel = float((mod.torch.norm(post_mean - true_field) / mod.torch.norm(true_field)).item())
                rel_errors.append(rel)
            arr = np.array(rel_errors, dtype=np.float64)
            _errors_hist(arr, images_dir, margin, name='Random')
            all_errors.append(arr)
            labels.append(f"m={margin}")
            summary["margins"].append(margin)
            summary["stats"].append({
                "margin": margin,
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "median": float(np.median(arr)),
                "q25": float(np.quantile(arr, 0.25)),
                "q75": float(np.quantile(arr, 0.75))
            })
        aopt_all, dopt_all, a_last, d_last = _a_d_opt_replicates_np(cov_path, nodes.detach().cpu().numpy(), true_field.detach().cpu().numpy().reshape(-1), prior_mean.detach().cpu().numpy().reshape(-1), args.margins, args.opt_replicates, args.num_obs, args.obs_noise, args.reader, images_dir)
        for i in range(len(args.margins)):
            s = summary["stats"][i]
            arr_a = aopt_all[i]
            arr_d = dopt_all[i]
            s.update({
                "aopt_error": float(arr_a.mean()),
                "dopt_error": float(arr_d.mean()),
                "aopt_errors": [float(x) for x in arr_a.tolist()],
                "dopt_errors": [float(x) for x in arr_d.tolist()],
                "aopt_indices": a_last[i],
                "dopt_indices": d_last[i]
            })
        _boxplot(all_errors, labels, images_dir, name='Random')
        out_json = os.path.join(results_dir, "batch_cov_random_margin_stats.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(out_json)
    except Exception:
        _numpy_fallback(args.cov_path, args.nodes_path, args.true_path, args.prior_path, args.margins, args.replicates, args.num_obs, args.obs_noise, reader=args.reader, opt_replicates=args.opt_replicates)

if __name__ == '__main__':
    main()