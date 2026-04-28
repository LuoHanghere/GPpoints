import os
import json
import time
import argparse
import torch
import pandas as pd
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

DTYPE = torch.float32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_nodes(nodes_path):
    nodes = torch.tensor(pd.read_csv(nodes_path, header=None).values[:, :3], dtype=DTYPE, device=DEVICE)
    return nodes

def select_interior_candidates(nodes, margin=0.1):
    coords = nodes[:, :3]
    mins, maxs = torch.min(coords, dim=0).values, torch.max(coords, dim=0).values
    # 仅限制 x、y 边界，z 轴不受限
    inner_mins = mins.clone()
    inner_maxs = maxs.clone()
    inner_mins[0] = mins[0] + (maxs[0] - mins[0]) * margin  # x
    inner_maxs[0] = maxs[0] - (maxs[0] - mins[0]) * margin
    inner_mins[1] = mins[1] + (maxs[1] - mins[1]) * margin  # y
    inner_maxs[1] = maxs[1] - (maxs[1] - mins[1]) * margin
    mask_x = (coords[:, 0] >= inner_mins[0]) & (coords[:, 0] <= inner_maxs[0])
    mask_y = (coords[:, 1] >= inner_mins[1]) & (coords[:, 1] <= inner_maxs[1])
    mask = mask_x & mask_y
    return torch.where(mask)[0]


def kernel(Xa, Xb, alpha=0.3, sigma_f=1.0):
    dist = torch.cdist(Xa, Xb, p=2)
    return (sigma_f ** 2) * torch.exp(-alpha * dist)

# --- CSV 列读取（协方差） ---
def read_cov_columns_fast(cov_path, col_indices, backend='pyarrow'):
    usecols = [int(i) for i in col_indices]
    if cov_path.lower().endswith('.npz'):
        try:
            data = np.load(cov_path)
            modes = data['modes']
            Sigma_a = data['Sigma_a']
            modes_use = modes[usecols, :]
            K_cols = modes @ (Sigma_a @ modes_use.T)
            return torch.tensor(K_cols, dtype=DTYPE, device=DEVICE)
        except Exception as e:
            print("Error loading .npz covariance:", e)
            pass

    # 优先使用 Feather（列式，读取更快）
    if cov_path.lower().endswith('.feather'):
        try:
            colnames = [str(i) for i in usecols]
            df = pd.read_feather(cov_path, columns=colnames)
            return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
        except Exception:
            # 回退：读取整份 Feather 再按位置切片
            try:
                df_all = pd.read_feather(cov_path)
                # 优先按列名选择，否则按位置选择
                try:
                    df = df_all[[str(i) for i in usecols]]
                except Exception:
                    df = df_all.iloc[:, usecols]
                return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
            except Exception:
                pass
    if backend in ('auto', 'pyarrow'):
        try:
            import pyarrow
            df = pd.read_csv(cov_path, header=None, usecols=usecols, engine='pyarrow')
            return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
        except Exception:
            pass
    if backend in ('auto', 'polars'):
        try:
            import polars as pl
            df = pl.read_csv(cov_path, has_header=False, columns=usecols)
            return torch.tensor(df.to_numpy(), dtype=DTYPE, device=DEVICE)
        except Exception:
            pass
    # 回退到 pandas 默认
    df = pd.read_csv(cov_path, header=None, usecols=usecols)
    return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)

# 将 CSV 转换为 Feather 列式文件以提速（一次性）
def ensure_cov_feather(cov_csv_path):
    if cov_csv_path.lower().endswith('.npz'):
        return cov_csv_path
    if not cov_csv_path.lower().endswith('.csv'):
        return cov_csv_path
    feather_path = cov_csv_path[:-4] + '.feather'
    if os.path.exists(feather_path):
        return feather_path
    print(f"首次运行：正在将 CSV -> Feather（这一步较慢，仅一次）\n源: {cov_csv_path}\n目标: {feather_path}")
    df = pd.read_csv(cov_csv_path, header=None, dtype=np.float32)
    df.columns = [str(i) for i in range(df.shape[1])]
    df.to_feather(feather_path)
    print("转换完成，后续将沿用 Feather 以加速列读取。")
    return feather_path

# D-opt 贪心选择
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

def dopt_select(nodes, candidate_idx, num_points=5, alpha=0.3, sigma_f=1.0, noise_var=0.01, tie_break="centroid", cov_path=None, reader='pyarrow', refine_top_k=50, repel_weight=0.0, criterion='D'):
    S = []  
    info_gains = []
    sigma2 = float(noise_var)
    L = None  # 增量维护 Cholesky 因子（K_SS + sigma^2 I 的下三角）

    centroid = torch.mean(nodes[candidate_idx], dim=0)

    # 若使用协方差文件，按需增量读取列形成 K[:, S]
    K_cols = None  # 形状 (N, |S|)
    diag_const = None  # 估计 K(cc) 常数

    if criterion.upper() == 'A':
        # 全量计算 K(cc) 时，缓存 K(cc) 常数
        desc="A-opt 贪心选择"
    else:
        desc="D-opt 贪心选择"
    
    for i in tqdm(range(num_points), desc=desc):
        # Remaining candidates
        remaining = [idx for idx in candidate_idx.tolist() if idx not in S]
        if not remaining:
            break
        remaining_t = torch.tensor(remaining, dtype=torch.long, device=DEVICE)

        if len(S) == 0:
            # 首点：平局按“距候选质心最远”打破（或随机）
            if tie_break == "centroid":
                dists = torch.norm(nodes[remaining_t] - centroid, dim=1)
                best_pos = int(torch.argmax(dists).item())
                chosen = remaining[best_pos]
            else:
                best_pos = int(torch.randperm(len(remaining), device=DEVICE)[0].item())
                chosen = remaining[best_pos]
            S.append(chosen)
            if cov_path is None:
                kcc = float(sigma_f ** 2)
                info_gains.append(0.5 * np.log(1.0 + kcc / sigma2))
                # 初始化 L 为 1x1（sqrt(kcc + sigma^2)）
                L = torch.tensor([[np.sqrt(kcc + sigma2)]], dtype=DTYPE, device=DEVICE)
            else:
                # 读取首列，建立 K[:, S]
                print(f"读取协方差列: index={chosen}")
                K_new = read_cov_columns_fast(cov_path, [chosen], backend=reader)
                K_cols = K_new  # (N,1)
                kcc = float(K_cols[chosen, 0].item())
                info_gains.append(0.5 * np.log(1.0 + kcc / sigma2))
                L = torch.tensor([[np.sqrt(kcc + sigma2)]], dtype=DTYPE, device=DEVICE)
            continue

        # 计算 tau(c)（批量），使用已维护的 L
        if cov_path is None:
            X_S = nodes[torch.tensor(S, dtype=torch.long, device=DEVICE)]
            X_rem = nodes[remaining_t]
            K_cS = kernel(X_rem, X_S, alpha=alpha, sigma_f=sigma_f)  # (#rem, |S|)
            V = torch.cholesky_solve(K_cS.T, L)                      # (|S|, #rem)
            tau_vec = (sigma_f ** 2) - torch.sum(K_cS * V.T, dim=1)  # (#rem,)
        else:
            K_cS = K_cols[remaining_t, :]                            # (#rem, |S|)
            V = torch.cholesky_solve(K_cS.T, L)                      # (|S|, #rem)
            if diag_const is None:
                diag_const = float(K_cols[S[0], 0].item())
            tau_vec = diag_const - torch.sum(K_cS * V.T, dim=1)      # (#rem,)
        tau_vec = torch.clamp(tau_vec, min=1e-12)

        # 选择候选：二阶段精炼（先粗选 top-k，再精算真实信息增益）
        if cov_path is not None and refine_top_k > 0 and len(S) >= 1:
            topk = int(min(refine_top_k, len(remaining)))
            _, top_pos = torch.topk(tau_vec, k=topk)
            best_score = -1e9
            chosen = remaining[int(top_pos[0].item())]  # 默认回退
            S_t = torch.tensor(S, dtype=torch.long, device=DEVICE)
            for pos in top_pos.tolist():
                c_idx = remaining[int(pos)]
                K_c_col = read_cov_columns_fast(cov_path, [c_idx], backend=reader)  # (N,1)
                k_vec_exact = K_c_col[S_t, 0]  # k_{S,c}
                kcc_exact = float(K_c_col[c_idx, 0].item())
                # w = L^{-1} k；beta_sq = kcc + sigma2 - ||w||^2
                w = torch.triangular_solve(k_vec_exact.view(-1, 1), L, upper=False).solution.view(-1)
                beta_sq = kcc_exact + sigma2 - torch.sum(w * w)
                beta_sq = float(torch.clamp(beta_sq, min=1e-12).item())
                if criterion.upper() == 'A':
                    # A-opt：全局方差减少量 ~ ||r||^2 / beta_sq
                    v = torch.cholesky_solve(k_vec_exact.view(-1, 1), L).view(-1)
                    r = K_c_col.view(-1) - (K_cols @ v)
                    score = float((torch.dot(r, r) / beta_sq).item())
                else:
                    # D-opt：用真实 tau 精算
                    tau_exact = float((kcc_exact - torch.sum(w * w)).item())
                    score = tau_exact
                # 防聚集惩罚（可选）
                if repel_weight > 0.0:
                    dists = torch.norm(nodes[c_idx] - nodes[S_t], dim=1)
                    min_d = float(torch.min(dists).item())
                    score = score - repel_weight / (min_d + 1e-6)
                if score > best_score:
                    best_score = score
                    chosen = c_idx
        else:
            # 无协方差或不精炼：直接选 tau 最大者；第二点仍采用距离最大避免黏连
            if len(S) == 1:
                s0 = torch.tensor([S[0]], dtype=torch.long, device=DEVICE)
                dists = torch.norm(nodes[remaining_t] - nodes[s0], dim=1)
                best_pos = int(torch.argmax(dists).item())
                chosen = remaining[best_pos]
            else:
                best_pos = int(torch.argmax(tau_vec).item())
                chosen = remaining[best_pos]

        S.append(chosen)

        # 读取新列并增量更新 L（Block-Cholesky），并以真实 tau 记录信息增益
        if cov_path is not None:
            print(f"读取协方差列: index={chosen}")
            K_new = read_cov_columns_fast(cov_path, [chosen], backend=reader)  # (N,1)
            K_cols = K_new if K_cols is None else torch.cat([K_cols, K_new], dim=1)
            k_vec = K_cols[torch.tensor(S[:-1], dtype=torch.long, device=DEVICE), -1]  # k_{S, c}
            kcc = float(K_cols[chosen, -1].item())
        else:
            X_S = nodes[torch.tensor(S[:-1], dtype=torch.long, device=DEVICE)]
            x_c = nodes[torch.tensor([chosen], dtype=torch.long, device=DEVICE)]
            k_vec = kernel(X_S, x_c, alpha=alpha, sigma_f=sigma_f).view(-1)          # k_{S, c}
            kcc = float((sigma_f ** 2))

        # 计算 w = L^{-1} k_vec
        w = torch.triangular_solve(k_vec.view(-1, 1), L, upper=False).solution.view(-1)
        beta_sq = kcc + sigma2 - torch.sum(w * w)
        beta = torch.sqrt(torch.clamp(beta_sq, min=1e-12))

        # 扩展 L
        s = L.shape[0]
        L_new = torch.zeros((s + 1, s + 1), dtype=DTYPE, device=DEVICE)
        L_new[:s, :s] = L
        L_new[s, :s] = w
        L_new[s, s] = beta
        L = L_new

        # 以真实 tau 记录信息增益
        tau_noiseless = torch.clamp(beta_sq - sigma2, min=1e-12)
        info_gains.append(0.5 * np.log(1.0 + float(tau_noiseless.item()) / sigma2))

    # Compute total mutual information（使用最终 L）
    if L is not None:
        logdet_K = 2.0 * torch.sum(torch.log(torch.diag(L))).item()
        info_gain_total = 0.5 * (logdet_K - len(S) * np.log(sigma2))
    else:
        info_gain_total = 0.0

    return torch.tensor(S, dtype=torch.long, device=DEVICE), info_gains, info_gain_total

# 导出结果
def ensure_output_dirs(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "outputs")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir

def main():
    torch.set_default_dtype(DTYPE)
    torch.set_grad_enabled(False)

    # Config
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_points', type=int, default=5)
    parser.add_argument('--margin', type=float, default=0.0)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--sigma_f', type=float, default=1.0)
    parser.add_argument('--noise_var', type=float, default=0.01)
    parser.add_argument('--criterion', type=str, default='D', choices=['D','A'])
    parser.add_argument('--refine_top_k', type=int, default=5)
    parser.add_argument('--repel_weight', type=float, default=0.0)
    parser.add_argument('--nodes_path', type=str, default=r"E:\LH\work\Thecode\point\nodes.csv")
    parser.add_argument('--cov_path', type=str, default=r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv")
    args = parser.parse_args()
    num_points = args.num_points
    margin = args.margin
    alpha = args.alpha
    sigma_f = args.sigma_f
    noise_var = args.noise_var

    t0 = time.perf_counter()
    nodes = load_nodes(args.nodes_path)
    cand_idx = select_interior_candidates(nodes, margin=margin)
    selected_idx, info_gains, info_gain_total = dopt_select(
        nodes, cand_idx, num_points=num_points, alpha=alpha, sigma_f=sigma_f, noise_var=noise_var, tie_break="centroid",
        cov_path=ensure_cov_feather(args.cov_path), reader='pyarrow',
        refine_top_k=args.refine_top_k, repel_weight=args.repel_weight, criterion=args.criterion
    )
    elapsed = time.perf_counter() - t0

    # Export JSON
    results_dir = ensure_output_dirs()
    out_path = os.path.join(results_dir, "selected_points_dopt.json")
    payload = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "device": str(DEVICE),
        "dtype": str(DTYPE),
        "num_points": num_points,
        "margin": margin,
        "alpha": alpha,
        "sigma_f": sigma_f,
        "noise_var": noise_var,
        "criterion": args.criterion,
        "refine_top_k": args.refine_top_k,
        "repel_weight": args.repel_weight,
        "selected_indices": selected_idx.tolist(),
        "info_gains": info_gains,
        "info_gain_total": info_gain_total,
        "elapsed_seconds": elapsed,
     }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"D-opt 选点已导出: {out_path}")
    print(f"信息增益(每步): {[float(x) for x in info_gains]}")
    print(f"总信息增益: {info_gain_total:.6f}")
    print(f"耗时: {elapsed:.2f}s")



if __name__ == "__main__":
    main()
