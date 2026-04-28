import os
import json
import time
import argparse
import torch
import random
import pandas as pd
import numpy as np
import matplotlib
import hashlib
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv

# --- Config ---
DTYPE = torch.float32  # 使用 float32 加速
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(nodes_path, true_path, prior_path):
    """加载节点、真实场和先验均值，返回 torch 张量 (DEVICE, DTYPE)。"""
    nodes = torch.tensor(pd.read_csv(nodes_path, header=None).values[:, :3], dtype=DTYPE, device=DEVICE)
    true_field = torch.tensor(pd.read_csv(true_path, header=None).values, dtype=DTYPE, device=DEVICE).flatten()
    prior_mean = torch.tensor(pd.read_csv(prior_path, header=None).values, dtype=DTYPE, device=DEVICE).flatten()
    return nodes, true_field, prior_mean

def select_3d_interior_points(nodes, num_obs, margin=0.2):
    coords = nodes[:, :3]
    mins, maxs = torch.min(coords, dim=0).values, torch.max(coords, dim=0).values
    # 仅在 x、y 轴上缩进，z 轴不受限
    inner_mins = mins.clone()
    inner_maxs = maxs.clone()
    inner_mins[0] = mins[0] + (maxs[0] - mins[0]) * margin  # x
    inner_maxs[0] = maxs[0] - (maxs[0] - mins[0]) * margin
    inner_mins[1] = mins[1] + (maxs[1] - mins[1]) * margin  # y
    inner_maxs[1] = maxs[1] - (maxs[1] - mins[1]) * margin
    # z 轴保持原范围（不受限）
    mask_x = (coords[:, 0] >= inner_mins[0]) & (coords[:, 0] <= inner_maxs[0])
    mask_y = (coords[:, 1] >= inner_mins[1]) & (coords[:, 1] <= inner_maxs[1])
    mask = mask_x & mask_y
    interior_indices = torch.where(mask)[0]
    # 若内部候选不足，退化为全局随机选取
    if interior_indices.shape[0] < num_obs:
        perm = torch.randperm(coords.shape[0], device=DEVICE)
        return perm[:num_obs]
    perm = torch.randperm(interior_indices.shape[0], device=DEVICE)
    return interior_indices[perm[:num_obs]]

def select_global_random_points(nodes, num_obs):
    N = nodes.shape[0]
    perm = torch.randperm(N, device=DEVICE)
    return perm[:num_obs]

# --- Cov blocks fast reader ---
def read_cov_columns_fast(cov_path, col_indices, backend='auto'):
    """尝试使用 Feather/Polars/pyarrow 加速读取指定列；失败则回退到 pandas 默认。"""
    usecols = [int(i) for i in col_indices]
    # 优先使用 Feather（列式存储，按列读取更快）
    if cov_path.lower().endswith('.feather'):
        try:
            colnames = [str(i) for i in usecols]
            df = pd.read_feather(cov_path, columns=colnames)
            return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
        except Exception:
            # 回退为全量读取再按位置切片（一次性少量列时仍较快）
            df_all = pd.read_feather(cov_path)
            df = df_all.iloc[:, usecols]
            return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
    if backend in ('auto', 'polars'):
        try:
            import polars as pl
            df = pl.read_csv(cov_path, has_header=False, columns=usecols)
            K_ao_np = df.to_numpy()
            return torch.tensor(K_ao_np, dtype=DTYPE, device=DEVICE)
        except Exception:
            pass
    if backend in ('auto', 'pyarrow'):
        try:
            import pyarrow  # noqa: F401
            df = pd.read_csv(cov_path, header=None, usecols=usecols, engine='pyarrow')
            return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)
        except Exception:
            pass
    df = pd.read_csv(cov_path, header=None, usecols=usecols)
    return torch.tensor(df.values, dtype=DTYPE, device=DEVICE)

# 若提供 CSV 路径，优先寻找同名 Feather
def ensure_cov_feather(cov_path):
    if cov_path.lower().endswith('.feather'):
        return cov_path
    if cov_path.lower().endswith('.csv'):
        fp = cov_path[:-4] + '.feather'
        if os.path.exists(fp):
            return fp
    return cov_path

def ensure_vtu_path(p):
    return p if p.lower().endswith('.vtu') else (p + '.vtu' if os.path.exists(p + '.vtu') else p)

def build_laplace_beltrami_from_vtu_aligned(vtu_path, nodes):
    mesh = pv.read(ensure_vtu_path(vtu_path))
    surf = mesh.triangulate() if isinstance(mesh, pv.PolyData) else mesh.extract_surface().triangulate()
    pts = surf.points.astype(np.float64)
    faces_v = surf.faces.reshape(-1, 4)[:, 1:]
    nodes_np = nodes.detach().cpu().numpy().astype(np.float64)
    N = nodes_np.shape[0]
    v2n = np.full(pts.shape[0], -1, dtype=np.int64)
    for i in range(N):
        j = surf.find_closest_point(nodes_np[i])
        v2n[j] = i
    faces = []
    for tri in faces_v:
        i, j, k = tri
        ni, nj, nk = v2n[i], v2n[j], v2n[k]
        if ni >= 0 and nj >= 0 and nk >= 0:
            faces.append([ni, nj, nk])
    faces = np.array(faces, dtype=np.int64)
    I, J, V = [], [], []
    diag = np.zeros(N, dtype=np.float64)
    varea = np.zeros(N, dtype=np.float64)
    def cot(a,b,c):
        u=a-c; v=b-c
        d=np.dot(u,v); cros=np.linalg.norm(np.cross(u,v))+1e-12
        return d/cros
    for tri in faces:
        i,j,k = tri
        pi,pj,pk = nodes_np[i],nodes_np[j],nodes_np[k]
        area = 0.5*np.linalg.norm(np.cross(pj-pi, pk-pi))+1e-15
        varea[i]+=area/3.0; varea[j]+=area/3.0; varea[k]+=area/3.0
        ci = cot(pj,pk,pi); cj = cot(pk,pi,pj); ck = cot(pi,pj,pk)
        w_ij=0.5*ck; w_jk=0.5*ci; w_ki=0.5*cj
        for a,b,w in [(i,j,w_ij),(j,i,w_ij),(j,k,w_jk),(k,j,w_jk),(k,i,w_ki),(i,k,w_ki)]:
            I.append(a); J.append(b); V.append(-w)
        diag[i]+= (w_ij+w_ki); diag[j]+= (w_ij+w_jk); diag[k]+= (w_jk+w_ki)
    for idx in range(N):
        I.append(idx); J.append(idx); V.append(diag[idx])
    W = torch.sparse_coo_tensor(indices=torch.tensor([I,J],dtype=torch.long), values=torch.tensor(V,dtype=DTYPE), size=(N,N), device=DEVICE).coalesce()
    Minv = torch.tensor(1.0/(varea+1e-15), dtype=DTYPE, device=DEVICE)
    idx = W.indices(); val = W.values()*Minv[idx[0]]
    L = torch.sparse_coo_tensor(idx, val, size=W.size(), device=DEVICE).coalesce()
    return L

def pde_refine(mean_init, L, sigma_p=1e-6, steps=20, lr=1e-4):
    s = mean_init.detach().clone().to(torch.float64)
    Lin = torch.sparse_coo_tensor(L.indices(), L.values().to(torch.float64), size=L.size(), device=L.device)
    m0 = mean_init.detach().to(torch.float64)
    v = torch.randn(s.shape[0], dtype=torch.float64, device=s.device)
    v = v / (torch.norm(v) + 1e-12)
    for _ in range(5):
        Lv = torch.sparse.mm(Lin, v.view(-1,1)).view(-1)
        LtLv = torch.sparse.mm(Lin, Lv.view(-1,1)).view(-1)
        nrm = torch.norm(LtLv) + 1e-12
        v = LtLv / nrm
    Lv = torch.sparse.mm(Lin, v.view(-1,1)).view(-1)
    LtLv = torch.sparse.mm(Lin, Lv.view(-1,1)).view(-1)
    lam = (torch.dot(v, LtLv) / (torch.dot(v, v) + 1e-12)).item()
    scale = np.sqrt(max(lam, 1e-12))
    Lin = torch.sparse_coo_tensor(L.indices(), (L.values().to(torch.float64) / scale), size=L.size(), device=L.device)
    for _ in range(steps):
        g1 = s - m0
        Ls = torch.sparse.mm(Lin, s.view(-1,1)).view(-1)
        LtLs = torch.sparse.mm(Lin, Ls.view(-1,1)).view(-1)
        grad = g1 + (sigma_p**2) * LtLs
        s = s - lr * grad
        if torch.isnan(s).any():
            break
    return s.to(mean_init.dtype)

def pde_refine_cg(mean_init, L, lam=1e-6, max_iter=100, tol=1e-6):
    b = mean_init.detach().to(torch.float64)
    Lin = torch.sparse_coo_tensor(L.indices(), L.values().to(torch.float64), size=L.size(), device=L.device)
    s = b.clone()
    def apply(x):
        x = x.view(-1,1)
        Lx = torch.sparse.mm(Lin, x).view(-1)
        LtLx = torch.sparse.mm(Lin.transpose(0,1), Lx.view(-1,1)).view(-1)
        y = x.view(-1) + lam * LtLx
        return y
    r = b - apply(s)
    p = r.clone()
    rs_old = torch.dot(r, r)
    for _ in range(max_iter):
        Ap = apply(p)
        denom = torch.dot(p, Ap) + 1e-18
        alpha = rs_old / denom
        s = s + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if rs_new.sqrt().item() < tol:
            break
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
    return s.to(mean_init.dtype)

def map_with_pde(L, obs_indices, y_obs, prior_mean, sigma_n=0.01, sigma_p=1e-6, lam=1e-6, max_iter=300, tol=1e-6, var_weight=None, bc_indices=None, bc_values=None, bc_weight=None):
    N = prior_mean.shape[0]
    b = prior_mean.detach().to(torch.float64) * lam
    b = b.clone()
    b[obs_indices] = b[obs_indices] + (y_obs.detach().to(torch.float64)) * (1.0 / (sigma_n ** 2))
    Lin = torch.sparse_coo_tensor(L.indices(), L.values().to(torch.float64), size=L.size(), device=L.device)
    v = torch.randn(N, dtype=torch.float64, device=prior_mean.device)
    v = v / (torch.norm(v) + 1e-12)
    for _ in range(5):
        Lv = torch.sparse.mm(Lin, v.view(-1,1)).view(-1)
        LtLv = torch.sparse.mm(Lin, Lv.view(-1,1)).view(-1)
        nrm = torch.norm(LtLv) + 1e-12
        v = LtLv / nrm
    Lv = torch.sparse.mm(Lin, v.view(-1,1)).view(-1)
    LtLv = torch.sparse.mm(Lin, Lv.view(-1,1)).view(-1)
    lam_spec = (torch.dot(v, LtLv) / (torch.dot(v, v) + 1e-12)).item()
    scale = np.sqrt(max(lam_spec, 1e-12))
    Lin = torch.sparse_coo_tensor(L.indices(), (L.values().to(torch.float64) / scale), size=L.size(), device=L.device)
    diag = torch.full((N,), lam, dtype=torch.float64, device=prior_mean.device)
    diag[obs_indices] = diag[obs_indices] + (1.0 / (sigma_n ** 2))
    if bc_indices is not None and bc_values is not None and bc_weight is not None:
        diag[bc_indices] = diag[bc_indices] + bc_weight
        b[bc_indices] = b[bc_indices] + (bc_values.to(torch.float64)) * bc_weight
    def apply(x):
        x = x.view(-1,1)
        Lx = torch.sparse.mm(Lin, x).view(-1)
        LtLx = torch.sparse.mm(Lin.transpose(0,1), Lx.view(-1,1)).view(-1)
        if var_weight is not None:
            y = diag * x.view(-1) + (sigma_p ** 2) * (var_weight * LtLx)
        else:
            y = diag * x.view(-1) + (sigma_p ** 2) * LtLx
        return y
    s = prior_mean.detach().to(torch.float64)
    r = b - apply(s)
    p = r.clone()
    rs_old = torch.dot(r, r)
    for _ in range(max_iter):
        Ap = apply(p)
        denom = torch.dot(p, Ap) + 1e-18
        alpha = rs_old / denom
        s = s + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if rs_new.sqrt().item() < tol:
            break
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
    return s.to(prior_mean.dtype)

# --- Kernel path ---
def kernel(Xa, Xb, alpha=0.3, sigma_f=1.0):
    """拉普拉斯核 k(x,z) = sigma_f^2 * exp(-alpha * ||x-z||_2)."""
    dist = torch.cdist(Xa, Xb, p=2)
    return (sigma_f ** 2) * torch.exp(-alpha * dist)

def gp_posterior_mean_diagvar(nodes, prior_mean, obs_indices, obs_values, alpha=0.3, obs_noise=0.01, sigma_f=1.0):
    """
    使用核函数只构造必要的块矩阵，计算后验均值和后验方差对角线。
    - nodes: (N,3)
    - prior_mean: (N,)
    - obs_indices: 观测点索引 (m,)
    - obs_values: 观测值 (m,)
    返回: post_mean (N,), post_var_diag (N,)
    """
    X_all = nodes
    X_obs = nodes[obs_indices]

    # K_oo + Sigma_y (m x m)
    K_oo = kernel(X_obs, X_obs, alpha=alpha, sigma_f=sigma_f)
    K_oo = K_oo + (obs_noise ** 2) * torch.eye(K_oo.shape[0], dtype=DTYPE, device=DEVICE)

    # Cholesky 分解与求解 (稳定且高效)
    L = torch.linalg.cholesky(K_oo)

    # 均值修正项：prior_mean + K_ao * (K_oo+Sig_y)^{-1} * (y - A mu_prior)
    K_ao = kernel(X_all, X_obs, alpha=alpha, sigma_f=sigma_f)  # (N, m)
    y_tilde = obs_values - prior_mean[obs_indices]             # (m,)
    # 解 alpha_vec = (K_oo+Sig_y)^{-1} y_tilde
    alpha_vec = torch.cholesky_solve(y_tilde.unsqueeze(1), L).squeeze(1)
    post_mean = prior_mean + K_ao @ alpha_vec

    # 方差对角线：var_i = k(x_i,x_i) - k(x_i,X_obs) (K_oo+Sig_y)^{-1} k(X_obs,x_i)
    V = torch.cholesky_solve(K_ao.T, L)                        # (m, N)
    k_ii = torch.full((X_all.shape[0],), sigma_f ** 2, dtype=DTYPE, device=DEVICE)
    post_var_diag = k_ii - torch.sum(K_ao * V.T, dim=1)        # (N,)
    return post_mean, post_var_diag

# --- Cov blocks posterior (robust solve) ---
def gp_posterior_mean_from_blocks(prior_mean, K_ao, obs_indices, obs_values, obs_noise=0.01, jitter_start=1e-8):
    m = obs_indices.shape[0]
    K_oo = K_ao[obs_indices, :]  # (m, m)
    base = 0.5 * (K_oo + K_oo.T) + (obs_noise ** 2) * torch.eye(m, dtype=DTYPE, device=DEVICE)
    jitter = jitter_start
    K_oo_noise = base
    for _ in range(8):
        try:
            y_tilde = obs_values - prior_mean[obs_indices]
            alpha_vec = torch.linalg.solve(K_oo_noise, y_tilde)
            post_mean = prior_mean + K_ao @ alpha_vec
            return post_mean
        except Exception:
            jitter *= 10.0
            K_oo_noise = base + jitter * torch.eye(m, dtype=DTYPE, device=DEVICE)
    evals, evecs = torch.linalg.eigh(base)
    evals = torch.clamp(evals, min=max(1e-3, float(evals.max().item()) * 1e-6))
    K_oo_noise = evecs @ torch.diag(evals) @ evecs.T
    y_tilde = obs_values - prior_mean[obs_indices]
    alpha_vec = torch.linalg.solve(K_oo_noise, y_tilde)
    post_mean = prior_mean + K_ao @ alpha_vec
    return post_mean

# --- 输出工具 ---
def ensure_output_dirs(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "outputs")
    results_dir = os.path.join(base_dir, "results")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    return results_dir, images_dir

def ensure_vtk_dir(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "outputs")
    vtk_dir = os.path.join(base_dir, "vtk")
    os.makedirs(vtk_dir, exist_ok=True)
    return vtk_dir

def build_surface_mesh_from_points(nodes):
    """从点云生成连续表面：优先 Delaunay2D，失败则回退为非结构网格。"""
    pts = nodes.detach().cpu().numpy()
    poly = pv.PolyData(pts)
    try:
        surf = poly.delaunay_2d()
        return surf
    except Exception:
        # 回退为非结构网格（仍可保存/读取，但显示为散点）
        return poly.cast_to_unstructured_grid()

def save_figure_to(images_dir, fig, filename):
    path = os.path.join(images_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f"Image saved: {path}")
    plt.close(fig)
    return path

def export_test_summary(results_dir, obs_coords_tensor, final_rel_error, elapsed_seconds, prior_rel_error=None):
    data = {
        "timestamp": (pd.Timestamp.now().isoformat()),
        "num_observations": int(obs_coords_tensor.shape[0]),
        "points": obs_coords_tensor.detach().cpu().numpy().tolist(),
        "final_relative_error": float(final_rel_error),
        "elapsed_seconds": float(elapsed_seconds)
    }
    if prior_rel_error is not None:
        data["prior_relative_error"] = float(prior_rel_error)
    out_path = os.path.join(results_dir, "test_summary_fast.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Test summary exported: {out_path}")
    return out_path

# --- 绘图 ---
def plot_3d_field(nodes, field, title, obs_indices=None, cmap='jet'):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    nodes_cpu = nodes.detach().cpu().numpy()
    field_cpu = field.detach().cpu().numpy()

    # 使用真实几何 Z，按温度着色的散点（稳健，避免 trisurf 在大数据/重复XY上的内存问题）
    x = nodes_cpu[:, 0]
    y = nodes_cpu[:, 1]
    z_geo = nodes_cpu[:, 2]
    vmin, vmax = float(field.min().item()), float(field.max().item())
    sc = ax.scatter(x, y, z_geo, c=field_cpu, cmap=cmap, s=2, alpha=0.9, vmin=vmin, vmax=vmax)
    fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.05, label='Temperature (K)')

    ax.set_title(title)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    # 标记观测点（几何坐标叠加）
    if obs_indices is not None:
        obs_idx_np = obs_indices.detach().cpu().numpy()
        ax.scatter(x[obs_idx_np], y[obs_idx_np], z_geo[obs_idx_np], c='black', marker='x', s=50, linewidths=1.5, label=f'Observations (n={len(obs_indices)})')
        ax.legend(loc='upper right')

    # XYZ 等比例：按最大跨度统一三轴范围，并设立方体纵横比
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    zmin, zmax = float(z_geo.min()), float(z_geo.max())
    xmid = 0.5 * (xmax + xmin)
    ymid = 0.5 * (ymax + ymin)
    zmid = -0.045
    r = max(xmax - xmin, ymax - ymin, 0.1) * 0.5
    ax.set_xlim(xmid - r, xmid + r)
    ax.set_ylim(ymid - r, ymid + r)
    ax.set_zlim(zmid - 0.01, zmid + 0.01)
    ax.set_box_aspect((1, 1, 1))
    return fig

def plot_3d_confidence(nodes, mean, band, obs_indices=None):
    fig = plt.figure(figsize=(14, 6))
    nodes_cpu = nodes.detach().cpu().numpy()
    mean_cpu = mean.detach().cpu().numpy()
    band_cpu = band.detach().cpu().numpy()

    x = nodes_cpu[:, 0]
    y = nodes_cpu[:, 1]
    z_geo = nodes_cpu[:, 2]

    # Posterior mean：几何散点，颜色映射为均值
    ax1 = fig.add_subplot(121, projection='3d')
    sc1 = ax1.scatter(x, y, z_geo, c=mean_cpu, cmap='jet', s=2, alpha=0.9,
                      vmin=float(mean.min().item()), vmax=float(mean.max().item()))
    fig.colorbar(sc1, ax=ax1, shrink=0.7, pad=0.05, label='Posterior Mean')
    ax1.set_title("Posterior Mean Field")
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')

    # Uncertainty band：几何散点，颜色映射为 95% CI 半宽
    ax2 = fig.add_subplot(122, projection='3d')
    sc2 = ax2.scatter(x, y, z_geo, c=band_cpu, cmap='viridis', s=2, alpha=0.9,
                      vmin=float(band.min().item()), vmax=float(band.max().item()))
    fig.colorbar(sc2, ax=ax2, shrink=0.7, pad=0.05, label='Uncertainty Band (95% CI)')
    ax2.set_title("Uncertainty Band (95% CI)")
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')

    # 叠加观测点（几何坐标）
    if obs_indices is not None:
        obs_idx_np = obs_indices.detach().cpu().numpy()
        ax1.scatter(x[obs_idx_np], y[obs_idx_np], z_geo[obs_idx_np], c='red', marker='x', s=50, label='Observations')
        ax2.scatter(x[obs_idx_np], y[obs_idx_np], z_geo[obs_idx_np], c='red', marker='x', s=50, label='Observations')
        ax1.legend(); ax2.legend()

    # 两个子图都设置 XYZ 等比例
    def _equalize_xyz(ax):
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        zmin, zmax = float(z_geo.min()), float(z_geo.max())
        xmid = 0.5 * (xmax + xmin)
        ymid = 0.5 * (ymax + ymin)
        zmid = 0.5 * (zmax + zmin)
        r = max(xmax - xmin, ymax - ymin, zmax - zmin) * 0.5
        ax.set_xlim(xmid - r, xmid + r)
        ax.set_ylim(ymid - r, ymid + r)
        ax.set_zlim(zmid - r, zmid + r)
        ax.set_box_aspect((1, 1, 1))

    _equalize_xyz(ax1)
    _equalize_xyz(ax2)

    plt.tight_layout()
    return fig

# --- 主流程（快速版） ---
def main():
    torch.set_default_dtype(DTYPE)
    torch.set_grad_enabled(False)

    parser = argparse.ArgumentParser()
    parser.add_argument('--use_cov_blocks', action='store_true', help='使用协方差块方案替代核近似')
    parser.add_argument('--cov_path', default=r"E:\LH\work\Thecode\point\reconstructed_fields_cov.csv")
    parser.add_argument('--reader', choices=['auto','polars','pyarrow','pandas'], default='auto')
    parser.add_argument('--obs_indices_path', default=None, help='JSON 文件路径，包含 selected_indices 用作观测点')
    parser.add_argument('--jitter', type=float, default=1e-8)
    parser.add_argument('--obs_noise', type=float, default=0.01)
    parser.add_argument('--hetero_noise', action='store_true', default=True)
    parser.add_argument('--obs_noise_min', type=float, default=2.0)
    parser.add_argument('--obs_noise_max', type=float, default=5.0)
    parser.add_argument('--num_obs', type=int, default=5)
    parser.add_argument('--margin', type=float, default=0.2)
    parser.add_argument('--template_mesh', default=os.path.join(os.path.dirname(__file__), 'outputs', 'vtk', 'fields_points.vtu'), help='用于保持拓扑的模板网格路径（建议 .vtu，以确保保存读取一致）')
    parser.add_argument('--seed', type=int, default=None, help='设置随机种子以保证可重复（包含 torch/numpy/python）')
    parser.add_argument('--use_pde', dest='use_pde', action='store_true')
    parser.add_argument('--no-use_pde', dest='use_pde', action='store_false')
    parser.set_defaults(use_pde=True)
    parser.add_argument('--mesh_path', default=r"E:\CXY\PodGp\true\bc-3.5-363-343\bc-3.5-363-343_0_0.vtu")
    parser.add_argument('--sigma_p', type=float, default=1e-3)
    parser.add_argument('--pde_steps', type=int, default=200)
    parser.add_argument('--pde_lr', type=float, default=1e-3)
    parser.add_argument('--pde_mode', choices=['map','tikhonov','gd'], default='map')
    parser.add_argument('--lam', type=float, default=1e-6)
    args = parser.parse_args()

    def _apply_seed(seed_val):
        torch.manual_seed(seed_val)
        np.random.seed(seed_val % (2**32 - 1))
        random.seed(seed_val)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    nodes_path = r"E:\LH\work\Thecode\point\nodes.csv"
    true_path = r"E:\LH\work\Thecode\point\temperature_data.csv"
    prior_path = r"E:\LH\work\Thecode\point\reconstructed_fields.csv"

    start_time = time.perf_counter()
    nodes, true_field, prior_mean = load_data(nodes_path, true_path, prior_path)

    # 选择观测点与观测值
    num_obs = args.num_obs
    margin = args.margin
    if args.obs_indices_path is not None and os.path.exists(args.obs_indices_path):
        with open(args.obs_indices_path, 'r', encoding='utf-8') as f:
            sel = json.load(f)
        indices_list = sel.get('selected_indices') or sel.get('indices') or sel.get('obs_indices')
        obs_indices = torch.tensor(indices_list, dtype=torch.long, device=DEVICE)
        num_obs = int(obs_indices.shape[0])
        print(f"Using greedy-selected points: n={num_obs} from {args.obs_indices_path}")
    else:
        # 全局随机选取，不使用内域限制
        obs_indices = select_global_random_points(nodes, num_obs=num_obs)
    obs_noise = args.obs_noise
    obs_noise_vec = None
    # 若未显式提供种子，则根据测点集合内容派生一个稳定种子，使同一测点集合的噪声固定
    if args.seed is None:
        h = hashlib.sha256(obs_indices.detach().cpu().numpy().tobytes()).digest()
        derived_seed = int.from_bytes(h[:8], 'little')
        _apply_seed(derived_seed)
    else:
        _apply_seed(args.seed)
    if args.hetero_noise:
        low = float(args.obs_noise_min)
        high = float(args.obs_noise_max)
        if args.use_pde:
            obs_noise_vec = torch.full((num_obs,), low, dtype=DTYPE, device=DEVICE)
        else:
            obs_noise_vec = (low + (high - low) * torch.rand(num_obs, dtype=DTYPE, device=DEVICE))
        obs_values = true_field[obs_indices] + torch.randn(num_obs, dtype=DTYPE, device=DEVICE) * obs_noise_vec
    else:
        obs_values = true_field[obs_indices] + (torch.randn(num_obs, dtype=DTYPE, device=DEVICE) * obs_noise if obs_noise > 0 else torch.zeros(num_obs, dtype=DTYPE, device=DEVICE))

    if args.use_cov_blocks:
        # 使用协方差块方案
        obs_idx_list = [int(i) for i in obs_indices.detach().cpu().numpy().tolist()]
        cov_path = ensure_cov_feather(args.cov_path)
        K_ao = read_cov_columns_fast(cov_path, obs_idx_list, backend=args.reader)
        if obs_noise_vec is None:
            post_mean = gp_posterior_mean_from_blocks(prior_mean, K_ao, obs_indices, obs_values, obs_noise=obs_noise, jitter_start=args.jitter)
        else:
            m = obs_indices.shape[0]
            K_oo = K_ao[obs_indices, :]
            base = 0.5 * (K_oo + K_oo.T) + torch.diag((obs_noise_vec ** 2).to(DTYPE))
            y_tilde = obs_values - prior_mean[obs_indices]
            alpha_vec = torch.linalg.solve(base, y_tilde)
            post_mean = prior_mean + K_ao @ alpha_vec
        if args.use_pde:
            L = build_laplace_beltrami_from_vtu_aligned(args.mesh_path, nodes)
            if args.pde_mode == 'map':
                sigma_n_eff = (obs_noise if obs_noise_vec is None else float(obs_noise_vec.mean().item()))
                post_mean = map_with_pde(L, obs_indices, obs_values, post_mean, sigma_n=sigma_n_eff, sigma_p=args.sigma_p, lam=args.lam, max_iter=args.pde_steps, tol=1e-6)
            elif args.pde_mode == 'tikhonov':
                post_mean = pde_refine_cg(post_mean, L, lam=args.sigma_p, max_iter=args.pde_steps, tol=1e-6)
            else:
                post_mean = pde_refine(post_mean, L, sigma_p=args.sigma_p, steps=args.pde_steps, lr=args.pde_lr)
        band = None
    else:
        # 使用核近似方案
        alpha = 0.3
        if obs_noise_vec is None:
            post_mean, post_var_diag = gp_posterior_mean_diagvar(nodes, prior_mean, obs_indices, obs_values, alpha=alpha, obs_noise=obs_noise, sigma_f=1.0)
        else:
            X_all = nodes
            X_obs = nodes[obs_indices]
            K_oo = kernel(X_obs, X_obs, alpha=alpha, sigma_f=1.0)
            K_oo = K_oo + torch.diag((obs_noise_vec ** 2).to(DTYPE))
            Lch = torch.linalg.cholesky(K_oo)
            K_ao_tmp = kernel(X_all, X_obs, alpha=alpha, sigma_f=1.0)
            y_tilde = obs_values - prior_mean[obs_indices]
            alpha_vec = torch.cholesky_solve(y_tilde.unsqueeze(1), Lch).squeeze(1)
            post_mean = prior_mean + K_ao_tmp @ alpha_vec
            V = torch.cholesky_solve(K_ao_tmp.T, Lch)
            k_ii = torch.full((X_all.shape[0],), 1.0, dtype=DTYPE, device=DEVICE)
            post_var_diag = k_ii - torch.sum(K_ao_tmp * V.T, dim=1)
        if args.use_pde:
            L = build_laplace_beltrami_from_vtu_aligned(args.mesh_path, nodes)
            if args.pde_mode == 'map':
                sigma_n_eff = (obs_noise if obs_noise_vec is None else float(obs_noise_vec.mean().item()))
                post_mean = map_with_pde(L, obs_indices, obs_values, post_mean, sigma_n=sigma_n_eff, sigma_p=args.sigma_p, lam=args.lam, max_iter=args.pde_steps, tol=1e-6)
            elif args.pde_mode == 'tikhonov':
                post_mean = pde_refine_cg(post_mean, L, lam=args.sigma_p, max_iter=args.pde_steps, tol=1e-6)
            else:
                post_mean = pde_refine(post_mean, L, sigma_p=args.sigma_p, steps=args.pde_steps, lr=args.pde_lr)
        band = compute_uncertainty_band_from_var(post_var_diag, z=1.96)

    # 误差指标
    rmse = lambda x, y: torch.sqrt(torch.mean((x - y) ** 2)).item()
    rel_err = lambda x, y: (torch.norm(x - y) / torch.norm(y)).item()
    prior_rmse = rmse(prior_mean, true_field)
    post_rmse = rmse(post_mean, true_field)
    prior_rel = rel_err(prior_mean, true_field)
    post_rel = rel_err(post_mean, true_field)

    # 导出与绘图
    results_dir, images_dir = ensure_output_dirs()
    elapsed = time.perf_counter() - start_time
    export_test_summary(results_dir, nodes[obs_indices], post_rel, elapsed, prior_rel_error=prior_rel)

    fig1 = plot_3d_field(nodes, true_field, "True Field", obs_indices=obs_indices)
    save_figure_to(images_dir, fig1, "true_fast.png")

    fig2 = plot_3d_field(nodes, prior_mean, "Prior Field", obs_indices=obs_indices)
    save_figure_to(images_dir, fig2, "prior_fast.png")

    if band is not None:
        fig3 = plot_3d_confidence(nodes, post_mean, band, obs_indices=obs_indices)
        save_figure_to(images_dir, fig3, "posterior_confidence_fast.png")

    print(f"RMSE:\nPrior: {prior_rmse:.6f}\nPosterior: {post_rmse:.6f}")
    print(f"Relative Error:\nPrior: {prior_rel:.6f}\nPosterior: {post_rel:.6f}")
    print(f"Elapsed: {elapsed:.2f}s on {DEVICE}, dtype={DTYPE}")

    # 结果保存（对齐 thepoint.py 的写法），输出到 outputs/vtk
    vtk_dir = ensure_vtk_dir()
    try:
        mesh = pv.read(args.mesh_path)
        mesh.point_data['Predicted_Temperature'] = post_mean.detach().cpu().numpy()
        if band is not None:
            mesh.point_data['Pos_uncertainty_band'] = band.detach().cpu().numpy()
        mesh.point_data['Prior'] = prior_mean.detach().cpu().numpy()
        # fast 版本未提供先验不确定度，置零以保持字段一致
        uncertainty_band_prior = torch.zeros_like(prior_mean)
        mesh.point_data['Prior_uncertainty_band'] = uncertainty_band_prior.detach().cpu().numpy()
        out_path = os.path.join(vtk_dir, "bc-3.5-363-343-temp-reconstruction.vtu")
        mesh.save(out_path)
        print("Results saved")
    except Exception as e:
        print(f"Error saving results: {e}")

# 计算不确定度带宽（保留原函数）
def compute_uncertainty_band_from_var(var_diag, z=1.96):
    band = z * torch.sqrt(torch.clamp(var_diag, min=1e-12))
    return band

if __name__ == "__main__":
    main()
