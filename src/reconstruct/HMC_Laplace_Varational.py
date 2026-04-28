import os
import time
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DTYPE = torch.float32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_output_dirs(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "outputs")
    results_dir = os.path.join(base_dir, "results")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    return results_dir, images_dir

def save_figure_to(images_dir, fig, filename):
    path = os.path.join(images_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path

def load_nodes(nodes_path):
    nodes = torch.tensor(pd.read_csv(nodes_path, header=None).values[:, :3], dtype=DTYPE, device=DEVICE)
    return nodes

def select_global_random_points(nodes, num_obs):
    N = nodes.shape[0]
    perm = torch.randperm(N, device=DEVICE)
    return perm[:num_obs]

def build_rbf_features(nodes, centers, beta):
    dists = torch.cdist(nodes, centers, p=2)
    Phi = torch.exp(-beta * dists * dists)
    return Phi

def predict_from_features(Phi, w):
    b = w[-1]
    u = Phi @ w[:-1] + b
    y_hat = torch.tanh(u)
    return y_hat

def nlp(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1):
    y_hat = predict_from_features(Phi_obs, w)
    res = y_obs - y_hat
    ll = 0.5 * torch.sum(res * res) / (sigma_noise * sigma_noise)
    l1 = lambda_l1 * torch.sum(torch.sqrt(w * w + eps_l1 * eps_l1))
    return ll + l1

def U_and_grad(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1):
    w = w.clone().detach().requires_grad_(True)
    u = nlp(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1)
    g = torch.autograd.grad(u, w)[0]
    return u.detach(), g.detach()

def _leapfrog(Phi_obs, y_obs, w, r, eps, sigma_noise, lambda_l1, eps_l1):
    U0, g0 = U_and_grad(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1)
    r_half = r - 0.5 * eps * g0
    w_new = w + eps * r_half
    U1, g1 = U_and_grad(Phi_obs, y_obs, w_new, sigma_noise, lambda_l1, eps_l1)
    r_new = r_half - 0.5 * eps * g1
    return w_new, r_new, U1

def _nuts_build_tree(Phi_obs, y_obs, w, r, u, v, j, eps, sigma_noise, lambda_l1, eps_l1, H0):
    if j == 0:
        w1, r1, U1 = _leapfrog(Phi_obs, y_obs, w, r, v * eps, sigma_noise, lambda_l1, eps_l1)
        H1 = U1 + 0.5 * torch.dot(r1, r1)
        n1 = 1 if u <= torch.exp(-H1) else 0
        s1 = n1
        alpha = torch.clamp(torch.exp(H0 - H1), max=1.0)
        return w1, r1, w1, r1, w1, n1, s1, alpha
    else:
        w_minus, r_minus, w_plus, r_plus, w_prime, n_prime, s_prime, alpha_sum = _nuts_build_tree(Phi_obs, y_obs, w, r, u, v, j - 1, eps, sigma_noise, lambda_l1, eps_l1, H0)
        if s_prime == 1:
            if torch.rand((), device=DEVICE) < 0.5:
                w_minus2, r_minus2, _, _, w_prime2, n_prime2, s_prime2, alpha_sum2 = _nuts_build_tree(Phi_obs, y_obs, w_minus, r_minus, u, v, j - 1, eps, sigma_noise, lambda_l1, eps_l1, H0)
                w_minus, r_minus = w_minus2, r_minus2
            else:
                _, _, w_plus2, r_plus2, w_prime2, n_prime2, s_prime2, alpha_sum2 = _nuts_build_tree(Phi_obs, y_obs, w_plus, r_plus, u, v, j - 1, eps, sigma_noise, lambda_l1, eps_l1, H0)
                w_plus, r_plus = w_plus2, r_plus2
            if n_prime + n_prime2 > 0:
                if torch.rand((), device=DEVICE) < (n_prime2 / float(n_prime + n_prime2)):
                    w_prime = w_prime2
            delta = w_plus - w_minus
            s_prime = s_prime and (torch.dot(delta, r_minus) >= 0) and (torch.dot(delta, r_plus) >= 0)
            n_prime = n_prime + n_prime2
            alpha_sum = alpha_sum + alpha_sum2
        return w_minus, r_minus, w_plus, r_plus, w_prime, n_prime, s_prime, alpha_sum

def run_nuts(Phi_obs, y_obs, w0, sigma_noise, lambda_l1, eps_l1, step_size, max_depth, num_samples, burn_in):
    d = w0.shape[0]
    w = w0.clone()
    samples = []
    acc_sum = 0.0
    total = burn_in + num_samples
    for i in range(int(total)):
        r0 = torch.randn(d, dtype=DTYPE, device=DEVICE)
        U0, g0 = U_and_grad(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1)
        H0 = U0 + 0.5 * torch.dot(r0, r0)
        u = torch.rand((), device=DEVICE) * torch.exp(-H0)
        w_minus, w_plus = w.clone(), w.clone()
        r_minus, r_plus = r0.clone(), r0.clone()
        j = 0
        n = 1
        s = 1
        w_prime = w.clone()
        alpha_total = 0.0
        while s == 1 and j < int(max_depth):
            v = 1 if torch.rand((), device=DEVICE) < 0.5 else -1
            w_minus, r_minus, w_plus, r_plus, w_prime_new, n_new, s_new, alpha_sum = _nuts_build_tree(Phi_obs, y_obs, w_minus if v == -1 else w_plus, r_minus if v == -1 else r_plus, u, v, j, step_size, sigma_noise, lambda_l1, eps_l1, H0)
            if s_new == 1:
                if torch.rand((), device=DEVICE) < (n_new / float(n + n_new)):
                    w_prime = w_prime_new
            n = n + n_new
            delta = w_plus - w_minus
            s = s_new and (torch.dot(delta, r_minus) >= 0) and (torch.dot(delta, r_plus) >= 0)
            j = j + 1
            alpha_total = alpha_total + float(alpha_sum)
        acc_sum += alpha_total / float(max(1, n))
        w = w_prime
        if i >= burn_in:
            samples.append(w.detach().clone())
    if len(samples) == 0:
        return torch.empty((0, d), dtype=DTYPE, device=DEVICE), 0.0
    return torch.stack(samples, dim=0), acc_sum / float(total)

def run_map(Phi_obs, y_obs, w0, sigma_noise, lambda_l1, eps_l1, iters, lr):
    w = w0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    best_w = w.detach().clone()
    best_u = float('inf')
    for _ in range(int(iters)):
        opt.zero_grad()
        u = nlp(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1)
        u.backward()
        opt.step()
        if u.item() < best_u:
            best_u = u.item()
            best_w = w.detach().clone()
    return best_w

def hessian_diag_numeric(Phi_obs, y_obs, w_map, sigma_noise, lambda_l1, eps_l1, h):
    d = w_map.shape[0]
    base = nlp(Phi_obs, y_obs, w_map, sigma_noise, lambda_l1, eps_l1)
    diag = torch.empty(d, dtype=DTYPE, device=DEVICE)
    for j in range(d):
        e = torch.zeros(d, dtype=DTYPE, device=DEVICE)
        e[j] = h
        up = nlp(Phi_obs, y_obs, w_map + e, sigma_noise, lambda_l1, eps_l1)
        down = nlp(Phi_obs, y_obs, w_map - e, sigma_noise, lambda_l1, eps_l1)
        diag[j] = (up - 2.0 * base + down) / (h * h)
    return torch.clamp(diag, min=1e-8)

def run_vi(Phi_obs, y_obs, d, iters, lr, init_mu, init_log_sigma, sigma_noise, lambda_l1, eps_l1, mc_samples):
    mu = init_mu.clone().detach().requires_grad_(True)
    log_sigma = init_log_sigma.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([mu, log_sigma], lr=lr)
    for _ in range(int(iters)):
        opt.zero_grad()
        elbo = 0.0
        for k in range(int(mc_samples)):
            eps = torch.randn(d, dtype=DTYPE, device=DEVICE)
            sigma = torch.exp(log_sigma)
            w = mu + sigma * eps
            y_hat = predict_from_features(Phi_obs, w)
            res = y_obs - y_hat
            log_like = -0.5 * torch.sum(res * res) / (sigma_noise * sigma_noise)
            log_prior = -lambda_l1 * torch.sum(torch.sqrt(w * w + eps_l1 * eps_l1))
            log_q = -0.5 * torch.sum(eps * eps) - torch.sum(log_sigma)
            elbo = elbo + (log_like + log_prior - log_q)
        elbo = elbo / float(mc_samples)
        loss = -elbo
        loss.backward()
        opt.step()
    mu_det = mu.detach().clone()
    sigma_det = torch.exp(log_sigma.detach().clone())
    return mu_det, sigma_det

def plot_methods_comparison(hmc_rmse, hmc_rel, hmc_time, lap_rmse, lap_rel, lap_time, vi_rmse, vi_rel, vi_time, acc_rate=None):
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121)
    methods = ['NUTS', 'Laplace', 'VI']
    rmse_vals = [hmc_rmse, lap_rmse, vi_rmse]
    rel_vals = [hmc_rel, lap_rel, vi_rel]
    x = np.arange(len(methods))
    width = 0.4
    ax1.bar(x - width/2, rmse_vals, width, label='RMSE')
    ax1.bar(x + width/2, rel_vals, width, label='RelErr')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.set_title('Accuracy')
    ax1.legend()
    ax2 = fig.add_subplot(122)
    times = [hmc_time, lap_time, vi_time]
    ax2.bar(methods, times)
    ax2.set_title('Efficiency (s)')
    if acc_rate is not None:
        ax2.text(0, times[0], f'acc={acc_rate:.2f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    return fig

def plot_3d_field(nodes, field, title, obs_indices=None, cmap='jet'):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    nodes_cpu = nodes.detach().cpu().numpy()
    field_cpu = field.detach().cpu().numpy()
    x = nodes_cpu[:, 0]
    y = nodes_cpu[:, 1]
    z = nodes_cpu[:, 2]
    vmin, vmax = float(field.min().item()), float(field.max().item())
    sc = ax.scatter(x, y, z, c=field_cpu, cmap=cmap, s=2, alpha=0.9, vmin=vmin, vmax=vmax)
    fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.05)
    ax.set_title(title)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    if obs_indices is not None:
        idx = obs_indices.detach().cpu().numpy()
        ax.scatter(x[idx], y[idx], z[idx], c='black', marker='x', s=50, linewidths=1.5)
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    zmin, zmax = float(z.min()), float(z.max())
    xmid = 0.5 * (xmax + xmin)
    ymid = 0.5 * (ymax + ymin)
    zmid = 0.5 * (zmax + zmin)
    r = max(xmax - xmin, ymax - ymin, zmax - zmin) * 0.5
    ax.set_xlim(xmid - r, xmid + r)
    ax.set_ylim(ymid - r, ymid + r)
    ax.set_zlim(zmid - r, zmid + r)
    ax.set_box_aspect((1, 1, 1))
    return fig

def make_square_grid(nx, ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0):
    x = torch.linspace(xmin, xmax, nx, dtype=DTYPE, device=DEVICE)
    y = torch.linspace(ymin, ymax, ny, dtype=DTYPE, device=DEVICE)
    Y, X = torch.meshgrid(y, x, indexing='ij')
    nodes = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    return nodes, x, y

def plot_2d_grid_field(nodes, field, nx, ny, title, obs_indices=None, cmap='jet'):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111)
    Z = field.detach().cpu().numpy().reshape((ny, nx))
    im = ax.imshow(Z, origin='lower', extent=(0.0, 1.0, 0.0, 1.0), cmap=cmap, aspect='equal')
    fig.colorbar(im, ax=ax, shrink=0.7, pad=0.05)
    ax.set_title(title)
    ax.set_xlabel('x'); ax.set_ylabel('y')
    if obs_indices is not None:
        pts = nodes.detach().cpu().numpy()
        idx = obs_indices.detach().cpu().numpy()
        ax.scatter(pts[idx,0], pts[idx,1], c='black', marker='x', s=20, linewidths=1.0)
    return fig

def plot_2x2_grid_fields(nodes, fields, nx, ny, titles, obs_indices=None, cmap='jet'):
    vmin = min([float(f.min().item()) for f in fields])
    vmax = max([float(f.max().item()) for f in fields])
    fig = plt.figure(figsize=(12, 10))
    axes = []
    im = None
    for i in range(4):
        ax = fig.add_subplot(2, 2, i + 1)
        Z = fields[i].detach().cpu().numpy().reshape((ny, nx))
        im = ax.imshow(Z, origin='lower', extent=(0.0, 1.0, 0.0, 1.0), cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax)
        ax.set_title(titles[i])
        ax.set_xlabel('x'); ax.set_ylabel('y')
        if obs_indices is not None:
            pts = nodes.detach().cpu().numpy()
            idx = obs_indices.detach().cpu().numpy()
            ax.scatter(pts[idx,0], pts[idx,1], c='black', marker='x', s=20, linewidths=1.0)
        axes.append(ax)
    plt.tight_layout(rect=[0.0, 0.0, 0.94, 1.0])
    cbar_ax = fig.add_axes([0.955, 0.12, 0.02, 0.76])
    fig.colorbar(im, cax=cbar_ax)
    return fig

def rmse(x, y):
    return torch.sqrt(torch.mean((x - y) * (x - y))).item()

def rel_err(x, y):
    return (torch.norm(x - y) / torch.norm(y)).item()

def main():
    torch.set_default_dtype(DTYPE)
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_rbf', type=int, default=32)
    parser.add_argument('--beta', type=float, default=50.0)
    parser.add_argument('--num_obs', type=int, default=80)
    parser.add_argument('--obs_noise', type=float, default=0.01)
    parser.add_argument('--lambda_l1', type=float, default=1.0)
    parser.add_argument('--eps_l1', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nuts_step_size', type=float, default=0.001)
    parser.add_argument('--nuts_max_depth', type=int, default=8)
    parser.add_argument('--nuts_samples', type=int, default=1200)
    parser.add_argument('--nuts_burn', type=int, default=600)
    parser.add_argument('--map_iters', type=int, default=300)
    parser.add_argument('--map_lr', type=float, default=0.02)
    parser.add_argument('--vi_iters', type=int, default=300)
    parser.add_argument('--vi_lr', type=float, default=0.02)
    parser.add_argument('--vi_mc', type=int, default=5)
    parser.add_argument('--grid_nx', type=int, default=100)
    parser.add_argument('--grid_ny', type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    results_dir, images_dir = ensure_output_dirs()
    nodes, gx, gy = make_square_grid(args.grid_nx, args.grid_ny)
    centers_idx = select_global_random_points(nodes, num_obs=args.num_rbf)
    centers = nodes[centers_idx]
    Phi_all = build_rbf_features(nodes, centers, beta=args.beta)
    d = args.num_rbf + 1
    scale = 1.0 / max(1.0, args.lambda_l1)
    w_true = torch.distributions.Laplace(loc=torch.zeros(d, dtype=DTYPE, device=DEVICE), scale=torch.full((d,), scale, dtype=DTYPE, device=DEVICE)).sample()
    y_true = predict_from_features(Phi_all, w_true)
    obs_indices = select_global_random_points(nodes, num_obs=args.num_obs)
    Phi_obs = Phi_all[obs_indices]
    y_obs = y_true[obs_indices] + args.obs_noise * torch.randn(args.num_obs, dtype=DTYPE, device=DEVICE)
    w0 = torch.zeros(d, dtype=DTYPE, device=DEVICE)

    t1 = time.perf_counter()
    w_map = run_map(Phi_obs, y_obs, w0, args.obs_noise, args.lambda_l1, args.eps_l1, args.map_iters, args.map_lr)
    hdiag = hessian_diag_numeric(Phi_obs, y_obs, w_map, args.obs_noise, args.lambda_l1, args.eps_l1, h=1e-3)
    t_lap = time.perf_counter() - t1
    y_lap = predict_from_features(Phi_all, w_map)

    t0 = time.perf_counter()
    smp, acc_rate = run_nuts(Phi_obs, y_obs, w_map, args.obs_noise, args.lambda_l1, args.eps_l1, args.nuts_step_size, args.nuts_max_depth, args.nuts_samples, args.nuts_burn)
    t_nuts = time.perf_counter() - t0
    if smp.shape[0] > 0:
        Wpre = smp[:, :-1].T
        Ymat = torch.tanh(Phi_all @ Wpre + smp[:, -1].unsqueeze(0))
        y_nuts = torch.mean(Ymat, dim=1)
    else:
        y_nuts = predict_from_features(Phi_all, w_map)

    t2 = time.perf_counter()
    mu_vi, sigma_vi = run_vi(Phi_obs, y_obs, d, args.vi_iters, args.vi_lr, w0, torch.full((d,), -2.3, dtype=DTYPE, device=DEVICE), args.obs_noise, args.lambda_l1, args.eps_l1, args.vi_mc)
    t_vi = time.perf_counter() - t2
    y_vi = predict_from_features(Phi_all, mu_vi)

    nuts_rmse = rmse(y_nuts, y_true)
    lap_rmse = rmse(y_lap, y_true)
    vi_rmse = rmse(y_vi, y_true)
    nuts_rel = rel_err(y_nuts, y_true)
    lap_rel = rel_err(y_lap, y_true)
    vi_rel = rel_err(y_vi, y_true)

    fig = plot_methods_comparison(nuts_rmse, nuts_rel, t_nuts, lap_rmse, lap_rel, t_lap, vi_rmse, vi_rel, t_vi, acc_rate)
    save_figure_to(images_dir, fig, "nonlinear_methods_comparison.png")
    fig_true = plot_2d_grid_field(nodes, y_true, args.grid_nx, args.grid_ny, "True field", obs_indices=obs_indices)
    save_figure_to(images_dir, fig_true, "nonlinear_2d_true.png")
    fig_nuts = plot_2d_grid_field(nodes, y_nuts, args.grid_nx, args.grid_ny, "NUTS reconstruction", obs_indices=obs_indices)
    save_figure_to(images_dir, fig_nuts, "nonlinear_2d_nuts.png")
    fig_lap = plot_2d_grid_field(nodes, y_lap, args.grid_nx, args.grid_ny, "Laplace reconstruction", obs_indices=obs_indices)
    save_figure_to(images_dir, fig_lap, "nonlinear_2d_laplace.png")
    fig_vi = plot_2d_grid_field(nodes, y_vi, args.grid_nx, args.grid_ny, "VI reconstruction", obs_indices=obs_indices)
    save_figure_to(images_dir, fig_vi, "nonlinear_2d_vi.png")

    titles = [
        "True field",
        f"NUTS (rmse={nuts_rmse:.3f}, rel={nuts_rel:.3f})",
        f"Laplace (rmse={lap_rmse:.3f}, rel={lap_rel:.3f})",
        f"VI (rmse={vi_rmse:.3f}, rel={vi_rel:.3f})",
    ]
    fig_all = plot_2x2_grid_fields(nodes, [y_true, y_nuts, y_lap, y_vi], args.grid_nx, args.grid_ny, titles, obs_indices=obs_indices)
    save_figure_to(images_dir, fig_all, "nonlinear_2d_panel.png")

    print(f"Nonlinear Laplace prior comparison")
    print(f"Subset n={args.num_obs}, d={d}, centers={args.num_rbf}")
    print(f"NUTS: rmse={nuts_rmse:.6f}, rel={nuts_rel:.6f}, time={t_nuts:.2f}s, acc={acc_rate:.2f}")
    print(f"Laplace: rmse={lap_rmse:.6f}, rel={lap_rel:.6f}, time={t_lap:.2f}s")
    print(f"VI: rmse={vi_rmse:.6f}, rel={vi_rel:.6f}, time={t_vi:.2f}s")

if __name__ == "__main__":
    main()
