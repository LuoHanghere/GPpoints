import os
import time
import argparse
import numpy as np
import torch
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
        base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "DataFile1")
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    return data_dir, images_dir

def save_figure_to(images_dir, fig, filename):
    path = os.path.join(images_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path

def make_square_grid(nx, ny, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0):
    x = torch.linspace(xmin, xmax, nx, dtype=DTYPE, device=DEVICE)
    y = torch.linspace(ymin, ymax, ny, dtype=DTYPE, device=DEVICE)
    Y, X = torch.meshgrid(y, x, indexing="ij")
    nodes = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    return nodes, x, y

def complex_true_field(nodes):
    x = nodes[:, 0]
    y = nodes[:, 1]
    g1 = 1.2 * torch.exp(-((x - 0.25) ** 2 + (y - 0.35) ** 2) / (0.04 ** 2))
    g2 = 0.8 * torch.exp(-((x - 0.75) ** 2 + (y - 0.65) ** 2) / (0.08 ** 2))
    s1 = 0.6 * torch.sin(2.0 * np.pi * x) * torch.sin(3.0 * np.pi * y)
    s2 = 0.3 * torch.sin(5.0 * np.pi * x) * torch.sin(2.0 * np.pi * y)
    p = 0.2 * (x - 0.5) + 0.1 * (y - 0.5)
    t = g1 + g2 + s1 + s2 + p
    # Scale to roughly (-1, 1) for tanh model compatibility
    t = torch.tanh(t)
    return t

# --- User Provided RBF / NUTS Code (with completions) ---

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
    # Support scalar or vector sigma_noise
    if isinstance(sigma_noise, torch.Tensor) and sigma_noise.numel() > 1:
         ll = 0.5 * torch.sum((res * res) / (sigma_noise * sigma_noise))
    else:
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
    best_loss = float('inf')
    
    for _ in range(iters):
        opt.zero_grad()
        loss = nlp(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1)
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_w = w.detach().clone()
    return best_w

# --- Added for Comparisons (VI and Laplace) ---

def run_vi(Phi_obs, y_obs, w0, sigma_noise, lambda_l1, eps_l1, iters, lr, mc=32):
    d = w0.shape[0]
    mu = w0.clone().detach().requires_grad_(True)
    log_sig = torch.full((d,), -3.0, dtype=DTYPE, device=DEVICE).requires_grad_(True)
    opt = torch.optim.Adam([mu, log_sig], lr=lr)
    
    for _ in range(iters):
        opt.zero_grad()
        eps = torch.randn(mc, d, dtype=DTYPE, device=DEVICE)
        w_samples = mu.unsqueeze(0) + torch.exp(log_sig).unsqueeze(0) * eps
        
        # Expectation of -log_prob
        lp = torch.zeros(mc, dtype=DTYPE, device=DEVICE)
        for i in range(mc):
            lp[i] = -nlp(Phi_obs, y_obs, w_samples[i], sigma_noise, lambda_l1, eps_l1)
            
        # Entropy
        lq = -0.5 * torch.sum(eps * eps, dim=1) - torch.sum(log_sig) - 0.5 * d * np.log(2.0 * np.pi)
        
        elbo = torch.mean(lp - lq)
        loss = -elbo
        loss.backward()
        opt.step()
        
    return mu.detach(), torch.exp(log_sig.detach())

def run_laplace(Phi_obs, y_obs, w_map, sigma_noise, lambda_l1, eps_l1):
    w_map = w_map.detach().clone().requires_grad_(True)
    H = torch.autograd.functional.hessian(lambda w: nlp(Phi_obs, y_obs, w, sigma_noise, lambda_l1, eps_l1), w_map)
    H = 0.5 * (H + H.T)
    # Covariance is inverse of Hessian
    # Add jitter for stability
    H_reg = H + 1e-5 * torch.eye(H.shape[0], device=DEVICE)
    try:
        Cov = torch.linalg.inv(H_reg)
    except:
        Cov = torch.eye(H.shape[0], device=DEVICE) * 1e-5
    return w_map.detach(), Cov

# --- Helpers ---

def rmse(a, b):
    return float(torch.sqrt(torch.mean((a - b) ** 2)).cpu().numpy())

def rel_err(a, b):
    return float((torch.linalg.norm(a - b) / torch.linalg.norm(b)).cpu().numpy())

def plot_field(nx, ny, x, y, field, title):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    Z = field.reshape(ny, nx).detach().cpu().numpy()
    im = ax.imshow(Z, origin="lower", extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])], cmap="viridis")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig

def plot_field_with_points(nx, ny, x, y, field, pts_xy, title):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    Z = field.reshape(ny, nx).detach().cpu().numpy()
    im = ax.imshow(Z, origin="lower", extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])], cmap="viridis")
    px = pts_xy[:, 0].detach().cpu().numpy()
    py = pts_xy[:, 1].detach().cpu().numpy()
    ax.scatter(px, py, s=20, c="red", marker="o", edgecolors="white")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig

def plot_compare_bar(names, rmses, rels, times):
    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(121)
    x_pos = np.arange(len(names))
    w = 0.4
    ax1.bar(x_pos - w/2, rmses, w, label="RMSE")
    ax1.bar(x_pos + w/2, rels, w, label="RelErr")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names)
    ax1.legend()
    ax2 = fig.add_subplot(122)
    ax2.bar(names, times)
    ax2.set_title("Time (s)")
    plt.tight_layout()
    return fig

def select_top_variance_indices(var_all, interior_indices, k):
    v_interior = var_all[interior_indices]
    vals, order = torch.sort(v_interior, descending=True)
    sel_local = order[:k]
    return interior_indices[sel_local]

def rbf_convergence_curve(nodes, T_true, sizes, obs_noise, images_dir, data_dir):
    rmses = []
    # RBF Hyperparameters
    beta = 20.0
    lambda_l1 = 0.01
    eps_l1 = 1e-6
    
    for n in sizes:
        perm = torch.randperm(nodes.shape[0], device=DEVICE)
        sel = perm[:n]
        X_tr = nodes[sel]
        y_tr = T_true[sel] + obs_noise * torch.randn(n, dtype=DTYPE, device=DEVICE)
        
        # Use training points as centers
        Phi_tr = build_rbf_features(X_tr, X_tr, beta)
        Phi_all = build_rbf_features(nodes, X_tr, beta)
        
        # Train MAP
        d = X_tr.shape[0] + 1
        w0 = torch.zeros(d, dtype=DTYPE, device=DEVICE)
        w_map = run_map(Phi_tr, y_tr, w0, obs_noise, lambda_l1, eps_l1, iters=500, lr=0.02)
        
        # Predict
        y_pred = predict_from_features(Phi_all, w_map)
        r = rmse(y_pred, T_true)
        rmses.append(r)
        
    fig = plt.figure(figsize=(6, 4))
    plt.plot(sizes, rmses, marker='o')
    plt.xlabel('Training size')
    plt.ylabel('RMSE')
    plt.title('RBF Convergence')
    plt.tight_layout()
    save_figure_to(images_dir, fig, 'rbf_convergence.png')
    
    arr = np.stack([np.array(sizes), np.array(rmses)], axis=1)
    np.savetxt(os.path.join(data_dir, "rbf_convergence.csv"), arr, delimiter=",", fmt=["%d", "%.6f"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid_nx", type=int, default=31)
    parser.add_argument("--grid_ny", type=int, default=31)
    parser.add_argument("--obs_noise", type=float, default=0.01)
    parser.add_argument("--num_obs_interior", type=int, default=5)
    parser.add_argument("--nuts_samples", type=int, default=800)
    parser.add_argument("--nuts_burn", type=int, default=400)
    parser.add_argument("--nuts_step", type=float, default=0.01)
    parser.add_argument("--nuts_depth", type=int, default=5)
    parser.add_argument("--vi_iters", type=int, default=500)
    parser.add_argument("--vi_lr", type=float, default=0.02)
    parser.add_argument("--conv_sizes", type=str, default="50,100,150,200,250,300")
    args = parser.parse_args()
    
    data_dir, images_dir = ensure_output_dirs()
    
    nodes, x, y = make_square_grid(args.grid_nx, args.grid_ny)
    T_true = complex_true_field(nodes)
    
    # Boundary Indices
    idxs_boundary = []
    for i in range(args.grid_ny):
        for j in range(args.grid_nx):
            k = i * args.grid_nx + j
            if i == 0 or i == args.grid_ny - 1 or j == 0 or j == args.grid_nx - 1:
                idxs_boundary.append(k)
    idxs_boundary = torch.tensor(idxs_boundary, dtype=torch.long, device=DEVICE)
    
    X_obs_b = nodes[idxs_boundary]
    y_obs_b = T_true[idxs_boundary] + args.obs_noise * torch.randn(X_obs_b.shape[0], dtype=DTYPE, device=DEVICE)
    
    # 1. Initial Boundary Model (MAP) to select interior points
    # Using boundary points as centers
    beta = 20.0
    lambda_l1 = 0.01
    eps_l1 = 1e-6
    
    Phi_b_tr = build_rbf_features(X_obs_b, X_obs_b, beta)
    Phi_b_all = build_rbf_features(nodes, X_obs_b, beta)
    
    w0_b = torch.zeros(X_obs_b.shape[0] + 1, dtype=DTYPE, device=DEVICE)
    noise_vec_b = torch.full((X_obs_b.shape[0],), args.obs_noise, dtype=DTYPE, device=DEVICE)
    
    w_map_b = run_map(Phi_b_tr, y_obs_b, w0_b, noise_vec_b, lambda_l1, eps_l1, iters=500, lr=0.02)
    
    # Predict and Estimate Uncertainty for Point Selection
    # For uncertainty, we can use Laplace approximation on this boundary model
    _, Cov_b = run_laplace(Phi_b_tr, y_obs_b, w_map_b, noise_vec_b, lambda_l1, eps_l1)
    
    # Propagate uncertainty (Linearized)
    u_b = Phi_b_all @ w_map_b[:-1] + w_map_b[-1]
    grad_act = 1.0 - torch.tanh(u_b)**2
    Phi_aug = torch.cat([Phi_b_all, torch.ones(nodes.shape[0], 1, device=DEVICE)], dim=1)
    J = grad_act.unsqueeze(1) * Phi_aug
    var_b = torch.sum((J @ Cov_b) * J, dim=1)
    
    # Select interior points
    interior_mask = torch.ones(nodes.shape[0], dtype=torch.bool, device=DEVICE)
    interior_mask[idxs_boundary] = False
    interior_indices = torch.where(interior_mask)[0]
    
    obs_interior = select_top_variance_indices(var_b, interior_indices, args.num_obs_interior)
    X_obs_i = nodes[obs_interior]
    y_obs_i = T_true[obs_interior] + args.obs_noise * torch.randn(X_obs_i.shape[0], dtype=DTYPE, device=DEVICE)
    
    # 2. Full Model Training
    X_obs_all = torch.cat([X_obs_b, X_obs_i], dim=0)
    y_obs_all = torch.cat([y_obs_b, y_obs_i], dim=0)
    noise_all = torch.cat([torch.full((X_obs_b.shape[0],), args.obs_noise, dtype=DTYPE, device=DEVICE),
                           torch.full((X_obs_i.shape[0],), args.obs_noise, dtype=DTYPE, device=DEVICE)], dim=0)
    
    # Centers = All Observation Points
    Phi_tr = build_rbf_features(X_obs_all, X_obs_all, beta)
    Phi_all = build_rbf_features(nodes, X_obs_all, beta)
    
    d = X_obs_all.shape[0] + 1
    w0 = torch.zeros(d, dtype=DTYPE, device=DEVICE)
    
    # -- NUTS (MCMC) --
    t1 = time.perf_counter()
    w_map = run_map(Phi_tr, y_obs_all, w0, noise_all, lambda_l1, eps_l1, iters=500, lr=0.02)
    samples, acc = run_nuts(Phi_tr, y_obs_all, w_map, noise_all, lambda_l1, eps_l1, 
                            args.nuts_step, args.nuts_depth, args.nuts_samples, args.nuts_burn)
    print(f"NUTS Acceptance Rate: {acc:.4f}")
    
    # Reconstruct from samples
    preds = []
    for s in samples:
        preds.append(predict_from_features(Phi_all, s).detach().cpu().numpy())
    preds = np.array(preds)
    if preds.shape[0] > 0:
        mu_nuts = torch.tensor(np.mean(preds, axis=0), device=DEVICE).reshape(-1)
        var_nuts = torch.tensor(np.var(preds, axis=0), device=DEVICE).reshape(-1)
    else:
        mu_nuts = torch.zeros(nodes.shape[0], device=DEVICE)
        var_nuts = torch.zeros(nodes.shape[0], device=DEVICE)
    t_nuts = time.perf_counter() - t1
    
    # -- VI --
    t2 = time.perf_counter()
    mu_vi_w, sig_vi_w = run_vi(Phi_tr, y_obs_all, w0, noise_all, lambda_l1, eps_l1, args.vi_iters, args.vi_lr)
    # Sample from VI posterior
    preds_vi = []
    for _ in range(200):
        eps = torch.randn(d, device=DEVICE)
        w_s = mu_vi_w + sig_vi_w * eps
        preds_vi.append(predict_from_features(Phi_all, w_s).detach().cpu().numpy())
    preds_vi = np.array(preds_vi)
    mu_vi = torch.tensor(np.mean(preds_vi, axis=0), device=DEVICE).reshape(-1)
    t_vi = time.perf_counter() - t2
    
    # -- Laplace (KF equivalent) --
    t3 = time.perf_counter()
    w_map_l, Cov_l = run_laplace(Phi_tr, y_obs_all, w_map, noise_all, lambda_l1, eps_l1)
    # Propagate (linearized)
    u_l = Phi_all @ w_map_l[:-1] + w_map_l[-1]
    y_hat_l = torch.tanh(u_l)
    grad_act = 1.0 - y_hat_l**2
    Phi_aug = torch.cat([Phi_all, torch.ones(nodes.shape[0], 1, device=DEVICE)], dim=1)
    J = grad_act.unsqueeze(1) * Phi_aug
    var_kf = torch.sum((J @ Cov_l) * J, dim=1)
    mu_kf = y_hat_l
    t_kf = time.perf_counter() - t3
    
    # Metrics
    r_nuts = rmse(mu_nuts, T_true)
    r_vi = rmse(mu_vi, T_true)
    r_kf = rmse(mu_kf, T_true)
    
    print(f"True Field Std: {torch.std(T_true):.6f}")
    print(f"NUTS RMSE: {r_nuts:.6f}")
    print(f"VI RMSE: {r_vi:.6f}")
    print(f"KF RMSE: {r_kf:.6f}")

    e_nuts = rel_err(mu_nuts, T_true)
    e_vi = rel_err(mu_vi, T_true)
    e_kf = rel_err(mu_kf, T_true)
    
    # Plots
    fig_true = plot_field(args.grid_nx, args.grid_ny, x, y, T_true, "True")
    fig_nuts = plot_field(args.grid_nx, args.grid_ny, x, y, mu_nuts, "NUTS (MCMC)")
    fig_vi = plot_field(args.grid_nx, args.grid_ny, x, y, mu_vi, "VI")
    fig_kf = plot_field(args.grid_nx, args.grid_ny, x, y, mu_kf, "Laplace (KF)")
    fig_unc = plot_field_with_points(args.grid_nx, args.grid_ny, x, y, torch.sqrt(var_nuts), X_obs_i, "NUTS Std (obs marked)")
    fig_cmp = plot_compare_bar(["NUTS", "VI", "KF"], [r_nuts, r_vi, r_kf], [e_nuts, e_vi, e_kf], [t_nuts, t_vi, t_kf])
    
    save_figure_to(images_dir, fig_true, "true_field.png")
    save_figure_to(images_dir, fig_nuts, "nuts_field.png")
    save_figure_to(images_dir, fig_vi, "vi_field.png")
    save_figure_to(images_dir, fig_kf, "kf_field.png")
    save_figure_to(images_dir, fig_unc, "nuts_uncertainty.png")
    save_figure_to(images_dir, fig_cmp, "compare.png")
    
    # Convergence Curve
    sizes = [int(s) for s in args.conv_sizes.split(",")]
    rbf_convergence_curve(nodes, T_true, sizes, args.obs_noise, images_dir, data_dir)

if __name__ == "__main__":
    main()
