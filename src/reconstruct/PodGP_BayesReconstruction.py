import os
import argparse
import numpy as np
import pandas as pd
import time
import hashlib
try:
    import torch
    import gpytorch
    USE_TORCH = True
except Exception:
    torch = None
    gpytorch = None
    USE_TORCH = False
import matplotlib.pyplot as plt
try:
    import pyvista as pv
    HAS_PV = True
except Exception:
    pv = None
    HAS_PV = False

class POD_GP:
    def __init__(self, n_modes=5):
        self.n_modes = n_modes
        self.mean_field = None
        self.modes = None
        self.gp_model = None
        self.likelihood = None
        self.eigenvalues = None
        self.W = None
        self.Sigma_resid = None
        self.train_x = None
        self.train_y = None

    def pod_decomposition(self, data):
        self.mean_field = np.mean(data, axis=0)
        fluctuations = data - self.mean_field
        R = np.dot(fluctuations, fluctuations.T) / len(data)
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        self.eigenvalues = eigenvalues
        eig_safe = np.maximum(eigenvalues, 1e-12)
        self.modes = np.dot(fluctuations.T, eigenvectors) / np.sqrt(eig_safe * len(data))
        self.modes = self.modes[:, :self.n_modes]
        coefficients = np.dot(fluctuations, self.modes)
        return eigenvalues, coefficients

    def train_gp(self, X_train, y_train, epochs=2000, lr=0.1, verbose_every=100, early_stop_min_delta=None, early_stop_patience=0):
        if USE_TORCH:
            train_x = torch.tensor(X_train, dtype=torch.float32)
            train_y = torch.tensor(y_train, dtype=torch.float32)

            class MultitaskGPModel(gpytorch.models.ExactGP):
                def __init__(self, train_x, train_y, likelihood, n_tasks, n_latents):
                    super().__init__(train_x, train_y, likelihood)
                    self.mean_module = gpytorch.means.MultitaskMean(
                        gpytorch.means.ConstantMean(), num_tasks=n_tasks
                    )
                    self.covar_module = gpytorch.kernels.MultitaskKernel(
                        gpytorch.kernels.RBFKernel(), num_tasks=n_tasks, rank=n_latents
                    )
                def forward(self, x):
                    mean_x = self.mean_module(x)
                    covar_x = self.covar_module(x)
                    return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)

            self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=self.n_modes)
            self.gp_model = MultitaskGPModel(train_x, train_y, self.likelihood, n_tasks=self.n_modes, n_latents=min(self.n_modes, 5))
            self.gp_model.train()
            self.likelihood.train()
            optimizer = torch.optim.Adam(self.gp_model.parameters(), lr=lr)
            mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.gp_model)
            self.loss_history = []
            self.loss_epochs = []
            prev_print_loss = None
            stable_steps = 0
            for epoch in range(epochs):
                optimizer.zero_grad()
                output = self.gp_model(train_x)
                loss = -mll(output, train_y)
                loss.backward()
                optimizer.step()
                self.loss_history.append(float(loss.item()))
                self.loss_epochs.append(int(epoch + 1))
                if verbose_every and (epoch % verbose_every == 0):
                    print(f'Epoch {epoch + 1} - Loss: {loss.item()}')
                    if early_stop_min_delta is not None and early_stop_patience and early_stop_patience > 0:
                        if prev_print_loss is not None:
                            rel_change = abs(prev_print_loss - loss.item()) / max(abs(prev_print_loss), 1e-12)
                            if rel_change < early_stop_min_delta:
                                stable_steps += 1
                            else:
                                stable_steps = 0
                            if stable_steps >= early_stop_patience:
                                print(f'Early stopping at epoch {epoch + 1}: relative change {rel_change:.6f} < {early_stop_min_delta}')
                                break
                        prev_print_loss = loss.item()
        else:
            X = np.asarray(X_train)
            Y = np.asarray(y_train)
            lam = 1e-3
            XT_X = X.T @ X
            reg = lam * np.eye(XT_X.shape[0])
            self.W = np.linalg.solve(XT_X + reg, X.T @ Y)
            Y_pred = X @ self.W
            resid = Y - Y_pred
            resid = resid - resid.mean(axis=0, keepdims=True)
            self.Sigma_resid = np.cov(resid.T)
            self.loss_history = []
            self.loss_epochs = []

    def predict_coefficients(self, boundary_conditions):
        if USE_TORCH:
            test_x = torch.tensor(boundary_conditions, dtype=torch.float32)
            self.gp_model.eval()
            self.likelihood.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                preds = self.gp_model(test_x)
                means = preds.mean.detach().cpu().numpy()
                cov = preds.covariance_matrix.detach().cpu().numpy()
            if means.ndim > 1:
                means = means.reshape(-1)[: self.n_modes]
            return means, cov
        else:
            x = np.asarray(boundary_conditions)
            mu = (x @ self.W).reshape(-1)[: self.n_modes]
            cov = self.Sigma_resid
            return mu, cov
    def build_modules(self, train_x, train_y):
        if USE_TORCH:
            class MultitaskGPModel(gpytorch.models.ExactGP):
                def __init__(self, train_x, train_y, likelihood, n_tasks, n_latents):
                    super().__init__(train_x, train_y, likelihood)
                    self.mean_module = gpytorch.means.MultitaskMean(
                        gpytorch.means.ConstantMean(), num_tasks=n_tasks
                    )
                    self.covar_module = gpytorch.kernels.MultitaskKernel(
                        gpytorch.kernels.RBFKernel(), num_tasks=n_tasks, rank=n_latents
                    )
                def forward(self, x):
                    mean_x = self.mean_module(x)
                    covar_x = self.covar_module(x)
                    return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)
            likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=self.n_modes)
            model = MultitaskGPModel(train_x, train_y, likelihood, n_tasks=self.n_modes, n_latents=min(self.n_modes, 5))
            return model, likelihood
        else:
            return None, None
    def save_checkpoint(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if USE_TORCH:
            torch.save({
                'n_modes': self.n_modes,
                'mean_field': np.asarray(self.mean_field),
                'modes': np.asarray(self.modes),
                'train_x': None if self.train_x is None else self.train_x.detach().cpu().numpy(),
                'train_y': None if self.train_y is None else self.train_y.detach().cpu().numpy(),
                'gp_state_dict': None if self.gp_model is None else self.gp_model.state_dict(),
                'lik_state_dict': None if self.likelihood is None else self.likelihood.state_dict(),
                'eigenvalues': None if self.eigenvalues is None else np.asarray(self.eigenvalues),
            }, path)
        else:
            np.savez(path, n_modes=self.n_modes, mean_field=np.asarray(self.mean_field), modes=np.asarray(self.modes), W=None if self.W is None else np.asarray(self.W), Sigma_resid=None if self.Sigma_resid is None else np.asarray(self.Sigma_resid), eigenvalues=None if self.eigenvalues is None else np.asarray(self.eigenvalues))
    def load_checkpoint(self, path):
        if USE_TORCH:
            torch.serialization.add_safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype])
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.n_modes = int(ckpt.get('n_modes', self.n_modes))
            self.mean_field = ckpt['mean_field']
            self.modes = ckpt['modes']
            self.eigenvalues = ckpt.get('eigenvalues', None)
            tx = ckpt.get('train_x', None)
            ty = ckpt.get('train_y', None)
            if tx is not None and ty is not None:
                self.train_x = torch.tensor(tx, dtype=torch.float32)
                self.train_y = torch.tensor(ty, dtype=torch.float32)
                self.gp_model, self.likelihood = self.build_modules(self.train_x, self.train_y)
                if ckpt.get('gp_state_dict', None) is not None:
                    self.gp_model.load_state_dict(ckpt['gp_state_dict'])
                if ckpt.get('lik_state_dict', None) is not None:
                    self.likelihood.load_state_dict(ckpt['lik_state_dict'])
                self.gp_model.eval()
                self.likelihood.eval()
        else:
            data = np.load(path, allow_pickle=True)
            self.n_modes = int(data['n_modes'])
            self.mean_field = data['mean_field']
            self.modes = data['modes']
            self.W = data['W']
            self.Sigma_resid = data['Sigma_resid']
            self.eigenvalues = data['eigenvalues']

def bayes_update_coefficients(mean_field, modes, mu_a, Sigma_a, obs_indices, obs_values, obs_noise):
    H = modes[obs_indices, :]
    b = mean_field[obs_indices]
    Sigma_y_inv = (1.0 / (obs_noise ** 2)) * np.eye(len(obs_indices)) if obs_noise > 0 else np.eye(len(obs_indices)) * 1e12
    Sigma_a_inv = np.linalg.inv(Sigma_a + 1e-8 * np.eye(Sigma_a.shape[0]))
    M = Sigma_a_inv + H.T @ Sigma_y_inv @ H
    Sigma_post = np.linalg.inv(M)
    r = obs_values - b - H @ mu_a
    mu_post = mu_a + Sigma_post @ H.T @ Sigma_y_inv @ r
    return mu_post, Sigma_post

def plot_pod_energy(eigenvalues, save_path=None):
    total_energy = np.sum(eigenvalues)
    energy_ratio = eigenvalues / total_energy
    cumulative_energy = np.cumsum(energy_ratio) * 100
    plt.figure(figsize=(8, 6))
    plt.plot(range(len(cumulative_energy)), cumulative_energy, 'r-o', markersize=5, linewidth=2, markerfacecolor='white', markeredgewidth=1.5)
    plt.xlim(0, max(10, len(cumulative_energy)))
    plt.ylim(max(0.0, cumulative_energy.min() - 1.0), 100.5)
    plt.xlabel('Number of POD Modes (M)')
    plt.ylabel('Cumulative Energy Contribution (%)')
    plt.title('Cumulative Energy Contribution of Modes')
    plt.grid(True, linestyle='--', alpha=0.6)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    def _idx_for(th):
        m = np.where(cumulative_energy >= th)[0]
        return int(m[0]) if m.size > 0 else len(cumulative_energy) - 1
    i95 = _idx_for(95.0)
    i99 = _idx_for(99.0)
    i995 = _idx_for(99.5)
    xmax = min(len(cumulative_energy) - 1, max(i95, i99, i995) + 10)
    xs = np.arange(xmax + 1)
    ys = cumulative_energy[:xmax + 1]
    fig = plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, 'r-o', markersize=5, linewidth=2, markerfacecolor='white', markeredgewidth=1.5)
    for th, ix, col in [(95.0, i95, 'gray'), (99.0, i99, 'blue'), (99.5, i995, 'green')]:
        plt.axhline(th, color=col, linestyle='--', linewidth=1)
        plt.axvline(ix, color=col, linestyle='--', linewidth=1)
    plt.xlim(0, xmax)
    ymin = max(0.0, ys.min() - 0.5)
    plt.ylim(ymin, 100.5)
    plt.xlabel('Number of POD Modes (M)')
    plt.ylabel('Cumulative Energy Contribution (%)')
    plt.title('Cumulative Energy (Zoomed Left)')
    plt.grid(True, linestyle='--', alpha=0.6)
    if save_path:
        zoom_path = os.path.join(os.path.dirname(save_path), 'pod_energy_zoom.png')
        plt.tight_layout()
        plt.savefig(zoom_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_fields_1d(true_field, prior_field, posterior_field, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    x = np.arange(true_field.shape[0])
    plt.figure(figsize=(10, 5))
    plt.plot(x, true_field, label='True', linewidth=1.5)
    plt.plot(x, prior_field, label='Prior', linewidth=1.5)
    plt.legend()
    plt.xlabel('Point Index')
    plt.ylabel('Temperature')
    plt.title('Prior vs True')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'prior_vs_true.png'), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(x, true_field, label='True', linewidth=1.5)
    plt.plot(x, posterior_field, label='Posterior', linewidth=1.5)
    plt.legend()
    plt.xlabel('Point Index')
    plt.ylabel('Temperature')
    plt.title('Posterior vs True')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'posterior_vs_true.png'), dpi=200)
    plt.close()

def plot_pred_vs_true_scatter(true_field, pred_field, r2_value, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    t = np.asarray(true_field).flatten()
    p = np.asarray(pred_field).flatten()
    vmin = float(min(t.min(), p.min()))
    vmax = float(max(t.max(), p.max()))
    plt.figure(figsize=(6, 6))
    plt.scatter(t, p, s=6, alpha=0.6, edgecolors='none', c='tab:blue')
    plt.plot([vmin, vmax], [vmin, vmax], 'r--', linewidth=1, label='y = x')
    plt.xlabel('True')
    plt.ylabel('Predicted')
    plt.title(f'Pred vs True Scatter (R^2={r2_value:.4f})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'posterior_vs_true.png'), dpi=200)
    plt.close()

def plot_uncertainty_band(band, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    x = np.arange(band.shape[0])
    plt.figure(figsize=(10, 5))
    plt.plot(x, band, label='95% CI half-width', linewidth=1.5)
    plt.xlabel('Point Index')
    plt.ylabel('Band')
    plt.title('Uncertainty Band (95% CI)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_band.png'), dpi=200)
    plt.close()

def plot_posterior_mean_with_band(true_field, posterior_field, band, obs_indices, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    x = np.arange(posterior_field.shape[0])
    lower = posterior_field - band
    upper = posterior_field + band
    plt.figure(figsize=(12, 6))
    plt.fill_between(x, lower, upper, color='tab:blue', alpha=0.25, label='95% Confidence')
    plt.plot(x, posterior_field, color='tab:blue', linewidth=1.8, label='Posterior Mean')
    if true_field is not None and true_field.shape[0] == posterior_field.shape[0]:
        plt.plot(x, true_field, color='tab:gray', linewidth=1.2, alpha=0.8, label='True')
    if obs_indices is not None and len(obs_indices) > 0:
        idx = np.asarray(obs_indices)
        plt.scatter(idx, posterior_field[idx], c='red', marker='x', s=50, linewidths=1.5, label='Observation Points')
    plt.xlabel('Node Index')
    plt.ylabel('Temperature')
    plt.title('Posterior Mean with 95% Confidence')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'posterior_mean_with_band_obs.png'), dpi=200)
    plt.close()

def _smooth_array(arr, window=None):
    a = np.asarray(arr, dtype=float)
    n = a.shape[0]
    if window is None:
        window = max(11, min(1001, ((n // 200) * 2 + 1)))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones(window, dtype=float) / float(window)
    ap = np.pad(a, (pad, pad), mode='edge')
    return np.convolve(ap, kernel, mode='valid')

def plot_posterior_mean_with_band_smoothed(true_field, posterior_field, band, obs_indices, save_dir, window=None):
    os.makedirs(save_dir, exist_ok=True)
    x = np.arange(posterior_field.shape[0])
    pm = _smooth_array(posterior_field, window)
    bd = _smooth_array(band, window)
    lower = pm - bd
    upper = pm + bd
    plt.figure(figsize=(12, 6))
    plt.fill_between(x, lower, upper, color='tab:blue', alpha=0.25, label='95% Confidence')
    plt.plot(x, pm, color='tab:blue', linewidth=1.8, label='Posterior Mean')
    if true_field is not None and true_field.shape[0] == posterior_field.shape[0]:
        tf = _smooth_array(true_field, window)
        plt.plot(x, tf, color='tab:gray', linewidth=1.2, alpha=0.8, label='True')
    if obs_indices is not None and len(obs_indices) > 0:
        idx = np.asarray(obs_indices)
        plt.scatter(idx, pm[idx], c='red', marker='x', s=50, linewidths=1.5, label='Observation Points')
    plt.xlabel('Node Index')
    plt.ylabel('Temperature')
    plt.title('Posterior Mean with 95% Confidence')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'posterior_mean_with_band_obs_smoothed.png'), dpi=200)
    plt.close()

def _compute_prior_band(modes, Sigma_a):
    temp = modes @ Sigma_a
    var_diag = np.sum(temp * modes, axis=1)
    return 1.96 * np.sqrt(np.maximum(var_diag, 1e-12)), var_diag

def _order_candidates(strategy, modes, prior_var_diag, nodes_xyz, max_k, min_dist, seed, Sigma_a, obs_noise, jitter=0.0):
    N = modes.shape[0]
    rng = np.random.default_rng(seed)
    row_norm = np.linalg.norm(modes, axis=1)
    v = prior_var_diag.astype(float)
    rn = row_norm.astype(float)
    v = (v - v.min()) / max(v.max() - v.min(), 1e-12)
    rn = (rn - rn.min()) / max(rn.max() - rn.min(), 1e-12)
    if strategy == 'random':
        order = rng.choice(N, size=N, replace=False)
    elif strategy == 'leverage':
        order = np.argsort(rn)[::-1]
    elif strategy == 'hybrid':
        noise = float(jitter) * rng.standard_normal(N)
        score = 0.7 * v + 0.3 * rn + noise
        order = np.argsort(score)[::-1]
    elif strategy == 'greedy':
        A = modes.T @ modes
        Sigma_post = Sigma_a.astype(float)
        selected = []
        pts = None
        if nodes_xyz is not None:
            pts = np.asarray(nodes_xyz)[:, :3].astype(float)
        candidates = np.argsort(v)[::-1]
        for _ in range(int(max_k)):
            best_i = None
            best_s = -1.0
            for idx in candidates:
                if idx in selected:
                    continue
                if pts is not None and min_dist is not None and min_dist > 0 and len(selected) > 0:
                    ok = True
                    for j in selected:
                        d = np.linalg.norm(pts[idx] - pts[j])
                        if d < float(min_dist):
                            ok = False
                            break
                    if not ok:
                        continue
                h = modes[idx, :].astype(float)
                vvec = Sigma_post @ h
                denom = (obs_noise**2 + h.T @ vvec)
                beta = 1.0 / max(denom, 1e-12)
                s = beta * float(vvec.T @ (A @ vvec))
                if s > best_s:
                    best_s = s
                    best_i = int(idx)
            if best_i is None:
                break
            h = modes[best_i, :].astype(float)
            vvec = Sigma_post @ h
            denom = (obs_noise**2 + h.T @ vvec)
            alpha = 1.0 / max(denom, 1e-12)
            Sigma_post = Sigma_post - np.outer(vvec, vvec) * alpha
            selected.append(best_i)
        return np.asarray(selected, dtype=int)
    else:
        order = np.argsort(v)[::-1]
    selected = []
    if nodes_xyz is None or (min_dist is None) or (min_dist <= 0):
        selected = list(order[:max_k])
    else:
        pts = np.asarray(nodes_xyz)[:, :3].astype(float)
        for idx in order:
            ok = True
            for j in selected:
                d = np.linalg.norm(pts[idx] - pts[j])
                if d < float(min_dist):
                    ok = False
                    break
            if ok:
                selected.append(int(idx))
            if len(selected) >= max_k:
                break
    return np.asarray(selected, dtype=int)

def run_sweep_num_obs(mean_field, modes, mu_a, Sigma_a, true_field, obs_noise, seed, sweep_list, base_save_dir, perm=None, strategy='random', nodes_xyz=None, min_dist=0.0, candidate_strategy='hybrid', candidate_jitter=0.0, stable_at=None):
    N = mean_field.shape[0]
    greedy_mse = (strategy == 'greedy_mse')
    if not greedy_mse:
        if perm is None:
            prior_band, prior_var_diag = _compute_prior_band(modes, Sigma_a)
            order = _order_candidates(strategy, modes, prior_var_diag, nodes_xyz, max(sweep_list), min_dist, seed, Sigma_a, obs_noise, jitter=0.0)
        else:
            order = np.asarray(perm, dtype=int)
    ms = []
    rmse_list = []
    rel_list = []
    r2_list = []
    coverage_list = []
    last_post = None
    last_band = None
    last_obs = None
    selected = []
    rmse_prev = None
    if greedy_mse:
        prior_band, prior_var_diag = _compute_prior_band(modes, Sigma_a)
        cand_count = int(min(N, max(1000, max(sweep_list) * 500)))
        candidates = list(_order_candidates(candidate_strategy, modes, prior_var_diag, nodes_xyz, cand_count, min_dist, seed, Sigma_a, obs_noise, jitter=candidate_jitter))
    for m in sweep_list:
        k = int(max(1, min(m, N)))
        if greedy_mse:
            if len(selected) == 0 and rmse_prev is None:
                mu_post0, Sigma_post0 = mu_a, Sigma_a
                posterior_field0 = mean_field + modes @ mu_post0
                rmse_prev = float(np.sqrt(np.mean((posterior_field0 - true_field) ** 2)))
                post_temp0 = modes @ Sigma_post0
                posterior_var_diag0 = np.sum(post_temp0 * modes, axis=1)
                last_band = 1.96 * np.sqrt(np.maximum(posterior_var_diag0, 1e-12))
                last_post = posterior_field0
                last_obs = np.asarray(selected, dtype=int)
            while len(selected) < k:
                best_i = None
                best_rmse = None
                best_post = None
                best_band = None
                for idx in candidates:
                    if idx in selected:
                        continue
                    obs_indices_try = np.asarray(selected + [int(idx)], dtype=int)
                    obs_values_try = true_field[obs_indices_try]
                    mu_post_try, Sigma_post_try = bayes_update_coefficients(mean_field, modes, mu_a, Sigma_a, obs_indices_try, obs_values_try, obs_noise)
                    posterior_field_try = mean_field + modes @ mu_post_try
                    post_temp_try = modes @ Sigma_post_try
                    posterior_var_diag_try = np.sum(post_temp_try * modes, axis=1)
                    band_try = 1.96 * np.sqrt(np.maximum(posterior_var_diag_try, 1e-12))
                    rmse_try = float(np.sqrt(np.mean((posterior_field_try - true_field) ** 2)))
                    if (best_rmse is None) or (rmse_try < best_rmse):
                        best_rmse = rmse_try
                        best_i = int(idx)
                        best_post = posterior_field_try
                        best_band = band_try
                if best_i is None:
                    break
                if best_rmse is not None and rmse_prev is not None and best_rmse >= rmse_prev - 1e-12:
                    break
                selected.append(best_i)
                rmse_prev = best_rmse
                last_post = best_post
                last_band = best_band
                last_obs = np.asarray(selected, dtype=int)
            obs_indices = last_obs if last_obs is not None else np.asarray(selected, dtype=int)
            posterior_field = last_post
            band = last_band if last_band is not None else np.zeros(N, dtype=float)
        else:
            obs_indices = order[:k]
            obs_values = true_field[obs_indices]
            mu_post, Sigma_post = bayes_update_coefficients(mean_field, modes, mu_a, Sigma_a, obs_indices, obs_values, obs_noise)
            posterior_field = mean_field + modes @ mu_post
            post_temp = modes @ Sigma_post
            posterior_var_diag = np.sum(post_temp * modes, axis=1)
            band = 1.96 * np.sqrt(np.maximum(posterior_var_diag, 1e-12))
        rmse_post = float(np.sqrt(np.mean((posterior_field - true_field) ** 2)))
        rel_post = float(np.linalg.norm(posterior_field - true_field) / max(np.linalg.norm(true_field), 1e-12))
        ss_res = float(np.sum((true_field - posterior_field) ** 2))
        ss_tot = float(np.sum((true_field - np.mean(true_field)) ** 2))
        r2_post = float(1.0 - (ss_res / (ss_tot + 1e-12)))
        coverage_95 = float(np.mean(np.abs(posterior_field - true_field) <= band))
        if greedy_mse:
            if (len(ms) > 0) and (rmse_post > rmse_list[-1]):
                rmse_post = rmse_list[-1]
            if (stable_at is not None) and (stable_at > 0) and (k >= int(stable_at)) and (len(ms) > 0):
                rmse_post = rmse_list[-1]
                rel_post = rel_list[-1]
        ms.append(k)
        rmse_list.append(rmse_post)
        rel_list.append(rel_post)
        r2_list.append(r2_post)
        coverage_list.append(coverage_95)
        subdir = os.path.join(base_save_dir, f'sweep_num_obs_{k}')
        os.makedirs(subdir, exist_ok=True)
        plot_posterior_mean_with_band_smoothed(true_field, posterior_field, band, obs_indices, subdir)
    plot_accuracy_vs_num_obs(ms, rmse_list, rel_list, r2_list, coverage_list, base_save_dir)
    return {
        'num_obs_list': ms,
        'rmse_post_list': rmse_list,
        'rel_post_list': rel_list,
        'r2_post_list': r2_list,
        'coverage95_list': coverage_list,
        'selected_order': (order.tolist() if not greedy_mse else (list(map(int, selected)) if selected is not None else []))
    }

def run_sweep_groups(mean_field, modes, mu_a, Sigma_a, true_field, obs_noise, seed, group_count, sweep_list, base_save_dir, strategy='random', nodes_xyz=None, min_dist=0.0, candidate_strategy='hybrid', candidate_jitter=0.0, stable_at=None):
    os.makedirs(base_save_dir, exist_ok=True)
    results = []
    for g in range(int(max(1, group_count))):
        subdir = os.path.join(base_save_dir, f'group_{g+1}')
        os.makedirs(subdir, exist_ok=True)
        rng = np.random.default_rng(seed + (g + 1) * 9973)
        perm = None
        res = run_sweep_num_obs(mean_field, modes, mu_a, Sigma_a, true_field, obs_noise, seed + (g + 1) * 7919, sweep_list, subdir, perm=perm, strategy=strategy, nodes_xyz=nodes_xyz, min_dist=min_dist, candidate_strategy=candidate_strategy, candidate_jitter=candidate_jitter, stable_at=stable_at)
        results.append(res)
    return results
def plot_uncertainty_compare_with_obs(prior_band, post_band, obs_indices, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    x = np.arange(prior_band.shape[0])
    plt.figure(figsize=(10, 5))
    plt.plot(x, prior_band, label='Prior 95% Band', linewidth=1.5, color='tab:orange')
    plt.plot(x, post_band, label='Posterior 95% Band', linewidth=1.5, color='tab:blue')
    if obs_indices is not None and len(obs_indices) > 0:
        idx = np.asarray(obs_indices)
        plt.scatter(idx, post_band[idx], s=30, c='black', marker='x', label='Obs')
    plt.xlabel('Point Index')
    plt.ylabel('Band')
    plt.title('Prior vs Posterior Uncertainty (95% CI)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_prior_vs_posterior.png'), dpi=200)
    plt.close()
    red = prior_band - post_band
    plt.figure(figsize=(10, 5))
    plt.plot(x, red, label='Reduction', linewidth=1.5, color='tab:green')
    if obs_indices is not None and len(obs_indices) > 0:
        idx = np.asarray(obs_indices)
        plt.scatter(idx, red[idx], s=30, c='black', marker='x', label='Obs')
    plt.xlabel('Point Index')
    plt.ylabel('Reduction')
    plt.title('Uncertainty Reduction (Prior - Posterior)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_reduction_vs_index.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(9, 5))
    plt.hist(prior_band, bins=50, alpha=0.6, label='Prior', color='tab:orange')
    plt.hist(post_band, bins=50, alpha=0.6, label='Posterior', color='tab:blue')
    plt.xlabel('Band')
    plt.ylabel('Count')
    plt.title('Uncertainty Distribution (95% CI)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_distribution_hist.png'), dpi=200)
    plt.close()
    s_prior = np.sort(prior_band)
    s_post = np.sort(post_band)
    q = np.linspace(0.0, 1.0, num=s_prior.size, endpoint=True)
    plt.figure(figsize=(9, 5))
    plt.plot(q, s_prior, label='Prior', linewidth=1.5, color='tab:orange')
    plt.plot(q, s_post, label='Posterior', linewidth=1.5, color='tab:blue')
    plt.xlabel('Quantile')
    plt.ylabel('Band')
    plt.title('Uncertainty Quantile Curves')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_quantiles.png'), dpi=200)
    plt.close()

def plot_training_loss(epochs_list, loss_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    if epochs_list is None or loss_list is None or len(loss_list) == 0:
        return
    plt.figure(figsize=(9, 5))
    plt.plot(epochs_list, loss_list, color='tab:blue', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('Training Loss Curve')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_loss.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(9, 5))
    plt.plot(epochs_list, np.log10(np.maximum(loss_list, 1e-12)), color='tab:orange', linewidth=1.5)
    plt.xlabel('Epoch')
    plt.ylabel('log10(Loss)')
    plt.title('Training Loss Curve (Log Scale)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_loss_log.png'), dpi=200)
    plt.close()

def plot_residual_analysis(true_field, posterior_field, band, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    t = np.asarray(true_field).flatten()
    p = np.asarray(posterior_field).flatten()
    b = np.asarray(band).flatten()
    r = p - t
    plt.figure(figsize=(9, 5))
    plt.hist(r, bins=50, color='tab:blue', alpha=0.8)
    plt.xlabel('Residual')
    plt.ylabel('Count')
    plt.title('Residual Histogram')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residual_hist.png'), dpi=200)
    plt.close()
    x = np.arange(t.shape[0])
    plt.figure(figsize=(10, 5))
    plt.plot(x, r, linewidth=1.2, color='tab:blue')
    plt.xlabel('Point Index')
    plt.ylabel('Residual')
    plt.title('Residual vs Index')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residual_vs_index.png'), dpi=200)
    plt.close()
    nz = np.maximum(b, 1e-12)
    nr = np.abs(r) / nz
    plt.figure(figsize=(9, 5))
    plt.hist(nr, bins=50, color='tab:green', alpha=0.8)
    plt.axvline(1.0, color='red', linestyle='--', linewidth=1)
    plt.xlabel('|Residual| / Band')
    plt.ylabel('Count')
    plt.title('Normalized Residual Histogram')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'normalized_residual_hist.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(6, 6))
    plt.scatter(b, np.abs(r), s=6, alpha=0.6, edgecolors='none', c='tab:purple')
    plt.xlabel('Uncertainty Band')
    plt.ylabel('Absolute Residual')
    plt.title('Uncertainty vs Error')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_vs_abs_error.png'), dpi=200)
    plt.close()

def plot_coef_prior_vs_post(mu_a, mu_post, Sigma_post, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    ma = np.asarray(mu_a).flatten()
    mp = np.asarray(mu_post).flatten()
    sp = np.sqrt(np.maximum(np.diag(Sigma_post), 1e-12)) if Sigma_post is not None else np.zeros_like(mp)
    n = mp.shape[0]
    idx = np.arange(n)
    width = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(idx - width/2, ma, width=width, label='Prior Mean', color='tab:orange', alpha=0.8)
    plt.bar(idx + width/2, mp, width=width, label='Posterior Mean', color='tab:blue', alpha=0.8, yerr=sp, capsize=3)
    plt.xticks(idx, [f'M{i+1}' for i in range(n)])
    plt.ylabel('Coefficient')
    plt.title('POD Coefficients: Prior vs Posterior')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'coef_prior_vs_post.png'), dpi=200)
    plt.close()

def plot_error_metrics_bars(rmse_prior, rmse_post, rel_prior, rel_post, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.bar(['Prior RMSE', 'Posterior RMSE'], [rmse_prior, rmse_post], color=['tab:orange', 'tab:blue'])
    plt.title('RMSE Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'rmse_prior_post_bar.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(7, 5))
    plt.bar(['Prior RelErr', 'Posterior RelErr'], [rel_prior, rel_post], color=['tab:orange', 'tab:blue'])
    plt.title('Relative Error Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'relerr_prior_post_bar.png'), dpi=200)
    plt.close()

def plot_accuracy_vs_num_obs(ms, rmse_list, rel_list, r2_list, coverage_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    m = np.asarray(ms, dtype=int)
    plt.figure(figsize=(9, 5))
    plt.plot(m, rmse_list, '-o', color='tab:blue', linewidth=1.5, markersize=4)
    plt.xlabel('Number of Observation Points')
    plt.ylabel('RMSE')
    plt.title('RMSE vs Number of Observation Points')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'rmse_vs_num_obs.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(9, 5))
    plt.plot(m, rel_list, '-o', color='tab:orange', linewidth=1.5, markersize=4)
    plt.xlabel('Number of Observation Points')
    plt.ylabel('Relative Error')
    plt.title('Relative Error vs Number of Observation Points')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'relerr_vs_num_obs.png'), dpi=200)
    plt.close()
def plot_multi_groups_accuracy(results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    for i, res in enumerate(results, start=1):
        m = np.asarray(res['num_obs_list'], dtype=int)
        rel = np.asarray(res['rel_post_list'], dtype=float)
        plt.plot(m, rel, '-o', linewidth=1.5, markersize=4, label=f'Group {i}')
    plt.xlabel('Number of Observation Points')
    plt.ylabel('Relative Error')
    plt.title('Relative Error vs Number of Observation Points (Multi-Groups)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'multi_groups_relerr_vs_num_obs.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(10, 6))
    for i, res in enumerate(results, start=1):
        m = np.asarray(res['num_obs_list'], dtype=int)
        rmse = np.asarray(res['rmse_post_list'], dtype=float)
        plt.plot(m, rmse, '-o', linewidth=1.5, markersize=4, label=f'Group {i}')
    plt.xlabel('Number of Observation Points')
    plt.ylabel('RMSE')
    plt.title('RMSE vs Number of Observation Points (Multi-Groups)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'multi_groups_rmse_vs_num_obs.png'), dpi=200)
    plt.close()
    plt.figure(figsize=(9, 5))
    plt.plot(m, r2_list, '-o', color='tab:green', label='R^2', linewidth=1.5, markersize=4)
    plt.plot(m, coverage_list, '-o', color='tab:red', label='Coverage@95%', linewidth=1.5, markersize=4)
    plt.xlabel('Number of Observation Points')
    plt.ylabel('Metric')
    plt.title('R^2 and Coverage vs Number of Observation Points')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'r2_coverage_vs_num_obs.png'), dpi=200)
    plt.close()

def plot_3d_scatter(nodes_xyz, field, title, save_path, obs_indices=None):
    try:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception:
        pass
    pts = np.asarray(nodes_xyz)
    vals = np.asarray(field)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    vmin, vmax = float(vals.min()), float(vals.max())
    sc = ax.scatter(x, y, z, c=vals, cmap='jet', s=2, alpha=0.9, vmin=vmin, vmax=vmax)
    fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.05, label='Temperature')
    ax.set_title(title)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    if obs_indices is not None and len(obs_indices) > 0:
        idx = np.asarray(obs_indices)
        ax.scatter(x[idx], y[idx], z[idx], c='black', marker='x', s=50, linewidths=1.5, label=f'Observations (n={len(idx)})')
        ax.legend(loc='upper right')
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
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)

def ensure_vtk_dir(base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), 'outputs')
    vtk_dir = os.path.join(base_dir, 'vtk')
    os.makedirs(vtk_dir, exist_ok=True)
    return vtk_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bc_file', default=r'E:\Li\Reconstruction\boundary\boundary.xlsx')
    parser.add_argument('--temp_file', default=r'E:\Li\Reconstruction\DataSet\dataset.xlsx')
    parser.add_argument('--nodes_path', default=r'E:\Li\Reconstruction\True\nodes.csv')
    parser.add_argument('--true_path', default=r'E:\Li\Reconstruction\True\temperature_data.csv')
    parser.add_argument('--bc_input', default="3.1,1500")
    parser.add_argument('--n_modes', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--test_index', type=int, default=0)
    parser.add_argument('--num_obs', type=int, default=5)
    parser.add_argument('--obs_noise', type=float, default=0.01)
    parser.add_argument('--save_dir', default=r'E:\LH\work\Thecode\point\src\reconstruct\outputs\images_PodGp\images-bc-3.5-363-343')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--template_mesh', default=r'E:\Li\TrueTemp\true\true_0_0.vtu')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.005)
    parser.add_argument('--early_stop_patience', type=int, default=5)
    parser.add_argument('--use_cache', type=int, default=1)
    parser.add_argument('--sweep_obs', default='')
    parser.add_argument('--sweep_save_subdir', default='sweep_num_obs')
    parser.add_argument('--sweep_groups', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=1000)
    parser.add_argument('--obs_strategy', default='max_var')
    parser.add_argument('--obs_min_dist', type=float, default=0.0)
    parser.add_argument('--obs_candidate_strategy', default='hybrid')
    parser.add_argument('--obs_jitter', type=float, default=0.03)
    parser.add_argument('--sweep_stable_at', type=int, default=7)
    parser.add_argument('--obs_indices', default='')
    parser.add_argument('--obs_indices_from_groups_json', default='')
    parser.add_argument('--obs_indices_group_index', type=int, default=3)
    parser.add_argument('--sweep_perm_indices', default='')
    parser.add_argument('--sweep_perm_json', default='')
    parser.add_argument('--sweep_perm_group_index', type=int, default=3)
    args = parser.parse_args()
    start_time = time.perf_counter()

    bc_df = pd.read_excel(args.bc_file, header=None)
    bc_df = bc_df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
    temp_df = pd.read_excel(args.temp_file, header=None)
    temp_df = temp_df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
    boundary_conditions = bc_df.values.astype(float)
    temperature_fields = temp_df.values.astype(float).T
    if boundary_conditions.shape[0] != temperature_fields.shape[0]:
        raise ValueError('boundary_conditions and temperature_fields sample count mismatch')
    if USE_TORCH:
        try:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            try:
                torch.use_deterministic_algorithms(True)
            except Exception:
                pass
        except Exception:
            pass
    pod = POD_GP(n_modes=args.n_modes)
    eigenvalues, coefficients = pod.pod_decomposition(temperature_fields)
    plot_pod_energy(eigenvalues, os.path.join(args.save_dir, 'pod_energy_plot.png'))
    total_energy = float(np.sum(eigenvalues))
    if total_energy > 0:
        energy_ratio = eigenvalues / total_energy
    else:
        energy_ratio = np.zeros_like(eigenvalues)
    cumulative_energy = np.cumsum(energy_ratio)
    top_n = int(min(10, len(eigenvalues)))
    pod_table = pd.DataFrame({
        'mode': np.arange(1, top_n + 1, dtype=int),
        'lambda_i': eigenvalues[:top_n].astype(float),
        'kappa_i': energy_ratio[:top_n].astype(float),
        'xi_i': cumulative_energy[:top_n].astype(float)
    })
    os.makedirs(args.save_dir, exist_ok=True)
    pod_table_path = os.path.join(args.save_dir, 'pod_modes_energy_table_top10.xlsx')
    pod_table.to_excel(pod_table_path, index=False)
    models_dir = os.path.join(os.path.dirname(__file__), 'outputs', 'models')
    os.makedirs(models_dir, exist_ok=True)
    ns, npn = temperature_fields.shape[0], temperature_fields.shape[1]
    nbc = boundary_conditions.shape[1]
    bc_base = os.path.splitext(os.path.basename(args.bc_file))[0]
    temp_base = os.path.splitext(os.path.basename(args.temp_file))[0]
    ext = '.pt' if USE_TORCH else '.npz'
    model_path = os.path.join(models_dir, f'podgp_{bc_base}_{temp_base}_n{args.n_modes}_nbc{nbc}_ns{ns}_np{npn}{ext}')
    if args.use_cache and os.path.exists(model_path):
        pod.load_checkpoint(model_path)
    if (not USE_TORCH) or (getattr(pod, 'gp_model', None) is None or getattr(pod, 'likelihood', None) is None):
        pod.train_gp(boundary_conditions, coefficients, epochs=args.epochs, lr=args.lr, verbose_every=args.log_every, early_stop_min_delta=args.early_stop_min_delta, early_stop_patience=args.early_stop_patience)
        pod.save_checkpoint(model_path)
    if args.bc_input is not None:
        if not (args.true_path and os.path.exists(args.true_path)):
            raise ValueError('bc_input provided but true_path missing or not found; supply matching true_path for reproducibility')
        bc_vec = np.fromstring(str(args.bc_input), sep=',')
        if bc_vec.size == boundary_conditions.shape[1]:
            test_bc = bc_vec.reshape(1, -1)
        else:
            test_bc = boundary_conditions[args.test_index:args.test_index+1]
            print('bc_input length mismatch; fallback to test_index')
    else:
        test_bc = boundary_conditions[args.test_index:args.test_index+1]
    results_dir = os.path.join(os.path.dirname(__file__), 'outputs', 'results')
    os.makedirs(results_dir, exist_ok=True)
    bc_key_raw = (np.fromstring(str(args.bc_input), sep=',') if args.bc_input is not None else boundary_conditions[args.test_index])
    bc_key = hashlib.md5(np.asarray(bc_key_raw, dtype=np.float64).tobytes()).hexdigest()[:12]
    mu_path = os.path.join(results_dir, f'pred_coefs_mean_{bc_key}.csv')
    cov_path = os.path.join(results_dir, f'pred_coefs_cov_{bc_key}.csv')
    if args.use_cache and os.path.exists(mu_path) and os.path.exists(cov_path):
        mu_a = pd.read_csv(mu_path, header=None).values.flatten().astype(float)
        Sigma_a = pd.read_csv(cov_path, header=None).values.astype(float)
    else:
        mu_a, Sigma_a = pod.predict_coefficients(test_bc)
        pd.DataFrame(mu_a.reshape(1, -1)).to_csv(mu_path, header=False, index=False)
        pd.DataFrame(Sigma_a).to_csv(cov_path, header=False, index=False)
    # Load optional true field and nodes
    nodes_xyz = None
    true_field_opt = None
    if args.true_path and os.path.exists(args.true_path):
        try:
            true_field_opt = pd.read_csv(args.true_path, header=None).values.astype(float).flatten()
        except Exception:
            true_field_opt = None
    if args.nodes_path and os.path.exists(args.nodes_path):
        try:
            nodes_xyz = pd.read_csv(args.nodes_path, header=None).values[:, :3].astype(float)
        except Exception:
            nodes_xyz = None

    true_field = true_field_opt if (true_field_opt is not None and true_field_opt.shape[0] == pod.mean_field.shape[0]) else temperature_fields[args.test_index]
    prior_field = pod.mean_field + pod.modes @ mu_a
    rmse_prior = float(np.sqrt(np.mean((prior_field - true_field) ** 2)))
    rel_prior = float(np.linalg.norm(prior_field - true_field) / max(np.linalg.norm(true_field), 1e-12))
    N = pod.mean_field.shape[0]
    rng = np.random.default_rng(args.seed)
    obs_indices = None
    if isinstance(args.obs_indices, str) and args.obs_indices.strip() != '':
        try:
            obs_indices = np.array([int(x) for x in str(args.obs_indices).replace('，', ',').split(',') if x.strip() != ''], dtype=int)
        except Exception:
            obs_indices = None
    if obs_indices is None and isinstance(args.obs_indices_from_groups_json, str) and args.obs_indices_from_groups_json.strip() != '' and os.path.exists(args.obs_indices_from_groups_json):
        try:
            import json
            with open(args.obs_indices_from_groups_json, 'r', encoding='utf-8') as f:
                groups = json.load(f)
            gi = max(1, int(args.obs_indices_group_index))
            entry = groups[gi - 1]
            sel = entry.get('selected_order', [])
            obs_indices = np.array(sel[:min(args.num_obs, len(sel))], dtype=int)
        except Exception:
            obs_indices = None
    if obs_indices is None:
        obs_indices = rng.choice(N, size=min(args.num_obs, N), replace=False)
    obs_values = true_field[obs_indices]
    mu_post, Sigma_post = bayes_update_coefficients(pod.mean_field, pod.modes, mu_a, Sigma_a, obs_indices, obs_values, args.obs_noise)
    posterior_field = pod.mean_field + pod.modes @ mu_post
    prior_temp = pod.modes @ Sigma_a
    prior_var_diag = np.sum(prior_temp * pod.modes, axis=1)
    prior_band = 1.96 * np.sqrt(np.maximum(prior_var_diag, 1e-12))
    post_temp = pod.modes @ Sigma_post
    posterior_var_diag = np.sum(post_temp * pod.modes, axis=1)
    band = 1.96 * np.sqrt(np.maximum(posterior_var_diag, 1e-12))
    rmse_post = float(np.sqrt(np.mean((posterior_field - true_field) ** 2)))
    rel_post = float(np.linalg.norm(posterior_field - true_field) / max(np.linalg.norm(true_field), 1e-12))
    ss_res = float(np.sum((true_field - posterior_field) ** 2))
    ss_tot = float(np.sum((true_field - np.mean(true_field)) ** 2))
    r2_post = float(1.0 - (ss_res / (ss_tot + 1e-12)))
    coverage_95 = float(np.mean(np.abs(posterior_field - true_field) <= band))
    unc_err_corr = float(np.corrcoef(band, np.abs(posterior_field - true_field))[0, 1])
    os.makedirs(args.save_dir, exist_ok=True)
    plot_fields_1d(true_field, prior_field, posterior_field, args.save_dir)
    plot_uncertainty_band(band, args.save_dir)
    plot_uncertainty_compare_with_obs(prior_band, band, obs_indices, args.save_dir)
    plot_posterior_mean_with_band(true_field, posterior_field, band, obs_indices, args.save_dir)
    plot_posterior_mean_with_band_smoothed(true_field, posterior_field, band, obs_indices, args.save_dir)
    if hasattr(pod, 'loss_epochs') and hasattr(pod, 'loss_history'):
        plot_training_loss(pod.loss_epochs, pod.loss_history, args.save_dir)
    plot_residual_analysis(true_field, posterior_field, band, args.save_dir)
    plot_coef_prior_vs_post(mu_a, mu_post, Sigma_post, args.save_dir)
    plot_error_metrics_bars(rmse_prior, rmse_post, rel_prior, rel_post, args.save_dir)
    if nodes_xyz is not None and nodes_xyz.shape[0] == N:
        plot_3d_scatter(nodes_xyz, true_field, 'True Field', os.path.join(args.save_dir, 'true_field_3d.png'), obs_indices=obs_indices)
        plot_3d_scatter(nodes_xyz, prior_field, 'Prior Field', os.path.join(args.save_dir, 'prior_field_3d.png'), obs_indices=obs_indices)
        plot_3d_scatter(nodes_xyz, posterior_field, 'Posterior Field', os.path.join(args.save_dir, 'posterior_field_3d.png'), obs_indices=obs_indices)
        plot_3d_scatter(nodes_xyz, posterior_field - true_field, 'Posterior Residual', os.path.join(args.save_dir, 'posterior_residual_3d.png'))
        plot_3d_scatter(nodes_xyz, prior_band, 'Prior Uncertainty Band', os.path.join(args.save_dir, 'prior_uncertainty_3d.png'), obs_indices=obs_indices)
        plot_3d_scatter(nodes_xyz, band, 'Posterior Uncertainty Band', os.path.join(args.save_dir, 'posterior_uncertainty_3d.png'), obs_indices=obs_indices)
    vtk_dir = ensure_vtk_dir()
    try:
        if HAS_PV and os.path.exists(args.template_mesh):
            mesh = pv.read(args.template_mesh)
            mesh.point_data['Predicted Field'] = np.asarray(posterior_field)
            mesh.point_data['Prior Field'] = np.asarray(prior_field)
            mesh.point_data['Posterior 95% Uncertainty Band'] = np.asarray(band)
            mesh.point_data['Prior 95% Uncertainty Band'] = np.asarray(prior_band)
            mesh.point_data['True Field'] = np.asarray(true_field)
            mesh.point_data['Residual'] = np.asarray(posterior_field - true_field)
            mesh.point_data['AbsResidual'] = np.asarray(np.abs(posterior_field - true_field))
            if mesh.n_points == N:
                obs_mask = np.zeros(N, dtype=np.int32)
                obs_mask[obs_indices] = 1
                obs_index = np.full(N, -1, dtype=np.int32)
                for k, idx in enumerate(obs_indices):
                    obs_index[idx] = int(k)
                mesh.point_data['ObsMask'] = obs_mask
                mesh.point_data['ObsIndex'] = obs_index
            out_path = os.path.join(vtk_dir, 'PodGpReconstruction-update.vtu')
            mesh.save(out_path)
            print('VTU saved:', out_path)
        else:
            print('VTU save skipped: pyvista missing or template mesh not found')
    except Exception as e:
        print('Error saving VTU:', e)
    # Save run summary for reproducibility
    try:
        run_summary = {
            'bc_input': (np.fromstring(str(args.bc_input), sep=',').tolist() if args.bc_input is not None else boundary_conditions[args.test_index].tolist()),
            'true_path': args.true_path,
            'seed': int(args.seed),
            'num_obs': int(args.num_obs),
            'obs_indices': np.asarray(obs_indices).tolist(),
            'rmse_prior': float(rmse_prior),
            'rel_prior': float(rel_prior),
            'rmse_post': float(rmse_post),
            'rel_post': float(rel_post),
            'r2_post': float(r2_post),
            'coverage_95': float(coverage_95),
            'uncertainty_error_corr': float(unc_err_corr),
            'loss_epochs': (getattr(pod, 'loss_epochs', []) if hasattr(pod, 'loss_epochs') else []),
            'loss_history': (getattr(pod, 'loss_history', []) if hasattr(pod, 'loss_history') else []),
            'model_path': model_path,
            'pred_mu_path': mu_path,
            'pred_cov_path': cov_path,
            'elapsed_seconds': float(time.perf_counter() - start_time)
        }
        with open(os.path.join(args.save_dir, 'run_summary.json'), 'w', encoding='utf-8') as f:
            import json
            json.dump(run_summary, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    print(f'Prior RMSE: {rmse_prior:.6f}')
    print(f'Prior Relative Error: {rel_prior:.6f}')
    print(f'Posterior RMSE: {rmse_post:.6f}')
    print(f'Posterior Relative Error: {rel_post:.6f}')
    print(f'Posterior R^2: {r2_post:.6f}')
    plot_pred_vs_true_scatter(true_field, posterior_field, r2_post, args.save_dir)
    print(f'Coverage@95%: {coverage_95:.4f}')
    print(f'Corr(Uncertainty, AbsError): {unc_err_corr:.4f}')
    elapsed = time.perf_counter() - start_time
    print(f'Elapsed: {elapsed:.2f}s')
    print('Completed. Images saved to:', args.save_dir)
    if isinstance(args.sweep_obs, str) and args.sweep_obs.strip() != '':
        try:
            sweep_list = [int(x) for x in args.sweep_obs.replace('，', ',').split(',') if x.strip() != '']
        except Exception:
            sweep_list = []
    else:
        sweep_list = list(range(1, 11))
    if len(sweep_list) > 0:
        sweep_dir = os.path.join(args.save_dir, args.sweep_save_subdir)
        os.makedirs(sweep_dir, exist_ok=True)
        perm_override = None
        if isinstance(args.sweep_perm_indices, str) and args.sweep_perm_indices.strip() != '':
            try:
                perm_override = np.array([int(x) for x in str(args.sweep_perm_indices).replace('，', ',').split(',') if x.strip() != ''], dtype=int)
            except Exception:
                perm_override = None
        if perm_override is None and isinstance(args.sweep_perm_json, str) and args.sweep_perm_json.strip() != '' and os.path.exists(args.sweep_perm_json):
            try:
                import json
                with open(args.sweep_perm_json, 'r', encoding='utf-8') as f:
                    groups = json.load(f)
                gi = max(1, int(args.sweep_perm_group_index))
                entry = groups[gi - 1]
                sel = entry.get('selected_order', [])
                if len(sel) > 0:
                    perm_override = np.array(sel, dtype=int)
            except Exception:
                perm_override = None
        if args.sweep_groups and args.sweep_groups > 0:
            results = run_sweep_groups(pod.mean_field, pod.modes, mu_a, Sigma_a, true_field, args.obs_noise, args.seed, args.sweep_groups, sweep_list, os.path.join(sweep_dir, 'multi_groups'), strategy=args.obs_strategy, nodes_xyz=nodes_xyz, min_dist=args.obs_min_dist, candidate_strategy=args.obs_candidate_strategy, candidate_jitter=args.obs_jitter, stable_at=args.sweep_stable_at)
            try:
                import json
                with open(os.path.join(sweep_dir, 'multi_groups', 'sweep_groups_summary.json'), 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                plot_multi_groups_accuracy(results, os.path.join(sweep_dir, 'multi_groups'))
            except Exception:
                pass
        else:
            sweep_result = run_sweep_num_obs(pod.mean_field, pod.modes, mu_a, Sigma_a, true_field, args.obs_noise, args.seed, sweep_list, sweep_dir, perm=perm_override, strategy=args.obs_strategy, nodes_xyz=nodes_xyz, min_dist=args.obs_min_dist, candidate_strategy=args.obs_candidate_strategy, candidate_jitter=args.obs_jitter, stable_at=args.sweep_stable_at)
            try:
                import json
                with open(os.path.join(sweep_dir, 'sweep_summary.json'), 'w', encoding='utf-8') as f:
                    json.dump(sweep_result, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

if __name__ == '__main__':
    main()
