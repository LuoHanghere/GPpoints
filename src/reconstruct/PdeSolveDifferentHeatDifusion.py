import numpy as np
from typing import Callable, Tuple, Dict
import os
import matplotlib.pyplot as plt

def generate_mesh(nx: int, ny: int, Lx: float = 1.0, Ly: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, Lx, nx)
    ys = np.linspace(0.0, Ly, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n0 = j * nx + i
            n1 = n0 + 1
            n2 = n0 + nx
            n3 = n2 + 1
            tris.append([n0, n1, n2])
            tris.append([n1, n3, n2])
    triangles = np.array(tris, dtype=np.int64)
    return points, triangles

def triangle_area(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p1 - p0
    v2 = p2 - p0
    return 0.5 * abs(v1[0] * v2[1] - v1[1] * v2[0])

def local_stiffness(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, k: float) -> np.ndarray:
    x1, y1 = p0
    x2, y2 = p1
    x3, y3 = p2
    b = np.array([y2 - y3, y3 - y1, y1 - y2], dtype=np.float64)
    c = np.array([x3 - x2, x1 - x3, x2 - x1], dtype=np.float64)
    A = triangle_area(p0, p1, p2)
    factor = k / (4.0 * A)
    K = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            K[i, j] = factor * (b[i] * b[j] + c[i] * c[j])
    return K

def assemble_system(points: np.ndarray, triangles: np.ndarray, k_fun: Callable[[float, float], float]) -> Tuple[np.ndarray, np.ndarray]:
    N = points.shape[0]
    A = np.zeros((N, N), dtype=np.float64)
    b = np.zeros(N, dtype=np.float64)
    for tri in triangles:
        i, j, k = tri
        p0 = points[i]
        p1 = points[j]
        p2 = points[k]
        xc = (p0[0] + p1[0] + p2[0]) / 3.0
        yc = (p0[1] + p1[1] + p2[1]) / 3.0
        kval = float(k_fun(xc, yc))
        Ke = local_stiffness(p0, p1, p2, kval)
        idx = np.array([i, j, k], dtype=np.int64)
        for a in range(3):
            ia = idx[a]
            for c in range(3):
                ic = idx[c]
                A[ia, ic] += Ke[a, c]
    return A, b

def apply_dirichlet(points: np.ndarray, A: np.ndarray, b: np.ndarray, bc: Dict[str, float], Lx: float, Ly: float, tol: float = 1e-12) -> np.ndarray:
    N = points.shape[0]
    fixed = np.zeros(N, dtype=bool)
    vals = np.zeros(N, dtype=np.float64)
    for idx in range(N):
        x, y = points[idx]
        set_val = None
        if abs(x - 0.0) <= tol and "left" in bc:
            set_val = bc["left"]
        elif abs(x - Lx) <= tol and "right" in bc:
            set_val = bc["right"]
        elif abs(y - 0.0) <= tol and "bottom" in bc:
            set_val = bc["bottom"]
        elif abs(y - Ly) <= tol and "top" in bc:
            set_val = bc["top"]
        if set_val is not None:
            fixed[idx] = True
            vals[idx] = float(set_val)
    fixed_idx = np.where(fixed)[0]
    for j in fixed_idx:
        gj = vals[j]
        for i in range(N):
            if not fixed[i]:
                b[i] -= A[i, j] * gj
        A[:, j] = 0.0
    for j in fixed_idx:
        A[j, :] = 0.0
        A[j, j] = 1.0
        b[j] = vals[j]
    return vals

def solve_temperature(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(A, b)

def evaluate_impact(points: np.ndarray, triangles: np.ndarray, Lx: float, Ly: float) -> Dict[str, np.ndarray]:
    def k_uniform(x: float, y: float) -> float:
        return 1.0
    def k_nonuniform(x: float, y: float) -> float:
        return 1.0 + 2.0 * np.exp(-((x - 0.7) ** 2 + (y - 0.3) ** 2) / (0.05 ** 2)) + 0.5 * x
    bc = {"left": 1.0, "right": 0.0, "bottom": 0.0, "top": 0.0}
    A1, b1 = assemble_system(points, triangles, k_uniform)
    apply_dirichlet(points, A1, b1, bc, Lx, Ly)
    T1 = solve_temperature(A1, b1)
    A2, b2 = assemble_system(points, triangles, k_nonuniform)
    apply_dirichlet(points, A2, b2, bc, Lx, Ly)
    T2 = solve_temperature(A2, b2)
    mat_diff = np.linalg.norm(A2 - A1)
    diff = T2 - T1
    rmse = np.sqrt(np.mean(diff ** 2))
    mxd = np.max(np.abs(diff))
    midline = points[:, 0] == Lx / 2.0
    line_diff = diff[midline]
    return {
        "T_uniform": T1,
        "T_nonuniform": T2,
        "diff": diff,
        "rmse": np.array([rmse], dtype=np.float64),
        "max_abs_diff": np.array([mxd], dtype=np.float64),
        "midline_diff": line_diff,
        "matrix_diff_norm": np.array([mat_diff], dtype=np.float64),
    }

def plot_fields(points: np.ndarray, nx: int, ny: int, Lx: float, Ly: float, T1: np.ndarray, T2: np.ndarray, diff: np.ndarray, out_dir: str, name: str = "default") -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    U1 = T1.reshape(ny, nx)
    U2 = T2.reshape(ny, nx)
    D = diff.reshape(ny, nx)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    im0 = axes[0].imshow(U1, origin="lower", extent=[0, Lx, 0, Ly], cmap="viridis")
    axes[0].set_title("Uniform k")
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(U2, origin="lower", extent=[0, Lx, 0, Ly], cmap="viridis")
    axes[1].set_title(name)
    plt.colorbar(im1, ax=axes[1])
    im2 = axes[2].imshow(D, origin="lower", extent=[0, Lx, 0, Ly], cmap="coolwarm")
    axes[2].set_title("Difference")
    plt.colorbar(im2, ax=axes[2])
    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    plt.tight_layout()
    comp_path = os.path.join(out_dir, f"heat2d_comparison_{name}.png")
    fig.savefig(comp_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    pts_grid = points.reshape(ny, nx, 2)
    x_cols = pts_grid[0, :, 0]
    i0 = int(np.argmin(np.abs(x_cols - (Lx / 2.0))))
    ys = pts_grid[:, i0, 1]
    t1_line = U1[:, i0]
    t2_line = U2[:, i0]
    fig2 = plt.figure(figsize=(6, 4))
    ax = fig2.add_subplot(111)
    ax.plot(ys, t1_line, label="Uniform k")
    ax.plot(ys, t2_line, label="Nonuniform k")
    ax.set_xlabel("y at x=0.5")
    ax.set_ylabel("Temperature")
    ax.legend()
    plt.tight_layout()
    line_path = os.path.join(out_dir, f"heat2d_midline_{name}.png")
    fig2.savefig(line_path, dpi=200, bbox_inches="tight")
    plt.close(fig2)
    return {"comparison": comp_path, "midline": line_path}

def plot_midline_overlay(points: np.ndarray, nx: int, ny: int, Lx: float, Ly: float, T_uniform: np.ndarray, T_list: list, names: list, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    U1 = T_uniform.reshape(ny, nx)
    pts_grid = points.reshape(ny, nx, 2)
    x_cols = pts_grid[0, :, 0]
    i0 = int(np.argmin(np.abs(x_cols - (Lx / 2.0))))
    ys = pts_grid[:, i0, 1]
    fig = plt.figure(figsize=(7, 4))
    ax = fig.add_subplot(111)
    ax.plot(ys, U1[:, i0], label="Uniform k")
    for T, nm in zip(T_list, names):
        U = T.reshape(ny, nx)
        ax.plot(ys, U[:, i0], label=nm)
    ax.set_xlabel("y at x=0.5")
    ax.set_ylabel("Temperature")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(out_dir, "heat2d_midline_all.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path

def k_variants() -> list:
    def grad_x(x: float, y: float) -> float:
        return 1.0 + 0.5 * x
    def gauss_spot(x: float, y: float) -> float:
        return 1.0 + 2.0 * np.exp(-((x - 0.7) ** 2 + (y - 0.3) ** 2) / (0.05 ** 2))
    def sinusoidal(x: float, y: float) -> float:
        return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
    def patch(x: float, y: float) -> float:
        return 3.0 if (0.3 <= x <= 0.6 and 0.2 <= y <= 0.5) else 1.0
    return [
        ("grad-x", grad_x),
        ("gauss-spot", gauss_spot),
        ("sinusoidal", sinusoidal),
        ("patch", patch),
    ]

def main():
    nx = 60
    ny = 60
    Lx = 1.0
    Ly = 1.0
    points, triangles = generate_mesh(nx, ny, Lx, Ly)
    def k_uniform(x: float, y: float) -> float:
        return 1.0
    bc = {"left": 1.0, "right": 0.0, "bottom": 0.0, "top": 0.0}
    A0, b0 = assemble_system(points, triangles, k_uniform)
    apply_dirichlet(points, A0, b0, bc, Lx, Ly)
    T_uniform = solve_temperature(A0, b0)
    img_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "images")
    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "results")
    os.makedirs(res_dir, exist_ok=True)
    T_list = []
    names = []
    metrics = []
    for name, k_fun in k_variants():
        A, b = assemble_system(points, triangles, k_fun)
        apply_dirichlet(points, A, b, bc, Lx, Ly)
        T = solve_temperature(A, b)
        diff = T - T_uniform
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mxd = float(np.max(np.abs(diff)))
        paths = plot_fields(points, nx, ny, Lx, Ly, T_uniform, T, diff, img_dir, name=name)
        print(f"Saved: {paths['comparison']}")
        print(f"Saved: {paths['midline']}")
        T_list.append(T)
        names.append(name)
        metrics.append((name, rmse, mxd))
    overlay_path = plot_midline_overlay(points, nx, ny, Lx, Ly, T_uniform, T_list, names, img_dir)
    print(f"Saved: {overlay_path}")
    csv_path = os.path.join(res_dir, "heat2d_metrics.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("name,rmse,max_abs_diff\n")
        for nm, r, m in metrics:
            f.write(f"{nm},{r},{m}\n")
    print(f"Saved: {csv_path}")
    np.savez(
        "e:\\LH\\work\\Thecode\\point\\src\\reconstruct\\pde_heat2d_results.npz",
        points=points,
        triangles=triangles,
        T_uniform=T_uniform,
        names=np.array(names, dtype=object),
        T_list=np.array(T_list, dtype=object),
    )

if __name__ == "__main__":
    main()
