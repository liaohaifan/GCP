"""
SolGP.py  —  稀疏变分高斯过程 (SVGP) 曲面拟合 + 不确定度热图
================================================================
纯 PyTorch 实现 whitened SVGP + Matérn(3/2) + ARD + 对角变分协方差。

输出:
  1. posterior mean 曲面（查找表 / 热图）
  2. latent σ_f 不确定度热图（反映"数据密度导致的认知不确定"）
  3. 3D 曲面 + 散点
  4. Parity 对比图
  5. 训练 loss 曲线

用法:  修改 __main__ 配置区后运行  python SolGP.py
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import math
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from SolFit import load_xy, calc_metrics


# ============================================================
#  核函数: Matérn 3/2 + ARD (两个长度尺度)
# ============================================================
class Matern32ARD(nn.Module):
    def __init__(self, init_ell: Tuple[float, float] = (0.5, 0.5),
                 init_outputscale: float = 1.0):
        super().__init__()
        self.raw_ell = nn.Parameter(torch.tensor(init_ell, dtype=torch.float32))
        self.raw_out = nn.Parameter(torch.tensor(float(init_outputscale), dtype=torch.float32))

    def ell(self) -> torch.Tensor:
        return 0.05 + 4.95 * torch.sigmoid(self.raw_ell)

    def outputscale(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_out) + 1e-6

    def K(self, X: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        ell = self.ell()
        Xs = X / ell
        Zs = Z / ell
        d2 = ((Xs[:, None, :] - Zs[None, :, :]) ** 2).sum(dim=-1)
        r = torch.sqrt(d2 + 1e-12)
        sqrt3_r = math.sqrt(3.0) * r
        k = (1.0 + sqrt3_r) * torch.exp(-sqrt3_r)
        return self.outputscale() * k

    def K_diag(self, X: torch.Tensor) -> torch.Tensor:
        return self.outputscale().expand(X.shape[0])


# ============================================================
#  Whitened SVGP (对角变分协方差)
# ============================================================
class SVGP2D(nn.Module):
    def __init__(self, Z: torch.Tensor, kernel: Matern32ARD,
                 init_noise: float = 0.15, noise_floor: float = 1e-4,
                 learn_inducing: bool = True):
        super().__init__()
        self.Z = nn.Parameter(Z, requires_grad=learn_inducing)
        self.kernel = kernel
        self.raw_noise = nn.Parameter(torch.tensor(float(init_noise), dtype=torch.float32))
        self.noise_floor = float(noise_floor)

        M = Z.shape[0]
        self.qm = nn.Parameter(torch.zeros(M))
        self.qlog_s = nn.Parameter(torch.zeros(M))

    def noise(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_noise) + self.noise_floor

    def elbo_minibatch(self, Xb: torch.Tensor, yb: torch.Tensor,
                       N_total: int, jitter: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = Xb.shape[0]
        Z = self.Z
        M = Z.shape[0]

        Kuu = self.kernel.K(Z, Z)
        Kuu = Kuu + jitter * torch.eye(M, device=Kuu.device, dtype=Kuu.dtype)
        L = torch.linalg.cholesky(Kuu)

        Kuf = self.kernel.K(Z, Xb)          # [M, B]
        A = torch.linalg.solve_triangular(L, Kuf, upper=False)  # [M, B]

        s2 = torch.exp(2.0 * self.qlog_s)
        mu_f = A.T @ self.qm               # [B]

        Kff = self.kernel.K_diag(Xb)       # [B]
        delta = s2 - 1.0                    # [M]
        var_f = Kff + (A.pow(2).T @ delta)  # [B]
        var_f = torch.clamp(var_f, min=1e-12)

        sigma2 = self.noise() ** 2
        sqerr = (yb - mu_f).pow(2) + var_f
        ell = -0.5 * (math.log(2.0 * math.pi) + torch.log(sigma2) + sqerr / sigma2)
        ell_sum = ell.sum() * (N_total / B)

        kl = 0.5 * torch.sum(s2 + self.qm.pow(2) - 1.0 - torch.log(s2 + 1e-12))

        elbo = ell_sum - kl
        return -elbo, mu_f.detach(), var_f.detach()

    @torch.no_grad()
    def predict_latent(self, Xnew: torch.Tensor, jitter: float = 1e-5,
                       chunk_size: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
        """分块预测，避免大网格爆内存。"""
        T = Xnew.shape[0]
        if T <= chunk_size:
            return self._predict_latent_single(Xnew, jitter)

        mu_all, var_all = [], []
        for i in range(0, T, chunk_size):
            mu, var = self._predict_latent_single(Xnew[i:i + chunk_size], jitter)
            mu_all.append(mu)
            var_all.append(var)
        return torch.cat(mu_all), torch.cat(var_all)

    def _predict_latent_single(self, Xnew: torch.Tensor, jitter: float) -> Tuple[torch.Tensor, torch.Tensor]:
        Z = self.Z
        M = Z.shape[0]
        Kuu = self.kernel.K(Z, Z)
        Kuu = Kuu + jitter * torch.eye(M, device=Kuu.device, dtype=Kuu.dtype)
        L = torch.linalg.cholesky(Kuu)

        Kuf = self.kernel.K(Z, Xnew)         # [M, T]
        A = torch.linalg.solve_triangular(L, Kuf, upper=False)  # [M, T]

        s2 = torch.exp(2.0 * self.qlog_s)
        mu_f = A.T @ self.qm               # [T]

        Kff = self.kernel.K_diag(Xnew)     # [T]
        delta = s2 - 1.0                    # [M]
        var_f = Kff + (A.pow(2).T @ delta)  # [T]
        var_f = torch.clamp(var_f, min=1e-12)
        return mu_f, var_f


# ============================================================
#  诱导点网格生成
# ============================================================
def make_inducing_grid(X_std: np.ndarray, m1: int = 25, m2: int = 25,
                       pad_frac: float = 0.05) -> torch.Tensor:
    lo = X_std.min(axis=0)
    hi = X_std.max(axis=0)
    span = hi - lo
    lo = lo - pad_frac * span
    hi = hi + pad_frac * span
    g1 = np.linspace(lo[0], hi[0], m1)
    g2 = np.linspace(lo[1], hi[1], m2)
    G1, G2 = np.meshgrid(g1, g2)
    Z = np.column_stack([G1.ravel(), G2.ravel()])
    return torch.tensor(Z, dtype=torch.float32)


# ============================================================
#  训练
# ============================================================
def train_svgp(model: SVGP2D, X_train: torch.Tensor, y_train: torch.Tensor,
               *, epochs: int = 2000, batch_size: int = 4096,
               lr: float = 1e-2, jitter: float = 1e-5,
               clip_norm: float = 5.0, print_every: int = 100) -> list:
    device = next(model.parameters()).device
    N = X_train.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []

    for step in range(epochs):
        idx = torch.randint(0, N, (batch_size,), device=device)
        Xb = X_train[idx]
        yb = y_train[idx]

        opt.zero_grad(set_to_none=True)
        loss, _, _ = model.elbo_minibatch(Xb, yb, N_total=N, jitter=jitter)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        opt.step()

        losses.append(loss.item())
        if (step + 1) % print_every == 0:
            ell_vals = model.kernel.ell().data.cpu().numpy()
            print(f"  step {step+1:5d}/{epochs}  loss={loss.item():.3f}  "
                  f"ell=[{ell_vals[0]:.3f},{ell_vals[1]:.3f}]  "
                  f"out={model.kernel.outputscale().item():.4f}  "
                  f"noise={model.noise().item():.4f}")
    return losses


# ============================================================
#  绘图函数
# ============================================================
def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def plot_surface_scatter_3d(X1g: np.ndarray, X2g: np.ndarray, Yg: np.ndarray,
                            X: np.ndarray, y: np.ndarray, save_path: str,
                            elev: float = 25, azim: float = -55) -> None:
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X1g, X2g, Yg, alpha=0.45, edgecolor="none", cmap="viridis")
    ax.scatter(X[:, 0], X[:, 1], y, c="crimson", s=12, alpha=0.55,
               edgecolors="k", linewidths=0.3, depthshade=True)
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    ax.set_title("GP Surface + Scatter")
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.1, label="y")
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show(); plt.close(fig)


def plot_parity(y: np.ndarray, yhat: np.ndarray, save_path: str,
                error_bands: Tuple[float, ...] = (0.10, 0.20)) -> None:
    lo = float(min(y.min(), yhat.min()))
    hi = float(max(y.max(), yhat.max()))
    pad = (hi - lo) * 0.05 if hi > lo else 0.1
    lo -= pad; hi += pad

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.2, label="y = x")
    for pct in sorted(error_bands):
        ax.plot([lo, hi], [lo * (1 - pct), hi * (1 - pct)], "--", lw=0.9, label=f"±{pct*100:.0f}%")
        ax.plot([lo, hi], [lo * (1 + pct), hi * (1 + pct)], "--", lw=0.9)
    ax.scatter(y, yhat, s=14, alpha=0.6, edgecolors="k", linewidths=0.3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual y"); ax.set_ylabel("Predicted y")
    ax.set_title("Predicted vs Actual (Parity)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=10)
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show(); plt.close(fig)


def plot_heatmap(X1g: np.ndarray, X2g: np.ndarray, Z: np.ndarray,
                 save_path: str, *, title: str = "GP Prediction",
                 cbar_label: str = "y", cmap: str = "viridis",
                 contour_levels: int = 10, log_scale: bool = False) -> None:
    from matplotlib.colors import LogNorm
    fig, ax = plt.subplots(figsize=(9, 7))
    norm = LogNorm(vmin=np.nanmin(Z[Z > 0]), vmax=np.nanmax(Z)) if log_scale else None
    im = ax.pcolormesh(X1g, X2g, Z, shading="auto", cmap=cmap, norm=norm)
    cs = ax.contour(X1g, X2g, Z, levels=contour_levels, colors="k", linewidths=0.6, alpha=0.7)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.3g")
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.9)
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show(); plt.close(fig)


def plot_training_loss(losses: list, save_path: str, smooth_window: int = 50) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(losses, alpha=0.25, color="steelblue", lw=0.5)
    if len(losses) >= smooth_window:
        kernel = np.ones(smooth_window) / smooth_window
        smoothed = np.convolve(losses, kernel, mode="valid")
        ax.plot(np.arange(smooth_window - 1, len(losses)), smoothed,
                color="darkblue", lw=1.5, label=f"smooth ({smooth_window})")
        ax.legend()
    ax.set_xlabel("Step"); ax.set_ylabel("-ELBO (loss)")
    ax.set_title("Training Loss")
    ax.grid(True, linestyle=":", alpha=0.4)
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show(); plt.close(fig)


# ============================================================
#  指标报告
# ============================================================
def print_gp_report(y: np.ndarray, yhat: np.ndarray, label: str = "GP") -> dict:
    m = calc_metrics(y, yhat)
    print(f"\n{'=' * 55}")
    print(f"  {label} 评估")
    print(f"{'=' * 55}")
    print(f"  数据点数: {len(y)}")
    print(f"  R²   = {m['R2']:.6f}")
    print(f"  RMSE = {m['RMSE']:.6g}")
    print(f"  MAPE = {m['MAPE']:.4f} %")
    print(f"  MRE  = {m['MRE']:.4f} %")
    rel = np.abs((y - yhat) / np.maximum(np.abs(y), 1e-12))
    for pct in (0.10, 0.20, 0.30):
        print(f"  |RE| < {pct*100:.0f}%: {np.mean(rel < pct)*100:.2f} %")
    print(f"{'=' * 55}\n")
    return m


# ============================================================
#  __main__
# ============================================================
if __name__ == "__main__":

    # ----------------------------------------------------------
    #  ▶ 1. 数据配置（与 SolFit / SolLUT 一致）
    # ----------------------------------------------------------
    CSV_PATH  = "results/results_int_260109_nc02_g030020_num18_data.csv"
    X_COLS    = [18, 19]
    Y_COL     = 20
    SKIPROWS  = 1
    ENCODING  = "utf-8"

    # y > 0 时建议 log 变换，使高斯似然更合理
    USE_LOG_Y = True
    # 原始 y 是否已经过某种变换（SolFit 中使用 np.exp）
    Y_TRANSFORM = np.exp

    # ----------------------------------------------------------
    #  ▶ 2. SVGP 超参
    # ----------------------------------------------------------
    INDUCING_GRID  = (30, 30)   # 诱导点网格 -> M=625；可升至 (30,30)
    LEARN_INDUCING = True       # 允许诱导点位置随训练优化，消除网格印记
    INIT_ELL       = (1., 1.)
    INIT_OUTSCALE  = 1.0
    INIT_NOISE     = 0.15       # log 空间约对应 15% 相对噪声
    NOISE_FLOOR    = 1e-4
    JITTER         = 1e-5

    # ----------------------------------------------------------
    #  ▶ 3. 训练配置
    # ----------------------------------------------------------
    EPOCHS      = 3000
    BATCH_SIZE  = 4096
    LR          = 0.01
    CLIP_NORM   = 5.0
    VAL_FRAC    = 0.15          # 验证集比例
    SEED        = 42
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------------------------------------------------------
    #  ▶ 4. 预测网格 & 绘图
    # ----------------------------------------------------------
    GRID_N        = 30         # 热图每轴分辨率
    SAVE_DIR      = "results_pic"
    PATH_LOSS     = os.path.join(SAVE_DIR, "SolGP_loss.png")
    PATH_SURF     = os.path.join(SAVE_DIR, "SolGP_surface_3d.png")
    PATH_PARITY   = os.path.join(SAVE_DIR, "SolGP_parity.png")
    PATH_HEAT_MU  = os.path.join(SAVE_DIR, "SolGP_mean_heatmap.png")
    PATH_HEAT_STD = os.path.join(SAVE_DIR, "SolGP_uncertainty_heatmap.png")

    # ==========================================================
    #  执行流程
    # ==========================================================
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ---- 1) 加载 & 原始变换 ----
    X_raw, y_raw = load_xy(CSV_PATH, X_COLS, Y_COL, skiprows=SKIPROWS, encoding=ENCODING)
    if Y_TRANSFORM is not None:
        y_orig = Y_TRANSFORM(y_raw)
    else:
        y_orig = y_raw.copy()

    print(f"[info] X shape={X_raw.shape}, y range=[{y_orig.min():.4g}, {y_orig.max():.4g}]")

    # ---- 2) log(y) 变换 ----
    if USE_LOG_Y:
        assert np.all(y_orig > 0), "USE_LOG_Y=True 但 y 中存在 <= 0 的值！"
        y_work = np.log(y_orig)
    else:
        y_work = y_orig.copy()

    # ---- 3) 标准化 ----
    x_mean, x_std = X_raw.mean(axis=0), X_raw.std(axis=0)
    X_std = (X_raw - x_mean) / x_std

    y_mean_work, y_std_work = y_work.mean(), y_work.std()
    y_norm = (y_work - y_mean_work) / y_std_work

    print(f"[info] x_mean={x_mean}, x_std={x_std}")
    print(f"[info] y_work mean={y_mean_work:.4g}, std={y_std_work:.4g}")

    # ---- 4) train / val 切分 ----
    N = len(y_norm)
    perm = np.random.permutation(N)
    n_val = int(N * VAL_FRAC)
    idx_val, idx_train = perm[:n_val], perm[n_val:]

    X_train_np, y_train_np = X_std[idx_train], y_norm[idx_train]
    X_val_np, y_val_np = X_std[idx_val], y_norm[idx_val]
    print(f"[info] train={len(idx_train)}, val={len(idx_val)}")

    X_train_t = torch.tensor(X_train_np, dtype=torch.float32, device=DEVICE)
    y_train_t = torch.tensor(y_train_np, dtype=torch.float32, device=DEVICE)
    X_val_t = torch.tensor(X_val_np, dtype=torch.float32, device=DEVICE)

    # ---- 5) 构建模型 ----
    Z = make_inducing_grid(X_train_np, m1=INDUCING_GRID[0], m2=INDUCING_GRID[1]).to(DEVICE)
    kernel = Matern32ARD(init_ell=INIT_ELL, init_outputscale=INIT_OUTSCALE)
    model = SVGP2D(Z, kernel, init_noise=INIT_NOISE, noise_floor=NOISE_FLOOR,
                   learn_inducing=LEARN_INDUCING).to(DEVICE)
    print(f"[model] inducing points M={Z.shape[0]}, learn_Z={LEARN_INDUCING}, device={DEVICE}")

    # ---- 6) 训练 ----
    print("\n===== 开始训练 =====")
    losses = train_svgp(
        model, X_train_t, y_train_t,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        jitter=JITTER, clip_norm=CLIP_NORM, print_every=100,
    )
    print("===== 训练完成 =====\n")

    # 保存模型 + 标准化参数（供 SolGPEval 加载）
    MODEL_DIR = "model_GP"
    os.makedirs(MODEL_DIR, exist_ok=True)
    CKPT_PATH = os.path.join(MODEL_DIR, "SolGP_checkpoint.pt")
    torch.save({
        "model_state": model.state_dict(),
        "x_mean": x_mean, "x_std": x_std,
        "y_mean_work": y_mean_work, "y_std_work": y_std_work,
        "USE_LOG_Y": USE_LOG_Y,
    }, CKPT_PATH)
    print(f"[save] checkpoint -> {CKPT_PATH}")

    plot_training_loss(losses, PATH_LOSS)

    # ---- 7) 训练集 & 验证集评估（在原始 y 空间） ----
    def to_original_y(mu_std: np.ndarray) -> np.ndarray:
        """从标准化空间反变换回原始 y。"""
        y_log = mu_std * y_std_work + y_mean_work
        if USE_LOG_Y:
            return np.exp(y_log)
        return y_log

    # 训练集
    mu_train_t, _ = model.predict_latent(X_train_t, jitter=JITTER)
    yhat_train = to_original_y(mu_train_t.cpu().numpy())
    y_train_orig = y_orig[idx_train]
    print_gp_report(y_train_orig, yhat_train, label="GP (train)")

    # 验证集
    mu_val_t, var_val_t = model.predict_latent(X_val_t, jitter=JITTER)
    yhat_val = to_original_y(mu_val_t.cpu().numpy())
    y_val_orig = y_orig[idx_val]
    print_gp_report(y_val_orig, yhat_val, label="GP (val)")

    # 验证集覆盖率校准
    std_val_norm = torch.sqrt(var_val_t).cpu().numpy()
    residual_norm = y_val_np - mu_val_t.cpu().numpy()
    z_scores = residual_norm / (std_val_norm + 1e-12)
    for ci in (0.68, 0.90, 0.95):
        z_ci = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96}[ci]
        coverage = np.mean(np.abs(z_scores) <= z_ci) * 100
        print(f"  Latent CI {ci*100:.0f}%: 实际覆盖率 = {coverage:.1f}%")

    # ---- 8) 预测网格（原始坐标空间） ----
    x1_lin = np.linspace(X_raw[:, 0].min(), X_raw[:, 0].max(), GRID_N)
    x2_lin = np.linspace(X_raw[:, 1].min(), X_raw[:, 1].max(), GRID_N)
    X1g, X2g = np.meshgrid(x1_lin, x2_lin)
    Xg_raw = np.column_stack([X1g.ravel(), X2g.ravel()])
    Xg_std = (Xg_raw - x_mean) / x_std

    Xg_t = torch.tensor(Xg_std, dtype=torch.float32, device=DEVICE)
    mu_grid_t, var_grid_t = model.predict_latent(Xg_t, jitter=JITTER)
    mu_grid_norm = mu_grid_t.cpu().numpy()
    std_grid_norm = np.sqrt(var_grid_t.cpu().numpy())

    # 反变换到原始空间
    mu_log = mu_grid_norm * y_std_work + y_mean_work
    std_log = std_grid_norm * y_std_work

    if USE_LOG_Y:
        Y_pred = np.exp(mu_log).reshape(X1g.shape)
        sigma_log_grid = std_log.reshape(X1g.shape)
        rel_std_pct = (np.sqrt(np.exp(sigma_log_grid ** 2) - 1) * 100)
    else:
        Y_pred = mu_log.reshape(X1g.shape)
        sigma_log_grid = std_log.reshape(X1g.shape)
        rel_std_pct = sigma_log_grid / (np.abs(Y_pred) + 1e-12) * 100

    # ---- 9) 绘图 ----
    # 9a) 3D 曲面
    plot_surface_scatter_3d(X1g, X2g, Y_pred, X_raw, y_orig, PATH_SURF)

    # 9b) Parity (全部数据)
    mu_all_t, _ = model.predict_latent(
        torch.tensor(X_std, dtype=torch.float32, device=DEVICE), jitter=JITTER)
    yhat_all = to_original_y(mu_all_t.cpu().numpy())
    plot_parity(y_orig, yhat_all, PATH_PARITY, error_bands=(0.10, 0.20))

    # 9c) 预测均值热图
    plot_heatmap(X1g, X2g, Y_pred, PATH_HEAT_MU,
                 title="GP Posterior Mean", cbar_label="y")

    # 9d) 不确定度热图 (相对标准差 %)
    plot_heatmap(X1g, X2g, rel_std_pct, PATH_HEAT_STD,
                 title="Epistemic Uncertainty (relative std %)",
                 cbar_label="σ_rel %", cmap="inferno")

    print("Done.")
