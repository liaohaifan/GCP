"""
SolLUT.py  —  基于 KNN + 高斯核回归 (GKR) 的热图 & 精度评估
================================================================
从 CSV 加载 (x1, x2, y)，在 x1-x2 平面上用 KNN + 高斯核加权
构建连续的预测曲面，绘制热图并计算 MAPE。

权重:  w = exp(-0.5 * (d / h)^2)
带宽 h 自动选取: h = median{ 训练集每个点到第 k_bw 近邻的距离 }

支持 scipy (CPU) 与 torch (GPU) 双后端，自动选择。

用法: 直接修改 __main__ 配置区后运行  python SolLUT.py
"""

from __future__ import annotations
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from SolFit import load_xy


# ============================================================
# 带宽自动估计
# ============================================================
def estimate_bandwidth(
    X_train: np.ndarray,
    k_bw: int = 50,
) -> float:
    """
    估计高斯核带宽: h = median{ 每个训练点到第 k_bw 近邻的距离 }。
    在标准化空间中计算。
    """
    from scipy.spatial import cKDTree

    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)
    X_std = (X_train - mu) / sigma

    k_actual = min(k_bw, len(X_train) - 1)
    tree = cKDTree(X_std)
    dist, _ = tree.query(X_std, k=k_actual + 1)  # +1 因为包含自身
    d_kth = dist[:, -1]                            # 第 k 近邻距离
    h_std = float(np.median(d_kth))

    h_orig = h_std * np.mean(sigma)
    print(f"[GKR] 自动带宽: h_std={h_std:.4g} (标准化空间), "
          f"h≈{h_orig:.4g} (原始空间近似)")
    return h_std, mu, sigma


# ============================================================
# 底层: scipy (CPU) KNN + 高斯核
# ============================================================
def _gkr_predict_scipy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k_bw: int = 50,
    h: float = 1.0,
    mu: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> np.ndarray:
    from scipy.spatial import cKDTree

    if mu is not None and sigma is not None:
        X_tr_std = (X_train - mu) / sigma
        X_q_std = (X_query - mu) / sigma
    else:
        X_tr_std = X_train
        X_q_std = X_query

    k_actual = min(k_bw, len(y_train))
    tree = cKDTree(X_tr_std)
    dist, idx = tree.query(X_q_std, k=k_actual)

    if k_actual == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    w = np.exp(-0.5 * (dist / h) ** 2)
    y_k = y_train[idx]
    return np.sum(w * y_k, axis=1) / np.sum(w, axis=1)


# ============================================================
# 底层: torch (GPU) KNN + 高斯核
# ============================================================
def _gkr_predict_torch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k_bw: int = 50,
    h: float = 1.0,
    mu: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    chunk: int = 4096,
    device: str = "cuda",
) -> np.ndarray:
    import torch

    if mu is not None and sigma is not None:
        X_tr_std = (X_train - mu) / sigma
        X_q_std = (X_query - mu) / sigma
    else:
        X_tr_std = X_train
        X_q_std = X_query

    X_t = torch.as_tensor(X_tr_std, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    k_actual = min(k_bw, X_t.shape[0])
    Q = X_q_std.shape[0]
    out = torch.empty(Q, device=device, dtype=torch.float32)
    h_t = torch.tensor(h, dtype=torch.float32, device=device)

    for i in range(0, Q, chunk):
        Qb = torch.as_tensor(
            X_q_std[i : i + chunk].copy(), dtype=torch.float32, device=device
        )
        d = torch.cdist(Qb, X_t)
        dk, idx = torch.topk(d, k=k_actual, dim=1, largest=False)
        yk = y_t[idx]
        w = torch.exp(-0.5 * (dk / h_t) ** 2)
        out[i : i + chunk] = (w * yk).sum(dim=1) / w.sum(dim=1)

    return out.cpu().numpy()


# ============================================================
# 统一入口: KNN + 高斯核回归预测
# ============================================================
def predict_gkr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    *,
    h: float | None = None,
    k_bw: int = 50,
    backend: str = "auto",
    device: str = "cuda",
    chunk: int = 4096,
) -> np.ndarray:
    """
    KNN + 高斯核回归预测。

    Parameters
    ----------
    X_train : (N, 2)  训练点坐标
    y_train : (N,)    训练点因变量
    X_query : (Q, 2)  查询点坐标
    h       : 高斯核带宽; None 则自动估计
    k_bw    : 近邻数, 同时用于带宽估计与预测截断
    backend : "scipy" | "torch" | "auto"
    device  : torch 设备 ("cuda" / "cpu")
    chunk   : torch 分块大小

    Returns
    -------
    y_pred : (Q,)
    """
    if backend == "auto":
        try:
            import torch
            backend = "torch" if torch.cuda.is_available() else "scipy"
        except ImportError:
            backend = "scipy"

    if h is None:
        h_val, mu, sigma = estimate_bandwidth(X_train, k_bw=k_bw)
    else:
        h_val, mu, sigma = h, None, None

    print(f"[GKR] backend={backend}, k_bw={k_bw}, h={h_val:.4g}")

    if backend == "torch":
        return _gkr_predict_torch(
            X_train, y_train, X_query,
            k_bw=k_bw, h=h_val, mu=mu, sigma=sigma,
            chunk=chunk, device=device,
        )
    return _gkr_predict_scipy(
        X_train, y_train, X_query,
        k_bw=k_bw, h=h_val, mu=mu, sigma=sigma,
    )


# ============================================================
# 构建高斯核回归插值网格 (用于热图可视化)
# ============================================================
def build_gkr_grid(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: Tuple[int, int] = (50, 50),
    x1_range: Optional[Tuple[float, float]] = None,
    x2_range: Optional[Tuple[float, float]] = None,
    h: float | None = None,
    k_bw: int = 50,
    backend: str = "auto",
    device: str = "cuda",
    chunk: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    在 x1-x2 平面上构建均匀网格，用 KNN+高斯核在每个格心处插值。

    Returns
    -------
    x1_edges : (n1+1,)  网格边界 (供 pcolormesh)
    x2_edges : (n2+1,)  网格边界
    Yhat     : (n2, n1) 每个格心的高斯核回归插值值
    """
    n1, n2 = n_bins
    x1_lo = x1_range[0] if x1_range else X[:, 0].min()
    x1_hi = x1_range[1] if x1_range else X[:, 0].max()
    x2_lo = x2_range[0] if x2_range else X[:, 1].min()
    x2_hi = x2_range[1] if x2_range else X[:, 1].max()

    x1_edges = np.linspace(x1_lo, x1_hi, n1 + 1)
    x2_edges = np.linspace(x2_lo, x2_hi, n2 + 1)
    x1_cen = 0.5 * (x1_edges[:-1] + x1_edges[1:])
    x2_cen = 0.5 * (x2_edges[:-1] + x2_edges[1:])
    X1c, X2c = np.meshgrid(x1_cen, x2_cen)
    G = np.column_stack([X1c.ravel(), X2c.ravel()])

    Yhat_flat = predict_gkr(
        X, y, G,
        h=h, k_bw=k_bw,
        backend=backend, device=device, chunk=chunk,
    )
    Yhat = Yhat_flat.reshape(n2, n1)

    print(f"[GKR-Grid] 网格 {n1}×{n2}, 总查询点 {n1 * n2}")
    return x1_edges, x2_edges, Yhat


# ============================================================
# 由热图格子查值进行预测 (LUT lookup)
# ============================================================
def predict_from_grid_lookup(
    X_query: np.ndarray,
    x1_edges: np.ndarray,
    x2_edges: np.ndarray,
    Yhat: np.ndarray,
) -> np.ndarray:
    """
    按查询点所在网格格子，直接查表返回该格子的热图值。
    """
    n1 = len(x1_edges) - 1
    n2 = len(x2_edges) - 1
    i1 = np.clip(np.digitize(X_query[:, 0], x1_edges) - 1, 0, n1 - 1)
    i2 = np.clip(np.digitize(X_query[:, 1], x2_edges) - 1, 0, n2 - 1)
    return Yhat[i2, i1]


# ============================================================
# 评估
# ============================================================
def evaluate_gkr(y: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算并打印高斯核回归的拟合优度指标。"""
    mask = np.isfinite(y_pred) & (np.abs(y) > 1e-12)
    ym, ypm = y[mask], y_pred[mask]

    r2 = 1 - np.sum((ym - ypm) ** 2) / np.sum((ym - np.mean(ym)) ** 2)
    rmse = np.sqrt(np.mean((ym - ypm) ** 2))
    rel_err = np.abs((ym - ypm) / ym)
    mape = np.mean(rel_err) * 100
    mre = np.mean((ym - ypm) / ym) * 100

    print("\n" + "=" * 50)
    print("KNN + 高斯核回归 (GKR) 评估")
    print("=" * 50)
    print(f"  有效点数: {len(ym)} / {len(y)}")
    print(f"  R²   = {r2:.6f}")
    print(f"  RMSE = {rmse:.6g}")
    print(f"  MAPE = {mape:.4f} %")
    print(f"  MRE  = {mre:.4f} %")
    for pct in (0.10, 0.20, 0.30):
        ratio = np.mean(rel_err < pct) * 100
        print(f"  |RE| < {pct * 100:.0f}%: {ratio:.2f} %")
    print("=" * 50 + "\n")

    return {"r2": r2, "rmse": rmse, "mape": mape, "mre": mre}


# ============================================================
# 绘制 Parity 图 (预测 vs 实际)
# ============================================================
def plot_gkr_parity(
    y: np.ndarray,
    y_pred: np.ndarray,
    *,
    error_bands: Tuple[float, ...] = (0.10, 0.20),
    save_path: str = "results_pic/SolLUT_parity.png",
    dpi: int = 220,
) -> str:
    mask = np.isfinite(y_pred) & np.isfinite(y)
    ym, ypm = y[mask], y_pred[mask]

    lo = float(min(ym.min(), ypm.min()))
    hi = float(max(ym.max(), ypm.max()))
    pad = (hi - lo) * 0.05 if hi > lo else 0.1
    lo -= pad; hi += pad

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.2, label="y = x")
    for pct in sorted(error_bands):
        ax.plot([lo, hi], [lo * (1 - pct), hi * (1 - pct)],
                "--", lw=0.9, label=f"±{pct * 100:.0f}%")
        ax.plot([lo, hi], [lo * (1 + pct), hi * (1 + pct)], "--", lw=0.9)
    ax.scatter(ym, ypm, s=14, alpha=0.6, edgecolors="k", linewidths=0.3)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual y", fontsize=12)
    ax.set_ylabel("Predicted y", fontsize=12)
    ax.set_title("GKR: Predicted vs Actual", fontsize=14)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=10)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[plot] Parity 图已保存至: {save_path}")
    plt.show(); plt.close(fig)
    return save_path


# ============================================================
# 绘制误差分布直方图
# ============================================================
def plot_gkr_error_hist(
    y: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bins_hist: int = 50,
    save_path: str = "results_pic/SolLUT_error_hist.png",
    dpi: int = 220,
) -> str:
    mask = np.isfinite(y_pred) & (np.abs(y) > 1e-12)
    ym, ypm = y[mask], y_pred[mask]
    rel_err = (ypm - ym) / ym * 100  # 相对误差 (%)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图: 相对误差直方图
    ax = axes[0]
    ax.hist(rel_err, bins=n_bins_hist, edgecolor="k", linewidth=0.5, alpha=0.75,
            color="steelblue")
    ax.axvline(0, color="k", lw=1.2, ls="-")
    ax.axvline(np.mean(rel_err), color="red", lw=1.2, ls="--",
               label=f"MRE = {np.mean(rel_err):.2f}%")
    ax.set_xlabel("Relative Error (%)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Relative Error Distribution", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)

    # 右图: 绝对相对误差 CDF
    ax = axes[1]
    abs_re = np.abs(rel_err)
    sorted_re = np.sort(abs_re)
    cdf = np.arange(1, len(sorted_re) + 1) / len(sorted_re) * 100
    ax.plot(sorted_re, cdf, color="steelblue", lw=1.8)
    for thr in (10, 20, 30):
        ratio = np.mean(abs_re < thr) * 100
        ax.axvline(thr, color="gray", lw=0.8, ls=":")
        ax.annotate(f"{ratio:.1f}%", xy=(thr, ratio),
                    xytext=(thr + 1, ratio - 5), fontsize=9, color="red")
    ax.set_xlabel("|Relative Error| (%)", fontsize=12)
    ax.set_ylabel("Cumulative %", fontsize=12)
    ax.set_title("Absolute Relative Error CDF", fontsize=14)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[plot] 误差分布图已保存至: {save_path}")
    plt.show(); plt.close(fig)
    return save_path


# ============================================================
# 绘制 3D 曲面 + 散点图
# ============================================================
def plot_gkr_surface_scatter(
    x1_edges: np.ndarray,
    x2_edges: np.ndarray,
    Yhat: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    x1_label: str = "x1",
    x2_label: str = "x2",
    y_label: str = "y",
    title: str = "GKR Surface + Scatter",
    save_path: str = "results_pic/SolLUT_surface3d.png",
    cmap: str = "viridis",
    dpi: int = 220,
    elev: float = 25,
    azim: float = -55,
) -> str:
    x1_cen = 0.5 * (x1_edges[:-1] + x1_edges[1:])
    x2_cen = 0.5 * (x2_edges[:-1] + x2_edges[1:])
    X1c, X2c = np.meshgrid(x1_cen, x2_cen)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        X1c, X2c, Yhat, alpha=0.45, edgecolor="none", cmap=cmap,
    )
    ax.scatter(
        X[:, 0], X[:, 1], y,
        c="crimson", s=12, alpha=0.55,
        edgecolors="k", linewidths=0.3, depthshade=True,
    )
    ax.set_xlabel(x1_label)
    ax.set_ylabel(x2_label)
    ax.set_zlabel(y_label)
    ax.set_title(title, fontsize=14)
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.1, label=y_label)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[plot] 3D 曲面+散点图已保存至: {save_path}")
    plt.show(); plt.close(fig)
    return save_path


# ============================================================
# 绘制热图
# ============================================================
def plot_gkr_heatmap(
    x1_edges: np.ndarray,
    x2_edges: np.ndarray,
    Yhat: np.ndarray,
    *,
    x1_label: str = "x1",
    x2_label: str = "x2",
    y_label: str = "y (GKR)",
    title: str = "Gaussian Kernel Regression Heatmap",
    save_path: str = "results_pic/SolLUT_heatmap.png",
    cmap: str = "viridis",
    dpi: int = 200,
    contour_levels: int = 10,
    log_scale: bool = False,
) -> str:
    from matplotlib.colors import LogNorm

    x1_cen = 0.5 * (x1_edges[:-1] + x1_edges[1:])
    x2_cen = 0.5 * (x2_edges[:-1] + x2_edges[1:])
    X1c, X2c = np.meshgrid(x1_cen, x2_cen)

    fig, ax = plt.subplots(figsize=(9, 7))
    norm = None
    if log_scale:
        pos = Yhat[np.isfinite(Yhat) & (Yhat > 0)]
        if pos.size > 0:
            norm = LogNorm(vmin=np.nanmin(pos), vmax=np.nanmax(pos))
        else:
            print("[plot] 警告: log_scale=True 但数据无正值，自动回退线性色标。")
    im = ax.pcolormesh(x1_edges, x2_edges, Yhat, cmap=cmap, shading="flat", norm=norm)

    if not np.all(np.isnan(Yhat)):
        cs = ax.contour(
            X1c, X2c, Yhat,
            levels=contour_levels, colors="k", linewidths=0.6, alpha=0.7,
        )
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.3g")

    ax.set_xlabel(x1_label, fontsize=12)
    ax.set_ylabel(x2_label, fontsize=12)
    ax.set_title(title, fontsize=14)
    fig.colorbar(im, ax=ax, label=y_label, shrink=0.85)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    print(f"[plot] GKR 热图已保存至: {save_path}")
    plt.show()
    plt.close(fig)
    return save_path


# ============================================================
#  __main__
# ============================================================
if __name__ == "__main__":

    # ----------------------------------------------------------
    #  ▶ 1. 数据配置
    # ----------------------------------------------------------
    CSV_PATH = "results/results_int_260109_nc02_g030020_num18_data.csv"
    X_COLS   = [18, 19]
    Y_COL    = 20
    SKIPROWS = 1

    # ----------------------------------------------------------
    #  ▶ 1.5 数据预变换
    # ----------------------------------------------------------
    X_TRANSFORMS = [None, None]
    Y_TRANSFORM  = lambda v: np.exp(v)

    # ----------------------------------------------------------
    #  ▶ 2. 高斯核回归配置
    # ----------------------------------------------------------
    N_BINS   = (25, 25)           # (x1方向格数, x2方向格数)
    X1_RANGE = None               # None 取数据极值, 或 (lo, hi)
    X2_RANGE = None
    H        = 10.              # 高斯核带宽; None = 自动估计
    K_BW     = 1000               # 近邻数: 带宽估计 & 预测截断 (h = median of k_bw-th NN dist)
    BACKEND  = "auto"             # "auto" | "scipy" | "torch"
    DEVICE   = "cuda"             # torch 设备

    # ----------------------------------------------------------
    #  ▶ 3. 绘图配置
    # ----------------------------------------------------------
    X1_LABEL = "x1"
    X2_LABEL = "x2"
    Y_LABEL  = "y"
    LOG_SCALE_Y = False            # True: 对数色标绘制热图 (要求 y>0)
    SAVE_DIR = "results_pic"

    # ==========================================================
    # 执行流程
    # ==========================================================

    # 1) 加载数据
    X, y = load_xy(CSV_PATH, X_COLS, Y_COL, skiprows=SKIPROWS)

    # 1.5) 预变换
    for j, fn in enumerate(X_TRANSFORMS):
        if fn:
            X[:, j] = fn(X[:, j])
    if Y_TRANSFORM:
        y = Y_TRANSFORM(y)

    # 2) 构建 GKR 插值网格
    x1_edges, x2_edges, Yhat = build_gkr_grid(
        X, y,
        n_bins=N_BINS, x1_range=X1_RANGE, x2_range=X2_RANGE,
        h=H, k_bw=K_BW, backend=BACKEND, device=DEVICE,
    )

    # 3) 按热图格子查值进行评估
    y_pred_grid = predict_from_grid_lookup(X, x1_edges, x2_edges, Yhat)
    print("[Eval] 使用热图格子查值 (grid lookup) 进行误差评估。")
    evaluate_gkr(y, y_pred_grid)

    # 3.5) 绘制误差图 (基于热图格子查值)
    plot_gkr_parity(
        y, y_pred_grid,
        save_path=os.path.join(SAVE_DIR, "SolLUT_parity.png"),
    )
    plot_gkr_error_hist(
        y, y_pred_grid,
        save_path=os.path.join(SAVE_DIR, "SolLUT_error_hist.png"),
    )

    # 4) 绘制热图
    plot_gkr_heatmap(
        x1_edges, x2_edges, Yhat,
        x1_label=X1_LABEL, x2_label=X2_LABEL, y_label=Y_LABEL,
        title="Gaussian Kernel Regression Heatmap",
        save_path=os.path.join(SAVE_DIR, "SolLUT_heatmap.png"),
        log_scale=LOG_SCALE_Y,
    )

    # 5) 绘制 3D 曲面 + 散点图
    plot_gkr_surface_scatter(
        x1_edges, x2_edges, Yhat, X, y,
        x1_label=X1_LABEL, x2_label=X2_LABEL, y_label=Y_LABEL,
        title="GKR Surface + Scatter",
        save_path=os.path.join(SAVE_DIR, "SolLUT_surface3d.png"),
    )

    print("完成！")
