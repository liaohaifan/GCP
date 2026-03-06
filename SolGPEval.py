"""
SolGPEval.py  —  加载已训练的 SVGP 模型，评估 & 绘图
"""
from __future__ import annotations
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

from SolFit import load_xy
from SolGP import (
    Matern32ARD, SVGP2D,
    plot_surface_scatter_3d, plot_parity, plot_heatmap, print_gp_report,
)

if __name__ == "__main__":

    # ---- 配置 ----
    CSV_PATH    = "results/results_int_260109_nc02_g030020_num18_data.csv"
    X_COLS, Y_COL, SKIPROWS = [18, 19], 20, 1
    Y_TRANSFORM = np.exp
    CKPT_PATH   = "model_GP/SolGP_checkpoint.pt"
    GRID_N      = 30
    LOG_SCALE   = True         # 热图色标是否使用对数刻度
    JITTER      = 1e-5
    SAVE_DIR    = "results_pic"
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 1) 加载 checkpoint ----
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    x_mean      = ckpt["x_mean"]
    x_std       = ckpt["x_std"]
    y_mean_work = ckpt["y_mean_work"]
    y_std_work  = ckpt["y_std_work"]
    USE_LOG_Y   = ckpt["USE_LOG_Y"]

    # ---- 2) 重建模型并加载权重 ----
    state = ckpt["model_state"]
    Z_saved = state["Z"]
    kernel = Matern32ARD()
    model = SVGP2D(Z_saved, kernel, learn_inducing=True).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"[load] M={Z_saved.shape[0]}, device={DEVICE}")

    ell = model.kernel.ell().data.cpu().numpy()
    print(f"  ell=[{ell[0]:.4f}, {ell[1]:.4f}]  "
          f"out={model.kernel.outputscale().item():.4f}  "
          f"noise={model.noise().item():.4f}")

    # ---- 3) 加载数据 ----
    X_raw, y_raw = load_xy(CSV_PATH, X_COLS, Y_COL, skiprows=SKIPROWS)
    y_orig = Y_TRANSFORM(y_raw) if Y_TRANSFORM else y_raw.copy()
    X_std_all = (X_raw - x_mean) / x_std

    def to_original_y(mu_norm: np.ndarray) -> np.ndarray:
        y_log = mu_norm * y_std_work + y_mean_work
        return np.exp(y_log) if USE_LOG_Y else y_log

    # ---- 4) 网格预测 (GP-LUT) ----
    x1_lin = np.linspace(X_raw[:, 0].min(), X_raw[:, 0].max(), GRID_N)
    x2_lin = np.linspace(X_raw[:, 1].min(), X_raw[:, 1].max(), GRID_N)
    X1g, X2g = np.meshgrid(x1_lin, x2_lin)
    Xg_std = (np.column_stack([X1g.ravel(), X2g.ravel()]) - x_mean) / x_std

    Xg_t = torch.tensor(Xg_std, dtype=torch.float32, device=DEVICE)
    mu_g, var_g = model.predict_latent(Xg_t, jitter=JITTER)
    mu_g_np = mu_g.cpu().numpy()
    std_g_np = np.sqrt(var_g.cpu().numpy())

    mu_log = mu_g_np * y_std_work + y_mean_work
    std_log = std_g_np * y_std_work

    if USE_LOG_Y:
        Y_pred = np.exp(mu_log).reshape(X1g.shape)
        rel_std_pct = (np.sqrt(np.exp((std_log ** 2).reshape(X1g.shape)) - 1) * 100)
    else:
        Y_pred = mu_log.reshape(X1g.shape)
        rel_std_pct = std_log.reshape(X1g.shape) / (np.abs(Y_pred) + 1e-12) * 100

    # ---- 5) LUT 查表评估（用网格最近格点的 GP 预测值作为每个数据点的预测） ----
    i1 = np.clip(np.searchsorted(x1_lin, X_raw[:, 0]) - 1, 0, GRID_N - 2)
    i2 = np.clip(np.searchsorted(x2_lin, X_raw[:, 1]) - 1, 0, GRID_N - 2)
    frac1 = (X_raw[:, 0] - x1_lin[i1]) / (x1_lin[i1 + 1] - x1_lin[i1] + 1e-30)
    near1 = np.where(frac1 < 0.5, i1, np.minimum(i1 + 1, GRID_N - 1))
    frac2 = (X_raw[:, 1] - x2_lin[i2]) / (x2_lin[i2 + 1] - x2_lin[i2] + 1e-30)
    near2 = np.where(frac2 < 0.5, i2, np.minimum(i2 + 1, GRID_N - 1))
    yhat_lut = Y_pred[near2, near1]
    print_gp_report(y_orig, yhat_lut, label=f"GP-LUT (grid {GRID_N}×{GRID_N})")

    # ---- 6) 逐点精确评估（不受 GRID_N 影响） ----
    X_t = torch.tensor(X_std_all, dtype=torch.float32, device=DEVICE)
    mu_t, _ = model.predict_latent(X_t, jitter=JITTER)
    yhat_all = to_original_y(mu_t.cpu().numpy())
    print_gp_report(y_orig, yhat_all, label="GP (exact)")

    # ---- 7) 绘图 ----
    plot_surface_scatter_3d(X1g, X2g, Y_pred, X_raw, y_orig,
                            os.path.join(SAVE_DIR, "SolGPEval_surface_3d.png"))
    plot_parity(y_orig, yhat_lut,
                os.path.join(SAVE_DIR, "SolGPEval_parity.png"))
    plot_heatmap(X1g, X2g, Y_pred,
                 os.path.join(SAVE_DIR, "SolGPEval_mean_heatmap.png"),
                 title=f"GP Posterior Mean (grid {GRID_N}×{GRID_N})",
                 cbar_label="y", log_scale=LOG_SCALE)
    plot_heatmap(X1g, X2g, rel_std_pct,
                 os.path.join(SAVE_DIR, "SolGPEval_uncertainty_heatmap.png"),
                 title="Epistemic Uncertainty (relative std %)",
                 cbar_label="σ_rel %", cmap="inferno")

    print("Done.")
