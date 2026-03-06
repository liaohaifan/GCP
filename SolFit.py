from __future__ import annotations

import os
import inspect
from typing import Optional, Sequence, Tuple, Dict

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import expit
import matplotlib.pyplot as plt


# ----------------------------
# 读取 CSV（两自变量 + 一因变量）
# ----------------------------
def load_xy(
    csv_path: str,
    x_cols: Sequence[int],
    y_col: int,
    skiprows: Optional[int] = None,
    encoding: str = "utf-8",
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path, skiprows=skiprows, encoding=encoding)
    X = df.iloc[:, list(x_cols)].to_numpy(dtype=np.float64)
    y = df.iloc[:, y_col].to_numpy(dtype=np.float64)

    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]

    print(f"[load] rows={len(df)}, valid={len(y)}, cols={len(df.columns)}")
    print(f"[load] X range: x1[{X[:,0].min():.6g},{X[:,0].max():.6g}], x2[{X[:,1].min():.6g},{X[:,1].max():.6g}]")
    print(f"[load] y range: [{y.min():.6g},{y.max():.6g}]")
    return X, y


# ----------------------------
# 稳定 softplus
# ----------------------------
def softplus(t: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(t))) + np.maximum(t, 0.0)


# ----------------------------
# 模型：6 参数 helmet2（原版）
#   x1=ln(pi1), x2=ln(pi2)
#   z = softplus(b10 + b11*x1 + b12*x2) - softplus(b20 + b21*x1 + b22*x2)
#   y = expit(z)
# ----------------------------
def helmet2_y(X: np.ndarray, b10, b11, b12, b20, b21, b22) -> np.ndarray:
    x1, x2 = X[:, 0], X[:, 1]
    z = softplus(b10 + b11 * x1 + b12 * x2) - softplus(b20 + b21 * x1 + b22 * x2)
    return expit(z)


# ----------------------------
# 模型：7 参数版本（新增 C7）
#   目标形式（pi 域）：
#     psi = (1 + C1*pi1^C2*pi2^C3) / (C7 + C4*pi1^C5*pi2^C6)
#     y   = psi / (1 + psi)
#
#   参数化：
#     C1 = exp(b10), C4 = exp(b20), C7 = exp(b30)
#     a  = b10 + b11*x1 + b12*x2
#     c  = b20 + b21*x1 + b22*x2
#
#   则：
#     log(psi) = log(1+exp(a)) - log(exp(b30)+exp(c))
#              = softplus(a) - logaddexp(b30, c)
#     y = expit(log(psi))
# ----------------------------
def helmet2_y_c7(X: np.ndarray, b10, b11, b12, b20, b21, b22, b30) -> np.ndarray:
    x1, x2 = X[:, 0], X[:, 1]
    a = b10 + b11 * x1 + b12 * x2
    c = b20 + b21 * x1 + b22 * x2
    z = softplus(a) - np.logaddexp(b30, c)  # 稳定计算 log(exp(b30) + exp(c))
    return expit(z)


# ----------------------------
# 自动参数名 & 默认 p0
# ----------------------------
def get_param_names(func) -> list[str]:
    sig = inspect.signature(func)
    names = list(sig.parameters.keys())
    if not names:
        raise ValueError("模型函数签名为空")
    if names[0] != "X":
        raise ValueError("模型函数第一个参数必须命名为 X")
    return names[1:]


def make_p0(param_names: Sequence[str], overrides: Optional[Dict[str, float]] = None) -> np.ndarray:
    p0 = np.zeros(len(param_names), dtype=float)
    if overrides:
        idx = {n: k for k, n in enumerate(param_names)}
        for n, v in overrides.items():
            if n in idx:
                p0[idx[n]] = float(v)
    return p0


# ----------------------------
# 指标
# ----------------------------
def calc_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    resid = y - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(y)))

    eps = 1e-12
    rel = resid / np.maximum(np.abs(y), eps)
    mape = float(np.mean(np.abs(rel)) * 100.0)
    mre = float(np.mean(rel) * 100.0)
    return {"R2": r2, "RMSE": rmse, "MAPE": mape, "MRE": mre}


# ----------------------------
# helmet2 / helmet2_c7 -> C_i 形式（pi 域：幂律因子）
#
# 6 参数版：
#   odds = (1 + C1*pi1^C2*pi2^C3) / (1 + C4*pi1^C5*pi2^C6)
#
# 7 参数版：
#   odds = (1 + C1*pi1^C2*pi2^C3) / (C7 + C4*pi1^C5*pi2^C6)
#
# 定义：
#   C1 = exp(b10), C2=b11, C3=b12
#   C4 = exp(b20), C5=b21, C6=b22
#   C7 = exp(b30)   (仅 7 参数版)
# ----------------------------
def to_C_from_helmet2(param_names: Sequence[str], popt: np.ndarray, pcov: Optional[np.ndarray]) -> Optional[dict]:
    need6 = ["b10", "b11", "b12", "b20", "b21", "b22"]
    if not all(n in param_names for n in need6):
        return None

    has_c7 = "b30" in param_names  # b30 = logC7

    P = dict(zip(param_names, popt))

    if pcov is not None and np.size(pcov):
        perr = np.sqrt(np.diag(pcov))
        S = dict(zip(param_names, perr))
    else:
        S = {n: np.nan for n in param_names}

    def safe_exp(L: float) -> float:
        if L > 709:
            return float("inf")
        if L < -745:
            return 0.0
        return float(np.exp(L))

    C1 = safe_exp(float(P["b10"]))
    C4 = safe_exp(float(P["b20"]))

    # delta method: se(exp(b)) ≈ exp(b) * se(b)
    seC1 = np.nan if not np.isfinite(S["b10"]) else abs(C1) * float(S["b10"])
    seC4 = np.nan if not np.isfinite(S["b20"]) else abs(C4) * float(S["b20"])

    out = {
        "C1": float(C1), "C2": float(P["b11"]), "C3": float(P["b12"]),
        "C4": float(C4), "C5": float(P["b21"]), "C6": float(P["b22"]),
        "seC1": float(seC1), "seC2": float(S["b11"]), "seC3": float(S["b12"]),
        "seC4": float(seC4), "seC5": float(S["b21"]), "seC6": float(S["b22"]),
        "logC1": float(P["b10"]), "selogC1": float(S["b10"]),
        "logC4": float(P["b20"]), "selogC4": float(S["b20"]),
    }

    if has_c7:
        C7 = safe_exp(float(P["b30"]))
        seC7 = np.nan if not np.isfinite(S["b30"]) else abs(C7) * float(S["b30"])
        out.update({
            "C7": float(C7), "seC7": float(seC7),
            "logC7": float(P["b30"]), "selogC7": float(S["b30"]),
        })

    return out


def print_report(param_names: Sequence[str], popt: np.ndarray, pcov: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> None:
    perr = np.sqrt(np.diag(pcov)) if pcov is not None and pcov.size else np.full_like(popt, np.nan)

    print("\n" + "=" * 60)
    print("Fit result")
    for n, v, s in zip(param_names, popt, perr):
        print(f"  {n:>4s} = {v: .10g}  ± {s:.3g}")

    m = calc_metrics(y, yhat)
    print(f"  R²   = {m['R2']:.6f}")
    print(f"  RMSE = {m['RMSE']:.6g}")
    print(f"  MAPE = {m['MAPE']:.4f} %")
    print(f"  MRE  = {m['MRE']:.4f} %")

    rel = np.abs((y - yhat) / np.maximum(np.abs(y), 1e-12))
    for pct in (0.10, 0.20, 0.30):
        print(f"  |RE| < {pct*100:.0f}%: {np.mean(rel < pct)*100:.2f} %")

    C = to_C_from_helmet2(param_names, popt, pcov)
    if C is not None:
        print("\nC-form (pi1=exp(x1), pi2=exp(x2)):")
        if "C7" in C:
            print("  odds = (1 + C1*pi1**C2*pi2**C3) / (C7 + C4*pi1**C5*pi2**C6)")
        else:
            print("  odds = (1 + C1*pi1**C2*pi2**C3) / (1 + C4*pi1**C5*pi2**C6)")
        print("  y = odds / (1 + odds)")

        print("\nC_i values:")
        print(f"   C1 = {C['C1']:.10g} ± {C['seC1']:.3g}    (logC1=b10={C['logC1']:.10g} ± {C['selogC1']:.3g})")
        print(f"   C2 = {C['C2']:.10g} ± {C['seC2']:.3g}")
        print(f"   C3 = {C['C3']:.10g} ± {C['seC3']:.3g}")
        print(f"   C4 = {C['C4']:.10g} ± {C['seC4']:.3g}    (logC4=b20={C['logC4']:.10g} ± {C['selogC4']:.3g})")
        print(f"   C5 = {C['C5']:.10g} ± {C['seC5']:.3g}")
        print(f"   C6 = {C['C6']:.10g} ± {C['seC6']:.3g}")
        if "C7" in C:
            print(f"   C7 = {C['C7']:.10g} ± {C['seC7']:.3g}    (logC7=b30={C['logC7']:.10g} ± {C['selogC7']:.3g})")

    print("=" * 60 + "\n")


# ----------------------------
# 图 1：3D 曲面 + 散点
# ----------------------------
def plot_surface_scatter_3d(model, X: np.ndarray, y: np.ndarray, popt: np.ndarray,
                            save_path: str, grid_n: int = 90, elev: float = 25, azim: float = -55) -> None:
    x1v, x2v = X[:, 0], X[:, 1]
    x1_lin = np.linspace(x1v.min(), x1v.max(), grid_n)
    x2_lin = np.linspace(x2v.min(), x2v.max(), grid_n)
    X1g, X2g = np.meshgrid(x1_lin, x2_lin)
    Xg = np.column_stack([X1g.ravel(), X2g.ravel()])
    Yg = model(Xg, *popt).reshape(X1g.shape)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X1g, X2g, Yg, alpha=0.45, edgecolor="none", cmap="viridis")
    ax.scatter(x1v, x2v, y, c="crimson", s=12, alpha=0.55, edgecolors="k", linewidths=0.3, depthshade=True)

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    ax.set_title("3D Surface + Scatter")
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.1, label="y")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show()
    plt.close(fig)


# ----------------------------
# 图 2：误差图（Parity + 误差带）
# ----------------------------
def plot_parity(y: np.ndarray, yhat: np.ndarray, save_path: str, error_bands=(0.10, 0.20)) -> None:
    lo = float(min(y.min(), yhat.min()))
    hi = float(max(y.max(), yhat.max()))
    pad = (hi - lo) * 0.05 if hi > lo else 0.1
    lo -= pad
    hi += pad

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([lo, hi], [lo, hi], "k-", lw=1.2, label="y = x")

    for pct in sorted(error_bands):
        ax.plot([lo, hi], [lo * (1 - pct), hi * (1 - pct)], "--", lw=0.9, label=f"±{pct*100:.0f}%")
        ax.plot([lo, hi], [lo * (1 + pct), hi * (1 + pct)], "--", lw=0.9)

    ax.scatter(y, yhat, s=14, alpha=0.6, edgecolors="k", linewidths=0.3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual y")
    ax.set_ylabel("Predicted y")
    ax.set_title("Predicted vs Actual (Parity)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=10)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show()
    plt.close(fig)


# ----------------------------
# 图 3：热图（x1-x2 平面）
# ----------------------------
def plot_heatmap(model, X: np.ndarray, popt: np.ndarray, save_path: str, grid_n: int = 250) -> None:
    x1, x2 = X[:, 0], X[:, 1]
    x1_lin = np.linspace(x1.min(), x1.max(), grid_n)
    x2_lin = np.linspace(x2.min(), x2.max(), grid_n)
    X1g, X2g = np.meshgrid(x1_lin, x2_lin)
    Xg = np.column_stack([X1g.ravel(), X2g.ravel()])
    Z = model(Xg, *popt).reshape(X1g.shape)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.pcolormesh(X1g, X2g, Z, shading="auto", cmap="viridis")
    cs = ax.contour(X1g, X2g, Z, levels=10, colors="k", linewidths=0.6, alpha=0.7)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.3g")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Prediction Heatmap")
    fig.colorbar(im, ax=ax, label="y", shrink=0.9)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    print(f"[plot] saved: {save_path}")
    plt.show()
    plt.close(fig)


# ----------------------------
# 主流程
# ----------------------------
if __name__ == "__main__":
    # 数据配置
    CSV_PATH = "results/results_int_260109_nc02_g030020_num18_data.csv"
    X_COLS = [18, 19]     # 两列自变量：x1=ln(pi1), x2=ln(pi2)
    Y_COL = 21            # 因变量列
    SKIPROWS = 1
    ENCODING = "utf-8"

    # 若 CSV 中 y 是 log(y)，用 np.exp；若 y 已是正常坐标，设为 None
    Y_TRANSFORM = np.exp

    # 选择模型（这里用新增 C7 的 7 参数版本）
    MODEL = helmet2_y_c7

    # 初值（没写到的参数默认 0）
    # b30 = log(C7)，设为 0 表示 C7=1（退化到你原来模型分母常数项为 1 的情形）
    P0_OVERRIDES = {
        "b10": -1.0,
        "b20":  1.0,
        "b30":  0.0,   # 新增参数：log(C7)
        # "b11": 0.0,
        # "b12": 0.0,
        # "b21": 0.0,
        # "b22": 0.0,
    }

    # 拟合边界（对 logC7=b30 放开即可，因为 C7=exp(b30) 天然 > 0）
    BOUNDS = (-np.inf, np.inf)
    MAXFEV = 500000

    OUT_DIR = "results_pic"
    os.makedirs(OUT_DIR, exist_ok=True)
    PATH_SURF = os.path.join(OUT_DIR, "surface_scatter_3d.png")
    PATH_PAR  = os.path.join(OUT_DIR, "parity.png")
    PATH_HEAT = os.path.join(OUT_DIR, "heatmap.png")

    # 读取 + 变换
    X, y_raw = load_xy(CSV_PATH, X_COLS, Y_COL, skiprows=SKIPROWS, encoding=ENCODING)
    y = Y_TRANSFORM(y_raw) if Y_TRANSFORM is not None else y_raw
    print(f"[data] y(after transform) range: [{y.min():.6g},{y.max():.6g}]")

    # 自动参数名 & p0
    param_names = get_param_names(MODEL)
    p0 = make_p0(param_names, overrides=P0_OVERRIDES)
    print(f"[fit] params = {param_names}")
    print(f"[fit] p0     = {p0}")

    # 拟合
    popt, pcov = curve_fit(
        MODEL, X, y,
        p0=p0, bounds=BOUNDS,
        method="lm", maxfev=MAXFEV,
    )

    # 报告
    yhat = MODEL(X, *popt)
    print_report(param_names, popt, pcov, y, yhat)

    # 三张图
    plot_surface_scatter_3d(MODEL, X, y, popt, PATH_SURF)
    plot_parity(y, yhat, PATH_PAR, error_bands=(0.10, 0.20))
    plot_heatmap(MODEL, X, popt, PATH_HEAT)

    print("Done.")