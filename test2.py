"""
test2.py

目标：
- 使用与 CalMIDAOnce 一致的数据读取（ExpData）与互信息估计器（EstimatorProvider + MIBackendConfig）
- 将“注入 MAPE 大小相对误差”的因变量构造为 y*（假想为自变量 Z）
- 计算互信息 mi(y; y*) 以及因变量熵 H(y)

说明：
- 为了与 CalMIDAOnce 的 y 处理一致，这里默认对 y_raw 做 log（log_y=True）。
  相对误差在“原始 y_raw 域”注入：y_raw* = y_raw * (1 + e)，随后再取 log 得到 y*。
- 文件风格按“从上到下赋值、直接运行”的形式组织（不做 CLI / argparse / main 函数封装）。
"""

from __future__ import annotations

import os
import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataExp import ExpData
from SolMIDA_flow import prepare_log_data
from SolMIDA_config import set_kdtree_eps
from SolMIDA_metrics import (
    BinningConfig,
    EstimatorProvider,
    MIBackendConfig,
    MIStabilityConfig,
    PermutationConfig,
)


# ============================================================
# 0) 基础配置（尽量与 CalMIDAOnce 对齐）
# ============================================================

ROOT = os.path.dirname(os.path.abspath(__file__))  # 仓库根目录（包含 CHFBench/）

DATA_RATE = 0.8
DATA_SEED = 42
DATA_DEVICE = "cpu"

LOG_Y = True  # CalMIDAOnce / SolMIDAOnce 默认 log_y=True

# 互信息后端：与 CalMIDAOnce 一致（默认 ksg）
MI_BACKEND = "plugin"  # "ksg" / "plugin"
MI_K = 5
MI_USE_NMI = False
MI_NORMALIZE = False
MI_NORMALIZE_EPS = 1e-12

# KDTree 近似参数（ksg 专属）；CalMIDAOnce 里常用 0.1
KDTREE_EPS = 0.1

# 稳定性（重复值 ties 时抖动）
MI_STAB_JITTER_SCALE = 1e-3

# plugin 专属（当 MI_BACKEND="plugin" 时才生效）
MI_N_BINS = 10
MI_BIN_STRATEGY = "quantile"
MI_BIN_EPS = 1e-12

# 置换检验（此脚本默认关闭，保证输出就是 MI 与 H）
MI_PERM_N = 0
MI_PERM_BASELINE = "p95"
MI_PERM_SUBTRACT = True
MI_PERM_RETURN_DETAILS = False

# 相对误差注入（MAPE）
MAPE = 0.05  # 例如 10%：y_raw* = y_raw * (1 ± MAPE)
ERR_SEED = 20260105
ERR_MODE = "rademacher"  # "rademacher"（±MAPE）或 "normal"（近似 MAPE）


# ============================================================
# 1) 加载数据（与 CalMIDAOnce 一致：ExpData）
# ============================================================

md = ExpData(rate=DATA_RATE, seed=DATA_SEED, root_path=ROOT, device=DATA_DEVICE)

xnp = np.asarray(md.x_data)
y_raw = np.asarray(md.y_data).reshape(-1)  # (n,)
Dnp = np.asarray(md.D)

# 与 SolMIDAOnce 一致：log(x) +（可选）log(y)
log_x, y, D_use = prepare_log_data(
    xnp, y_raw, Dnp, log_y=bool(LOG_Y), require_pos_x=True
)

n = int(y.shape[0])


# ============================================================
# 2) 构造注入 MAPE 的 y*（y* 作为自变量 Z）
#    - 注入在 y_raw 域（更符合“相对误差”的定义）
#    - 之后转换到与 y 一致的域（若 LOG_Y=True，则再取 log）
# ============================================================

if not (0.0 <= float(MAPE) < 1.0):
    raise ValueError("MAPE 必须满足 0 <= MAPE < 1（避免 y_raw* 变为非正数）")

rng = np.random.default_rng(int(ERR_SEED))

if ERR_MODE == "rademacher":
    # 每个样本误差幅度恒为 MAPE，只改变符号 -> 经验 MAPE 基本精确等于 MAPE（忽略 y=0）
    rel_err = rng.choice(np.array([-float(MAPE), float(MAPE)], dtype=np.float64), size=n, replace=True)
elif ERR_MODE == "normal":
    # 近似：令 E|N(0,σ)| ≈ MAPE -> σ = MAPE * sqrt(pi/2)
    sigma = float(MAPE) * np.sqrt(np.pi / 2.0)
    rel_err = rng.standard_normal(n).astype(np.float64) * sigma
else:
    raise ValueError("ERR_MODE 仅支持 'rademacher' 或 'normal'")

y_raw_star = y_raw.astype(np.float64, copy=False) * (1.0 + rel_err)

if np.any(y_raw_star <= 0):
    bad = int(np.sum(y_raw_star <= 0))
    raise ValueError(
        f"注入误差后出现非正 y_raw*（数量={bad}）。请减小 MAPE 或改用 ERR_MODE='rademacher'。"
    )

y_star = np.log(y_raw_star) if bool(LOG_Y) else y_raw_star.astype(np.float64, copy=False)

Z = np.asarray(y_star, dtype=np.float64).reshape(-1, 1)  # Z := y*


# ============================================================
# 3) 构造与 CalMIDAOnce 一致的 MI 估计器，并计算 mi(y;y*) 与 H(y)
# ============================================================

set_kdtree_eps(float(KDTREE_EPS))

mi_stab_cfg = MIStabilityConfig(jitter_scale=float(MI_STAB_JITTER_SCALE))

bin_cfg = BinningConfig(
    n_bins=int(MI_N_BINS),
    strategy=str(MI_BIN_STRATEGY),
    eps=float(MI_BIN_EPS),
)

perm_cfg = PermutationConfig(
    n_perm=int(MI_PERM_N),
    baseline=str(MI_PERM_BASELINE),
    subtract=bool(MI_PERM_SUBTRACT),
    return_details=bool(MI_PERM_RETURN_DETAILS),
)

mi_cfg = MIBackendConfig(
    backend=str(MI_BACKEND),
    use_nmi=bool(MI_USE_NMI),
    k=int(MI_K),
    normalize=bool(MI_NORMALIZE),
    normalize_eps=float(MI_NORMALIZE_EPS),
    bin_cfg=bin_cfg,
    perm_cfg=perm_cfg,
    stab_cfg=mi_stab_cfg,
    i_den=None,
    dtype=None,
)

est = EstimatorProvider(np.asarray(y), mi_cfg)

mi_y_y_star = float(est(Z))  # MI(Z; y) == MI(y*; y) == MI(y; y*)
H_y = float(est._est._H_y)   # 复用估计器内部缓存的 H(y)


# ============================================================
# 4) 输出（包含一个小 sanity check：mi(y;y) ≈ H(y)）
# ============================================================

eps_div = 1e-12
mape_emp = float(np.mean(np.abs((y_raw_star - y_raw) / np.maximum(np.abs(y_raw), eps_div))))

Z_self = np.asarray(y, dtype=np.float64).reshape(-1, 1)
mi_y_y = float(est(Z_self))

print("=" * 80)
print("test2.py | mi(y; y*) 与 H(y)")
print(f"ROOT = {ROOT}")
print(f"n = {n} | LOG_Y = {LOG_Y}")
print(f"MI_BACKEND = {MI_BACKEND} | k = {MI_K} | use_nmi = {MI_USE_NMI} | normalize = {MI_NORMALIZE}")
if str(MI_BACKEND).lower() == "plugin":
    print(f"plugin bins = {MI_N_BINS} | strategy = {MI_BIN_STRATEGY}")
print(f"KDTREE_EPS = {KDTREE_EPS}")
print("-" * 80)
print(f"MAPE target = {MAPE:.6f} | ERR_MODE = {ERR_MODE} | MAPE empirical ≈ {mape_emp:.6f}")
print("-" * 80)
print(f"H(y)        = {H_y:.6f}  (nats)")
print(f"mi(y; y*)   = {mi_y_y_star:.6f}  (nats)")
print(f"mi(y; y)    = {mi_y_y:.6f}  (sanity: plugin 情况下应接近 H(y))")
print("=" * 80)


