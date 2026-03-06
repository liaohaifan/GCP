"""
test.py - 分箱数敏感性分析

对 N_CAND 个随机无量纲组，计算各 n_bins 下的 MI，
列出 |MI(n_bins) - MI(n_bins-1)| 随 n_bins 的变化，
用于判断 MI 在哪个 n_bins 附近进入"平台期"。
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
from scipy.linalg import null_space

from dataExp import ExpData
from SolMIDA_flow import prepare_log_data
from SolMIDA_metrics import BinningConfig, EstimatorProvider, MIBackendConfig, PermutationConfig


# ============================================================
# 配置
# ============================================================

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RATE, DATA_SEED, DATA_DEVICE = 0.8, 42, "cpu"

rng = np.random.default_rng(20260103)

N_CAND       = 1000
N_COMPONENTS = 1
BIN_RANGE    = range(2, 41)   # n_bins 从 2 逐一扫到 400
BIN_STRATEGY = "quantile"     # "quantile" / "uniform"


# ============================================================
# 加载数据 & 构造候选无量纲组
# ============================================================

md = ExpData(rate=DATA_RATE, seed=DATA_SEED, root_path=ROOT, device=DATA_DEVICE)
xnp = np.asarray(md.x_data)
ynp = np.asarray(md.y_data).reshape(-1)
Dnp = np.asarray(md.D)

log_x, y_log, D_use = prepare_log_data(xnp, ynp, Dnp, log_y=True, require_pos_x=True)

Wnull  = null_space(D_use)
n_indep = Wnull.shape[1]
n = log_x.shape[0]
print(f"x={xnp.shape}  y={ynp.shape}  n_indep={n_indep}  n={n}")

V_pop = rng.standard_normal((N_CAND, n_indep, N_COMPONENTS)).astype(np.float64)
V_pop /= np.maximum(np.linalg.norm(V_pop, axis=1, keepdims=True), 1e-12)
W_pop  = np.einsum("pn,knm->kpm", Wnull, V_pop)
Z_list = [(log_x @ W_pop[i]).astype(np.float64) for i in range(N_CAND)]

print(f"已生成 {N_CAND} 个随机候选无量纲组")


# ============================================================
# 对每个候选、每个 n_bins 计算 MI
# mi_matrix[k, i] = MI of Z_list[i] at n_bins = bin_list[k]
# ============================================================

bin_list = list(BIN_RANGE)
mi_matrix = np.zeros((len(bin_list), N_CAND), dtype=np.float64)

for ki, nb in enumerate(bin_list):
    cfg = MIBackendConfig(
        backend="plugin", use_nmi=False,
        bin_cfg=BinningConfig(n_bins=nb, strategy=BIN_STRATEGY),
        perm_cfg=PermutationConfig(n_perm=0),
    )
    est = EstimatorProvider(y_log, cfg)
    for ci, Z in enumerate(Z_list):
        mi_matrix[ki, ci] = float(est(Z))
    print(f"  n_bins={nb:>3d} 完成", end="\r")

print()


# ============================================================
# 输出 |MI(k) - MI(k-1)| 随 n_bins 的变化
# 每行是 100 个候选的统计（mean / std / median / max）
# ============================================================

print("=" * 100)
print(f"分箱敏感性  |  N_CAND={N_CAND}  BIN_STRATEGY={BIN_STRATEGY}  n={n}")
print(f"  |ΔMI|     = |MI(k) - MI(k-1)|              绝对变化量")
print(f"  |ΔMI|/MI  = |MI(k) - MI(k-1)| / MI(k-1)   相对变化量（越小越稳定）")
print("=" * 100)
print(
    f"{'n_bins':>7}  {'from':>5}  |"
    f"  {'mean|ΔMI|':>12}  {'std|ΔMI|':>10}  |"
    f"  {'mean|ΔMI|/MI|':>14}  {'std|ΔMI|/MI|':>13}"
)
print("-" * 100)

for ki in range(1, len(bin_list)):
    nb_curr = bin_list[ki]
    nb_prev = bin_list[ki - 1]
    mi_prev = mi_matrix[ki - 1]
    delta   = np.abs(mi_matrix[ki] - mi_prev)
    # 相对变化量：仅对 MI(k-1) > 0 的候选计算，避免除零
    valid   = mi_prev > 1e-12
    rel     = np.where(valid, delta / mi_prev, np.nan)
    print(
        f"  {nb_curr:>5d}  ({nb_prev:>2d}→)  |"
        f"  {delta.mean():>12.6f}  {delta.std():>10.6f}  |"
        f"  {np.nanmean(rel):>14.6f}  {np.nanstd(rel):>13.6f}"
    )
