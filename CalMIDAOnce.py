import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataExp import ExpData
import numpy as np
from SolMIDAOnce import midl_nsga3_once
from SolMIDA_config import set_kdtree_eps
from SolMIDA_metrics import (
    BinningConfig,
    MIBackendConfig,
    MIStabilityConfig,
    PermutationConfig,
)

# Explicit run configuration (avoid env/default overrides)
ROOT = "/home/kuang4cloud/vsFold/UnifiedCHF_GCP_03"  # 数据与输出的根目录
RESULTS_PATH = ROOT + "/model_MIDAOnce/results_once_260109_nc02_g050000_sd0042.npz"  # 结果保存目录
RESUME_PATH = ROOT + "/model_MIDAOnce/results_once_260109_nc02_g090000_sb10_sd0042.npz"  # 断点续训文件路径；None 表示全新开始

DATA_RATE = 0.8       # 训练/验证数据采样比例, 30000 datapoints
DATA_SEED = 42        # 数据划分随机种子
DATA_DEVICE = "cpu"   # 数据加载设备

N_COMPONENTS = 2      # 投影方向数量 m
POP_SIZE = 100         # 种群大小
N_GEN = 10000           # 进化代数
SOLVER_SEED = 42       # 优化随机种子
SPARSITY_METRIC = "sum_l1"  # 稀疏性指标
VERBOSE = True         # 是否打印过程日志
HIST_PATH = None       # 历史记录输出路径；None 表示不保存
PARETO_PATH = RESULTS_PATH  # 帕累托解保存目录
MERGE_RESUME = True    # 恢复时是否合并历史
SUB_SAMPLE=None
INIT_POP=None

# ---- 互信息后端选择（互斥）----
MI_BACKEND = "plugin"          # 互信息后端："ksg" 或 "plugin"
MI_USE_NMI = False          # 是否返回 NMI（自动启用归一化）
MI_NORMALIZE = False        # 是否对输入做标准化
MI_NORMALIZE_EPS = 1e-6    # 标准化时的最小方差
MI_PERM_N = 0               # 置换检验次数（0 表示关闭）
MI_PERM_BASELINE = "p95"    # 置换基线："mean"/"median"/"p95"
MI_PERM_SUBTRACT = True     # 是否用置换基线做偏差校正
MI_PERM_RETURN_DETAILS = False  # 是否返回详细置换结果
MI_DENOMINATOR = None       # 外部 NMI 分母；None 使用默认

# ---- KSG 专属参数 ----
KDTREE_EPS = 0.1            # KDTree 近似查询精度（0 为精确）
MI_K = 5               # KSG 最近邻数（plugin 后端忽略）

# ---- 稳定性参数（KSG / plugin 共用）----
# 说明：
# - 只在检测到“重复值(ties)”时才会加极小随机抖动，用于打破完全相同的数值
# - 对 KSG：避免 KDTree 距离为 0 导致的计数/eps 歧义，提高稳定性
# - 对 plugin：降低分位数分箱在大量重复值下的边界/落箱敏感性，提高稳定性
MI_STAB_JITTER_SCALE = 1e-3    # jitter 强度：相对标准差的比例（越小越“保守”）

# ---- Plugin 专属参数 ----
MI_N_BINS = 10              # plugin 分箱数量
MI_BIN_STRATEGY = "quantile"  # plugin 分箱策略："quantile"/"uniform"
MI_BIN_EPS = 1e-12              # 分箱时的最小区间跨度

# Load data
md = ExpData(rate=DATA_RATE, seed=DATA_SEED, root_path=ROOT, device=DATA_DEVICE)
xnp = md.x_data
ynp = md.y_data
Dnp = md.D

print("=" * 60)
print("CalMIDAOnce - run one-shot optimization with SolMIDAOnce")
print("=" * 60)

print("Data shapes:")
print(f"  x_data: {xnp.shape}")
print(f"  y_data: {ynp.shape}")
print(f"  dim_mat: {Dnp.shape}")

# Set optimization parameters
set_kdtree_eps(KDTREE_EPS)
mi_stab_cfg = MIStabilityConfig(jitter_scale=MI_STAB_JITTER_SCALE)
# Permutation baseline config (set n_perm=0 to disable)
perm_cfg = PermutationConfig(
    n_perm=MI_PERM_N,          # e.g., 50 for baseline; 0 disables
    baseline=MI_PERM_BASELINE,  # "mean" / "median" / "p95"
    subtract=MI_PERM_SUBTRACT,
    return_details=MI_PERM_RETURN_DETAILS,
)
# Optional external MI denominator (e.g., I_den_nats); None means no normalization
mi_denominator = MI_DENOMINATOR
bin_cfg = BinningConfig(
    n_bins=MI_N_BINS,
    strategy=MI_BIN_STRATEGY,
    eps=MI_BIN_EPS,
)
mi_cfg = MIBackendConfig(
    backend=MI_BACKEND,
    use_nmi=MI_USE_NMI,
    k=MI_K,
    normalize=MI_NORMALIZE,
    normalize_eps=MI_NORMALIZE_EPS,
    bin_cfg=bin_cfg,
    perm_cfg=perm_cfg,
    stab_cfg=mi_stab_cfg,
    i_den=mi_denominator,
    dtype=None,
)

# Run optimization
print("\nStarting optimization...")
W_pi, info = midl_nsga3_once(
    x_data=xnp,
    y_data=ynp,
    dim_mat=Dnp,
    n_components=N_COMPONENTS,  # number of projection directions
    k=MI_K,  # KSG neighbor count
    pop_size=POP_SIZE,  # population size
    n_gen=N_GEN,  # generations
    seed=SOLVER_SEED,
    verbose=VERBOSE,
    sparsity=SPARSITY_METRIC,  # use per-column L1 sum
    hist_path=HIST_PATH,
    pareto_path=PARETO_PATH,
    resume_path=RESUME_PATH,
    merge_resume=MERGE_RESUME,
    mi_cfg=mi_cfg,
    init_pop=INIT_POP,
    subsample=SUB_SAMPLE
)

# Show results
print("\n" + "=" * 60)
print("Optimization results")
print("=" * 60)
print(f"Projection matrix W_pi shape: {W_pi.shape}")
print(f"W_pi = \n{W_pi}")

# Analyze results
if 'F' in info and 'nd_idx' in info:
    F_all = info['F']
    nd_idx = info['nd_idx']
    best_idx = info['best_idx']

    print("\nOptimization summary:")
    print(f"  Total evaluations: {len(F_all)}")
    print(f"  Pareto front size: {len(nd_idx)}")

    # Best solution
    best_F = F_all[best_idx]
    print(f"  Best MI: {-best_F[0]:.6f}")
    print(f"  Best sparsity: {best_F[1]:.6f}")

    # Pareto front stats
    pareto_F = F_all[nd_idx]
    print("\nPareto front summary:")
    print(f"  MI range: [{-pareto_F[:, 0].max():.6f}, {-pareto_F[:, 0].min():.6f}]")
    print(f"  Sparsity range: [{pareto_F[:, 1].min():.6f}, {pareto_F[:, 1].max():.6f}]")

print("=" * 60)
print("Optimization complete!")
