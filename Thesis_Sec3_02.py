"""
Thesis_Sec3_02.py
──────────────────────────────────────────────────────────────────────────────
统计 isLUT=1（LUT-2006）与 isLUT=2（CHFBench-21）数据集中以下参数的分布：

    - Lh/d
    - xc
    - xi
    - Wed
    - ρf/ρg
    - Bo
    - Bo*

并计算：
    1. isLUT=1 与 isLUT=2 各自的直方图（视作 PDF，给出各区间计数与百分比）。
    2. isLUT=1 + isLUT=2 合并后的直方图（区间计数与百分比）。

说明：
    - 为确保对比公平，同一参数在 isLUT=1 与 isLUT=2 中使用完全相同的
      分箱下限、上限和分箱数；默认由合并数据的总体 min/max 自动给出，
      分箱数在脚本顶部通过常量设置，用户可按需修改。
    - 所有结果 CSV 会保存在项目根目录下的 results_Thesis 子目录中。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from SolOthers import other_model as OtherModel


# ──────────────────────────────────────────────────────────────────────────────
# 路径与全局配置（用户可按需修改）
# ──────────────────────────────────────────────────────────────────────────────
ROOT_PATH = os.path.dirname(os.path.abspath(__file__))
# 所有 CSV 和图像统一输出到 results_Thesis 目录下
OUT_DIR = os.path.join(ROOT_PATH, "results_Thesis")
os.makedirs(OUT_DIR, exist_ok=True)

# 默认每个参数的分箱数（若单独未指定，则使用该值）
DEFAULT_N_BINS = 50

# 若希望对某些参数手动固定 [min, max] 和分箱数，可在此处填写，
# 否则留空字典，程序将自动用“isLUT=1+2 合并数据”的总体 min/max。
# 例如：
# MANUAL_BINS = {
#     "Lh/d": {"range": (0.0, 200.0), "bins": 40},
#     "Bo":   {"bins": 30},  # 只改分箱数，范围仍使用自动的 min/max
# }
MANUAL_BINS: Dict[str, Dict[str, float]] = {}


PARAM_ORDER: List[str] = [
    "Lh/d",
    "xc",
    "xi",
    "Wed",
    "rho_f/rho_g",
    "Bo",
    "Bo*",
]

# 需要在对数空间（log10）上进行分箱统计的参数
LOG10_PARAMS = {"Lh/d", "Wed", "rho_f/rho_g", "Bo", "Bo*"}

PARAM_LABELS: Dict[str, str] = {
    "Lh/d": "Lh/d [-]",
    "xc": "xc [-]",
    "xi": "xi [-]",
    "Wed": "Wed [-]",
    "rho_f/rho_g": "ρf/ρg [-]",
    "Bo": "Bo [-]",
    "Bo*": "Bo* [-]",
}


# ──────────────────────────────────────────────────────────────────────────────
# 数据加载与参数计算
# ──────────────────────────────────────────────────────────────────────────────
def _to_1d(arr: np.ndarray) -> np.ndarray:
    """将 (N, 1) 或 (N,) 数组安全展平为 (N,)。"""
    a = np.asarray(arr)
    return a.reshape(-1)


def load_params_for_isLUT(isLUT: int) -> Dict[str, np.ndarray]:
    """
    使用 SolOthers.other_model/ExpData 加载指定 isLUT 数据集的参数。

    isLUT
    -----
    1 : 仅 LUT-2006
    2 : 仅 CHFBench-21

    返回字典键：
        'Lh/d', 'xc', 'xi', 'Wed', 'rho_f/rho_g', 'Bo', 'Bo*'
    """
    if isLUT not in (1, 2):
        raise ValueError("isLUT 只能为 1 或 2")

    print(f"\n正在加载 isLUT={isLUT} 数据（通过 SolOthers.other_model）...")
    md = OtherModel(root_path=ROOT_PATH, rate=0.8, seed=888, isLUT=isLUT)

    # 注意：SolOthers 中的符号约定
    #   d    : 管内径 [m]
    #   L    : 加热长度 [m]
    #   xin  : 入口干度 [-]
    #   Bo   : 沸腾数 [-]
    #   Bo_star : Bo* [-]
    #   xout : 出口干度 [-] = xin + 4 * L/d * Bo
    #   rhof, rhog, sig, G : 见 SolOthers.PROP_NAMES 注释

    d = _to_1d(md.d)
    L = _to_1d(md.L)
    xin = _to_1d(md.xin)
    Bo = _to_1d(md.Bo)
    Bo_star = _to_1d(md.Bo_star)
    xout = _to_1d(md.xout)
    rhof = _to_1d(md.rhof)
    rhog = _to_1d(md.rhog)
    sig = _to_1d(md.sig)
    G = _to_1d(md.G)

    # Lh/d：此处直接使用 L 视作加热长度
    Lh_over_d = L / d

    # xc：沿用 Thesis_Sec3_01 中定义：xc = xin + 4 * (Lh/d) * Bo
    xc = xin + 4.0 * Lh_over_d * Bo

    # xi：入口干度
    xi = xin

    # Wed：基于直径的 Weber 数，与 SolOthers 中 We 定义一致
    Wed = d * G**2 / (sig * rhof)

    # ρf/ρg
    rho_ratio = rhof / rhog

    return {
        "Lh/d": Lh_over_d,
        "xc": xc,
        "xi": xi,
        "Wed": Wed,
        "rho_f/rho_g": rho_ratio,
        "Bo": Bo,
        "Bo*": Bo_star,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 直方图（PDF）与统计量计算
# ──────────────────────────────────────────────────────────────────────────────
def _clean_array(arr: np.ndarray) -> np.ndarray:
    """去除 NaN / ±Inf，返回干净的一维数组。"""
    a = np.asarray(arr, dtype=float).reshape(-1)
    mask = np.isfinite(a)
    return a[mask]


def _clean_positive(arr: np.ndarray) -> np.ndarray:
    """去除 NaN / ±Inf 以及非正数，供 log10 统计使用。"""
    a = np.asarray(arr, dtype=float).reshape(-1)
    mask = np.isfinite(a) & (a > 0.0)
    return a[mask]


def compute_bins_for_param(
    name: str, data_all: np.ndarray
) -> Tuple[np.ndarray, float, float, int]:
    """
    对某个参数，给出统一的分箱设置。

    优先级：
        1) 若 MANUAL_BINS[name]['range'] 存在，则使用；否则用 data_all 的 min/max。
        2) 若 MANUAL_BINS[name]['bins'] 存在，则使用；否则用 DEFAULT_N_BINS。
    """
    cfg = MANUAL_BINS.get(name, {})

    data_all = _clean_array(data_all)
    if data_all.size == 0:
        raise ValueError(f"参数 {name} 无有效数据，无法分箱")

    if "range" in cfg:
        vmin, vmax = cfg["range"]
    else:
        vmin = float(np.nanmin(data_all))
        vmax = float(np.nanmax(data_all))

    n_bins = int(cfg.get("bins", DEFAULT_N_BINS))

    if n_bins <= 0:
        raise ValueError(f"参数 {name} 的分箱数必须为正整数，当前为 {n_bins}")
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        raise ValueError(f"参数 {name} 的范围非法: vmin={vmin}, vmax={vmax}")

    bins = np.linspace(vmin, vmax, n_bins + 1)
    return bins, vmin, vmax, n_bins


def build_histogram_rows(
    dataset_name: str,
    param_name: str,
    values: np.ndarray,
    bins: np.ndarray,
) -> List[Dict[str, float]]:
    """生成某个数据集在指定参数上的直方图（计数与百分比）记录。"""
    vals = _clean_array(values)
    n = len(vals)
    if n == 0:
        return []

    counts, edges = np.histogram(vals, bins=bins)
    percents = counts / n * 100.0

    rows: List[Dict[str, float]] = []
    for i in range(len(counts)):
        rows.append(
            {
                "dataset": dataset_name,
                "param": param_name,
                "bin_index": i,
                "bin_left": edges[i],
                "bin_right": edges[i + 1],
                "count": int(counts[i]),
                "percent": float(percents[i]),
            }
        )
    return rows


def compute_basic_stats(
    dataset_name: str,
    param_name: str,
    values: np.ndarray,
) -> Dict[str, float]:
    """计算一个数据集+参数的基础统计量。"""
    vals = _clean_array(values)
    if vals.size == 0:
        return {
            "dataset": dataset_name,
            "param": param_name,
            "N": 0,
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
        }

    return {
        "dataset": dataset_name,
        "param": param_name,
        "N": int(vals.size),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1) if vals.size > 1 else 0.0),
        "median": float(np.median(vals)),
        "q25": float(np.percentile(vals, 25.0)),
        "q75": float(np.percentile(vals, 75.0)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("Thesis_Sec3_02: 开始统计 isLUT=1 与 isLUT=2 参数分布与统计量...\n")

    # 1) 加载两个数据集的所有参数
    params_1 = load_params_for_isLUT(isLUT=1)
    params_2 = load_params_for_isLUT(isLUT=2)

    # 2) 针对每个参数，构建统一分箱，并生成直方图统计
    hist_rows: List[Dict[str, float]] = []

    for pname in PARAM_ORDER:
        print(f"\n──────────────── 参数 {pname} ────────────────")

        # 根据参数是否在对数空间中统计，选择线性或 log10 处理
        if pname in LOG10_PARAMS:
            v1_raw = _clean_positive(params_1[pname])
            v2_raw = _clean_positive(params_2[pname])
            v1 = np.log10(v1_raw)
            v2 = np.log10(v2_raw)
        else:
            v1 = _clean_array(params_1[pname])
            v2 = _clean_array(params_2[pname])

        vall = np.concatenate([v1, v2], axis=0)

        # 2.1 统一分箱
        bins, vmin, vmax, n_bins = compute_bins_for_param(pname, vall)
        if pname in LOG10_PARAMS:
            print(
                f"  分箱范围 (log10): [{vmin:.4g}, {vmax:.4g}], 分箱数: {n_bins} "
                f"(有效样本: isLUT=1: {len(v1)}, isLUT=2: {len(v2)}, 合并: {len(vall)})"
            )
        else:
            print(
                f"  分箱范围: [{vmin:.4g}, {vmax:.4g}], 分箱数: {n_bins} "
                f"(有效样本: isLUT=1: {len(v1)}, isLUT=2: {len(v2)}, 合并: {len(vall)})"
            )

        # 2.2 直方图记录（PDF：计数与百分比）
        hist_rows.extend(build_histogram_rows("isLUT=1", pname, v1, bins))
        hist_rows.extend(build_histogram_rows("isLUT=2", pname, v2, bins))
        hist_rows.extend(build_histogram_rows("combined", pname, vall, bins))

    # 3) 写出 CSV 结果（仅分箱计数与百分比）
    hist_df = pd.DataFrame(hist_rows)
    hist_csv = os.path.join(OUT_DIR, "Thesis_Sec3_02_histogram_bins.csv")
    hist_df.to_csv(hist_csv, index=False, encoding="utf-8-sig")
    print(f"\n直方图区间统计已保存至: {hist_csv}")

    print("\nThesis_Sec3_02: 区间计数与百分比分箱统计已完成。")


if __name__ == "__main__":
    main()

