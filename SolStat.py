import os
from typing import Optional

import numpy as np
import pandas as pd
from dataExp import ExpData


# =========================================================================
# 与 SolOthers 保持一致的列名映射
# ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]
# 单位：d[m], Lh[m], xin[-], P_Pc[-], P[Pa], G[kg/m²s], qw[W/m²], Bo[-]
# =========================================================================
ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]


def fmt_range(arr: np.ndarray, decimals: int = 2) -> str:
    """将数组格式化为 '下限 to 上限'，上下限相同则只写一个值。"""
    lo = float(arr.min())
    hi = float(arr.max())
    fmt = f"{{:.{decimals}f}}"
    if abs(hi - lo) <= 5e-3 * 10 ** (-decimals):   # 在末位精度内视为相同
        return fmt.format(lo)
    return f"{fmt.format(lo)} to {fmt.format(hi)}"


def build_stat_csv(root_path: str, isLUT: int = 3,
                   save_path: Optional[str] = None) -> pd.DataFrame:
    """
    加载全部实验数据，按流体分组统计各参数范围，返回 DataFrame 并可选保存 CSV。

    Parameters
    ----------
    root_path : str
        项目根路径（含 CHFBench/csv/ 子目录）。
    isLUT : int
        数据集选择：3 = YK+LUT 合并，2 = 仅 YK，1 = 仅 LUT。
    save_path : str or None
        CSV 保存路径；None 则不保存。

    Returns
    -------
    pd.DataFrame  每行一种流体的参数范围统计。
    """
    # ── 加载数据（与 SolOthers.other_model.__init__ 相同方式） ──────────────
    md = ExpData(rate=0.8, seed=888, root_path=root_path, isLUT=isLUT)
    origin_data = np.asarray(md.data_origin)          # shape (N, 8)
    fluid_names = md.fluid_names                        # list[str], length N

    _o = {name: i for i, name in enumerate(ORIGIN_NAMES)}

    # ── 提取各参数（与 SolOthers 命名对应） ────────────────────────────────
    d    = origin_data[:, _o["d"]]       # [m]
    Lh   = origin_data[:, _o["Lh"]]     # [m]
    xin  = origin_data[:, _o["xin"]]    # [-]
    P_Pc = origin_data[:, _o["P_Pc"]]   # [-]
    G    = origin_data[:, _o["G"]]       # [kg/m²s]
    Bo   = origin_data[:, _o["Bo"]]     # [-]

    # 导出量（与 SolOthers 中 xout 定义一致）
    Lhd  = Lh / d                        # [-]
    d_mm = d * 1e3                       # [mm]
    G_k  = G * 1e-3                      # [kg/m²s] × 10^-3
    Bo_4 = Bo * 1e4                      # Bo × 10^4
    xout = xin + 4.0 * Lhd * Bo         # [-]，出口干度

    # ── 按流体分组（不区分大小写） ──────────────────────────────────────────
    fluid_lower = np.array([f.lower() for f in fluid_names])
    unique_lower = sorted(set(fluid_lower))

    # 取首次出现的原始大小写作为显示名称
    display_name: dict[str, str] = {}
    for fl_lo, fl_orig in zip(fluid_lower, fluid_names):
        if fl_lo not in display_name:
            display_name[fl_lo] = fl_orig

    # ── 逐流体生成统计行 ────────────────────────────────────────────────────
    rows = []
    for fl in unique_lower:
        mask = fluid_lower == fl
        rows.append({
            "Fluid":               display_name[fl],
            "d [mm]":              fmt_range(d_mm[mask]),
            "Lh/d [-]":            fmt_range(Lhd[mask]),
            "P/Pc [-]":            fmt_range(P_Pc[mask]),
            "G×10^-3 [kg/m2s]":   fmt_range(G_k[mask]),
            "xi [-]":              fmt_range(xin[mask]),
            "xe [-]":              fmt_range(xout[mask]),
            "Bo×10^4 [-]":         fmt_range(Bo_4[mask]),
            "Num.":                int(mask.sum()),
        })

    # ── 最后一行：全体数据总范围 ────────────────────────────────────────────
    rows.append({
        "Fluid":               "All",
        "d [mm]":              fmt_range(d_mm),
        "Lh/d [-]":            fmt_range(Lhd),
        "P/Pc [-]":            fmt_range(P_Pc),
        "G×10^-3 [kg/m2s]":   fmt_range(G_k),
        "xi [-]":              fmt_range(xin),
        "xe [-]":              fmt_range(xout),
        "Bo×10^4 [-]":         fmt_range(Bo_4),
        "Num.":                len(fluid_names),
    })

    df = pd.DataFrame(rows)

    # ── 保存 ────────────────────────────────────────────────────────────────
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"[SolStat] 统计结果已保存至: {save_path}")

    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    root_path = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(root_path, "results_datastat", "stat_summary.csv")
    build_stat_csv(root_path=root_path, isLUT=2, save_path=save_path)
