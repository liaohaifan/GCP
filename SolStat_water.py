"""
SolStat_water.py
按 "作者 (年份)" 分组，统计 Water 数据集中各参数范围并输出 CSV。

数据来源：
  - YK-250806-origin.csv        ：Author / Year / Fluid / d / L_h / x_in / P/Pc / G / q_w / Bo
  - table-2006-250313-origin.csv：文献作者 / 年份 / 工质（含 d / Lh / xin / P / G / qchf，无 P/Pc）
  - table-2006-250313-origin-noname.csv：同 LUT 但含 P/Pc 和 Bo，无作者名（按行对齐）
"""
import os
from typing import Optional

import numpy as np
import pandas as pd


# ── CSV 路径 ───────────────────────────────────────────────────────────────
def _csv(root_path: str, name: str) -> str:
    return os.path.join(root_path, "CHFBench", "csv", name)


def _read(path: str) -> pd.DataFrame:
    """读取 CSV，跳过第 2 行（单位行）。"""
    for enc in ("utf-8", "latin1", "gbk"):
        try:
            return pd.read_csv(path, skiprows=[1], encoding=enc,
                               dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取文件: {path}")


# ── 与 SolStat 相同的格式函数 ──────────────────────────────────────────────
def fmt_range(arr: np.ndarray, decimals: int = 2) -> str:
    lo, hi = float(arr.min()), float(arr.max())
    fmt = f"{{:.{decimals}f}}"
    if abs(hi - lo) <= 5e-3 * 10 ** (-decimals):
        return fmt.format(lo)
    return f"{fmt.format(lo)} to {fmt.format(hi)}"


# ── 统计函数 ───────────────────────────────────────────────────────────────
def _stat_row(label: str, d_mm, Lhd, P_Pc, G_k, xin, xout, qw_kw) -> dict:
    return {
        "Source":              label,
        "d [mm]":              fmt_range(d_mm),
        "Lh/d [-]":            fmt_range(Lhd),
        "P/Pc [-]":            fmt_range(P_Pc),
        "G×10^-3 [kg/m2s]":   fmt_range(G_k),
        "xi [-]":              fmt_range(xin),
        "xe [-]":              fmt_range(xout),
        "q_CHF [kW/m2]":       fmt_range(qw_kw),
        "Num.":                len(d_mm),
    }


def build_water_stat_csv(root_path: str,
                         save_path: Optional[str] = None) -> pd.DataFrame:
    """
    加载 YK + LUT 数据集中的 Water 数据，按 "Author (Year)" 分组统计，
    返回 DataFrame 并可选保存 CSV。
    """
    # ── 1. YK 数据（含 Author / Year / P/Pc / Bo） ────────────────────────
    df_yk = _read(_csv(root_path, "YK-250806-origin.csv"))
    mask_yk = df_yk["Fluid"].str.lower() == "water"
    df_yk_w = df_yk[mask_yk].copy()

    df_yk_w["_author"] = df_yk_w["Author"].astype(str).str.strip()
    df_yk_w["_year"]   = df_yk_w["Year"].astype(str).str.strip()
    df_yk_w["_source"] = df_yk_w["_author"] + " (" + df_yk_w["_year"] + ")"

    df_yk_w["_d"]     = pd.to_numeric(df_yk_w["d"],     errors="coerce")
    df_yk_w["_Lh"]    = pd.to_numeric(df_yk_w["L_h"],   errors="coerce")
    df_yk_w["_xin"]   = pd.to_numeric(df_yk_w["x_in"],  errors="coerce")
    df_yk_w["_P_Pc"]  = pd.to_numeric(df_yk_w["P/Pc"],  errors="coerce")
    df_yk_w["_G"]     = pd.to_numeric(df_yk_w["G"],      errors="coerce")
    df_yk_w["_qw"]    = pd.to_numeric(df_yk_w["q_w"],    errors="coerce")
    df_yk_w["_Bo"]    = pd.to_numeric(df_yk_w["Bo"],     errors="coerce")

    # ── 2. LUT 数据：作者来自 origin（有名），P/Pc 和 Bo 来自 noname（按行对齐）──
    # table-2006-250313-origin.csv 列序（中文列名用位置索引规避编码问题）：
    #   0:No. 1:文献作者 2:年份 3:工质 4:d 5:Lh 6:xin 7:P 8:G 9:qchf 10:壁厚 11:材料
    # table-2006-250313-origin-noname.csv 列序（英文，含 P/Pc 和 Bo）：
    #   0:Category 1:Number 2:Author 3:Year 4:Fluid 5:d 6:L_h 7:x_in
    #   8:P/Pc 9:P 10:G 11:q_w 12:Bo 13:th_w 14:Material
    df_lut_named  = _read(_csv(root_path, "table-2006-250313-origin.csv"))
    df_lut_noname = _read(_csv(root_path, "table-2006-250313-origin-noname.csv"))

    # 按位置读取流体列（col 3）做水过滤
    fluid_col_named = df_lut_named.iloc[:, 3].str.strip().str.lower()
    mask_lut = fluid_col_named == "water"

    # 按行对齐：两份文件行数、顺序相同
    if len(df_lut_named) != len(df_lut_noname):
        raise ValueError(
            f"LUT named ({len(df_lut_named)}) 与 noname ({len(df_lut_noname)}) 行数不一致"
        )

    def _col(df: pd.DataFrame, idx: int) -> pd.Series:
        return pd.to_numeric(df.iloc[:, idx], errors="coerce")

    df_lut_w = pd.DataFrame({
        "_author": df_lut_named.iloc[mask_lut.values, 1].astype(str).str.strip().values,
        "_year":   df_lut_named.iloc[mask_lut.values, 2].astype(str).str.strip().values,
        "_d":      _col(df_lut_noname, 5)[mask_lut.values].values,   # d [m]
        "_Lh":     _col(df_lut_noname, 6)[mask_lut.values].values,   # L_h [m]
        "_xin":    _col(df_lut_noname, 7)[mask_lut.values].values,   # x_in
        "_P_Pc":   _col(df_lut_noname, 8)[mask_lut.values].values,   # P/Pc
        "_G":      _col(df_lut_noname, 10)[mask_lut.values].values,  # G [kg/m²s]
        "_qw":     _col(df_lut_noname, 11)[mask_lut.values].values,  # q_w [W/m²]
        "_Bo":     _col(df_lut_noname, 12)[mask_lut.values].values,  # Bo
    })
    df_lut_w["_source"] = df_lut_w["_author"] + " (" + df_lut_w["_year"] + ")"

    # ── 3. 合并 YK + LUT ─────────────────────────────────────────────────
    cols = ["_source", "_d", "_Lh", "_xin", "_P_Pc", "_G", "_qw", "_Bo"]
    df_all = pd.concat([
        df_yk_w[cols].reset_index(drop=True),
        df_lut_w[cols].reset_index(drop=True),
    ], ignore_index=True).dropna(subset=["_d", "_G"])

    # ── 4. 导出量 ─────────────────────────────────────────────────────────
    d    = df_all["_d"].to_numpy()
    Lh   = df_all["_Lh"].to_numpy()
    xin  = df_all["_xin"].to_numpy()
    P_Pc = df_all["_P_Pc"].to_numpy()
    G    = df_all["_G"].to_numpy()
    qw   = df_all["_qw"].to_numpy()
    Bo   = df_all["_Bo"].to_numpy()

    d_mm  = d * 1e3
    Lhd   = Lh / d
    G_k   = G * 1e-3
    qw_kw = qw * 1e-3
    xout  = xin + 4.0 * Lhd * Bo     # 与 SolOthers.xout 定义一致

    # ── 5. 按来源分组统计 ─────────────────────────────────────────────────
    sources = df_all["_source"].to_numpy()

    # 从 "Author (Year)" 中提取年份数字用于排序，无法解析时置 9999
    import re
    def _sort_key(src: str):
        m = re.search(r'\((\d{4})\)', src)
        return int(m.group(1)) if m else 9999

    unique_sources = sorted(set(sources), key=_sort_key)

    rows = []
    for src in unique_sources:
        mask = sources == src
        rows.append(_stat_row(
            src,
            d_mm[mask], Lhd[mask], P_Pc[mask],
            G_k[mask],  xin[mask], xout[mask], qw_kw[mask],
        ))

    # 最后一行：总体范围
    rows.append(_stat_row(
        "All",
        d_mm, Lhd, P_Pc, G_k, xin, xout, qw_kw,
    ))
    rows[-1]["Num."] = len(df_all)

    df = pd.DataFrame(rows)

    # ── 6. 保存 ───────────────────────────────────────────────────────────
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"[SolStat_water] 结果已保存至: {save_path}")

    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    root_path = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(root_path, "results_datastat", "stat_water_by_source.csv")
    build_water_stat_csv(root_path=root_path, save_path=save_path)
