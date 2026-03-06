"""
SolStat_otherfluids.py
对 YK 数据集中水以外的流体，按 "流体首字母 → 流体名 → 年份" 分组统计参数范围并输出 CSV。

数据来源：YK-250806-origin.csv（含 Author / Year / Fluid / d / L_h / x_in / P/Pc / G / q_w / Bo）
列参数：Source, Fluids, d [mm], Lh/d [-], P/Pc [-], G×10^-3 [kg/m2s], xi [-], xe [-], Bo×10^4 [-], Num.
"""
import os
import re
from typing import Optional

import numpy as np
import pandas as pd


def _csv(root_path: str, name: str) -> str:
    return os.path.join(root_path, "CHFBench", "csv", name)


def _read(path: str) -> pd.DataFrame:
    """读取 CSV，跳过第 2 行（单位行），全部读为字符串。"""
    for enc in ("utf-8", "latin1", "gbk"):
        try:
            return pd.read_csv(path, skiprows=[1], encoding=enc,
                               dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取文件: {path}")


def fmt_range(arr: np.ndarray, decimals: int = 2) -> str:
    """将数组格式化为 '下限 to 上限'，上下限相同则只写一个值。"""
    lo, hi = float(arr.min()), float(arr.max())
    fmt = f"{{:.{decimals}f}}"
    if abs(hi - lo) <= 5e-3 * 10 ** (-decimals):
        return fmt.format(lo)
    return f"{fmt.format(lo)} to {fmt.format(hi)}"


def _stat_row(source: str, fluid: str,
              d_mm, Lhd, P_Pc, G_k, xin, xout, Bo_4) -> dict:
    return {
        "Source":             source,
        "Fluids":             fluid,
        "d [mm]":             fmt_range(d_mm),
        "Lh/d [-]":           fmt_range(Lhd),
        "P/Pc [-]":           fmt_range(P_Pc),
        "G×10^-3 [kg/m2s]":  fmt_range(G_k),
        "xi [-]":             fmt_range(xin),
        "xe [-]":             fmt_range(xout),
        "Bo×10^4 [-]":        fmt_range(Bo_4),
        "Num.":               len(d_mm),
    }


def _year_key(src: str) -> int:
    """从 'Author (Year)' 中提取年份，无法解析时置 9999。"""
    m = re.search(r'\((\d{4})\)', src)
    return int(m.group(1)) if m else 9999


def build_otherfluids_stat_csv(root_path: str,
                               save_path: Optional[str] = None) -> pd.DataFrame:
    """
    加载 YK 数据集中非水流体数据，按流体名（字母序）再按年份分组统计，
    返回 DataFrame 并可选保存 CSV。
    """
    # ── 1. 读取 YK 数据，过滤非水流体 ─────────────────────────────────────
    df = _read(_csv(root_path, "YK-250806-origin.csv"))

    mask_non_water = df["Fluid"].str.strip().str.lower() != "water"
    df = df[mask_non_water].copy()

    # 数值化
    def _num(col: str) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").to_numpy()

    d_arr    = _num("d")        # [m]
    Lh_arr   = _num("L_h")     # [m]
    xin_arr  = _num("x_in")
    P_Pc_arr = _num("P/Pc")
    G_arr    = _num("G")        # [kg/m²s]
    Bo_arr   = _num("Bo")

    d_mm  = d_arr  * 1e3
    Lhd   = Lh_arr / d_arr
    G_k   = G_arr  * 1e-3
    Bo_4  = Bo_arr * 1e4
    xout  = xin_arr + 4.0 * Lhd * Bo_arr    # 与 SolOthers.xout 定义一致

    author = df["Author"].astype(str).str.strip().to_numpy()
    year   = df["Year"].astype(str).str.strip().to_numpy()
    # 归一化流体名：统一转小写用于分组，首字母大写用于显示
    fluid_raw   = df["Fluid"].astype(str).str.strip().to_numpy()
    fluid_lower = np.array([f.lower() for f in fluid_raw])
    fluid_title = np.array([f.capitalize() for f in fluid_lower])

    source = np.array([f"{a} ({y})" for a, y in zip(author, year)])

    # ── 2. 收集 (fluid_lower, source) 的唯一组合，按流体名字母序 + 年份排序 ──
    pairs = sorted(
        set(zip(fluid_lower, source)),
        key=lambda fs: (fs[0], _year_key(fs[1]))
    )

    # ── 3. 逐组生成统计行 ─────────────────────────────────────────────────
    rows = []
    for fl_lo, src in pairs:
        mask = (fluid_lower == fl_lo) & (source == src)
        if not mask.any():
            continue
        # 显示名取当前组内首行的 capitalize 形式（与 fl_lo 对应）
        fl_display = fl_lo.capitalize()
        rows.append(_stat_row(
            src, fl_display,
            d_mm[mask], Lhd[mask], P_Pc_arr[mask],
            G_k[mask],  xin_arr[mask], xout[mask], Bo_4[mask],
        ))

    # ── 4. 最后一行：全体非水数据总范围 ───────────────────────────────────
    valid = ~(np.isnan(d_mm) | np.isnan(G_k))
    rows.append({
        "Source":             "All",
        "Fluids":             "-",
        "d [mm]":             fmt_range(d_mm[valid]),
        "Lh/d [-]":           fmt_range(Lhd[valid]),
        "P/Pc [-]":           fmt_range(P_Pc_arr[valid]),
        "G×10^-3 [kg/m2s]":  fmt_range(G_k[valid]),
        "xi [-]":             fmt_range(xin_arr[valid]),
        "xe [-]":             fmt_range(xout[valid]),
        "Bo×10^4 [-]":        fmt_range(Bo_4[valid]),
        "Num.":               int(valid.sum()),
    })

    df_out = pd.DataFrame(rows)

    # ── 5. 保存 ───────────────────────────────────────────────────────────
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        df_out.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"[SolStat_otherfluids] 结果已保存至: {save_path}")

    print(df_out.to_string(index=False))
    return df_out


if __name__ == "__main__":
    root_path = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(root_path, "results_datastat", "stat_otherfluids_by_source.csv")
    build_otherfluids_stat_csv(root_path=root_path, save_path=save_path)
