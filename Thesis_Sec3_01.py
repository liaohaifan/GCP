"""
Thesis_Sec3_01.py
─────────────────────────────────────────────────────────────────────────────
分析 isLUT=2（CHFBench-21）数据中，哪些数据点在以下参数上超出了
isLUT=1（LUT-2006）数据的参数范围，并统计这些超范围数据的文献来源。

分析参数:
    d       管道内径 [m]
    Lh/d    加热长度与内径之比 [-]
    P/Pc    对比压力（约化压力）[-]
    xc      计算出口干度 = xin + 4·Lh/d·Bo [-]
    Re      液相雷诺数 = G·d / μ_satf [-]
    Bo      沸腾数 [-]
─────────────────────────────────────────────────────────────────────────────
"""

import os
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────────────────────────────────────
ROOT_PATH = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(ROOT_PATH, 'CHFBench', 'csv')

ORIGIN_LUT1  = 'table-2006-250313-origin-noname.csv'
PROP_LUT1    = 'table-2006-250313-18prop-csv.csv'
ORIGIN_LUT2  = 'YK-250806-origin.csv'
PROP_LUT2    = 'YK-250806-18prop-csv.csv'

PARAM_LABELS = {
    'd'    : 'd [m]',
    'Lh/d' : 'Lh/d [-]',
    'P/Pc' : 'P/Pc [-]',
    'xc'   : 'xc [-]',
    'Re'   : 'Re [-]',
    'Bo'   : 'Bo [-]',
}


# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────────────────────
def _read_csv(name: str, skiprows=None) -> pd.DataFrame:
    """读取 CSV，自动处理编码。skiprows=[1] 跳过单位行。"""
    path = os.path.join(CSV_PATH, name)
    for enc in ('utf-8', 'latin1', 'gbk'):
        try:
            return pd.read_csv(path, skiprows=skiprows, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法读取文件: {path}")


def compute_params(ori: pd.DataFrame, prop: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    由 origin 表和 18prop 表计算六个分析参数。

    Parameters
    ----------
    ori  : origin CSV（已跳过单位行）
    prop : 18prop CSV（已跳过单位行）

    Returns
    -------
    dict，键为参数名，值为 numpy 数组
    """
    d      = pd.to_numeric(ori['d'],      errors='coerce').values
    Lh     = pd.to_numeric(ori['L_h'],    errors='coerce').values
    PPc    = pd.to_numeric(ori['P/Pc'],   errors='coerce').values
    xin    = pd.to_numeric(ori['x_in'],   errors='coerce').values
    G      = pd.to_numeric(ori['G'],      errors='coerce').values
    Bo     = pd.to_numeric(ori['Bo'],     errors='coerce').values
    mu_f   = pd.to_numeric(prop['mu_satf'], errors='coerce').values

    Re = G * d / mu_f
    xc = xin + 4.0 * (Lh / d) * Bo

    return {
        'd'    : d,
        'Lh/d' : Lh / d,
        'P/Pc' : PPc,
        'xc'   : xc,
        'Re'   : Re,
        'Bo'   : Bo,
    }


def param_ranges(params: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """计算各参数的 [min, max] 范围（忽略 NaN）。"""
    return {k: (float(np.nanmin(v)), float(np.nanmax(v))) for k, v in params.items()}


# ─────────────────────────────────────────────────────────────────────────────
# 加载数据
# ─────────────────────────────────────────────────────────────────────────────
print("正在加载数据...")
df1_ori  = _read_csv(ORIGIN_LUT1, skiprows=[1])
df1_prop = _read_csv(PROP_LUT1,   skiprows=[1])
df2_ori  = _read_csv(ORIGIN_LUT2, skiprows=[1])
df2_prop = _read_csv(PROP_LUT2,   skiprows=[1])

print(f"  isLUT=1 (LUT-2006)   : {len(df1_ori):>6d} 条")
print(f"  isLUT=2 (CHFBench-21): {len(df2_ori):>6d} 条")

# ─────────────────────────────────────────────────────────────────────────────
# 计算分析参数
# ─────────────────────────────────────────────────────────────────────────────
p1 = compute_params(df1_ori, df1_prop)
p2 = compute_params(df2_ori, df2_prop)

rng1 = param_ranges(p1)

# ─────────────────────────────────────────────────────────────────────────────
# 打印 isLUT=1 参数范围
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("isLUT=1 参数范围（LUT-2006，作为基准）")
print("=" * 70)
print(f"  {'参数':<10s}  {'最小值':>14s}  {'最大值':>14s}")
print(f"  {'-'*10}  {'-'*14}  {'-'*14}")
for k, (lo, hi) in rng1.items():
    print(f"  {PARAM_LABELS[k]:<20s}  {lo:>14.4g}  {hi:>14.4g}")

# ─────────────────────────────────────────────────────────────────────────────
# 打印 isLUT=2 参数范围（对比）
# ─────────────────────────────────────────────────────────────────────────────
rng2 = param_ranges(p2)
print("\n" + "=" * 70)
print("isLUT=2 参数范围（CHFBench-21）")
print("=" * 70)
print(f"  {'参数':<10s}  {'最小值':>14s}  {'最大值':>14s}")
print(f"  {'-'*10}  {'-'*14}  {'-'*14}")
for k, (lo, hi) in rng2.items():
    lo1, hi1 = rng1[k]
    lo_flag = " <LUT_min" if lo < lo1 else ""
    hi_flag = " >LUT_max" if hi > hi1 else ""
    print(f"  {PARAM_LABELS[k]:<20s}  {lo:>14.4g}{lo_flag:<10s}  {hi:>14.4g}{hi_flag}")

# ─────────────────────────────────────────────────────────────────────────────
# 识别超出 isLUT=1 范围的数据点
# ─────────────────────────────────────────────────────────────────────────────
n2 = len(df2_ori)
param_out_mask: dict[str, np.ndarray] = {}   # 每个参数的超范围掩码
any_out_mask = np.zeros(n2, dtype=bool)       # 任意参数超范围

for k, (lo, hi) in rng1.items():
    v = p2[k]
    mask = (v < lo) | (v > hi)
    param_out_mask[k] = mask
    any_out_mask |= mask

n_out = int(any_out_mask.sum())
print(f"\nisLUT=2 中任意参数超出 isLUT=1 范围的数据量: {n_out} / {n2}  "
      f"({100 * n_out / n2:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 按参数分别统计超范围数量
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("按参数统计超出范围数据量")
print("=" * 70)
print(f"  {'参数':<20s}  {'超出总数':>8s}  {'低于下限':>8s}  {'高于上限':>8s}")
print(f"  {'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
for k, (lo, hi) in rng1.items():
    v = p2[k]
    lo_cnt = int((v < lo).sum())
    hi_cnt = int((v > hi).sum())
    tot    = int(param_out_mask[k].sum())
    print(f"  {PARAM_LABELS[k]:<20s}  {tot:>8d}  {lo_cnt:>8d}  {hi_cnt:>8d}")

# ─────────────────────────────────────────────────────────────────────────────
# 超范围数据的来源汇总（任意参数超出）
# ─────────────────────────────────────────────────────────────────────────────
out_df = df2_ori[any_out_mask].copy().reset_index(drop=True)

# 添加每个参数是否超出的标记列
for k in param_out_mask:
    out_df[f'out_{k}'] = param_out_mask[k][any_out_mask]

# 每个来源的超出数量
source_out = (
    out_df.groupby(['Author', 'Year', 'Fluid'])
    .size()
    .reset_index(name='超出条数')
)

# 每个来源的总数量（在整个 isLUT=2 中）
source_total = (
    df2_ori.groupby(['Author', 'Year', 'Fluid'])
    .size()
    .reset_index(name='该来源总条数')
)

source_summary = source_out.merge(source_total, on=['Author', 'Year', 'Fluid'], how='left')
source_summary['超出占比'] = (
    source_summary['超出条数'] / source_summary['该来源总条数']
).map(lambda x: f"{100 * x:.1f}%")
source_summary = source_summary.sort_values('超出条数', ascending=False).reset_index(drop=True)

print("\n" + "=" * 70)
print("超出范围数据的文献来源汇总（任意参数超出）")
print("=" * 70)
print(source_summary.to_string(index=False))
if not source_summary.empty:
    summary_str = "、".join(
        f"{row['Author']}（{row['Fluid']}，{int(row['超出条数'])}）"
        for _, row in source_summary.iterrows()
    )
    print("文献来源串行形式：")
    print("  " + summary_str)

# ─────────────────────────────────────────────────────────────────────────────
# 按参数分别列出来源
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("按参数分别列出超出范围数据来源")
print("=" * 70)

for k, (lo, hi) in rng1.items():
    mask_k = param_out_mask[k]
    n_k = int(mask_k.sum())
    if n_k == 0:
        print(f"\n  [{PARAM_LABELS[k]}] — 无超范围数据")
        continue

    lo_cnt = int((p2[k] < lo).sum())
    hi_cnt = int((p2[k] > hi).sum())
    print(f"\n  [{PARAM_LABELS[k]}]  共 {n_k} 条超出范围"
          f"  (低于下限 {lo_cnt} 条 / 高于上限 {hi_cnt} 条)")
    print(f"    LUT-2006 范围: [{lo:.4g}, {hi:.4g}]")

    src_k = (
        df2_ori[mask_k]
        .groupby(['Author', 'Year', 'Fluid'])
        .size()
        .reset_index(name='条数')
        .sort_values('条数', ascending=False)
    )
    print(f"    {'Author':<35s} {'Year':<6s} {'Fluid':<22s} {'条数':>5s}")
    print(f"    {'-'*35} {'-'*6} {'-'*22} {'-'*5}")
    for _, row in src_k.iterrows():
        print(f"    {str(row['Author']):<35s} {str(row['Year']):<6s} "
              f"{str(row['Fluid']):<22s} {int(row['条数']):>5d}")
    series_str = "、".join(
        f"{row['Author']}（{row['Fluid']}，{int(row['条数'])}）"
        for _, row in src_k.iterrows()
    )
    print(f"    串行形式：{series_str}")

# ─────────────────────────────────────────────────────────────────────────────
# 导出到 Excel（可选，若 openpyxl 可用）
# ─────────────────────────────────────────────────────────────────────────────
try:
    out_excel = os.path.join(ROOT_PATH, 'Thesis_Sec3_01_result.xlsx')
    with pd.ExcelWriter(out_excel, engine='openpyxl') as writer:
        source_summary.to_excel(writer, sheet_name='来源汇总（任意参数）', index=False)

        for k in param_out_mask:
            mask_k = param_out_mask[k]
            if mask_k.sum() == 0:
                continue
            sheet_name = k.replace('/', '_')[:31]
            src_k = (
                df2_ori[mask_k]
                .groupby(['Author', 'Year', 'Fluid'])
                .size()
                .reset_index(name='条数')
                .sort_values('条数', ascending=False)
            )
            src_k.to_excel(writer, sheet_name=sheet_name, index=False)

        # 超出范围详细数据
        detail_cols = ['Author', 'Year', 'Fluid'] + [f'out_{k}' for k in param_out_mask]
        out_df[detail_cols].to_excel(writer, sheet_name='超出范围明细', index=False)

    print(f"\n结果已导出至: {out_excel}")
except ImportError:
    print("\n[提示] 未安装 openpyxl，跳过 Excel 导出。可运行 pip install openpyxl 后重试。")
