import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Sol2006LUT import GroeneveldLUT, CHFModel
from SolOthers import other_model as om

root_path = os.path.dirname(os.path.abspath(__file__))

# 加载水数据（isLUT=1）
mydata = om(root_path=root_path, rate=0.8, seed=888, isLUT=1)

# 初始化 2006 LUT 模型（关闭越界报错，越界返回 NaN）
lut = GroeneveldLUT(
    os.path.join(root_path, "CHFBench", "2006LUT.csv"),
    bounds_error=False
)
model = CHFModel(lut)

# 提取数据
# origin_data: P 单位为 Pa，qw 为 W/m²
# x_data(18prop): d 单位为 m，hfg 为 J/kg，G 为 kg/m²s，L 为 m
n       = len(mydata.d)
d_m     = np.asarray(mydata.d).flatten()            # m
d_mm    = d_m * 1000.0                              # m -> mm
L_m     = np.asarray(mydata.L).flatten()            # m
G       = np.asarray(mydata.G).flatten()            # kg/m²s
xin     = np.asarray(mydata.xin).flatten()          # -
hfg     = np.asarray(mydata.hfg).flatten()          # J/kg
P_mpa   = np.asarray(mydata.P).flatten() / 1e6     # Pa -> MPa
qw_true = np.asarray(mydata.qw).flatten()           # W/m²

# 仅评估前 1000 个点
n_eval  = min(20000, n)
sl      = slice(0, n_eval)
d_m_e   = d_m[sl];    d_mm_e  = d_mm[sl]
L_m_e   = L_m[sl];    G_e     = G[sl]
xin_e   = xin[sl];    hfg_e   = hfg[sl]
P_mpa_e = P_mpa[sl];  qw_e    = qw_true[sl]

# DSM：用真值 qw 通过热平衡关系计算局部干度 xc
#   xc = xin + 4 * qw * L / (G * hfg * d)
#   单位：W/m² * m / (kg/m²s * J/kg * m) = 无量纲 ✓
xc = xin_e + 4.0 * qw_e * L_m_e / (G_e * hfg_e * d_m_e)

# 批量查 LUT（8 mm 基准值），再乘管径修正系数 (d/8)^(-0.5)
print(f"\n开始 DSM 预测（共 {n_eval} 个点，批量查表）...")
points   = np.column_stack([P_mpa_e, G_e, xc])    # (n_eval, 3)
q8_kwm2  = lut.lookup_many(points)                 # kW/m²，越界处为 NaN
fac_d    = (d_mm_e / 8.0) ** (-0.5)
qw_pred  = q8_kwm2 * fac_d * 1000.0               # kW/m² -> W/m²
print(f"  完成。")

# 过滤有效点（LUT 越界返回 NaN）
valid   = np.isfinite(qw_pred) & (qw_e != 0)
n_valid = int(valid.sum())
y_true  = qw_e[valid]
y_pred  = qw_pred[valid]

# 计算评估指标
mae     = np.mean(np.abs(y_true - y_pred))
rel_err = np.abs((y_true - y_pred) / y_true)
mape    = rel_err.mean() * 100
w10     = np.mean(rel_err <= 0.10) * 100
w20     = np.mean(rel_err <= 0.20) * 100
w30     = np.mean(rel_err <= 0.30) * 100

print(f"\n{'='*55}")
print(f"  2006 LUT 评估结果（DSM，水数据, isLUT=1，前 {n_eval} 个点）")
print(f"{'='*55}")
print(f"  有效预测点数 : {n_valid} / {n}  ({100 * n_valid / n:.1f}%)")
print(f"  MAE          = {mae:.2f} W/m²")
print(f"  MAPE         = {mape:.2f} %")
print(f"  |err| ≤ 10%  = {w10:.2f} %")
print(f"  |err| ≤ 20%  = {w20:.2f} %")
print(f"  |err| ≤ 30%  = {w30:.2f} %")
print(f"{'='*55}")

# 绘制真值-预测值散点图（parity plot）
error_band = 0.30
vmin, vmax = y_true.min(), y_true.max()
ref = np.logspace(np.log10(vmin * 0.8), np.log10(vmax * 1.2), 300)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_true, y_pred, s=3, alpha=0.4, edgecolors="none", c="#1f77b4")
ax.plot(ref, ref,                    "k-",  linewidth=0.9, label="±0%")
ax.plot(ref, ref * (1 + error_band), "r--", linewidth=0.7, label=f"±{int(error_band*100)}%")
ax.plot(ref, ref * (1 - error_band), "r--", linewidth=0.7)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(vmin * 0.7, vmax * 1.5)
ax.set_ylim(vmin * 0.7, vmax * 1.5)
ax.set_xlabel("True $q_w$  (W/m²)", fontsize=12)
ax.set_ylabel("Predicted $q_w$  (W/m²)", fontsize=12)
ax.set_title(
    f"2006 LUT DSM — Parity Plot (water, n={n_valid})\n"
    f"MAPE={mape:.1f}%  W30={w30:.1f}%",
    fontsize=11,
)
ax.legend(fontsize=9)
ax.grid(True, linewidth=0.3, alpha=0.4)
fig.tight_layout()

os.makedirs(os.path.join(root_path, "results_pic"), exist_ok=True)
pic_path = os.path.join(root_path, "results_pic", "2006LUT_parity_qw.png")
fig.savefig(pic_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\n散点图已保存: {pic_path}")
