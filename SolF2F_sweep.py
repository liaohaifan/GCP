"""
SolF2F_sweep.py  —  Katto vs Yang 模化结果 2D 热图组图

以原型压力 P_proto / Pc 与质量流速 G_proto 为二维坐标轴：
  左列 (3 图)：Katto P_model、Yang P_model、二者差值 ΔP_model
  右列 (3 图)：Katto G_model、Yang G_model、二者差值 ΔG_model
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import CoolProp.CoolProp as CP
from SolF2F import katto_scaling, yang_scaling

# ── 配置 ──────────────────────────────────────────────
FLUID_MODEL = "R12"   # 模化流体（"R134a" / "R245fa" / "CO2" …）

D  = 10e-3    # 管径 (m)
LH = 100e-3    # 加热长度 (m)

NP = 30       # P_proto 扫描点数
NG = 30       # G_proto 扫描点数

PR_MIN, PR_MAX = 0.10, 0.90      # 水的对比压力范围 P/Pc
G_MIN,  G_MAX  = 10.0, 6000.0   # 水的质量流速范围 kg/(m²·s)
# ──────────────────────────────────────────────────────

Pc_proto = CP.PropsSI("Pcrit", "Water")
Pc_model = CP.PropsSI("Pcrit", FLUID_MODEL)

PR_arr = np.linspace(PR_MIN, PR_MAX, NP)
G_arr  = np.linspace(G_MIN,  G_MAX,  NG)
P_arr  = PR_arr * Pc_proto

# 2D 结果数组：行 = G_proto，列 = P_proto
Pk = np.full((NG, NP), np.nan)   # Katto  P_model/Pc
Gk = np.full((NG, NP), np.nan)   # Katto  G_model  [kg/(m²·s)]
Py = np.full((NG, NP), np.nan)   # Yang   P_model/Pc
Gy = np.full((NG, NP), np.nan)   # Yang   G_model  [kg/(m²·s)]

total = NP * NG
cnt   = 0
for j, G in enumerate(G_arr):
    for i, P in enumerate(P_arr):
        cnt += 1
        print(f"\r  扫描进度: {cnt}/{total}  ({cnt/total*100:.1f}%)",
              end="", flush=True)
        try:
            r = katto_scaling(P, D, LH, 0.0, G,
                              fluid_model=FLUID_MODEL, verbose=False)
            Pk[j, i] = r["P_model"] / Pc_model
            Gk[j, i] = r["G_model"]
        except Exception:
            pass
        try:
            r = yang_scaling(P, D, LH, 0.0, G,
                             fluid_model=FLUID_MODEL, verbose=False)
            Py[j, i] = r["P_model"] / Pc_model
            Gy[j, i] = r["G_model"]
        except Exception:
            pass
print()

# 差值（Katto − Yang）
dP = Pk - Py
dG = Gk - Gy

# ── 保存 CSV（6 个矩阵拼入单一文件，标记行隔开）────────────
os.makedirs("results", exist_ok=True)
csv_path = f"results/SolF2F_sweep2D_{FLUID_MODEL}.csv"

col_labels = [f"{pr:.4f}" for pr in PR_arr]   # 列名 = PR_proto 值
row_labels = [f"{g:.2f}"  for g  in G_arr]    # 行名 = G_proto 值

matrices = [
    ("Pk_Pc [Katto P_model/Pc]",              Pk),
    ("Gk    [Katto G_model, kg/m2/s]",        Gk),
    ("Py_Pc [Yang  P_model/Pc]",              Py),
    ("Gy    [Yang  G_model, kg/m2/s]",        Gy),
    ("dP_Pc [Katto-Yang P_model/Pc]",         dP),
    ("dG    [Katto-Yang G_model, kg/m2/s]",   dG),
]

with open(csv_path, "w", newline="") as f:
    for name, mat in matrices:
        f.write(f"## {name}\n")
        df = pd.DataFrame(mat, index=row_labels, columns=col_labels)
        df.index.name = "G_proto \\ PR_proto"
        f.write(df.to_csv(float_format="%.6g"))
        f.write("\n")

print(f"  CSV 已保存: {csv_path}  (6 个 {NG}×{NP} 矩阵)")

# ── 绘图 ──────────────────────────────────────────────
XX, YY = np.meshgrid(PR_arr, G_arr)

fig, axes = plt.subplots(3, 2, figsize=(14, 14))
fig.suptitle(
    f"Water → {FLUID_MODEL}  |  d = {D*1e3:.0f} mm  "
    f"Lh = {LH*1e3:.0f} mm",
    fontsize=13, fontweight="bold",
)


def _hm(ax, data, title, cbar_label, cmap="viridis", diverging=False):
    """绘制单张热图，diverging=True 时使用双色对称色标。"""
    if diverging:
        vmax = np.nanpercentile(np.abs(data[np.isfinite(data)]), 98) or 1.0
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        im = ax.pcolormesh(XX, YY, data, cmap="RdBu_r", norm=norm,
                           shading="auto")
    else:
        im = ax.pcolormesh(XX, YY, data, cmap=cmap, shading="auto")
    ax.set_xlabel("$P_{proto}$ / $P_c$  [Water]", fontsize=9)
    ax.set_ylabel("$G_{proto}$  [kg m⁻² s⁻¹]", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label=cbar_label, pad=0.02)


# ── 左列：P_model / Pc ─────────────────────────────────
_hm(axes[0, 0], Pk,
    f"Katto  —  $P_{{model}}$ / $P_c$  [{FLUID_MODEL}]",
    "$P_{model}$ / $P_c$",
    cmap="plasma")

_hm(axes[1, 0], Py,
    f"Yang   —  $P_{{model}}$ / $P_c$  [{FLUID_MODEL}]",
    "$P_{model}$ / $P_c$",
    cmap="plasma")

_hm(axes[2, 0], dP,
    r"Diff (Katto $-$ Yang)  $\Delta P_{model}$ / $P_c$",
    r"$\Delta P_{model}$ / $P_c$",
    diverging=True)

# ── 右列：G_model ──────────────────────────────────────
_hm(axes[0, 1], Gk,
    f"Katto  —  $G_{{model}}$  [{FLUID_MODEL}]",
    "$G_{model}$  [kg m⁻² s⁻¹]",
    cmap="viridis")

_hm(axes[1, 1], Gy,
    f"Yang   —  $G_{{model}}$  [{FLUID_MODEL}]",
    "$G_{model}$  [kg m⁻² s⁻¹]",
    cmap="viridis")

_hm(axes[2, 1], dG,
    r"Diff (Katto $-$ Yang)  $\Delta G_{model}$",
    r"$\Delta G_{model}$  [kg m⁻² s⁻¹]",
    diverging=True)

fig.tight_layout()
os.makedirs("results_pic", exist_ok=True)
out = f"results_pic/SolF2F_sweep2D_{FLUID_MODEL}.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"  已保存: {out}")
plt.show()
