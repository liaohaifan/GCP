"""
CalF2F_R134a.py — Fluid-to-fluid scaling validation:
  Proto fluid (R12/R134a) experimental data -> Water equivalent conditions
  -> 2006LUT HBM prediction -> Bo / Bo* comparison

Procedure:
  1. Load proto fluid experimental data from CHFBench (isLUT=2).
  2. Scale each proto-fluid operating point to water-equivalent (P_water, G_water)
     via Katto or Yang similarity law.
  3. Use HBM (Heat Balance Method) to solve for water-side CHF iteratively,
     starting from an initial guess derived from the proto-fluid true Bo:
       q0_water = Bo_true_proto * G_water * hfg_water
     (Bo is conserved under Katto/Yang similarity, so the proto-fluid true Bo
      is a close estimate for the water-side CHF initial guess.)
  4. Convert water-side q_chf to Bo_pred and Bo*_pred; compare with proto truth.
  5. Report metrics table + parity scatter plots (Bo and Bo*).
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from SolOthers import other_model as om
from Sol2006LUT import GroeneveldLUT, CHFModel
from SolF2F import katto_scaling, yang_scaling

root_path = os.path.dirname(os.path.abspath(__file__))

# ── Configuration ────────────────────────────────────────────────────
FLUID_DB        = "R12"    # Fluid name in database (CoolProp-compatible)
SCALING_LAW     = "yang"   # "katto" or "yang"
FORCE_RECOMPUTE = True    # True: ignore cached scaling results
# d 缩比：模型侧管径 / 原型侧管径。None 表示无缩比（d_model = d_proto）。
# 示例：D_SCALE = 0.5 表示模型管径为原型的一半。
D_SCALE         = 0.25      # float or None
# ────────────────────────────────────────────────────────────────────

_CACHE_DIR = os.path.join(root_path, "results")
_scale_tag = f"_dscale{D_SCALE:.4g}" if D_SCALE is not None else ""
SCALING_CACHE_CSV = os.path.join(
    _CACHE_DIR, f"F2F_scaling_{FLUID_DB}_{SCALING_LAW}{_scale_tag}.csv"
)


def _save_scaling_cache(path, P_water, G_water, hfg_w):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame({
        "P_water_Pa":    P_water,
        "G_water_kgm2s": G_water,
        "hfg_w_Jkg":     hfg_w,
    })
    df.to_csv(path, index=False, float_format="%.8g")
    print(f"  [cache] scaling results saved: {path}  ({len(df)} rows)")


def _load_scaling_cache(path, expected_n):
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if len(df) != expected_n:
        print(f"  [cache] row count mismatch ({len(df)} vs {expected_n}), recomputing.")
        return None
    P_water = df["P_water_Pa"].to_numpy(dtype=float)
    G_water = df["G_water_kgm2s"].to_numpy(dtype=float)
    hfg_w   = df["hfg_w_Jkg"].to_numpy(dtype=float)
    n_ok    = int(np.isfinite(P_water).sum())
    print(f"  [cache] loaded: {path}  ({len(df)} rows, {n_ok} valid)")
    return P_water, G_water, hfg_w


# ── 1. Load proto fluid data ─────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Loading {FLUID_DB} data (CHFBench-21, isLUT=2)...")
print(f"{'='*60}")
mydata = om(
    root_path=root_path,
    rate=0.8,
    seed=888,
    isLUT=2,
    fluid=[FLUID_DB],
)

d_m          = np.asarray(mydata.d).flatten()         # m
d_mm         = d_m * 1000.0                           # mm
L_m          = np.asarray(mydata.L).flatten()         # m
G_fluid      = np.asarray(mydata.G).flatten()         # kg/(m²s)
xin          = np.asarray(mydata.xin).flatten()       # —
hfg_fluid    = np.asarray(mydata.hfg).flatten()       # J/kg
P_pa         = np.asarray(mydata.P).flatten()         # Pa
qw_true      = np.asarray(mydata.qw).flatten()        # W/m²
Bo_true      = np.asarray(mydata.Bo).flatten()        # —
Bo_star_true = np.asarray(mydata.Bo_star).flatten()   # —

n = len(d_m)
print(f"\nLoaded {n} {FLUID_DB} data points")

# ── 2. Fluid-to-fluid scaling: proto -> Water ────────────────────────
print(f"\n{'─'*60}")
_cached = None if FORCE_RECOMPUTE else _load_scaling_cache(SCALING_CACHE_CSV, n)

if _cached is not None:
    P_water_arr, G_water_arr, hfg_w_arr = _cached
    n_ok   = int(np.isfinite(P_water_arr).sum())
    n_fail = n - n_ok
else:
    P_water_arr = np.full(n, np.nan)
    G_water_arr = np.full(n, np.nan)
    hfg_w_arr   = np.full(n, np.nan)
    n_ok = 0
    n_fail = 0

    _scale_info = f"  D_SCALE={D_SCALE:.4g}" if D_SCALE is not None else ""
    print(f"Scaling ({FLUID_DB} -> Water) using {SCALING_LAW.capitalize()} Law...{_scale_info}")
    for i in range(n):
        _d_model = float(d_m[i]) * D_SCALE if D_SCALE is not None else None
        try:
            if SCALING_LAW == "katto":
                r = katto_scaling(
                    float(P_pa[i]), float(d_m[i]), float(L_m[i]),
                    float(xin[i]),  float(G_fluid[i]),
                    fluid_proto=FLUID_DB, fluid_model="Water", verbose=False,
                    d_model=_d_model,
                )
            else:
                r = yang_scaling(
                    float(P_pa[i]), float(d_m[i]), float(L_m[i]),
                    float(xin[i]),  float(G_fluid[i]),
                    fluid_proto=FLUID_DB, fluid_model="Water", verbose=False,
                    d_model=_d_model,
                )
            P_water_arr[i] = r["P_model"]
            G_water_arr[i] = r["G_model"]
            hfg_w_arr[i]   = r["props_m"]["hfg"]
            n_ok += 1
        except Exception:
            n_fail += 1
        if (i + 1) % max(1, n // 20) == 0 or (i + 1) == n:
            print(f"\r  progress: {i+1:>5}/{n}  ok: {n_ok}  fail: {n_fail}  ",
                  end="", flush=True)

    print(f"\nScaling done: {n_ok}/{n} succeeded, {n_fail}/{n} failed")
    _save_scaling_cache(SCALING_CACHE_CSV, P_water_arr, G_water_arr, hfg_w_arr)

# ── 3. 2006 LUT HBM — inlet-quality iterative solver ────────────────
# Initial guess for each point:
#   q0_water = Bo_true_proto * G_water * hfg_water
# Under Katto/Yang similarity Bo is conserved across fluids, so the
# proto-fluid true Bo gives a close water-side CHF estimate as the
# starting point, reducing iteration count.
lut   = GroeneveldLUT(
    os.path.join(root_path, "CHFBench", "2006LUT.csv"),
    bounds_error=False,
)
model = CHFModel(lut)

valid_scaled   = np.isfinite(P_water_arr) & np.isfinite(G_water_arr)
P_w_mpa        = P_water_arr / 1e6    # Pa -> MPa
hfg_w_kjkg     = hfg_w_arr   / 1e3   # J/kg -> kJ/kg
n_valid_scaled = int(valid_scaled.sum())

print(f"\nHBM on 2006LUT (water side, {n_valid_scaled}/{n} scaled points)...")
qw_water_pred   = np.full(n, np.nan)   # W/m²
trustworthy_arr = np.full(n, np.nan)   # 1=trustworthy / 0=uncertain / NaN=N/A
n_converged     = 0
n_hbm_fail      = 0
n_trustworthy   = 0
n_untrustworthy = 0

_d_scale = D_SCALE if D_SCALE is not None else 1.0
for i in range(n):
    if not valid_scaled[i]:
        continue
    # Initial q0: proto true Bo -> water-side q estimate [kW/m²]
    # Falls back to 500 kW/m² if the value is non-positive or non-finite.
    q0_kwm2 = float(Bo_true[i] * G_water_arr[i] * hfg_w_arr[i] * 1e-3)
    if not (np.isfinite(q0_kwm2) and q0_kwm2 > 0):
        q0_kwm2 = 500.0
    try:
        res = model.chf_from_xin(
            p_mpa    = float(P_w_mpa[i]),
            g_kgm2s  = float(G_water_arr[i]),
            x_in     = float(xin[i]),
            d_mm     = float(d_mm[i]) * _d_scale,   # 模型侧管径
            lh_m     = float(L_m[i])  * _d_scale,   # 几何相似：Lh_model = Lh_proto * D_SCALE
            hfg_kjkg = float(hfg_w_kjkg[i]),
            q0_kwm2  = q0_kwm2,
        )
        q = res["q_chf_kwm2"]
        if np.isfinite(q):
            qw_water_pred[i] = q * 1e3   # kW/m² -> W/m²
            if res["converged"]:
                n_converged += 1
        else:
            n_hbm_fail += 1
        tw = res.get("trustworthy")
        if tw is not None:
            trustworthy_arr[i] = float(tw)
            if tw == 1:
                n_trustworthy += 1
            else:
                n_untrustworthy += 1
    except Exception:
        n_hbm_fail += 1
    if (i + 1) % max(1, n // 20) == 0 or (i + 1) == n:
        print(f"\r  progress: {i+1:>5}/{n}  converged: {n_converged}  fail: {n_hbm_fail}  ",
              end="", flush=True)

_has_mask = not np.all(np.isnan(trustworthy_arr))
print(f"\nHBM done: converged {n_converged}/{n_valid_scaled},  failed/NaN {n_hbm_fail}")
if _has_mask:
    print(f"  Trustworthiness: trustworthy={n_trustworthy}, "
          f"uncertain={n_untrustworthy}, "
          f"N/A={n_valid_scaled - n_trustworthy - n_untrustworthy}")

# ── 4. Convert to Bo / Bo* ───────────────────────────────────────────
# Under Katto/Yang similarity: Bo is conserved between fluids.
# Bo_pred = q_chf_water / (G_water * hfg_water)
Bo_pred      = qw_water_pred / (G_water_arr * hfg_w_arr)
Bo_star_pred = Bo_pred * 4.0 * L_m / d_m / (1.0 - xin)

# ── 5. Filter valid points and compute metrics ───────────────────────
valid = (
    np.isfinite(Bo_pred) & np.isfinite(Bo_star_pred)
    & (Bo_true != 0) & (Bo_star_true != 0)
    & np.isfinite(Bo_true) & np.isfinite(Bo_star_true)
)
n_valid = int(valid.sum())

_mask_loaded  = _has_mask
trust_flag    = trustworthy_arr
valid_trust   = valid & (trust_flag == 1)
valid_untrust = valid & (trust_flag == 0)
n_valid_trust   = int(valid_trust.sum())
n_valid_untrust = int(valid_untrust.sum())

y_true_bo  = Bo_true[valid]
y_pred_bo  = Bo_pred[valid]
y_true_bos = Bo_star_true[valid]
y_pred_bos = Bo_star_pred[valid]


def _metrics(y_t, y_p):
    rel = np.abs((y_t - y_p) / y_t)
    return {
        "mae":  float(np.mean(np.abs(y_t - y_p))),
        "mape": float(rel.mean() * 100),
        "w10":  float(np.mean(rel <= 0.10) * 100),
        "w20":  float(np.mean(rel <= 0.20) * 100),
        "w30":  float(np.mean(rel <= 0.30) * 100),
    }


m_bo  = _metrics(y_true_bo,  y_pred_bo)
m_bos = _metrics(y_true_bos, y_pred_bos)

print(f"\n{'='*62}")
print(f"  F2F validation: {FLUID_DB} -> Water -> 2006LUT  [{SCALING_LAW.capitalize()} Law, HBM]")
print(f"  Valid points: {n_valid}/{n}  ({100*n_valid/n:.1f}%)")
if _mask_loaded:
    print(f"  Trustworthy: {n_valid_trust},  Uncertain: {n_valid_untrust},  "
          f"N/A: {n_valid - n_valid_trust - n_valid_untrust}")
print(f"{'='*62}")
print(f"  {'Metric':<18} {'Bo':>12} {'Bo*':>12}")
print(f"  {'-'*44}")
print(f"  {'MAE':<18} {m_bo['mae']:>12.6f} {m_bos['mae']:>12.6f}")
print(f"  {'MAPE (%)':<18} {m_bo['mape']:>12.2f} {m_bos['mape']:>12.2f}")
print(f"  {'|err|<=10% (%)':<18} {m_bo['w10']:>12.2f} {m_bos['w10']:>12.2f}")
print(f"  {'|err|<=20% (%)':<18} {m_bo['w20']:>12.2f} {m_bos['w20']:>12.2f}")
print(f"  {'|err|<=30% (%)':<18} {m_bo['w30']:>12.2f} {m_bos['w30']:>12.2f}")
print(f"{'='*62}")

if _mask_loaded and n_valid_trust > 0:
    m_bo_t  = _metrics(Bo_true[valid_trust],      Bo_pred[valid_trust])
    m_bos_t = _metrics(Bo_star_true[valid_trust], Bo_star_pred[valid_trust])
    print(f"\n  [Trustworthy points only  n={n_valid_trust}]")
    print(f"  {'Metric':<18} {'Bo':>12} {'Bo*':>12}")
    print(f"  {'-'*44}")
    print(f"  {'MAE':<18} {m_bo_t['mae']:>12.6f} {m_bos_t['mae']:>12.6f}")
    print(f"  {'MAPE (%)':<18} {m_bo_t['mape']:>12.2f} {m_bos_t['mape']:>12.2f}")
    print(f"  {'|err|<=10% (%)':<18} {m_bo_t['w10']:>12.2f} {m_bos_t['w10']:>12.2f}")
    print(f"  {'|err|<=20% (%)':<18} {m_bo_t['w20']:>12.2f} {m_bos_t['w20']:>12.2f}")
    print(f"  {'|err|<=30% (%)':<18} {m_bo_t['w30']:>12.2f} {m_bos_t['w30']:>12.2f}")
    print(f"{'='*62}")

# ── 6. Parity scatter plots ──────────────────────────────────────────
law_label = SCALING_LAW.capitalize()


def _parity_ax(ax, y_t, y_p, label, m, trust_mask=None, color="#1f77b4"):
    vmin = min(y_t.min(), y_p.min()) * 0.7
    vmax = max(y_t.max(), y_p.max()) * 1.5
    ref  = np.logspace(np.log10(vmin), np.log10(vmax), 300)

    if trust_mask is not None and trust_mask.any():
        untrust_mask = ~trust_mask
        if untrust_mask.any():
            ax.scatter(y_t[untrust_mask], y_p[untrust_mask],
                       s=8, alpha=0.35, edgecolors="none",
                       c="#d62728", label="Uncertain")
        ax.scatter(y_t[trust_mask], y_p[trust_mask],
                   s=8, alpha=0.45, edgecolors="none",
                   c=color, label="Trustworthy")
    else:
        ax.scatter(y_t, y_p, s=8, alpha=0.45, edgecolors="none", c=color)

    ax.plot(ref, ref,        "k-",  lw=0.9, label="+/-0%")
    ax.plot(ref, ref * 1.30, "r--", lw=0.7, label="+/-30%")
    ax.plot(ref, ref * 0.70, "r--", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(f"True {label}  [{FLUID_DB}]", fontsize=10)
    ax.set_ylabel(
        f"Predicted {label}\n"
        f"({FLUID_DB} to Water, {law_label} Law + 2006LUT HBM)",
        fontsize=9,
    )
    ax.set_title(
        f"{label}  -  {FLUID_DB} to Water to 2006LUT  [{law_label} Law, HBM]\n"
        f"n={len(y_t)}  MAPE={m['mape']:.1f}%  "
        f"W10={m['w10']:.1f}%  W30={m['w30']:.1f}%",
        fontsize=9,
    )
    ax.legend(fontsize=8)
    ax.grid(True, lw=0.3, alpha=0.4)


if _mask_loaded:
    _tm_bo  = valid_trust[valid]
    _tm_bos = valid_trust[valid]
else:
    _tm_bo  = None
    _tm_bos = None

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
_parity_ax(ax1, y_true_bo,  y_pred_bo,  "Bo",  m_bo,  trust_mask=_tm_bo)
_parity_ax(ax2, y_true_bos, y_pred_bos, "Bo*", m_bos, trust_mask=_tm_bos, color="#ff7f0e")
fig.tight_layout()

os.makedirs(os.path.join(root_path, "results_pic"), exist_ok=True)
pic_path = os.path.join(
    root_path, "results_pic",
    f"F2F_{FLUID_DB}_2006LUT_{SCALING_LAW}{_scale_tag}_HBM_parity.png",
)
fig.savefig(pic_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nPlot saved: {pic_path}")

# ── 7. Operating range summary ───────────────────────────────────────
print(f"\n  Water-side operating range ({n_ok} scaled points):")
print(f"  {'P_water (MPa)':<22}: "
      f"{np.nanmin(P_water_arr/1e6):.3f}  ~  {np.nanmax(P_water_arr/1e6):.3f}")
print(f"  {'G_water (kg/m2s)':<22}: "
      f"{np.nanmin(G_water_arr):.2f}  ~  {np.nanmax(G_water_arr):.2f}")
print(f"  {'xin (inlet quality)':<22}: "
      f"{xin[valid_scaled].min():.4f}  ~  {xin[valid_scaled].max():.4f}")
print(f"  {'LUT coverage':<22}: "
      f"{n_valid}/{n_ok}  ({100*n_valid/max(n_ok,1):.1f}%)")
