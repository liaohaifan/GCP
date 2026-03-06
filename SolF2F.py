"""
SolF2F.py  —  流体-流体模化 (Water → R-134a)

── Katto Law ─────────────────────────────────────────────────
  π₁ = rhog/rhof               → 确定 P_model
  π₂ = Wed = G²d/(rhof·σ)     → 确定 G_model
  Lh/d, dh/hfg=-xi             → 相等（无需计算）

  [d 缩比] d_model ≠ d_proto 时，We_d 两侧各用自身管径：
    G_model = G_proto · √(d_proto/d_model) · √(ρf_m·σ_m / ρf_p·σ_p)

── Yang Law ──────────────────────────────────────────────────
  π₁ = G·μg / (σ·ρf)
  π₂ = (1-xi)²·(ρf-ρg)·μf·hfg·L / (G·d·σ)

  乘积消 G → 匹配量 Φ(P) = (ρf-ρg)·μg·μf·hfg / (ρf·σ²)
           → 确定 P_model（假设几何相似 L/d 相等，d 不出现）
  由 π₁ 相等 → G_model = G_proto · (μg_p·σ_m·ρf_m)/(μg_m·σ_p·ρf_p)
             （π₁ 不含 d，G_model 公式不受 d 缩比影响）
  Lh/d, xi  → 相等（几何相似：Lh_model = Lh_proto · d_model/d_proto）

  [d 缩比] π₂ 验证时两侧分别用各自 d 和 Lh；
           Φ 匹配（确定 P_model）本身不受 d 缩比影响。
"""

import math
from functools import lru_cache

import numpy as np
import CoolProp.CoolProp as CP
from scipy.optimize import brentq


# ========= 内部缓存（不改外部接口） =========

_STATE_CACHE = {}
_PCRIT_CACHE = {}


def _get_state(fluid: str):
    """复用 CoolProp 状态对象，减少 PropsSI 冷启动开销。"""
    st = _STATE_CACHE.get(fluid)
    if st is None:
        st = CP.AbstractState("HEOS", fluid)
        _STATE_CACHE[fluid] = st
    return st


def _pcrit(fluid: str) -> float:
    """缓存临界压力。"""
    Pc = _PCRIT_CACHE.get(fluid)
    if Pc is None:
        Pc = float(CP.PropsSI("Pcrit", fluid))
        _PCRIT_CACHE[fluid] = Pc
    return Pc


@lru_cache(maxsize=8192)
def _sat_tuple(fluid: str, P: float):
    """
    返回饱和物性（tuple, 可缓存）。
    用 AbstractState 提速；必要时对 σ 回退到 PropsSI。
    """
    P = float(P)
    Pc = _pcrit(fluid)
    st = _get_state(fluid)

    # 饱和液
    st.update(CP.PQ_INPUTS, P, 0.0)
    Tsat = float(st.T())
    rhof = float(st.rhomass())
    hf = float(st.hmass())
    muf = float(st.viscosity())
    cpf = float(st.cpmass())
    try:
        sigma = float(st.surface_tension())
    except Exception:
        # 某些工况/工质可能 surface_tension() 抛异常，回退 PropsSI
        sigma = float(CP.PropsSI("I", "P", P, "Q", 0, fluid))

    # 饱和汽
    st.update(CP.PQ_INPUTS, P, 1.0)
    rhog = float(st.rhomass())
    hg = float(st.hmass())
    mug = float(st.viscosity())

    hfg = hg - hf

    return (Pc, Tsat, rhof, rhog, hf, hfg, muf, mug, sigma, cpf)


def sat(fluid, P):
    """返回流体在压力 P(Pa) 下的饱和物性字典。接口不变。"""
    Pc, Tsat, rhof, rhog, hf, hfg, muf, mug, sigma, cpf = _sat_tuple(fluid, float(P))
    return {
        "Pc": Pc,
        "Tsat": Tsat,
        "rhof": rhof,
        "rhog": rhog,
        "hf": hf,
        "hfg": hfg,
        "muf": muf,
        "mug": mug,
        "sigma": sigma,
        "cpf": cpf,
    }


@lru_cache(maxsize=8192)
def _rho_ratio_cached(fluid: str, P: float) -> float:
    s = sat(fluid, float(P))
    return s["rhog"] / s["rhof"]


def _rho_ratio(P, fluid):
    return _rho_ratio_cached(fluid, float(P))


def _yang_phi(P, fluid):
    """Yang Law 匹配量 Φ = (ρf-ρg)·μg·μf·hfg / (ρf·σ²)"""
    s = sat(fluid, float(P))
    # 靠近临界区 sigma -> 0，避免数值炸裂/无意义除零
    if abs(s["sigma"]) < 1e-16:
        return np.nan
    return ((s["rhof"] - s["rhog"]) * s["mug"] * s["muf"] * s["hfg"]
            / (s["rhof"] * s["sigma"]**2))


def _safe_eval(f, P):
    try:
        v = f(P)
        if np.isfinite(v):
            return float(v)
        return np.nan
    except Exception:
        return np.nan


def _rel_err(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def _make_cached_residual(phi_func, target):
    """
    返回带缓存的残差函数 r(P)=phi(P)-target，减少扫描和brentq重复计算。
    """
    cache = {}

    def r(P):
        P = float(P)
        if P in cache:
            return cache[P]
        v = _safe_eval(phi_func, P)
        out = (v - target) if np.isfinite(v) else np.nan
        cache[P] = out
        return out

    return r


def _find_P_monotone(fluid, phi_func, target):
    """
    单调函数求根（Katto）。
    增加 bracket 可达性检查与更清晰的报错信息。
    """
    Pc = _pcrit(fluid)
    lo, hi = Pc * 0.01, Pc * 0.99
    r = _make_cached_residual(phi_func, target)

    flo, fhi = r(lo), r(hi)

    if not (np.isfinite(flo) and np.isfinite(fhi)):
        # 尝试在内部抽样找有效端点
        grid = np.geomspace(lo, hi, 30)
        vals = np.array([r(P) for P in grid])
        finite_idx = np.where(np.isfinite(vals))[0]
        if len(finite_idx) < 2:
            raise ValueError(f"[{fluid}] 单调求根失败：区间内有效物性点不足。")
        lo = float(grid[finite_idx[0]])
        hi = float(grid[finite_idx[-1]])
        flo, fhi = r(lo), r(hi)

    # 端点即命中
    if np.isfinite(flo) and abs(flo) == 0.0:
        return lo
    if np.isfinite(fhi) and abs(fhi) == 0.0:
        return hi

    # 检查是否夹根
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        # 给出可达范围信息（用采样近似）
        grid = np.geomspace(lo, hi, 80)
        phi_vals = np.array([_safe_eval(phi_func, P) for P in grid])
        finite = phi_vals[np.isfinite(phi_vals)]
        if finite.size == 0:
            raise ValueError(f"[{fluid}] 单调求根失败：无法评估 phi(P)。")
        raise ValueError(
            f"[{fluid}] 目标值超出可达范围或未形成夹根区间。\n"
            f"  target = {target:.6g}\n"
            f"  phi_model(扫描近似范围) = [{np.min(finite):.6g}, {np.max(finite):.6g}]"
        )

    return brentq(r, lo, hi, xtol=1.0, rtol=1e-8)


def _dedup_roots(roots, atol=1.0, rtol=1e-9):
    """去重（多个变号区间可能收敛到几乎同一根）。"""
    roots_sorted = sorted(float(x) for x in roots)
    out = []
    for x in roots_sorted:
        if not out:
            out.append(x)
            continue
        if abs(x - out[-1]) <= max(atol, rtol * max(abs(x), abs(out[-1]), 1.0)):
            continue
        out.append(x)
    return out


def _find_P_scan(fluid, phi_func, target, n_scan=120, prefer_P=None, max_scan=960):
    """
    非单调函数：自适应对数扫描 + 收集所有变号区间 + brentq。
    若多根，优先选最接近 prefer_P 的根（若提供）。
    接口兼容原调用；新增参数仅内部使用。
    """
    Pc = _pcrit(fluid)
    lo, hi = Pc * 0.01, Pc * 0.99
    r = _make_cached_residual(phi_func, target)

    last_grid = None
    last_res = None

    ns = max(16, int(n_scan))
    while True:
        P_grid = np.geomspace(lo, hi, ns)
        res = np.array([r(P) for P in P_grid], dtype=float)

        last_grid, last_res = P_grid, res

        roots = []
        sign_intervals = []

        # 1) 精确命中（采样点刚好接近根）
        for i in range(len(P_grid)):
            if np.isfinite(res[i]) and abs(res[i]) == 0.0:
                roots.append(float(P_grid[i]))

        # 2) 变号区间
        for i in range(len(res) - 1):
            a, b = res[i], res[i + 1]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            if a == 0.0 or b == 0.0:
                continue
            if a * b < 0:
                sign_intervals.append((float(P_grid[i]), float(P_grid[i + 1])))

        # 用 brentq 求所有根
        for a, b in sign_intervals:
            try:
                roots.append(brentq(r, a, b, xtol=1.0, rtol=1e-8))
            except ValueError:
                # 极少数情况下端点数值抖动；跳过这个区间继续
                continue

        roots = _dedup_roots(roots)

        if roots:
            if prefer_P is None or not np.isfinite(prefer_P) or prefer_P <= 0:
                return roots[0]

            # 多根时优先选“最接近 prefer_P”的根（用对数距离更稳妥）
            def _score(x):
                try:
                    return abs(math.log(float(x) / float(prefer_P)))
                except Exception:
                    return abs(float(x) - float(prefer_P))

            return min(roots, key=_score)

        # 未找到变号区间：自适应加密扫描
        if ns >= max_scan:
            phi_vals = res + target
            finite_phi = phi_vals[np.isfinite(phi_vals)]
            finite_res = res[np.isfinite(res)]

            if finite_phi.size == 0:
                raise ValueError(
                    f"[{fluid}] 未找到变号区间，且扫描区间内无法稳定评估 phi(P)。"
                )

            # 给出最近点信息，便于判断是“无根”还是“漏根/切触”
            idx_best = int(np.nanargmin(np.abs(res))) if np.any(np.isfinite(res)) else None
            near_msg = ""
            if idx_best is not None and np.isfinite(res[idx_best]):
                near_msg = (
                    f"\n  最近采样点: P={P_grid[idx_best]/1e6:.6f} MPa, "
                    f"phi={phi_vals[idx_best]:.6g}, residual={res[idx_best]:.6g}"
                )

            raise ValueError(
                f"[{fluid}] 未找到变号区间（已扫描到 n={ns}）。\n"
                f"  phi_proto (target) = {target:.6g}\n"
                f"  phi_model 范围     = [{np.nanmin(finite_phi):.6g}, {np.nanmax(finite_phi):.6g}]"
                f"{near_msg}"
            )

        ns = min(max_scan, ns * 2)


def katto_scaling(P_proto, d, Lh, xi, G_proto,
                  fluid_proto="Water", fluid_model="R134a",
                  d_model=None,
                  tol=0.05, verbose=True):
    """Katto Law 模化：rhog/rhof 相等 → P_model；Wed 相等 → G_model。

    Parameters
    ----------
    d_model : float, optional
        模型侧管径 (m)。若提供且不等于 d，则 We_d 等式两侧各用自身管径，
        G_model 包含额外因子 sqrt(d_proto / d_model)；几何相似时
        Lh_model 自动按比例缩放。默认 None（d_model = d，即无缩比）。
    """
    d_proto = d
    if d_model is None:
        d_model = d_proto
    Lh_model = Lh * (d_model / d_proto)   # 几何相似：Lh/d 不变

    p = sat(fluid_proto, P_proto)

    target = _rho_ratio(P_proto, fluid_proto)
    P_model = _find_P_monotone(fluid_model, lambda P: _rho_ratio(P, fluid_model), target)

    m = sat(fluid_model, P_model)

    # We_d_proto = We_d_model
    # G_proto² * d_proto / (ρf_p * σ_p) = G_model² * d_model / (ρf_m * σ_m)
    G_model = G_proto * np.sqrt(d_proto / d_model
                                * m["rhof"] * m["sigma"]
                                / (p["rhof"] * p["sigma"]))

    pi_p = [p["rhog"] / p["rhof"], G_proto**2 * d_proto / (p["rhof"] * p["sigma"])]
    pi_m = [m["rhog"] / m["rhof"], G_model**2 * d_model / (m["rhof"] * m["sigma"])]
    names = ["rhog/rhof", "Wed"]
    errs = {n: _rel_err(vm, vp) for n, vp, vm in zip(names, pi_p, pi_m)}

    if verbose:
        _print_result("Katto", fluid_proto, fluid_model, P_proto, P_model,
                      G_proto, G_model, d_proto, Lh, xi, p, m, names, pi_p, pi_m, tol,
                      d_model=d_model, Lh_model=Lh_model)
    _check_tol(errs, tol, "Katto")
    return {"P_model": P_model, "G_model": G_model,
            "props_p": p, "props_m": m, "rel_err": errs, "tol": tol}


def yang_scaling(P_proto, d, Lh, xi, G_proto,
                 fluid_proto="Water", fluid_model="R134a",
                 d_model=None,
                 tol=0.05, verbose=True):
    """Yang Law 模化：Φ=(ρf-ρg)μgμfhfg/(ρfσ²) 相等 → P_model；π₁ 相等 → G_model。

    Parameters
    ----------
    d_model : float, optional
        模型侧管径 (m)。若提供，则 π₂ 验证时两侧分别使用各自的 d 和 Lh
        （Lh_model 按几何相似自动推算：Lh_model = Lh · d_model/d）。
        π₁ 不含 d，故 G_model 公式不受 d 缩比影响。
        Φ 匹配（确定 P_model）同样不受 d 缩比影响（L/d 在乘积中相消）。
        默认 None（d_model = d，即无缩比）。
    """
    d_proto = d
    if d_model is None:
        d_model = d_proto
    Lh_model = Lh * (d_model / d_proto)   # 几何相似：Lh/d 不变

    p = sat(fluid_proto, P_proto)
    phi_target = _yang_phi(P_proto, fluid_proto)

    # 多根时优选：用 reduced pressure 映射得到一个“物理上更自然”的参考压力
    Pc_model = _pcrit(fluid_model)
    P_pref = (P_proto / p["Pc"]) * Pc_model if p["Pc"] > 0 else None

    P_model = _find_P_scan(fluid_model,
                           lambda P: _yang_phi(P, fluid_model),
                           phi_target,
                           n_scan=120,
                           prefer_P=P_pref,
                           max_scan=960)

    m = sat(fluid_model, P_model)

    # 由 π₁ = G·μg/(σ·ρf) 相等推导（π₁ 不含 d，d 缩比不影响 G_model）
    G_model = G_proto * (p["mug"] / m["mug"]) * (m["sigma"] / p["sigma"]) * (m["rhof"] / p["rhof"])

    pi1 = lambda s, G: G * s["mug"] / (s["sigma"] * s["rhof"])
    # pi2 验证：原型用 d_proto/Lh，模型用 d_model/Lh_model
    pi2_proto = ((1 - xi)**2 * (p["rhof"] - p["rhog"]) * p["muf"]
                 * p["hfg"] * Lh / (G_proto * d_proto * p["sigma"]))
    pi2_model = ((1 - xi)**2 * (m["rhof"] - m["rhog"]) * m["muf"]
                 * m["hfg"] * Lh_model / (G_model * d_model * m["sigma"]))

    pi_p = [pi1(p, G_proto), pi2_proto]
    pi_m = [pi1(m, G_model), pi2_model]
    names = ["π₁=G·μg/(σ·ρf)", "π₂=(1-xi)²…/σ"]
    errs = {n: _rel_err(vm, vp) for n, vp, vm in zip(names, pi_p, pi_m)}

    if verbose:
        _print_result("Yang", fluid_proto, fluid_model, P_proto, P_model,
                      G_proto, G_model, d_proto, Lh, xi, p, m, names, pi_p, pi_m, tol,
                      d_model=d_model, Lh_model=Lh_model)
    _check_tol(errs, tol, "Yang")
    return {"P_model": P_model, "G_model": G_model,
            "props_p": p, "props_m": m, "rel_err": errs, "tol": tol}


def _check_tol(errs: dict, tol: float, law: str):
    """若任意无量纲数相对误差超出 tol，打印警告。"""
    for name, e in errs.items():
        if e > tol:
            print(f"  [警告] {law}: {name} 相对误差 {e*100:.2f}% > tol={tol*100:.1f}%")


def _print_result(law, fp, fm, Pp, Pm, Gp, Gm, d, Lh, xi, p, m,
                  pi_names, pi_p, pi_m, tol,
                  d_model=None, Lh_model=None):
    print(f"\n{'='*60}")
    print(f"  {law} Law  ({fp} → {fm})  tol={tol*100:.1f}%")
    if d_model is None:
        d_model = d
    if Lh_model is None:
        Lh_model = Lh
    _scale = (d_model != d)
    if _scale:
        print(f"  proto: d={d*1e3:.2f}mm  Lh={Lh*1e3:.0f}mm  xi={xi:.3f}")
        print(f"  model: d={d_model*1e3:.2f}mm  Lh={Lh_model*1e3:.0f}mm  (scale={d_model/d:.4g})")
    else:
        print(f"  d={d*1e3:.1f}mm  Lh={Lh*1e3:.0f}mm  xi={xi:.3f}")
    print(f"{'─'*60}")
    print(f"  原型 {fp}:  P={Pp/1e6:.3f} MPa  Tsat={p['Tsat']-273.15:.1f}°C  G={Gp:.2f} kg/m²/s")
    print(f"    ρf={p['rhof']:.2f}  ρg={p['rhog']:.4f}  σ={p['sigma']*1e3:.3f} mN/m  "
          f"μf={p['muf']*1e6:.2f} μPa·s  hfg={p['hfg']/1e3:.1f} kJ/kg")
    print(f"  模化 {fm}:  P={Pm/1e6:.4f} MPa  Tsat={m['Tsat']-273.15:.1f}°C  G={Gm:.4f} kg/m²/s")
    print(f"    ρf={m['rhof']:.2f}  ρg={m['rhog']:.4f}  σ={m['sigma']*1e3:.3f} mN/m  "
          f"μf={m['muf']*1e6:.2f} μPa·s  hfg={m['hfg']/1e3:.1f} kJ/kg")
    print(f"{'─'*60}")
    print(f"  {'无量纲数':<22} {'原型':>12} {'模化':>12} {'误差':>9}  {'':>4}")
    for name, vp, vm in zip(pi_names, pi_p, pi_m):
        e = _rel_err(vm, vp)
        flag = "  *** 超限" if e > tol else ""
        print(f"  {name:<22} {vp:>12.5g} {vm:>12.5g} {e*100:>8.2e}%{flag}")
    print(f"{'='*60}")


# ── 示例 ───────────────────────────────────────────────────────
if __name__ == "__main__":
    kw = dict(P_proto=5.0e6, d=10e-3, Lh=100e-3, xi=-0.1, G_proto=1000.0)
    katto_scaling(**kw)
    yang_scaling(**kw)