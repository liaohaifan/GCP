import os
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

# 判定为"不确定区域"的 mask 值集合
_UNCERTAIN_MASK_VALUES = {1, 4}


class GroeneveldLUT:
    def __init__(self, csv_path, bounds_error=True, mask_path=None):
        # 固定格式：第1行表头，前2列分别是 P 和 G，后面列名就是 x 节点
        df = pd.read_csv(csv_path).dropna(how="all")

        p_col, g_col = df.columns[:2]
        x_cols = df.columns[2:]

        # 转数值（空行/分隔行会变成 NaN，后面过滤掉）
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce")
        df[g_col] = pd.to_numeric(df[g_col], errors="coerce")
        df[x_cols] = df[x_cols].apply(pd.to_numeric, errors="coerce")

        df = df.dropna(subset=[p_col, g_col])

        # 三个坐标轴
        self.p = np.sort(df[p_col].unique())                        # Pressure axis
        self.x = np.array([float(c) for c in x_cols], dtype=float)  # Quality axis

        # 假设每个压力块的 G 节点相同（按你的固定格式成立）
        self.g = (
            df[df[p_col] == self.p[0]]
            .sort_values(g_col)[g_col]
            .to_numpy(dtype=float)
        )

        # 组装 3D 网格: shape = (nP, nG, nX)
        self.chf = np.stack([
            df[df[p_col] == p]
            .sort_values(g_col)[x_cols]
            .to_numpy(dtype=float)
            for p in self.p
        ], axis=0)

        # 三线性插值器
        self._interp = RegularGridInterpolator(
            (self.p, self.g, self.x),
            self.chf,
            method="linear",
            bounds_error=bounds_error,
            fill_value=np.nan,
        )

        # ── 加载不确定度 mask ────────────────────────────────────────────
        self._mask = None  # shape = (nP, nG, nX)，与 self.chf 相同
        if mask_path is not None:
            self._load_mask(mask_path)
        else:
            # 自动探测：与 LUT 同目录，文件名加 _mask 后缀
            _auto = os.path.splitext(csv_path)[0] + "_mask.csv"
            if os.path.isfile(_auto):
                self._load_mask(_auto)

    # ------------------------------------------------------------------
    # Mask 相关方法
    # ------------------------------------------------------------------

    def _load_mask(self, mask_path):
        """按与 LUT 相同的格式读取 mask CSV，组装为 3D 浮点数组。"""
        df = pd.read_csv(mask_path).dropna(how="all")
        p_col, g_col = df.columns[:2]
        x_cols = df.columns[2:]

        df[p_col] = pd.to_numeric(df[p_col], errors="coerce")
        df[g_col] = pd.to_numeric(df[g_col], errors="coerce")
        df[x_cols] = df[x_cols].apply(pd.to_numeric, errors="coerce")
        df = df.dropna(subset=[p_col, g_col])

        self._mask = np.stack([
            df[df[p_col] == p]
            .sort_values(g_col)[x_cols]
            .to_numpy(dtype=float)
            for p in self.p
        ], axis=0)
        print(f"  [GroeneveldLUT] 已加载不确定度 mask: {mask_path}")

    def _corner_indices(self, p, g, x):
        """
        返回三线性插值所用的 8 个角点索引下界 (ip, ig, ix)。
        结果已 clip 至有效范围 [0, n-2]，配合 +1 取上界不越界。
        """
        ip = int(np.clip(np.searchsorted(self.p, p) - 1, 0, len(self.p) - 2))
        ig = int(np.clip(np.searchsorted(self.g, g) - 1, 0, len(self.g) - 2))
        ix = int(np.clip(np.searchsorted(self.x, x) - 1, 0, len(self.x) - 2))
        return ip, ig, ix

    def check_trustworthy(self, p, g, x):
        """
        判断点 (p, g, x) 处的插值是否可信。

        规则：若三线性插值所用的全部 8 个角点在 mask 中均为不确定值
        （1 或 4），则认为预测不可信，返回 0；
        只要有至少一个角点不在不确定区域，返回 1（可信）。
        若未加载 mask，返回 None。

        参数
        ----
        p, g, x : float
            与 lookup() 相同的单位（MPa / kg·m⁻²·s⁻¹ / —）

        返回
        ----
        int | None : 1 = 可信，0 = 不可信，None = 无 mask
        """
        if self._mask is None:
            return None

        ip, ig, ix = self._corner_indices(p, g, x)
        np_max = len(self.p) - 1
        ng_max = len(self.g) - 1
        nx_max = len(self.x) - 1

        for dp in range(2):
            for dg in range(2):
                for dx in range(2):
                    val = self._mask[
                        min(ip + dp, np_max),
                        min(ig + dg, ng_max),
                        min(ix + dx, nx_max),
                    ]
                    if int(round(val)) not in _UNCERTAIN_MASK_VALUES:
                        return 1   # 至少一个角点不在不确定区域 → 可信
        return 0   # 全部 8 个角点均在不确定区域 → 不可信

    # ------------------------------------------------------------------
    # 原有查询接口（不变）
    # ------------------------------------------------------------------

    def lookup(self, p, g, x):
        """标量查询，返回 CHF [kW/m²]（8 mm 参考管）"""
        return float(self._interp([[p, g, x]])[0])

    def lookup_many(self, points):
        """
        批量查询: points = [[p,g,x], [p,g,x], ...]
        返回 np.ndarray
        """
        points = np.asarray(points, dtype=float)
        return self._interp(points)


class CHFModel:
    """
    基于已有 LUT 插值器（lut.lookup(p, g, x)）封装：
    1) d != 8 mm 的局部条件预测
    2) 输入 xin 的 HBM 迭代预测

    两个方法的返回 dict 均包含 trustworthy 字段：
      1 = 可信，0 = 不可信，None = 未加载 mask
    """

    def __init__(self, lut):
        self.lut = lut  # GroeneveldLUT 实例

    @staticmethod
    def _diameter_factor(d_mm: float) -> float:
        # 文献修正：(D/8)^(-1/2)，D 用 mm（与文献 reference 8 mm 一致）
        return (d_mm / 8.0) ** (-0.5)

    def chf_from_xlocal(self, p_mpa, g_kgm2s, x_local, d_mm=8.0):
        """
        局部条件法（DSM）
        输入: P [MPa], G [kg/m²s], 局部干度 x [-], 管径 d [mm]
        输出: dict
          q_chf_kwm2  : CHF [kW/m²]
          trustworthy : 1=可信 / 0=不可信 / None=无mask
        """
        q8 = self.lut.lookup(p_mpa, g_kgm2s, x_local)
        q_chf = q8 * self._diameter_factor(d_mm)
        trustworthy = self.lut.check_trustworthy(p_mpa, g_kgm2s, x_local)
        return {"q_chf_kwm2": q_chf, "trustworthy": trustworthy}

    @staticmethod
    def _x_local_from_xin(x_in, q_kwm2, g_kgm2s, hfg_kjkg, d_mm, lh_m):
        """
        热平衡关系（HBM 中用）
        x_local = x_in + 4*q*Lh/(G*hfg*D)

        单位约定：
        - q:    kW/m²
        - G:    kg/m²s
        - hfg:  kJ/kg
        - d_mm: mm
        - lh_m: m
        """
        d_m = d_mm * 1e-3
        return x_in + 4.0 * q_kwm2 * lh_m / (g_kgm2s * hfg_kjkg * d_m)

    def chf_from_xin(
        self,
        p_mpa,
        g_kgm2s,
        x_in,
        d_mm,
        lh_m,
        hfg_kjkg,
        q0_kwm2=500.0,
        tol_rel=1e-4,
        max_iter=1000,
        return_history=False,
    ):
        """
        入口条件法（HBM）
        输入:
          p_mpa, g_kgm2s
          x_in     : 入口热力学干度（可为负，代表入口欠热）
          d_mm     : 管径 [mm]
          lh_m     : 加热长度 [m]
          hfg_kjkg : 对应压力下汽化潜热 [kJ/kg]
          q0_kwm2  : 迭代初值（默认 500 kW/m²）
        输出 dict:
          q_chf_kwm2  : 收敛 CHF [kW/m²]
          x_local     : 收敛时局部干度
          n_iter      : 迭代次数
          converged   : bool
          trustworthy : 1=可信 / 0=不可信 / None=无mask（基于收敛时的 x_local）
          history     : 可选，迭代历史列表
        """
        fac_d = self._diameter_factor(d_mm)

        def F(q_for_x):
            x_local = self._x_local_from_xin(x_in, q_for_x, g_kgm2s, hfg_kjkg, d_mm, lh_m)
            q8 = self.lut.lookup(p_mpa, g_kgm2s, x_local)
            return q8 * fac_d, x_local

        q_prev = float(q0_kwm2)
        # 初始化 x_new，防止迭代一次都未完成时变量未定义
        x_new = self._x_local_from_xin(x_in, q_prev, g_kgm2s, hfg_kjkg, d_mm, lh_m)
        hist = []

        for i in range(1, max_iter + 1):
            # 1) 用 q_prev 算一次
            q_pred_1, x1 = F(q_prev)

            # 2) 按文献做"平均热流"再算一次局部干度和 CHF
            q_avg = 0.5 * (q_prev + q_pred_1)
            q_new, x_new = F(q_avg)

            err_rel = abs(q_new - q_prev) / max(abs(q_new), 1.0)

            if return_history:
                hist.append({
                    "iter": i,
                    "q_prev": q_prev,
                    "q_pred_1": q_pred_1,
                    "q_avg": q_avg,
                    "q_new": q_new,
                    "x1": x1,
                    "x_new": x_new,
                    "err_rel": err_rel,
                })

            if err_rel < tol_rel:
                out = {
                    "q_chf_kwm2": q_new,
                    "x_local": x_new,
                    "n_iter": i,
                    "converged": True,
                    "trustworthy": self.lut.check_trustworthy(p_mpa, g_kgm2s, x_new),
                }
                if return_history:
                    out["history"] = hist
                return out

            q_prev = q_new

        out = {
            "q_chf_kwm2": q_prev,
            "x_local": x_new,
            "n_iter": max_iter,
            "converged": False,
            "trustworthy": self.lut.check_trustworthy(p_mpa, g_kgm2s, x_new),
        }
        if return_history:
            out["history"] = hist
        return out
