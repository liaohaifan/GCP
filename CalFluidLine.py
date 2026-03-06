"""
CalFluidLine.py

基于 CoolProp 查询指定流体在不同约化压力 P_r (= P_sat / P_c) 下的
饱和物性，并计算无量纲数。

物性列名（与 matrixeval_f.py 一致，去除 dRhodP / dTsatdP）：
    [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
     9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g]

其中：
    CoolProp 查询: rhof, rhog, drho, muf, mug, hfg, cpf, cpg, kf, kg, eta
    用户给定工况: d, L, dh, g, G

无量纲数系数指定方式与 matrixeval_f.py 的 DIMENSIONLESS_DEFS 一致，
使用 {物性名称: 指数} 的声明式字典。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Union

import numpy as np

try:
    import CoolProp.CoolProp as CP
except ImportError:
    raise ImportError("需要安装 CoolProp: pip install CoolProp")


# =============================================================================
# 从实验 CSV 提取各流体的 P_r 范围
# =============================================================================

def load_exp_Pr_ranges(root_path: str, isLUT: int = 3) -> Dict[str, tuple]:
    """
    读取实验数据 CSV，提取每种流体的 P/Pc (P_r) 范围。

    CSV 结构（与 dataExp.py 一致）：
        第 1 列: Fluid, 第 9 列(index=8): P/Pc

    Args:
        root_path: 项目根路径（包含 CHFBench/csv/ 子目录）
        isLUT: 数据集选择 (3=全部, 2=仅 YK, 1=仅 LUT)

    Returns:
        {fluid_name_lower: (Pr_min, Pr_max)} 字典
    """
    import pandas as pd

    csv_dir = os.path.join(root_path, "CHFBench", "csv")
    name1 = os.path.join(csv_dir, "table-2006-250313-origin-noname.csv")
    name2 = os.path.join(csv_dir, "YK-250806-origin.csv")

    def _read(path):
        try:
            return pd.read_csv(path, skiprows=[1], encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(path, skiprows=[1], encoding="latin1")

    frames = []
    if isLUT in (1, 3) and os.path.isfile(name1):
        frames.append(_read(name1))
    if isLUT in (2, 3) and os.path.isfile(name2):
        frames.append(_read(name2))

    if not frames:
        print("[load_exp_Pr_ranges] 未找到实验数据 CSV")
        return {}

    df = pd.concat(frames, ignore_index=True)

    # 列名: Fluid, P/Pc
    df["Fluid_lower"] = df["Fluid"].astype(str).str.strip().str.lower()
    df["P/Pc"] = pd.to_numeric(df["P/Pc"], errors="coerce")
    df = df.dropna(subset=["P/Pc"])

    result: Dict[str, tuple] = {}
    for fluid, grp in df.groupby("Fluid_lower"):
        pr_min = grp["P/Pc"].min()
        pr_max = grp["P/Pc"].max()
        result[fluid] = (float(pr_min), float(pr_max))

    print(f"[load_exp_Pr_ranges] 加载 {len(result)} 种流体的 P_r 范围:")
    for fname, (lo, hi) in sorted(result.items()):
        print(f"  {fname:20s}: P_r ∈ [{lo:.5f}, {hi:.5f}]")
    return result


class FluidLine:
    """
    查询指定流体在 P_r = P/Pc 从 a 到 b 变化时的饱和物性，并计算无量纲数。

    示例用法：
        >>> fl = FluidLine(
        ...     fluid="Water",
        ...     Pr_range=(0.01, 0.9),
        ...     n_points=200,
        ...     d=0.008, L=1.0, dh=0.008, g=9.81, G=1000.0,
        ... )
        >>> fl.print_summary()
        >>> df = fl.to_dataframe()
    """

    # =========================================================================
    # 16 个物性列名称（与 matrixeval_f 一致，去除 dRhodP, dTsatdP）
    # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
    #  9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g]
    # =========================================================================
    PROP_NAMES = [
        "d", "L", "rhof", "rhog", "drho", "muf", "mug", "hfg", "dh",
        "cpf", "cpg", "kf", "kg", "eta", "G", "g",
    ]

    # =========================================================================
    # 无量纲数定义表：使用 {物性名称: 指数} 的声明式定义（与 matrixeval_f 一致）
    # =========================================================================
    DIMENSIONLESS_DEFS: Dict[str, dict] = {
        "L_d":       {"formula": {"L": 1, "d": -1},                                    "desc": "L/d"},
        "rhog_rhof": {"formula": {"rhog": 1, "rhof": -1},                              "desc": "rhog/rhof"},
        "drho_rhof": {"formula": {"drho": 1, "rhof": -1},                              "desc": "drho/rhof"},
        "mug_muf":   {"formula": {"mug": 1, "muf": -1},                                "desc": "mug/muf"},
        "dh_hfg":    {"formula": {"dh": 1, "hfg": -1},                                 "desc": "dh/hfg"},
        "cpg_cpf":   {"formula": {"cpg": 1, "cpf": -1},                                "desc": "cpg/cpf"},
        "kg_kf":     {"formula": {"kg": 1, "kf": -1},                                  "desc": "kg/kf"},
        "Ar":        {"formula": {"d": 3, "rhof": 1, "drho": 1, "muf": -2, "g": 1},    "desc": "Ar"},
        "Eo":        {"formula": {"d": 2, "drho": 1, "eta": -1, "g": 1},               "desc": "Eo"},
        "Fr":        {"formula": {"d": -0.5, "rhof": -1, "G": 1, "g": -0.5},           "desc": "Fr"},
        "La":        {"formula": {"d": 1, "rhof": 1, "muf": -2, "eta": 1},             "desc": "La"},
        "Mo":        {"formula": {"rhof": -1, "muf": 4, "eta": -3, "g": 1},            "desc": "Mo"},
        "Prf":       {"formula": {"muf": 1, "cpf": 1, "kf": -1},                       "desc": "Prf"},
        "Prg":       {"formula": {"mug": 1, "cpg": 1, "kg": -1},                       "desc": "Prg"},
        "Pef":       {"formula": {"d": 1, "cpf": 1, "kf": -1, "G": 1},                 "desc": "Pef"},
        "Peg":       {"formula": {"d": 1, "cpg": 1, "kg": -1, "G": 1},                 "desc": "Peg"},
        "Ref":       {"formula": {"d": 1, "muf": -1, "G": 1},                          "desc": "Ref"},
        "Reg":       {"formula": {"d": -1, "mug": 1, "G": -1},                         "desc": "Reg"},
        "Wed":       {"formula": {"d": 1, "rhof": -1, "eta": -1, "G": 2},              "desc": "Wed"},
        "WeL":       {"formula": {"L": 1, "rhof": -1, "eta": -1, "G": 2},              "desc": "WeL"},
        "Lh/d*rhog/rhof": {"formula": {"L": 1, "rhof": -1, "d": -1, "rhog": 1},       "desc": "L/d*rhog/rhof"},
    }

    def __init__(
        self,
        fluid: str,
        Pr_range: tuple,
        n_points: int = 100,
        *,
        d: float,
        L: float,
        dh_hfg: float,
        g: float = 9.81,
        G: float,
        exp_name: Optional[str] = None,
    ):
        """
        初始化流体物性线查询器。

        Args:
            fluid: CoolProp 流体名称，如 "Water", "R134a", "CO2", "R410A" 等
            Pr_range: (a, b) 约化压力范围, 0 < a < b < 1
            n_points: P_r 等距取点数
            d:  管径 [m]
            L:  加热长度 [m]
            dh_hfg: dh/hfg 的比值（无量纲），dh = dh_hfg * hfg，随压力变化
            g:  重力加速度 [m/s^2]，默认 9.81
            G:  质量流速 [kg/(m^2·s)]
            exp_name: 该流体在实验数据 CSV 中的名称（用于匹配 P_r 范围）。
                      若为 None 则默认使用 fluid。CoolProp 名与实验数据名不同时需指定，
                      如 CoolProp "Water" 对应实验数据中的 "water"。
        """
        self.fluid = fluid
        self.exp_name = (exp_name or fluid).strip().lower()  # 统一小写用于匹配
        self.Pr_a, self.Pr_b = Pr_range
        self.n_points = n_points

        # 用户给定工况参数
        self.d = d
        self.L = L
        self.dh_hfg = dh_hfg  # dh/hfg 比值，dh 在查询 hfg 后计算
        self.g = g
        self.G_val = G  # 避免与 PROP_NAMES 中的 "G" 混淆

        # 获取临界压力
        self.P_critical = CP.PropsSI("Pcrit", "", 0, "", 0, fluid)

        # P_r 数组和实际压力
        self.Pr_arr = np.linspace(self.Pr_a, self.Pr_b, n_points)
        self.P_arr = self.Pr_arr * self.P_critical  # [Pa]

        # 查询 CoolProp 饱和物性
        self._query_properties()

        # 构建物性矩阵 (n_points, 16)
        self._build_prop_matrix()

        # 特征数
        self.n_features = len(self.PROP_NAMES)

        print(f"[FluidLine] 初始化完成")
        print(f"  流体: {fluid},  P_critical = {self.P_critical:.0f} Pa ({self.P_critical/1e6:.4f} MPa)")
        print(f"  P_r 范围: [{self.Pr_a}, {self.Pr_b}],  {n_points} 个点")
        print(f"  工况: d={d} m, L={L} m, dh/hfg={dh_hfg}, g={g} m/s², G={G} kg/(m²·s)")

    # =========================================================================
    # CoolProp 物性查询
    # =========================================================================

    def _query_properties(self):
        """从 CoolProp 查询各 P_r 对应的饱和物性。"""
        n = self.n_points

        self.rhof_arr = np.zeros(n)
        self.rhog_arr = np.zeros(n)
        self.muf_arr = np.zeros(n)
        self.mug_arr = np.zeros(n)
        self.hf_arr = np.zeros(n)
        self.hg_arr = np.zeros(n)
        self.cpf_arr = np.zeros(n)
        self.cpg_arr = np.zeros(n)
        self.kf_arr = np.zeros(n)
        self.kg_arr = np.zeros(n)
        self.sigma_arr = np.zeros(n)   # 表面张力 (对应 PROP_NAMES 中的 "eta")
        self.Tsat_arr = np.zeros(n)

        for i, P in enumerate(self.P_arr):
            # 饱和液相 (Q=0)
            self.rhof_arr[i] = CP.PropsSI("D", "P", P, "Q", 0, self.fluid)
            self.muf_arr[i]  = CP.PropsSI("V", "P", P, "Q", 0, self.fluid)
            self.hf_arr[i]   = CP.PropsSI("H", "P", P, "Q", 0, self.fluid)
            self.cpf_arr[i]  = CP.PropsSI("C", "P", P, "Q", 0, self.fluid)
            self.kf_arr[i]   = CP.PropsSI("L", "P", P, "Q", 0, self.fluid)
            self.Tsat_arr[i] = CP.PropsSI("T", "P", P, "Q", 0, self.fluid)

            # 饱和气相 (Q=1)
            self.rhog_arr[i] = CP.PropsSI("D", "P", P, "Q", 1, self.fluid)
            self.mug_arr[i]  = CP.PropsSI("V", "P", P, "Q", 1, self.fluid)
            self.hg_arr[i]   = CP.PropsSI("H", "P", P, "Q", 1, self.fluid)
            self.cpg_arr[i]  = CP.PropsSI("C", "P", P, "Q", 1, self.fluid)
            self.kg_arr[i]   = CP.PropsSI("L", "P", P, "Q", 1, self.fluid)

            # 表面张力
            self.sigma_arr[i] = CP.PropsSI("I", "P", P, "Q", 0, self.fluid)

        # 衍生物性
        self.drho_arr = self.rhof_arr - self.rhog_arr   # drho = rhof - rhog
        self.hfg_arr = self.hg_arr - self.hf_arr        # hfg  = hg - hf
        self.dh_arr = self.dh_hfg * self.hfg_arr        # dh   = (dh/hfg) * hfg

    def _build_prop_matrix(self):
        """
        构建物性矩阵 (n_points, 16)，列顺序与 PROP_NAMES 一致。

        [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
         9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g]
        """
        n = self.n_points
        self.prop_matrix = np.column_stack([
            np.full(n, self.d),        # 0:  d
            np.full(n, self.L),        # 1:  L
            self.rhof_arr,             # 2:  rhof
            self.rhog_arr,             # 3:  rhog
            self.drho_arr,             # 4:  drho
            self.muf_arr,              # 5:  muf
            self.mug_arr,              # 6:  mug
            self.hfg_arr,              # 7:  hfg
            self.dh_arr,               # 8:  dh = dh_hfg * hfg
            self.cpf_arr,              # 9:  cpf
            self.cpg_arr,              # 10: cpg
            self.kf_arr,               # 11: kf
            self.kg_arr,               # 12: kg
            self.sigma_arr,            # 13: eta (表面张力 σ)
            np.full(n, self.G_val),    # 14: G
            np.full(n, self.g),        # 15: g
        ])

        # 对数物性矩阵（用于无量纲数计算）
        self.log_prop = np.log(self.prop_matrix)

    # =========================================================================
    # 系数与无量纲数计算
    # =========================================================================

    def _formula_to_coeffs(self, formula: Dict[str, float]) -> np.ndarray:
        """
        将 {物性名: 指数} 字典转换为系数数组 (n_features,)。

        Args:
            formula: 物性名称 -> 指数，如 {"d": 1, "G": 1, "muf": -1}

        Returns:
            系数数组 (16,)
        """
        coeffs = np.zeros(len(self.PROP_NAMES))
        for name, exp in formula.items():
            if name not in self.PROP_NAMES:
                raise ValueError(f"未知的物性名称: {name}，可选: {self.PROP_NAMES}")
            idx = self.PROP_NAMES.index(name)
            coeffs[idx] = exp
        return coeffs

    def calc_dimensionless(self, name: str) -> np.ndarray:
        """
        计算单个预定义无量纲数。

        Args:
            name: DIMENSIONLESS_DEFS 中的键名

        Returns:
            无量纲数值数组 (n_points,)
        """
        if name not in self.DIMENSIONLESS_DEFS:
            raise ValueError(
                f"未定义的无量纲数: {name}，可选: {list(self.DIMENSIONLESS_DEFS.keys())}"
            )
        defn = self.DIMENSIONLESS_DEFS[name]
        coeffs = self._formula_to_coeffs(defn["formula"])
        log_val = self.log_prop @ coeffs
        return np.exp(log_val)

    def calc_dimensionless_log(self, name: str) -> np.ndarray:
        """计算单个预定义无量纲数的对数值。"""
        if name not in self.DIMENSIONLESS_DEFS:
            raise ValueError(f"未定义的无量纲数: {name}")
        defn = self.DIMENSIONLESS_DEFS[name]
        coeffs = self._formula_to_coeffs(defn["formula"])
        return self.log_prop @ coeffs

    def calc_custom(self, formula: Dict[str, float]) -> np.ndarray:
        """
        计算自定义公式的无量纲数。

        Args:
            formula: {物性名: 指数}，如 {"d": 3, "rhof": 1, "drho": 1, "muf": -2, "g": 1}

        Returns:
            值数组 (n_points,)
        """
        coeffs = self._formula_to_coeffs(formula)
        log_val = self.log_prop @ coeffs
        return np.exp(log_val)

    def calc_custom_log(self, formula: Dict[str, float]) -> np.ndarray:
        """计算自定义公式的对数值。"""
        coeffs = self._formula_to_coeffs(formula)
        return self.log_prop @ coeffs

    def calc_all_dimensionless(self) -> Dict[str, np.ndarray]:
        """
        计算所有预定义的无量纲数。

        Returns:
            {名称: 值数组 (n_points,)} 字典
        """
        results = {}
        for name in self.DIMENSIONLESS_DEFS:
            results[name] = self.calc_dimensionless(name)
        return results

    # =========================================================================
    # 添加自定义无量纲数
    # =========================================================================

    def add_dimensionless_def(
        self, name: str, formula: Dict[str, float], desc: str = ""
    ) -> None:
        """
        动态添加一个无量纲数定义到 DIMENSIONLESS_DEFS。

        Args:
            name:    无量纲数名称
            formula: {物性名: 指数} 字典
            desc:    描述
        """
        # 验证物性名称
        for prop in formula:
            if prop not in self.PROP_NAMES:
                raise ValueError(f"未知物性名: {prop}，可选: {self.PROP_NAMES}")
        self.DIMENSIONLESS_DEFS[name] = {"formula": formula, "desc": desc or name}
        print(f"[add_def] 已添加: {name} = {formula}  ({desc})")

    # =========================================================================
    # 数据导出
    # =========================================================================

    def to_dataframe(
        self,
        dimensionless_names: Optional[List[str]] = None,
        include_props: bool = True,
    ):
        """
        将查询结果导出为 pandas DataFrame。

        Args:
            dimensionless_names: 包含的无量纲数（None 则全部包含）
            include_props: 是否包含 16 列原始物性

        Returns:
            pandas DataFrame
        """
        import pandas as pd

        data: dict = {
            "Pr": self.Pr_arr,
            "P_Pa": self.P_arr,
            "Tsat_K": self.Tsat_arr,
        }

        # 原始物性
        if include_props:
            for i, name in enumerate(self.PROP_NAMES):
                data[f"prop_{name}"] = self.prop_matrix[:, i]

        # 无量纲数
        if dimensionless_names is None:
            dimensionless_names = list(self.DIMENSIONLESS_DEFS.keys())

        for name in dimensionless_names:
            data[name] = self.calc_dimensionless(name)

        return pd.DataFrame(data)

    def to_csv(
        self,
        output_path: str,
        dimensionless_names: Optional[List[str]] = None,
        include_props: bool = True,
    ) -> str:
        """
        导出结果到 CSV 文件。

        Args:
            output_path: 输出路径
            dimensionless_names: 包含的无量纲数（None 则全部）
            include_props: 是否包含原始物性

        Returns:
            输出路径
        """
        df = self.to_dataframe(
            dimensionless_names=dimensionless_names,
            include_props=include_props,
        )
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        df.to_csv(output_path, index=False, float_format="%.8g")
        print(f"[FluidLine] CSV 已导出: {output_path}  ({len(df)} 行, {len(df.columns)} 列)")
        return output_path

    # =========================================================================
    # 信息打印
    # =========================================================================

    def print_summary(self):
        """打印物性和无量纲数摘要。"""
        print(f"\n{'='*65}")
        print(f"流体: {self.fluid}  |  P_r: [{self.Pr_a}, {self.Pr_b}]  |  {self.n_points} 个点")
        print(f"P_critical = {self.P_critical:.0f} Pa  ({self.P_critical / 1e6:.4f} MPa)")
        print(f"工况: d={self.d} m, L={self.L} m, dh/hfg={self.dh_hfg}, "
              f"g={self.g} m/s², G={self.G_val} kg/(m²·s)")
        print(f"{'='*65}")

        print("\n饱和物性范围:")
        print("-" * 55)
        for i, name in enumerate(self.PROP_NAMES):
            col = self.prop_matrix[:, i]
            print(f"  [{i:2d}] {name:8s}: min={col.min():.6g},  max={col.max():.6g}")
        print(f"  [--] {'Tsat':8s}: min={self.Tsat_arr.min():.4f} K,  max={self.Tsat_arr.max():.4f} K")

        print("\n无量纲数范围:")
        print("-" * 55)
        for name, defn in self.DIMENSIONLESS_DEFS.items():
            vals = self.calc_dimensionless(name)
            print(f"  {name:20s} ({defn['desc']:16s}): "
                  f"min={vals.min():.6g},  max={vals.max():.6g}")
        print(f"{'='*65}\n")

    def list_dimensionless_defs(self):
        """列出所有已定义的无量纲数及其公式。"""
        print("\n可用的无量纲数定义:")
        print("-" * 60)
        for name, defn in self.DIMENSIONLESS_DEFS.items():
            formula = defn["formula"]
            terms = []
            for prop, exp in formula.items():
                if exp == 1:
                    terms.append(prop)
                elif exp == -1:
                    terms.append(f"{prop}^(-1)")
                else:
                    terms.append(f"{prop}^{exp}")
            formula_str = " * ".join(terms)
            print(f"  {name:20s}: {formula_str:40s}  ({defn['desc']})")
        print("-" * 60)


# =============================================================================
# 多流体对比绘图（模块级函数）
# =============================================================================

def compare_fluids(
    fluids: List[Union[str, tuple]],
    name: str,
    Pr_range: tuple = (0.001, 0.95),
    n_points: int = 300,
    *,
    d: float,
    L: float,
    dh_hfg: float,
    g: float = 9.81,
    G: float,
    root_path: Optional[str] = None,
    log_y: bool = True,
    save_path: Optional[str] = None,
    figsize: tuple = (7, 5),
):
    """
    一站式多流体无量纲数对比绘图。

    内部自动为每种流体创建 FluidLine 并绘制，
    若提供 root_path 则自动标记实验数据的 P_r 可信范围。

    Args:
        fluids: 流体列表，每个元素可以是：
                - str:   CoolProp 名称（同时作为实验数据匹配名），如 "Water"
                - tuple: (CoolProp名, 实验数据名)，如 ("Water", "water")
        name: 要绘制的无量纲数名称（DIMENSIONLESS_DEFS 中的 key）
        Pr_range: (a, b) 约化压力范围，所有流体共用
        n_points: P_r 取点数，所有流体共用
        d:  管径 [m]
        L:  加热长度 [m]
        dh_hfg: dh/hfg 比值（无量纲），dh = dh_hfg * hfg
        g:  重力加速度 [m/s^2]
        G:  质量流速 [kg/(m^2·s)]
        root_path: 项目根路径，提供后自动标记实验 P_r 范围
        log_y: y 轴是否取对数
        save_path: 图片保存路径（None 则不保存）
        figsize: 图片尺寸

    Returns:
        (fig, fluid_lines) — matplotlib Figure 和已创建的 FluidLine 列表
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not fluids:
        raise ValueError("fluids 不能为空")

    # 解析流体名称
    parsed: List[tuple] = []
    for f in fluids:
        if isinstance(f, str):
            parsed.append((f, f))          # (CoolProp名, exp_name)
        else:
            parsed.append((f[0], f[1]))    # (CoolProp名, exp_name)

    # 批量创建 FluidLine
    fluid_lines: List[FluidLine] = []
    for cp_name, exp_n in parsed:
        fl = FluidLine(
            fluid=cp_name,
            Pr_range=Pr_range,
            n_points=n_points,
            d=d, L=L, dh_hfg=dh_hfg, g=g, G=G,
            exp_name=exp_n,
        )
        fluid_lines.append(fl)

    # 加载实验 P_r 范围
    exp_Pr_ranges: Optional[Dict[str, tuple]] = None
    if root_path is not None:
        exp_Pr_ranges = load_exp_Pr_ranges(root_path)

    # 绘图
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10.colors

    for j, fl in enumerate(fluid_lines):
        color = colors[j % len(colors)]
        vals = fl.calc_dimensionless(name)

        # 完整曲线（细半透明）
        ax.plot(fl.Pr_arr, vals, "-", color=color, linewidth=1.0, alpha=0.4)

        # 标记实验范围
        if exp_Pr_ranges and fl.exp_name in exp_Pr_ranges:
            pr_lo, pr_hi = exp_Pr_ranges[fl.exp_name]
            mask = (fl.Pr_arr >= pr_lo) & (fl.Pr_arr <= pr_hi)
            if mask.any():
                ax.plot(
                    fl.Pr_arr[mask], vals[mask], "-",
                    color=color, linewidth=2.0,
                    label=f"{fl.fluid} [{pr_lo:.3f}, {pr_hi:.3f}]",
                )
                idx_lo = np.where(mask)[0][0]
                idx_hi = np.where(mask)[0][-1]
                ax.plot(fl.Pr_arr[idx_lo], vals[idx_lo], "o",
                        color=color, markersize=7,
                        markeredgecolor="k", markeredgewidth=0.6)
                ax.plot(fl.Pr_arr[idx_hi], vals[idx_hi], "o",
                        color=color, markersize=7,
                        markeredgecolor="k", markeredgewidth=0.6)
            else:
                ax.plot([], [], "-", color=color, linewidth=2.0,
                        label=f"{fl.fluid} (exp range outside plot)")
        else:
            # 无实验数据时用粗线
            ax.plot(fl.Pr_arr, vals, "-", color=color, linewidth=1.8, label=fl.fluid)

    ax.set_xlabel("$P_r$", fontsize=11)
    ax.set_ylabel(name, fontsize=11)
    desc = fluid_lines[0].DIMENSIONLESS_DEFS.get(name, {}).get("desc", name)
    ax.set_title(f"{name} ({desc})", fontsize=12)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"[compare_fluids] 对比图已保存: {save_path}")

    plt.close(fig)
    return fig, fluid_lines


# =============================================================================
# 直接运行示例
# =============================================================================

if __name__ == "__main__":

    ROOT = os.path.dirname(os.path.abspath(__file__))

    # ---------- 添加自定义无量纲数 ----------
    # 向类级别的定义表中添加，所有后续创建的 FluidLine 实例均可使用
    FluidLine.DIMENSIONLESS_DEFS["test01"] = {
        "formula": {"L": 1, "drho": 1, "mug": 1, "dh": 1, "kg": 1,
                    "d": -2, "cpg": -1, "eta": -1, "G": -2},
        "desc": "test01",
    }

    # ---------- 对比绘图（可使用预定义或自定义的无量纲数） ----------
    compare_fluids(
        fluids=[
            ("Water", "water"),
            ("Ammonia", "ammonia"),
            ("CO2", "carbon dioxide"),
            ("Helium", "helium"),
            ("Isobutane", "isobutane"),
            ("Methane", "methane"),
            ("Methanol", "methanol"),
            ("Nitrogen", "nitrogen"),
            ("parahydrogen", "parahydrogen"),
            ("Propane", "propane"),
            ("R11", "r11"),
            #("R113", "r113"),
            ("R12", "r12"),
            ("R123", "r123"),
            ("R1234yf", "r1234yf"),
            ("R125", "r125"),
            ("R134a", "r134a"),
            ("R152a", "r152a"),
            ("R22", "r22"),
            ("R245fa", "r245fa"),       
            #("RC318", "rc318"),

        ],
        name="test01",            # 使用刚添加的自定义无量纲数
        Pr_range=(0.1, 0.9),
        n_points=300,
        d=0.008, L=1.0, dh_hfg=0.05, g=9.81, G=1000.0,
        root_path=ROOT,
        save_path="results/FluidLine_compare_test01.png",
    )
