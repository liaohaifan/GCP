"""
matrixeval_f.py

灵活的矩阵评估模块，支持多种方式构造自变量列：
- 矩阵乘积: log_x @ coeffs
- 表达式计算: 自定义函数
- 从 origin/CSV 直接取列
- 拼接多列

使用类 + 子方法的形式，每个子方法代表一个固定的文献组合。
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端，避免弹窗
import matplotlib.pyplot as plt

from dataExp import ExpData
from SolMIDA_config import set_default_dtype, set_kdtree_eps
from SolMIDA_metrics import (
    BinningConfig,
    EstimatorProvider,
    MIBackendConfig,
    MIStabilityConfig,
    PermutationConfig,
)


class FlexibleMatrixEval:
    """
    灵活的矩阵评估器，支持多种列构造方式。

    示例用法：
        >>> fme = FlexibleMatrixEval(root_path="...")
        >>> result = fme.eval_combination_example()
    """

    # =========================================================================
    # 18 个物性列的名称（与 dataExp 18prop 对应）
    # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
    #  9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g, 16d(rhof/rhog)/dP, 17dTsat/dP]
    # =========================================================================
    PROP_NAMES = [
        "d", "L", "rhof", "rhog", "drho", "muf", "mug", "hfg", "dh",
        "cpf", "cpg", "kf", "kg", "eta", "G", "g", "dRhodP", "dTsatdP"
    ]

    # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
    ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

    # =========================================================================
    # 无量纲数定义表：使用 {物性名称: 指数} 的声明式定义
    # =========================================================================
    DIMENSIONLESS_DEFS = {
        "L_d":       {"formula": {"L": 1, "d": -1},                                    "desc": "Lh/d"},
        "rhog_rhof": {"formula": {"rhog": 1, "rhof": -1},                              "desc": "rhog/rhof"},
        "drho_rhof": {"formula": {"drho": 1, "rhof": -1},                              "desc": "drho/rhof"},
        "mug_muf":   {"formula": {"mug": 1, "muf": -1},                                "desc": "mug/muf"},
        "dh_hfg":    {"formula": {"dh": 1, "hfg": -1},                                 "desc": "dh/hfg"},
        "cpg_cpf":   {"formula": {"cpg": 1, "cpf": -1},                                "desc": "cpg/cpf"},
        "kg_kf":     {"formula": {"kg": 1, "kf": -1},                                  "desc": "kg/kf"},
        "P_star":    {"origin": "P_Pc", "log": True,                                   "desc": "P/Pc"},
        "Ar":        {"formula": {"d": 3, "rhof": 1, "drho": 1, "muf": -2, "g": 1},    "desc": "Ar"},
        "Eo":        {"formula": {"d": 2, "drho": 1, "eta": -1, "g": 1},               "desc": "Eo"},
        "Fr":        {"formula": {"d": -0.5, "rhof": -1, "G": 1, "g": -0.5},           "desc": "Fr"},
        "La":        {"formula": {"d": 1, "rhof": 1, "muf": -2, "eta": 1},             "desc": "La"},
        "Mo":        {"formula": {"rhof": -1, "muf": 4, "eta": -3, "g": 1},            "desc": "Mo"},
        "Prf":       {"formula": {"muf": 1, "cpf": 1, "kf": -1},                       "desc": "Prf"},
        "Prg":       {"formula": {"mug": 1, "cpg": 1, "kg": -1},                       "desc": "Prg"},
        "Pef":       {"formula": {"d": 1, "cpf": 1, "kf": -1, "G": 1},     "desc": "Pef"},
        "Peg":       {"formula": {"d": 1, "cpg": 1, "kg": -1, "G": 1},     "desc": "Peg"},
        "Ref":       {"formula": {"d": 1, "muf": -1, "G": 1},                          "desc": "Ref"},
        "Reg":       {"formula": {"d": -1, "mug": 1, "G": -1},                          "desc": "Reg"},
        "Wed":       {"formula": {"d": 1, "rhof": -1, "eta": -1, "G": 2},              "desc": "Wed"},
        "WeL":       {"formula": {"L": 1, "rhof": -1, "eta": -1, "G": 2},              "desc": "WeL"},
        "Lh/d*rhog/rhof": {"formula": {"L": 1, "rhof": -1, "d": -1, "rhog": 1}, "desc": "Lh/d*rhof/rhof"}, 
        "test01": {"formula": {"L": 1, "drho": 1, "mug":1, "dh":1, "kg": 1,
                               "d": -2, "cpg": -1, "eta": -1, "G": -2}, "desc": "test01"}, 
    }

    # =========================================================================
    # 因变量定义表：用于公平比较的标准化因变量
    # 表达式基于: (log_x, x_raw, origin, y_raw) -> (n_samples,)
    # 注意: y_raw 是 Bo_star = (1-xi)/(1-xc)，qw 在 origin[:, 6]
    # Origin 列: [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
    # =========================================================================
    Y_DEFS = {
        "Bo_star": {
            "desc": "log(Bo*) = log((1-xi)/(1-xc)) - 原始因变量",
            # y_raw 就是 Bo_star
            "expr": lambda log_x, x_raw, origin, y_raw: np.log(y_raw),
        },
        "qw": {
            "desc": "log(qw) - 热流密度",
            # qw 在 origin[:, 6]
            "expr": lambda log_x, x_raw, origin, y_raw: np.log(origin[:, 6]),
        },
        "Bo": {
            "desc": "log(Bo) = log(qw/(G*hfg)) - 沸腾数",
            # Bo = qw / (G * hfg) => log(Bo) = log(qw) - log(G) - log(hfg)
            "expr": lambda log_x, x_raw, origin, y_raw: np.log(origin[:, 7]),
        },
        "Barnett_y": {
            "desc": "log(qw * gamma^0.5 / (hfg * rhof^0.5)) - Barnett 因变量",
            # qw * gamma^0.5 / (hfg * rhof^0.5)
            "expr": lambda log_x, x_raw, origin, y_raw: np.log(origin[:, 6]) + 0.5 * log_x[:, 16] - log_x[:, 7] - 0.5 * log_x[:, 2],
        },
        "Sarma_y": {
            "desc": "log(qw * d / (hfg * muf)) - Sarma 因变量",
            # qw * d / (hfg * muf)
            "expr": lambda log_x, x_raw, origin, y_raw: np.log(origin[:, 6]) + log_x[:, 0] - log_x[:, 7] - log_x[:, 5],
        },
    }

    def __init__(
        self,
        root_path: str,
        *,
        rate: float = 0.8,
        seed: int = 42,
        isLUT: int = 3,
        device: str = "cpu",
        log_y: bool = True,
        # ---- MI 配置 ----
        mi_backend: str = "plugin",
        use_nmi: bool = False,
        mi_normalize: bool = False,
        mi_normalize_eps: float = 1e-6,
        k: int = 5,
        mi_stab_jitter_scale: float = 1e-3,
        mi_perm_n: int = 200,
        mi_perm_baseline: str = "p95",
        mi_perm_subtract: bool = True,
        mi_perm_return_details: bool = False,
        mi_denominator: Optional[float] = None,
        mi_n_bins: int = 10,
        mi_bin_strategy: str = "quantile",
        mi_bin_eps: float = 1e-12,
        dtype: np.dtype = np.float32,
        kdtree_eps: float = 0.1,
    ):
        """初始化评估器，加载数据并配置 MI 估计器。"""
        set_default_dtype(dtype)
        set_kdtree_eps(kdtree_eps)

        self.root_path = root_path

        # 加载数据
        self.md = ExpData(
            rate=rate, seed=seed, root_path=root_path, device=device, isLUT=isLUT
        )

        # 原始数据
        self.x_raw = np.asarray(self.md.x_data)  # (n, n_features)
        self.y_raw = np.asarray(self.md.y_data).ravel()  # (n,)
        self.D = np.asarray(self.md.D)  # 量纲矩阵

        # 对数变换后的数据
        self.log_x = np.log(self.x_raw)
        self.y = np.log(self.y_raw) if log_y else self.y_raw.copy()
        self.log_y = log_y

        # Origin 数据（原始实验条件）
        self.origin = np.asarray(self.md.data_origin)  # (n, 8)

        self.n_samples = self.y.shape[0]
        self.n_features = self.x_raw.shape[1]

        # 构建 MI 估计器
        mi_stab_cfg = MIStabilityConfig(jitter_scale=mi_stab_jitter_scale)
        perm_cfg = PermutationConfig(
            n_perm=mi_perm_n,
            baseline=mi_perm_baseline,
            subtract=mi_perm_subtract,
            return_details=mi_perm_return_details,
        )
        bin_cfg = BinningConfig(
            n_bins=mi_n_bins,
            strategy=mi_bin_strategy,
            eps=mi_bin_eps,
        )
        self.mi_cfg = MIBackendConfig(
            backend=mi_backend,
            use_nmi=use_nmi,
            k=k,
            normalize=mi_normalize,
            normalize_eps=mi_normalize_eps,
            bin_cfg=bin_cfg,
            perm_cfg=perm_cfg,
            stab_cfg=mi_stab_cfg,
            i_den=mi_denominator,
            dtype=None,
        )
        self._mi_func = EstimatorProvider(self.y, self.mi_cfg)

        print(f"[FlexibleMatrixEval] 初始化完成")
        print(f"  样本数: {self.n_samples}, 特征数: {self.n_features}")
        print(f"  log_y: {log_y}, MI后端: {mi_backend}")

    # =========================================================================
    # 列构造工具方法
    # =========================================================================

    def _formula_to_coeffs(self, formula: Dict[str, float]) -> np.ndarray:
        """
        将物性名称字典转换为系数数组。

        Args:
            formula: 物性名称 -> 指数 的字典，如 {"d": 1, "G": 1, "muf": -1}

        Returns:
            系数数组 (n_features,)
        """
        coeffs = np.zeros(self.n_features)
        for name, exp in formula.items():
            if name not in self.PROP_NAMES:
                raise ValueError(f"未知的物性名称: {name}")
            idx = self.PROP_NAMES.index(name)
            coeffs[idx] = exp
        return coeffs

    def check_dimensionless(
        self, coeffs: np.ndarray, name: str = "", tol: float = 1e-10
    ) -> bool:
        """
        检查系数向量是否满足量纲一致性（D @ coeffs == 0）。

        Args:
            coeffs: 系数向量 (n_features,)
            name: 可选的名称，用于打印警告信息
            tol: 判断为零的容差

        Returns:
            True 如果是有效的无量纲组合，False 否则
        """
        coeffs = np.asarray(coeffs, dtype=np.float64).ravel()
        dim_result = self.D @ coeffs
        is_valid = np.allclose(dim_result, 0, atol=tol)

        if not is_valid and name:
            print(f"[警告] {name} 不是有效的无量纲组合!")
            print(f"  D @ coeffs = {dim_result}")

        return is_valid

    def check_all_dimensionless_defs(self, verbose: bool = True) -> Dict[str, bool]:
        """
        检查 DIMENSIONLESS_DEFS 中所有定义的量纲一致性。

        Args:
            verbose: 是否打印详细信息

        Returns:
            {名称: 是否有效} 的字典
        """
        results = {}
        invalid_count = 0

        if verbose:
            print("\n检查无量纲数定义的量纲一致性:")
            print("-" * 50)

        for name, defn in self.DIMENSIONLESS_DEFS.items():
            if "formula" in defn:
                coeffs = self._formula_to_coeffs(defn["formula"])
                dim_result = self.D @ coeffs
                is_valid = np.allclose(dim_result, 0, atol=1e-10)
                results[name] = is_valid

                if verbose:
                    status = "✓" if is_valid else "✗"
                    print(f"  {status} {name:12s}: D@c = {dim_result}")
                    if not is_valid:
                        invalid_count += 1
            elif "origin" in defn:
                # origin 列不需要检查量纲（如 P/Pc 本身就是无量纲的）
                results[name] = True
                if verbose:
                    print(f"  - {name:12s}: (origin 列，跳过检查)")

        if verbose:
            print("-" * 50)
            if invalid_count == 0:
                print(f"所有 {len(results)} 个定义均通过量纲检查!")
            else:
                print(f"警告: {invalid_count}/{len(results)} 个定义未通过量纲检查!")

        return results

    def check_coeffs_list(
        self, coeffs_list: List[np.ndarray], names: Optional[List[str]] = None, verbose: bool = True
    ) -> List[bool]:
        """
        检查一组系数向量的量纲一致性。

        Args:
            coeffs_list: 系数向量列表
            names: 可选的名称列表，用于打印信息
            verbose: 是否打印详细信息

        Returns:
            各系数向量是否有效的布尔列表
        """
        results = []
        if names is None:
            names = [f"col_{i}" for i in range(len(coeffs_list))]

        for coeffs, name in zip(coeffs_list, names):
            dim_result = self.D @ coeffs
            is_valid = np.allclose(dim_result, 0, atol=1e-10)
            results.append(is_valid)

            if verbose:
                status = "✓" if is_valid else "✗"
                print(f"  {status} {name:20s}: D@c = {dim_result}")

        return results

    def col_matrix(self, coeffs: np.ndarray) -> np.ndarray:
        """
        通过矩阵乘积构造列: log_x @ coeffs

        Args:
            coeffs: 系数向量 (n_features,) 或矩阵 (n_features, k)

        Returns:
            构造的列 (n_samples,) 或 (n_samples, k)
        """
        coeffs = np.asarray(coeffs, dtype=np.float64)
        if coeffs.ndim == 1:
            coeffs = coeffs.reshape(-1, 1)
        if coeffs.shape[0] != self.n_features:
            raise ValueError(
                f"coeffs 行数 ({coeffs.shape[0]}) 必须等于特征数 ({self.n_features})"
            )
        result = self.log_x @ coeffs
        return result.ravel() if result.shape[1] == 1 else result

    def col_expr(
        self,
        expr_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """
        通过表达式函数构造列。

        Args:
            expr_fn: 接受 (log_x, x_raw, origin) 返回 (n_samples,) 或 (n_samples, k) 的函数

        Returns:
            构造的列
        """
        result = expr_fn(self.log_x, self.x_raw, self.origin)
        return np.asarray(result, dtype=np.float64)

    def col_origin(self, col_idx: Union[int, str], log: bool = False) -> np.ndarray:
        """
        从 origin 数据取列。

        Args:
            col_idx: 列索引（int）或列名（str，如 "xin", "P_Pc"）
            log: 是否对结果取对数

        Returns:
            列数据 (n_samples,)
        """
        if isinstance(col_idx, str):
            if col_idx not in self.ORIGIN_NAMES:
                raise ValueError(f"未知的 origin 列名: {col_idx}")
            col_idx = self.ORIGIN_NAMES.index(col_idx)
        col = self.origin[:, col_idx].astype(np.float64)
        return np.log(col) if log else col

    def col_prop(self, col_idx: Union[int, str], log: bool = True) -> np.ndarray:
        """
        从物性数据 x 取列。

        Args:
            col_idx: 列索引（int）或列名（str，如 "rhof", "G"）
            log: 是否返回对数值（默认 True，与 log_x 一致）

        Returns:
            列数据 (n_samples,)
        """
        if isinstance(col_idx, str):
            if col_idx not in self.PROP_NAMES:
                raise ValueError(f"未知的物性列名: {col_idx}")
            col_idx = self.PROP_NAMES.index(col_idx)
        return self.log_x[:, col_idx] if log else self.x_raw[:, col_idx].astype(np.float64)

    def concat(self, *cols: np.ndarray) -> np.ndarray:
        """
        拼接多个列形成 Z 矩阵。

        Args:
            *cols: 多个列，每个形状为 (n_samples,) 或 (n_samples, k)

        Returns:
            拼接后的矩阵 (n_samples, total_cols)
        """
        processed = []
        for c in cols:
            c = np.asarray(c, dtype=np.float64)
            if c.ndim == 1:
                c = c.reshape(-1, 1)
            processed.append(c)
        return np.hstack(processed)

    # =========================================================================
    # 因变量修改方法
    # =========================================================================

    def set_y(self, new_y: np.ndarray, description: str = "custom") -> None:
        """
        设置新的因变量并重建 MI 估计器。

        Args:
            new_y: 新的因变量 (n_samples,)
            description: 描述信息
        """
        new_y = np.asarray(new_y, dtype=np.float64).ravel()
        if new_y.shape[0] != self.n_samples:
            raise ValueError(
                f"new_y 长度 ({new_y.shape[0]}) 必须等于样本数 ({self.n_samples})"
            )
        self.y = new_y
        self._mi_func = EstimatorProvider(self.y, self.mi_cfg)
        print(f"[set_y] 因变量已更新: {description}")

    def build_y_expr(
        self,
        expr_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        description: str = "expr",
    ) -> np.ndarray:
        """
        通过表达式构造新的因变量并设置。

        Args:
            expr_fn: 接受 (log_x, x_raw, origin, y_raw) 返回 (n_samples,) 的函数
            description: 描述信息

        Returns:
            构造的因变量
        """
        new_y = expr_fn(self.log_x, self.x_raw, self.origin, self.y_raw)
        new_y = np.asarray(new_y, dtype=np.float64).ravel()
        self.set_y(new_y, description=description)
        return new_y

    def reset_y(self) -> None:
        """恢复因变量到初始状态（根据 log_y 设置）。"""
        self.y = np.log(self.y_raw) if self.log_y else self.y_raw.copy()
        self._mi_func = EstimatorProvider(self.y, self.mi_cfg)
        print(f"[reset_y] 因变量已恢复 (log_y={self.log_y})")

    def set_y_by_name(self, name: str) -> None:
        """
        根据 Y_DEFS 中的名称设置因变量。

        Args:
            name: Y_DEFS 中定义的因变量名称
        """
        if name not in self.Y_DEFS:
            raise ValueError(f"未定义的因变量: {name}，可选: {list(self.Y_DEFS.keys())}")

        defn = self.Y_DEFS[name]
        new_y = defn["expr"](self.log_x, self.x_raw, self.origin, self.y_raw)
        new_y = np.asarray(new_y, dtype=np.float64).ravel()
        self.y = new_y
        self._mi_func = EstimatorProvider(self.y, self.mi_cfg)
        self._current_y_name = name
        print(f"[set_y_by_name] 因变量已设置为: {name} ({defn['desc']})")

    def get_y_name(self) -> str:
        """返回当前使用的因变量名称。"""
        return getattr(self, "_current_y_name", "qw")

    def list_y_defs(self) -> None:
        """打印所有可用的因变量定义。"""
        print("\n可用的因变量定义:")
        print("-" * 50)
        for name, defn in self.Y_DEFS.items():
            print(f"  {name:12s}: {defn['desc']}")
        print("-" * 50)

    # =========================================================================
    # MI 评估
    # =========================================================================

    def evaluate(self, Z: np.ndarray, y: Optional[np.ndarray] = None) -> float:
        """
        计算 Z 与 y 的互信息。

        Args:
            Z: 自变量矩阵 (n_samples, k)
            y: 可选，临时使用的因变量（不改变内部状态）

        Returns:
            互信息值
        """
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)

        if y is not None:
            # 临时使用指定的 y，不改变内部状态
            y = np.asarray(y, dtype=np.float64).ravel()
            temp_mi_func = EstimatorProvider(y, self.mi_cfg)
            return float(temp_mi_func(Z))

        return float(self._mi_func(Z))

    def get_H_y(self) -> float:
        """返回当前 y 的熵（若估计器已计算）。"""
        return float(self._mi_func._est._H_y)

    def get_current_y(self) -> np.ndarray:
        """返回当前使用的因变量。"""
        return self.y.copy()

    # =========================================================================
    # 无量纲数评估（基于 DIMENSIONLESS_DEFS 声明式定义）
    # =========================================================================

    def eval_dimensionless(self, name: str) -> Dict[str, object]:
        """
        评估单个无量纲数。

        Args:
            name: 无量纲数名称（需在 DIMENSIONLESS_DEFS 中定义）

        Returns:
            包含 name, Z, MI, description 的字典
        """
        if name not in self.DIMENSIONLESS_DEFS:
            raise ValueError(f"未定义的无量纲数: {name}")

        defn = self.DIMENSIONLESS_DEFS[name]

        # 根据定义类型构造列
        if "formula" in defn:
            # 矩阵系数方式
            coeffs = self._formula_to_coeffs(defn["formula"])
            col = self.col_matrix(coeffs)
        elif "origin" in defn:
            # 从 origin 取列
            col = self.col_origin(defn["origin"], log=defn.get("log", False))
        else:
            raise ValueError(f"无量纲数 {name} 定义不完整")

        Z = self.concat(col)
        mi = self.evaluate(Z)
        return {"name": name, "Z": Z, "MI": mi, "description": defn["desc"]}

    def eval_all_dimensionless(self) -> List[Dict[str, object]]:
        """评估所有在 DIMENSIONLESS_DEFS 中定义的无量纲数。"""
        results = []
        for name in self.DIMENSIONLESS_DEFS:
            result = self.eval_dimensionless(name)
            results.append(result)
            print(f"  {result['name']:12s}: MI = {result['MI']:.6f}")
        return results

    # =========================================================================
    # 文献组合方法（示例）
    # 每个方法代表一个固定的组合，返回 MI 值和构造的 Z
    # =========================================================================
    def combination_example_mixed(self) -> Dict[str, object]:
        """
        示例：混合使用矩阵和表达式。

        构造:
            - col1: Re = d * G / muf (矩阵方式)
            - col2: Pr_f = cpf * muf / kf (表达式方式)
            - col3: P/Pc (从 origin)
        """
        # Re: log(Re) = log(d) + log(G) - log(muf)
        coeffs_re = np.zeros(self.n_features)
        coeffs_re[0] = 1   # d
        coeffs_re[14] = 1  # G
        coeffs_re[5] = -1  # muf
        col_re = self.col_matrix(coeffs_re)

        # Pr_f 表达式
        def expr_prf(log_x, x_raw, origin):
            # Pr_f = cpf * muf / kf
            return log_x[:, 9] + log_x[:, 5] - log_x[:, 11]

        col_prf = self.col_expr(expr_prf)

        # P/Pc
        col_ppc = self.col_origin("P_Pc", log=False)

        Z = self.concat(col_re, col_prf, col_ppc)
        mi = self.evaluate(Z)

        return {
            "name": "example_mixed",
            "Z": Z,
            "MI": mi,
            "description": "Re, Pr_f, P/Pc",
        }

    
    def combination_Barnett(self) -> Dict[str, object]:
        """
        Barnett 文献组合 (仅自变量，因变量需提前通过 set_y_by_name("Barnett_y") 设置)

        构造:
            - col1: rhog/rhof
            - col2: G^2/(gamma*rhof)
            - col3: L_h/d
            - col4: d^2*cpf^2*rhof/(kf^2*gamma)
            - col5: dh/hfg
        """
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhog/rhof
        coeffs_2 = np.array([+0, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +2, +0, +1, +0])  # G^2/gamma/rhof
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d
        coeffs_4 = np.array([+2, +0, +1, +0, +0, +0, +0, +0, +0, +2, -0, -2, +0, +0, +0, +0, -1, +0])  # d^2*cpf^2*rhof/kf^2/gamma
        coeffs_5 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/hfg
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)
        col_5 = self.col_matrix(coeffs_5)

        Z = self.concat(col_1, col_2, col_3, col_4, col_5)
        mi = self.evaluate(Z)

        return {
            "name": "Barnett",
            "Z": Z,
            "MI": mi,
            "description": "Barnett (原配因变量: Barnett_y)",
        }

    def combination_Ahmad(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog  >2
        coeffs_2 = np.array([+8, +0, -8, +0, +0, -5, -3, +0, +0, +0, +0, +0, +0, +0, +24,+0, +8, +0])  # Ahmad num. >56
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d  >2
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg >2
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        Z = self.concat(col_1, col_2, col_3, col_4)
        mi = self.evaluate(Z)

        return {
            "name": "Ahmad_1",
            "Z": Z,
            "MI": mi,
            "description": "Ahmad_1",
        }

    def combination_Ahmad_2(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog  > 2
        coeffs_2 = np.array([+5, +0, -10,+0, +0, +8, -3, +0, +0, +0, +0, +0, +0, -10,+15,+0, +0, +0])  # Ahmad num. > 51
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d  > 2
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg >2
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        Z = self.concat(col_1, col_2, col_3, col_4)
        mi = self.evaluate(Z)

        return {
            "name": "Ahmad_2",
            "Z": Z,
            "MI": mi,
            "description": "Ahmad_2",
        }

    def combination_Shah(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_2 = np.array([+3, +0, -4, +0, +0, +3, -3, +0, +0, +5, +0, -5, +0, +0, +9 ,-2, +0, +0])  # Ahmad num.  >44
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d  >2
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg >2
        
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        # P/Pc
        col_ppc = self.col_origin("P_Pc", log=False)

        Z = self.concat(col_ppc, col_2, col_3, col_4)
        mi = self.evaluate(Z)

        return {
            "name": "Shah",
            "Z": Z,
            "MI": mi,
            "description": "Shah",
        }

    def combination_Katto(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog  >2
        coeffs_2 = np.array([+1, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +2, +0, +0, +0])  # Wed  >5
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d  >2
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg >2
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        Z = self.concat(col_1, col_2, col_3, col_4)
        mi = self.evaluate(Z)

        return {
            "name": "Katto",
            "Z": Z,
            "MI": mi,
            "description": "Katto",
        }
    
    def combination_Katto_plus(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog
        coeffs_2 = np.array([+1, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +2, +0, +0, +0])  # Wed
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg
        coeffs_5 = np.array([-1,	1,	0,	0,	1,	1,	0,	-1,	2,	0,	0,	0,	0,	-1,	-1,	0,	0,	0])  # 3Ev=drho*h_fg*d/eth
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)
        col_5 = self.col_matrix(coeffs_5)

        Z = self.concat(col_1, col_2, col_3, col_4, col_5)
        mi = self.evaluate(Z)

        return {
            "name": "Katto_plus",
            "Z": Z,
            "MI": mi,
            "description": "Katto_plus",
        }

    def combination_Groeneveld(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog
        coeffs_2 = np.array([+1, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +2, +0, +0, +0])  # Wed
        
        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)

        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]
        xin = self.col_origin("xin", log=False)
        Lh = self.col_origin("Lh", log=False)
        d = self.col_origin("d", log=False)
        Bo = self.col_origin("Bo", log=False)
        xc = xin + 4 * Lh/d * Bo

        Z = self.concat(col_1, col_2, Lh, d, xc)
        mi = self.evaluate(Z)

        return {
            "name": "G&D",
            "Z": Z,
            "MI": mi,
            "description": "G&D",
        }

    def combination_Sarma(self) -> Dict[str, object]:
        """
        Sarma 文献组合 (仅自变量，因变量需提前通过 set_y_by_name("Sarma_y") 设置)

        构造:
            - col1: P/Pc
            - col2: rhof*d/muf
            - col3: L_h/d
            - col4: xc (出口干度)
            - col5: P*d/(hfg^0.5*muf)
        """
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]
        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_2 = np.array([+1, +0, +0, +0, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +1, +0, +0, +0])  # rhof*d/muf
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d

        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)

        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]
        xin = self.col_origin("xin", log=False)
        Lh = self.col_origin("Lh", log=False)
        d = self.col_origin("d", log=False)
        Bo = self.col_origin("Bo", log=False)
        xc = xin + 4 * Lh/d * Bo
        col_ppc = self.col_origin("P_Pc", log=False)

        def Sarma_num(log_x, x_raw, origin):
            # Num = P * d / hfg^0.5 / muf
            return np.log(origin[:, 4]) + log_x[:, 0] - 0.5 * log_x[:, 7] - log_x[:, 5]

        col_Snum = self.col_expr(Sarma_num)

        Z = self.concat(col_ppc, col_2, col_3, xc, col_Snum)
        mi = self.evaluate(Z)

        return {
            "name": "Sarma",
            "Z": Z,
            "MI": mi,
            "description": "Sarma (原配因变量: Sarma_y)",
        }

    def combination_Ganesan(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]

        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog
        coeffs_2 = np.array([+1, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +2, +0, +0, +0])  # Wed
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg

        col_1 = self.col_matrix(coeffs_1)
        col_2 = self.col_matrix(coeffs_2)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

        def alpha(log_x, x_raw, origin):
            # Num = P * d / h_fg^0.5 / muf
            xin = self.col_origin("xin", log=False)
            Lh = self.col_origin("Lh", log=False)
            d = self.col_origin("d", log=False)
            Bo = self.col_origin("Bo", log=False)
            xc = xin + 4 * Lh/d * Bo

            rhof = x_raw[:, 2]
            rhog = x_raw[:, 3]
            alpha_val = 1 / (1 + (1 - xc) / xc * (rhog / rhof) ** (2 / 3))
            return np.maximum(alpha_val, 1e-6)

        col_alpha = self.col_expr(alpha)

        Z = self.concat(col_1, col_2, col_3, col_4, col_alpha)
        mi = self.evaluate(Z)

        return {
            "name": "Ganesan",
            "Z": Z,
            "MI": mi,
            "description": "Ganesan",
        }
    
    def combination_Steven(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]

        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg

        col_1 = self.col_matrix(coeffs_1)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

        def Steven(log_x, x_raw, origin):
            # Num = P * d / h_fg^0.5 / muf
            G = x_raw[:, 14]
            d = x_raw[:, 0]
            Lh = x_raw[:, 1]

            return G * d**0.25 * (d/Lh)**0.59

        col_Steven = self.col_expr(Steven)

        Z = self.concat(col_1, col_3, col_4, col_Steven)
        mi = self.evaluate(Z)

        return {
            "name": "Steven",
            "Z": Z,
            "MI": mi,
            "description": "Steven",
        }
    
    def combination_Dix(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]

        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_1 = np.array([+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # rhof/rhog
        coeffs_3 = np.array([-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # L_h/d
        coeffs_4 = np.array([+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0])  # dh/h_fg

        col_1 = self.col_matrix(coeffs_1)
        col_3 = self.col_matrix(coeffs_3)
        col_4 = self.col_matrix(coeffs_4)

        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

        def Dix(log_x, x_raw, origin):
            # Num = P * d / h_fg^0.5 / muf
            G = x_raw[:, 14]
            return G 

        col_Dix = self.col_expr(Dix)

        Z = self.concat(col_1, col_3, col_4, col_Dix)
        mi = self.evaluate(Z)

        return {
            "name": "Dix",
            "Z": Z,
            "MI": mi,
            "description": "Dix",
        }
    
    def combination_Yang(self) -> Dict[str, object]:
        # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
        #  11kf, 12kg, 13eta, 14G, 15g, 16gamma=d(rhof/rhog)/dP, 17beta=dTsat/dP]

        ####################[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7])  # num.
        coeffs_10 = np.array([-1,	1,	0,	0,	1,	1,	0,	-1,	2,	0,	0,	0,	0,	-1,	-1,	0,	0,	0])  # #1-0 顺序与草稿一致
        coeffs_11 = -np.array([-2,	1,	0,	1,	0,	-6,	3,	-5,	1,	2,	0,	-1,	-1,	7,	-3,	1,	0,	0])  # #1-1

        coeffs_21 = np.array([1,	0,	-1,	0,	1,	2,	1,	3,	0,	-1,	0,	0,	1,	-5,	2,	0,	1,	0])  # #2-1
        coeffs_20 = np.array([-1,	1,	1,	0,	0,	1,	0,	-1,	2,	0,	0,	0,	0,	-1,	-1,	0,	0,	0])  # #2-0

        coeffs_31 = np.array([0,	0,	0,	0,	0,	0,	1,	0,	0,	1,	0,	0,	0,	-1,	1,	0,	0,	1])  # #3-0
        coeffs_30 = np.array([-2,	1,	0,	0,	0,	0,	1,	-2,	2,	0,	0,	0,	0,	0,	-1,	0,	0,	0])  # #3-1

        coeffs_41 = np.array([0,	0,	0,	0,	0,	0,	1,	0,	0,	1,	0,	0,	0,	-1,	1,	0,	0,	1])  # #4-0
        coeffs_40 = np.array([-2,	1,	0,	0,	0,	0,	1,	-1,	1,	0,	0,	0,	0,	0,	-1,	0,	0,	0])  # #4-1

        coeffs_51 = np.array([0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	-1,	1,	0,	0,	1])  # #5-0
        coeffs_50 = np.array([-1,	1,	0,	0,	1,	1,	0,	0,	1,	0,	0,	0,	0,	-1,	-1,	0,	0,	0])  # #5-1

        coeffs_61 = -np.array([-1,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	-1,	0,	0,	0])  # #6-0
        coeffs_60 = np.array([0,	1,	0,	0,	1,	0,	0,	0,	1,	0,	0,	0,	0,	-1,	0,	0,	0,	0])  # #6-1

        coeffs_71 = np.array([0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	1,	0,	-1,	1,	0,	0,	1])  # #7-0
        coeffs_70 = np.array([-1,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0])  # #7-1

        coeffs_80 = -np.array([-1,	0,	0,	0,	0,	0,	1,	0,	0,	0,	0,	0,	0,	0,	-1,	0,	0,	0])  # #8-0
        coeffs_81 = np.array([0,	0,	-1,	0,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0])  # #8-1

        coeffs_91 = np.array([0,	0,	-1,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0])  # #9-0
        coeffs_90 = np.array([-1,	1,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0,	0])  # #9-1

        coeffs_line2 = np.array([-2,	1,	0,	2,	0,	-6,	1,	-5,	1,	1,	0,	0,	0,	7,	-3,	1,	0,	1])

        col_10 = self.col_matrix(coeffs_10)
        col_11 = self.col_matrix(coeffs_11)
        col_20 = self.col_matrix(coeffs_20)
        col_21 = self.col_matrix(coeffs_21)
        col_30 = self.col_matrix(coeffs_30)
        col_31 = self.col_matrix(coeffs_31)
        col_40 = self.col_matrix(coeffs_40)
        col_41 = self.col_matrix(coeffs_41)
        col_50 = self.col_matrix(coeffs_50)
        col_51 = self.col_matrix(coeffs_51)
        col_60 = self.col_matrix(coeffs_60)
        col_61 = self.col_matrix(coeffs_61)
        col_70 = self.col_matrix(coeffs_70)
        col_71 = self.col_matrix(coeffs_71)
        col_80 = self.col_matrix(coeffs_80)
        col_81 = self.col_matrix(coeffs_81)
        col_90 = self.col_matrix(coeffs_90)
        col_91 = self.col_matrix(coeffs_91)
        col_line2 = self.col_matrix(coeffs_line2)


        # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
        # ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

        Z = self.concat(col_10, col_11, col_20, col_21, col_30, col_31, col_40, col_41, col_50, col_51, 
                        col_60, col_61, col_70, col_71, col_80, col_81, col_90, col_91, col_line2)
        mi = self.evaluate(Z)

        return {
            "name": "Yang",
            "Z": Z,
            "MI": mi,
            "description": "Yang",
        }



    # =========================================================================
    # 便捷方法
    # =========================================================================

    def eval_all_combinations(self, include_dimensionless: bool = True) -> List[Dict[str, object]]:
        """
        评估所有已定义的组合方法。

        Args:
            include_dimensionless: 是否包含 DIMENSIONLESS_DEFS 中定义的无量纲数
        """
        results = []

        # 评估 combination_ 开头的文献组合方法
        print("文献组合:")
        for name in dir(self):
            if name.startswith("combination_") and callable(getattr(self, name)):
                method = getattr(self, name)
                try:
                    result = method()
                    results.append(result)
                    print(f"  {result['name']:16s}: MI = {result['MI']:.6f}")
                except Exception as e:
                    print(f"  {name}: 错误 - {e}")

        # 评估 DIMENSIONLESS_DEFS 中定义的无量纲数
        if include_dimensionless:
            print("\n无量纲数:")
            dim_results = self.eval_all_dimensionless()
            results.extend(dim_results)

        return results

    def check_combination_coeffs(self, verbose: bool = True) -> Dict[str, Dict[str, bool]]:
        """检查各文献组合方法中所有系数向量的量纲一致性 (D@c=0)。自动从源代码提取系数定义。"""
        import inspect
        import re
        
        results = {}
        total, invalid = 0, 0
        
        if verbose:
            print("\n检查文献组合中的系数向量量纲一致性 (D@c=0):")
            print("=" * 60)
        
        # 遍历所有 combination_ 开头的方法
        for name in sorted(dir(self)):
            if not name.startswith("combination_") or not callable(getattr(self, name)):
                continue
            
            method = getattr(self, name)
            combo_name = name.replace("combination_", "")
            
            # 获取方法源代码
            try:
                source = inspect.getsource(method)
            except Exception:
                continue
            
            # 提取 coeffs_N = np.array([...])  # 注释 形式的定义
            pattern = r'(coeffs_\d+)\s*=\s*np\.array\(\[([^\]]+)\]\)\s*(?:#\s*(.+))?'
            matches = re.findall(pattern, source)
            
            if not matches:
                continue
            
            results[combo_name] = {}
            if verbose:
                print(f"\n[{combo_name}]")
            
            for var_name, coeffs_str, comment in matches:
                # 解析系数（处理空格、制表符等）
                coeffs = [float(x.strip()) for x in coeffs_str.replace('\t', ',').split(',') if x.strip()]
                c = np.array(coeffs, dtype=np.float64)
                dim_result = self.D @ c
                is_valid = np.allclose(dim_result, 0, atol=1e-10)
                
                # 使用注释作为项名，否则用变量名
                item_name = comment.strip() if comment else var_name
                
                results[combo_name][item_name] = is_valid
                total += 1
                if not is_valid:
                    invalid += 1
                if verbose:
                    status = "✓" if is_valid else "✗"
                    print(f"  {status} {item_name:25s}: D@c = {dim_result}")
        
        if verbose:
            print("\n" + "=" * 60)
            print(f"共 {total} 项，{invalid} 项不满足量纲守恒" if invalid else f"全部 {total} 项通过!")
        return results

    def eval_from_csv(
        self,
        input_csv: str,
        output_csv: str,
        n_components: int = 1,
        coeff_start_col: int = 2,
    ) -> None:
        """
        从 CSV 读取系数组合，评估 MI 并保存结果。

        Args:
            input_csv: 输入 CSV 路径，格式为 [MI, Sparsity, alpha_0, alpha_1, ..., alpha_17, ...]
            output_csv: 输出 CSV 路径
            n_components: 无量纲数组件数（每组件 18 个系数）
            coeff_start_col: 系数起始列索引（默认 2，即跳过 MI 和 Sparsity 列）
        """
        import pandas as pd

        df = pd.read_csv(input_csv)
        n_rows = len(df)
        n_features = self.n_features  # 18

        # 提取系数矩阵
        coeffs_all = df.iloc[:, coeff_start_col:coeff_start_col + n_components * n_features].values

        # 评估每一行
        mi_list = []
        print(f"\n[eval_from_csv] 开始评估 {n_rows} 行, {n_components} 组件/行")
        print("-" * 60)
        for i in range(n_rows):
            # 重组系数为 (n_features, n_components) 并构造 Z
            coeffs_row = coeffs_all[i].reshape(n_components, n_features).T
            Z = self.log_x @ coeffs_row
            mi = self.evaluate(Z)
            mi_list.append(mi)
            # 打印每行评估结果
            coeffs_str = " | ".join(
                f"c{c}: {coeffs_row[:, c].astype(int)}" for c in range(n_components)
            )
            print(f"[{i:3d}] MI={mi:.6f}  {coeffs_str}")
        print("-" * 60)

        # 构造输出 DataFrame
        result_df = pd.DataFrame({
            "MI_new": mi_list,
            "y_type": self.get_y_name(),
        })
        # 保留原始系数列
        for j in range(n_components * n_features):
            col_name = f"alpha_{j}"
            result_df[col_name] = coeffs_all[:, j]

        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        result_df.to_csv(output_csv, index=False, float_format="%.6f")
        print(f"[eval_from_csv] 已保存 {n_rows} 行结果到: {output_csv}")

    def print_data_info(self):
        """打印数据信息，便于构造组合时参考。"""
        print("\n" + "=" * 60)
        print("物性列 (x_data / log_x):")
        for i, name in enumerate(self.PROP_NAMES):
            col = self.x_raw[:, i]
            print(f"  [{i:2d}] {name:12s}: min={col.min():.4g}, max={col.max():.4g}")

        print("\nOrigin 列 (origin):")
        for i, name in enumerate(self.ORIGIN_NAMES):
            col = self.origin[:, i]
            print(f"  [{i}] {name:8s}: min={col.min():.4g}, max={col.max():.4g}")

        print("\n因变量 y:")
        print(f"  y_raw: min={self.y_raw.min():.4g}, max={self.y_raw.max():.4g}")
        print(f"  y (log={self.log_y}): min={self.y.min():.4g}, max={self.y.max():.4g}")
        print("=" * 60 + "\n")

    # =========================================================================
    # 数据导出方法
    # =========================================================================

    def export_combination_to_csv(
        self,
        combination_name: str,
        output_path: str,
        col_names: Optional[List[str]] = None,
        include_origin: bool = True,
        include_raw_props: bool = False,
        save_scatter: bool = True,
    ) -> str:
        """
        评估指定组合并将自变量、因变量数据导出到 CSV 文件，同时生成散点组合图。

        Args:
            combination_name: 组合方法名称（不含 combination_ 前缀，如 "Katto", "Shah" 等）
            output_path: 输出 CSV 文件路径
            col_names: 自变量列名列表（可选，若不提供则自动命名为 Z_0, Z_1, ...）
            include_origin: 是否包含原始 origin 数据列（d, Lh, xin, P_Pc, P, G, qw, Bo）
            include_raw_props: 是否包含原始物性数据列（18 个物性）
            save_scatter: 是否保存每个自变量 vs 因变量的散点组合图到 results_pic 目录

        Returns:
            输出文件路径
        """
        # 查找并调用组合方法
        method_name = f"combination_{combination_name}"
        if not hasattr(self, method_name):
            # 尝试检查是否是无量纲数
            if combination_name in self.DIMENSIONLESS_DEFS:
                result = self.eval_dimensionless(combination_name)
            else:
                available = [n.replace("combination_", "") for n in dir(self) 
                            if n.startswith("combination_")]
                available += list(self.DIMENSIONLESS_DEFS.keys())
                raise ValueError(
                    f"未找到组合 '{combination_name}'，可用的组合: {available}"
                )
        else:
            method = getattr(self, method_name)
            result = method()

        Z = result["Z"]
        mi = result["MI"]
        desc = result.get("description", combination_name)

        return self._export_Z_y_to_csv(
            Z=Z,
            output_path=output_path,
            combination_name=combination_name,
            col_names=col_names,
            include_origin=include_origin,
            include_raw_props=include_raw_props,
            mi_value=mi,
            description=desc,
            save_scatter=save_scatter,
        )

    def _export_Z_y_to_csv(
        self,
        Z: np.ndarray,
        output_path: str,
        combination_name: str = "custom",
        col_names: Optional[List[str]] = None,
        include_origin: bool = True,
        include_raw_props: bool = False,
        mi_value: Optional[float] = None,
        description: str = "",
        save_scatter: bool = True,
    ) -> str:
        """
        将自变量矩阵 Z 和因变量 y 导出到 CSV 文件（内部方法）。

        Args:
            Z: 自变量矩阵 (n_samples, k)
            output_path: 输出 CSV 文件路径
            combination_name: 组合名称（用于标识）
            col_names: 自变量列名列表
            include_origin: 是否包含原始 origin 数据列
            include_raw_props: 是否包含原始物性数据列
            mi_value: 互信息值（可选，写入文件头注释）
            description: 描述信息
            save_scatter: 是否保存自变量 vs 因变量的散点组合图

        Returns:
            输出文件路径
        """
        import pandas as pd

        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        n_cols = Z.shape[1]

        # 自动生成列名
        if col_names is None:
            col_names = [f"Z_{i}" for i in range(n_cols)]
        elif len(col_names) != n_cols:
            raise ValueError(f"col_names 长度 ({len(col_names)}) 与 Z 列数 ({n_cols}) 不匹配")

        # 构建 DataFrame
        data_dict = {}

        # 1. 自变量 Z 列
        for i, name in enumerate(col_names):
            data_dict[name] = Z[:, i]

        # 2. 因变量 y
        data_dict["y"] = self.y
        data_dict["y_raw"] = self.y_raw

        # 3. 原始 origin 数据（可选）
        if include_origin:
            for i, name in enumerate(self.ORIGIN_NAMES):
                data_dict[f"origin_{name}"] = self.origin[:, i]

        # 4. 原始物性数据（可选）
        if include_raw_props:
            for i, name in enumerate(self.PROP_NAMES):
                data_dict[f"prop_{name}"] = self.x_raw[:, i]

        df = pd.DataFrame(data_dict)

        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # 保存 CSV
        df.to_csv(output_path, index=False, float_format="%.8g")

        # 绘制并保存散点组合图
        if save_scatter:
            self._plot_scatter_combination(
                Z=Z,
                col_names=col_names,
                combination_name=combination_name,
                output_path=output_path,
                mi_value=mi_value,
                description=description,
            )

        # 打印信息
        y_name = getattr(self, "_current_y_name", "default")
        print(f"\n[export_combination_to_csv] 数据已导出")
        print(f"  组合名称: {combination_name}")
        print(f"  描述: {description}")
        print(f"  因变量: {y_name}")
        if mi_value is not None:
            print(f"  MI: {mi_value:.6f}")
        print(f"  样本数: {self.n_samples}")
        print(f"  自变量列: {col_names}")
        print(f"  包含 origin: {include_origin}")
        print(f"  包含物性: {include_raw_props}")
        print(f"  输出路径: {output_path}")

        return output_path

    def _plot_scatter_combination(
        self,
        Z: np.ndarray,
        col_names: List[str],
        combination_name: str,
        output_path: str,
        mi_value: Optional[float] = None,
        description: str = "",
    ) -> str:
        """
        绘制每个自变量列与因变量 y 的散点图，拼成组合图并保存到 results_pic 目录。

        Args:
            Z: 自变量矩阵 (n_samples, k)
            col_names: 自变量列名列表
            combination_name: 组合名称
            output_path: CSV 输出路径（用于确定 results_pic 所在的基准目录）
            mi_value: 互信息值（可选，显示在标题中）
            description: 描述信息

        Returns:
            图片保存路径
        """
        n_cols = Z.shape[1]
        y_name = getattr(self, "_current_y_name", "y")

        # 根据列数自动确定子图布局：最多 4 列
        max_per_row = 4
        n_rows_fig = int(np.ceil(n_cols / max_per_row))
        n_cols_fig = min(n_cols, max_per_row)

        fig, axes = plt.subplots(
            n_rows_fig, n_cols_fig,
            figsize=(4.5 * n_cols_fig, 4 * n_rows_fig),
            squeeze=False,
        )

        for i in range(n_cols):
            row_idx = i // max_per_row
            col_idx = i % max_per_row
            ax = axes[row_idx, col_idx]

            ax.scatter(Z[:, i], self.y, s=3, alpha=0.35, edgecolors="none", c="#1f77b4")
            ax.set_xlabel(col_names[i], fontsize=10)
            ax.set_ylabel(y_name, fontsize=10)
            ax.set_title(f"{col_names[i]}  vs  {y_name}", fontsize=10)
            ax.tick_params(labelsize=8)
            ax.grid(True, linewidth=0.3, alpha=0.5)

        # 隐藏多余的子图
        for i in range(n_cols, n_rows_fig * n_cols_fig):
            row_idx = i // max_per_row
            col_idx = i % max_per_row
            axes[row_idx, col_idx].set_visible(False)

        # 总标题
        mi_str = f"  |  MI = {mi_value:.6f}" if mi_value is not None else ""
        fig.suptitle(
            f"{combination_name} ({description}){mi_str}",
            fontsize=13, fontweight="bold", y=1.01,
        )
        fig.tight_layout()

        # 保存到 ROOT/results_pic 目录
        pic_dir = os.path.join(self.root_path, "results_pic")
        os.makedirs(pic_dir, exist_ok=True)

        pic_filename = f"{combination_name}_{y_name}_scatter.png"
        pic_path = os.path.join(pic_dir, pic_filename)

        fig.savefig(pic_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        print(f"  [scatter] 散点组合图已保存: {pic_path}")
        return pic_path

    def export_custom_Z_to_csv(
        self,
        Z: np.ndarray,
        output_path: str,
        col_names: Optional[List[str]] = None,
        include_origin: bool = True,
        include_raw_props: bool = False,
        save_scatter: bool = True,
    ) -> str:
        """
        将自定义的自变量矩阵 Z 和当前因变量 y 导出到 CSV 文件。

        Args:
            Z: 自变量矩阵 (n_samples, k)
            output_path: 输出 CSV 文件路径
            col_names: 自变量列名列表
            include_origin: 是否包含原始 origin 数据列
            include_raw_props: 是否包含原始物性数据列
            save_scatter: 是否保存每个自变量 vs 因变量的散点组合图到 results_pic 目录

        Returns:
            输出文件路径

        示例:
            >>> Z = fme.concat(fme.col_prop("Ref"), fme.col_origin("P_Pc", log=True))
            >>> fme.export_custom_Z_to_csv(Z, "output/my_data.csv", col_names=["Re_f", "log_P_Pc"])
        """
        mi = self.evaluate(Z)
        return self._export_Z_y_to_csv(
            Z=Z,
            output_path=output_path,
            combination_name="custom",
            col_names=col_names,
            include_origin=include_origin,
            include_raw_props=include_raw_props,
            mi_value=mi,
            description="自定义组合",
            save_scatter=save_scatter,
        )


# =============================================================================
# 直接运行示例
# =============================================================================

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    ROOT = os.path.dirname(os.path.abspath(__file__))

    fme = FlexibleMatrixEval(
        root_path=ROOT,
        log_y=True,
        mi_backend="plugin",
        k=5,
    )

    fme.print_data_info()

    # 检查所有无量纲数定义的量纲一致性
    fme.check_all_dimensionless_defs()

    # 检查文献组合中的系数向量量纲一致性
    fme.check_combination_coeffs()

    # 列出所有可用的因变量定义
    fme.list_y_defs()

    # ========== 公平横向评估示例 ==========
    # 固定一种因变量，评估所有组合
    
    y_name = "Bo_star"   # Barnett_y, 
    print(f"\n{'='*60}")
    print(f"因变量: {y_name}")
    print(f"{'='*60}")
    fme.set_y_by_name(y_name)
    print(f"H(y) = {fme.get_H_y():.6f}")

    print("\n评估所有组合:")
    print("-" * 40)
    #results = fme.eval_all_combinations()
    print("-" * 40)

    # ========== 从 CSV 读取系数并重新评估 MI 示例 ==========
    # fme.set_y_by_name("Bo")  # 更换因变量
    """
    fme.eval_from_csv(
         input_csv=ROOT + "/model_BoInt/results_int_260203_nc01_g030120_sd0042_pareto.csv",
         output_csv=ROOT + "/results/reeval_Bo_nc01_g030020_sd0042.csv",
         n_components=1,
         coeff_start_col=2,
     )
    """
    fme.export_combination_to_csv(combination_name="Yang", 
                                  output_path=ROOT + "/results/results_int_260109_nc02_g030020_num18_data.csv")
