"""
SolSearch.py

从数据集 A 中查找与数据集 B 匹配的数据。

功能：
1. 加载两个 CSV 数据集（格式与 dataExp 的 18prop 一致）
2. 构造无量纲自变量（使用系数矩阵方式）
3. 遍历 B 的每一行，在 A 中查找所有无量纲变量都匹配的行
4. 统计匹配数量的分布

使用方式：
    python SolSearch.py --csv_a path/to/a.csv --csv_b path/to/b.csv --tol 0.01
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy import genfromtxt

from SolMIDA_config import DEFAULT_DTYPE

NP_DTYPE = np.dtype(DEFAULT_DTYPE)


# =============================================================================
# 18 个物性列的名称（与 dataExp 18prop 对应）
# [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
#  9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g, 16d(rhof/rhog)/dP, 17dTsat/dP]
# =============================================================================
PROP_NAMES = [
    "d", "L", "rhof", "rhog", "drho", "muf", "mug", "hfg", "dh",
    "cpf", "cpg", "kf", "kg", "eta", "G", "g", "dRhodP", "dTsatdP"
]


class DataMatcher:
    """
    数据匹配器，用于在数据集 A 中查找与数据集 B 匹配的数据。
    """

    def __init__(
        self,
        tolerance: float = 0.01,
        skip_header: int = 2,
        start_col: int = 2,
        root_path: str = '',
    ):
        """
        初始化数据匹配器。

        Args:
            tolerance: 匹配的绝对误差容许值
            skip_header: CSV 跳过的行数
            start_col: 数据开始的列索引
            root_path: 根路径，CSV 文件位于 root_path/CHFBench/csv/ 下
        """
        self.root = root_path
        self.csv_a = self.root + '/CHFBench/csv/' + 'table-2006-250313-18prop-csv.csv'
        self.csv_b = self.root + '/CHFBench/csv/' + 'Guo-260126-18prop-csv.csv'
        self.tolerance = tolerance

        # 加载数据
        print(f"加载数据集 A: {self.csv_a}")
        self.x_a, self.y_a = self._load_csv(self.csv_a, skip_header, start_col)
        print(f"  A 数据量: {len(self.x_a)}")

        print(f"加载数据集 B: {self.csv_b}")
        self.x_b, self.y_b = self._load_csv(self.csv_b, skip_header, start_col)
        print(f"  B 数据量: {len(self.x_b)}")

        # 确保特征数一致
        if self.x_a.shape[1] != self.x_b.shape[1]:
            raise ValueError(
                f"特征数不一致: A={self.x_a.shape[1]}, B={self.x_b.shape[1]}"
            )

        self.n_features = self.x_a.shape[1]
        print(f"特征数: {self.n_features}")

        # 对数变换
        self.log_x_a = np.log(self.x_a)
        self.log_x_b = np.log(self.x_b)

        # 无量纲变量（初始为 None，需要调用 build_dimensionless 构建）
        self.dim_a: Optional[np.ndarray] = None
        self.dim_b: Optional[np.ndarray] = None
        self.dim_names: List[str] = []

    def _load_csv(
        self, csv_path: str, skip_header: int, start_col: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载 CSV 数据。

        返回:
            x_data: 自变量 (n, 18)
            y_data: 因变量 (n, 1)
        """
        data = genfromtxt(csv_path, dtype=NP_DTYPE, delimiter=',', skip_header=skip_header)
        data = data[:, start_col:]  # 跳过前几列（如编号列）

        # 最后 3 列是输出相关的，取最后一列作为 y
        x_data = data[:, :-3]
        y_data = data[:, [-1]]

        return x_data, y_data

    def build_dimensionless_matrix(self, coeffs: np.ndarray, names: Optional[List[str]] = None):
        """
        通过系数矩阵构造无量纲变量。

        无量纲变量通过 log_x @ coeffs 计算（等价于原始变量的幂次组合取对数）

        Args:
            coeffs: 系数矩阵 (n_features, n_dim)，每列代表一个无量纲变量
            names: 无量纲变量的名称列表

        示例：
            构造 L/d 和 drho/rhof:
            coeffs = np.array([
                [-1, 0],   # d:     L/d 取 -1, drho/rhof 取 0
                [1, 0],    # L:     L/d 取 1
                [0, -1],   # rhof:  drho/rhof 取 -1
                [0, 0],    # rhog
                [0, 1],    # drho:  drho/rhof 取 1
                ...        # 其他列为 0
            ])
        """
        coeffs = np.asarray(coeffs, dtype=np.float64)
        if coeffs.ndim == 1:
            coeffs = coeffs.reshape(-1, 1)

        if coeffs.shape[0] != self.n_features:
            raise ValueError(
                f"coeffs 行数 ({coeffs.shape[0]}) 必须等于特征数 ({self.n_features})"
            )

        self.dim_a = self.log_x_a @ coeffs
        self.dim_b = self.log_x_b @ coeffs

        n_dim = coeffs.shape[1]
        if names is not None and len(names) == n_dim:
            self.dim_names = names
        else:
            self.dim_names = [f"dim_{i}" for i in range(n_dim)]

        print(f"构建了 {n_dim} 个无量纲变量: {self.dim_names}")

    def build_dimensionless_katto(self):
        """
        按照 Katto 方式构造无量纲自变量（与 matrixeval_f.py 中的 combination_Katto 一致）。

        Katto 的无量纲数包括:
        1. rhog/rhof (密度比)
        2. Wed = d * G^2 / (rhof * eta) (韦伯数)
        3. L_h/d (长径比)
        4. dh/h_fg (焓差比)

        物性列索引:
        [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
         9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g, 16dRhodP, 17dTsatdP]
        """
        # 系数矩阵：每行对应一个物性，每列对应一个无量纲变量
        # 参考 matrixeval_f.py 中的 combination_Katto
        #                       d   L rhof rhog drho  muf  mug  hfg   dh  cpf  cpg   kf   kg  eta    G    g dRhodP dTsatdP
        coeffs_1 = np.array([+0, +0,  -1,  +1,   +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,    +0,     +0])  # rhog/rhof
        coeffs_2 = np.array([+1, +0,  -1,  +0,   +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  -1,  +2,  +0,    +0,     +0])  # Wed = d*G^2/(rhof*eta)
        coeffs_3 = np.array([-1, +1,  +0,  +0,   +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,  +0,    +0,     +0])  # L_h/d
        coeffs_4 = np.array([+0, +0,  +0,  +0,   +0,  +0,  +0,  -1,  +1,  +0,  +0,  +0,  +0,  +0,  +0,  +0,    +0,     +0])  # dh/h_fg

        coeffs = np.column_stack([coeffs_1, coeffs_2, coeffs_3, coeffs_4])
        names = ["rhog/rhof", "Wed", "L_h/d", "dh/h_fg"]

        self.build_dimensionless_matrix(coeffs, names)

    def build_dimensionless_direct(self):
        """
        直接使用 log_x 作为无量纲变量（所有 18 个物性的对数值）。
        """
        self.dim_a = self.log_x_a.copy()
        self.dim_b = self.log_x_b.copy()
        self.dim_names = PROP_NAMES.copy()
        print(f"使用全部 {len(self.dim_names)} 个物性对数作为无量纲变量")

    def find_matches(self) -> Dict[int, List[int]]:
        """
        对 B 的每一行，在 A 中查找所有无量纲变量都匹配的行。

        返回:
            matches: {b_row_idx: [a_row_idx1, a_row_idx2, ...]}
        """
        if self.dim_a is None or self.dim_b is None:
            raise ValueError("请先调用 build_dimensionless_* 方法构建无量纲变量")

        matches = {}
        n_b = len(self.dim_b)
        n_a = len(self.dim_a)

        print(f"\n开始匹配，容许值 = {self.tolerance}")
        print(f"在 A ({n_a} 条) 中搜索与 B ({n_b} 条) 匹配的数据...")

        for i in range(n_b):
            b_row = self.dim_b[i]
            # 计算与 A 每行的绝对误差
            abs_diff = np.abs(self.dim_a - b_row)  # (n_a, n_dim)
            # 所有无量纲变量的误差都小于容许值
            match_mask = np.all(abs_diff <= self.tolerance, axis=1)
            match_indices = np.where(match_mask)[0].tolist()
            matches[i] = match_indices

            if (i + 1) % 1000 == 0:
                print(f"  已处理 {i + 1}/{n_b} 行...")

        return matches

    def find_partial_matches(self) -> Dict[int, Dict[int, int]]:
        """
        对 B 的每一行，统计在 A 中不同列数匹配的数据量。

        返回:
            partial_matches: {b_row_idx: {matched_cols: count}}
            例如: {0: {4: 5, 3: 20, 2: 100, 1: 500, 0: 1000}}
            表示 B 的第 0 行在 A 中有 5 条数据 4 列都匹配，20 条数据 3 列匹配，以此类推
        """
        if self.dim_a is None or self.dim_b is None:
            raise ValueError("请先调用 build_dimensionless_* 方法构建无量纲变量")

        partial_matches = {}
        n_b = len(self.dim_b)
        n_a = len(self.dim_a)
        n_dim = self.dim_a.shape[1]

        print(f"\n开始部分匹配统计，容许值 = {self.tolerance}")
        print(f"在 A ({n_a} 条) 中搜索与 B ({n_b} 条) 的部分匹配...")

        for i in range(n_b):
            b_row = self.dim_b[i]
            # 计算与 A 每行的绝对误差
            abs_diff = np.abs(self.dim_a - b_row)  # (n_a, n_dim)
            # 每列是否匹配
            col_match = abs_diff <= self.tolerance  # (n_a, n_dim)
            # 每行匹配的列数
            matched_cols_per_row = np.sum(col_match, axis=1)  # (n_a,)
            # 统计不同匹配列数的数量
            col_counts = Counter(matched_cols_per_row.tolist())
            partial_matches[i] = dict(col_counts)

            if (i + 1) % 1000 == 0:
                print(f"  已处理 {i + 1}/{n_b} 行...")

        return partial_matches

    def get_partial_match_statistics(self, partial_matches: Dict[int, Dict[int, int]]) -> Dict[int, Dict[int, int]]:
        """
        汇总部分匹配统计：对于每个匹配列数阈值，统计 B 中有多少条数据能找到至少 N 个匹配。

        返回:
            stats: {matched_cols: {match_count_threshold: b_count}}
            例如: {4: {1: 100, 5: 50, 10: 20}, 3: {1: 500, 5: 300, 10: 150}, ...}
            表示：对于 4 列都匹配，B 中有 100 条数据能找到至少 1 个匹配，50 条能找到至少 5 个，20 条能找到至少 10 个
        """
        n_dim = len(self.dim_names)
        thresholds = [1, 2, 3, 4, 5, 10, 20, 50]

        stats = {}
        for col_req in range(n_dim, 0, -1):  # 从最高列数到 1
            stats[col_req] = {}
            for thresh in thresholds:
                # 统计 B 中有多少条数据，在 A 中能找到至少 thresh 条 col_req 列匹配的数据
                count = 0
                for b_idx, col_counts in partial_matches.items():
                    # 累计 col_req 及以上列数匹配的数量
                    total_matches = sum(cnt for cols, cnt in col_counts.items() if cols >= col_req)
                    if total_matches >= thresh:
                        count += 1
                stats[col_req][thresh] = count

        return stats

    def get_match_statistics(self, matches: Dict[int, List[int]]) -> Dict[int, int]:
        """
        统计匹配数量的分布。

        Args:
            matches: find_matches 的返回值

        Returns:
            count_dist: {匹配数: 数据条数}
        """
        match_counts = [len(v) for v in matches.values()]
        count_dist = Counter(match_counts)
        return dict(sorted(count_dist.items()))

    def report(self, matches: Dict[int, List[int]]) -> None:
        """
        打印匹配报告。
        """
        count_dist = self.get_match_statistics(matches)

        print("\n" + "=" * 60)
        print("匹配统计报告")
        print("=" * 60)
        print(f"数据集 A: {self.csv_a}")
        print(f"数据集 B: {self.csv_b}")
        print(f"容许值: {self.tolerance}")
        print(f"无量纲变量数: {len(self.dim_names)}")
        print(f"无量纲变量: {self.dim_names}")
        print("-" * 60)
        print(f"{'匹配数':<15} {'B 中数据条数':<15} {'占比':<15}")
        print("-" * 60)

        total = len(matches)
        for count, num in count_dist.items():
            pct = num / total * 100
            print(f"{count:<15} {num:<15} {pct:.2f}%")

        print("-" * 60)

        # 统计有匹配的数据条数
        has_match = sum(1 for v in matches.values() if len(v) > 0)
        print(f"有匹配的数据: {has_match}/{total} ({has_match/total*100:.2f}%)")

        # 统计不同匹配阈值的数据条数
        thresholds = [1, 2, 3, 4, 5, 10]
        print("\n按匹配数阈值统计（全部列匹配）：")
        for thresh in thresholds:
            count = sum(1 for v in matches.values() if len(v) >= thresh)
            print(f"  匹配数 >= {thresh}: {count}/{total} ({count/total*100:.2f}%)")

        print("=" * 60)

    def report_partial(self, partial_matches: Dict[int, Dict[int, int]]) -> None:
        """
        打印部分匹配报告。
        """
        stats = self.get_partial_match_statistics(partial_matches)
        total = len(partial_matches)
        n_dim = len(self.dim_names)

        print("\n" + "=" * 80)
        print("部分匹配统计报告")
        print("=" * 80)
        print(f"无量纲变量数: {n_dim}")
        print(f"无量纲变量: {self.dim_names}")
        print(f"容许值: {self.tolerance}")
        print("-" * 80)

        # 表头
        thresholds = [1, 2, 3, 4, 5, 10, 20, 50]
        header = f"{'匹配列数':<12}"
        for thresh in thresholds:
            header += f"{'≥'+str(thresh)+'条':<10}"
        print(header)
        print("-" * 80)

        # 每行：不同列数匹配的统计
        for col_req in range(n_dim, 0, -1):
            row = f"{col_req}列一致    "
            for thresh in thresholds:
                count = stats[col_req].get(thresh, 0)
                pct = count / total * 100
                row += f"{count}({pct:.1f}%)  "
            print(row)

        print("-" * 80)
        print(f"B 数据总量: {total}")
        print("=" * 80)

        # 详细统计：每个列数匹配的分布
        print("\n详细分布（B 中每条数据在 A 中找到的匹配数分布）：")
        for col_req in range(n_dim, 0, -1):
            print(f"\n--- {col_req} 列一致 ---")
            # 统计 B 中每条数据能找到多少个 col_req 列匹配的数据
            match_counts = []
            for b_idx, col_counts in partial_matches.items():
                total_matches = sum(cnt for cols, cnt in col_counts.items() if cols >= col_req)
                match_counts.append(total_matches)

            count_dist = Counter(match_counts)
            sorted_counts = sorted(count_dist.items())

            # 只显示前 10 个和后 5 个
            if len(sorted_counts) <= 15:
                for match_cnt, b_cnt in sorted_counts:
                    print(f"  找到 {match_cnt} 个匹配: {b_cnt} 条 ({b_cnt/total*100:.2f}%)")
            else:
                for match_cnt, b_cnt in sorted_counts[:10]:
                    print(f"  找到 {match_cnt} 个匹配: {b_cnt} 条 ({b_cnt/total*100:.2f}%)")
                print(f"  ... (省略 {len(sorted_counts) - 15} 项)")
                for match_cnt, b_cnt in sorted_counts[-5:]:
                    print(f"  找到 {match_cnt} 个匹配: {b_cnt} 条 ({b_cnt/total*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="从数据集 A 中查找与数据集 B 匹配的数据")
    parser.add_argument("--root", type=str, default="", help="根路径，CSV 文件位于 root/CHFBench/csv/ 下")
    parser.add_argument("--tol", type=float, default=0.01, help="匹配的绝对误差容许值")
    parser.add_argument(
        "--mode",
        type=str,
        default="katto",
        choices=["katto", "direct"],
        help="无量纲变量构造方式: katto 或 direct"
    )
    parser.add_argument("--skip_header", type=int, default=2, help="CSV 跳过的行数")
    parser.add_argument("--start_col", type=int, default=2, help="数据开始的列索引")

    args = parser.parse_args()

    matcher = DataMatcher(
        tolerance=args.tol,
        skip_header=args.skip_header,
        start_col=args.start_col,
        root_path=args.root,
    )

    # 构建无量纲变量
    if args.mode == "katto":
        matcher.build_dimensionless_katto()
    else:
        matcher.build_dimensionless_direct()

    # 查找完全匹配
    matches = matcher.find_matches()

    # 打印完全匹配报告
    matcher.report(matches)

    # 查找部分匹配
    partial_matches = matcher.find_partial_matches()

    # 打印部分匹配报告
    matcher.report_partial(partial_matches)


# =============================================================================
# 使用示例
# =============================================================================

if __name__ == "__main__":
    # 如果没有命令行参数，使用默认路径运行
    import sys
    if len(sys.argv) == 1:
        # 默认使用当前文件所在目录作为 root_path
        ROOT = os.path.dirname(os.path.abspath(__file__))

        matcher = DataMatcher(
            tolerance=0.01,
            root_path=ROOT,
        )

        # 使用 Katto 无量纲变量
        matcher.build_dimensionless_katto()

        # 查找完全匹配
        matches = matcher.find_matches()

        # 打印完全匹配报告
        matcher.report(matches)

        # 查找部分匹配
        partial_matches = matcher.find_partial_matches()

        # 打印部分匹配报告
        matcher.report_partial(partial_matches)
    else:
        main()
