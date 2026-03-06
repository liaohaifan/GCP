from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from dataExp import ExpData
from SolMIDA_config import set_default_dtype, set_kdtree_eps, smith_normal_form_nullspace
from SolMIDA_metrics import (
    BinningConfig,
    EstimatorProvider,
    MIBackendConfig,
    MIStabilityConfig,
    PermutationConfig,
)


def run_matrix_eval(
    root_path: str,
    manual_matrix: np.ndarray,
    *,
    rate: float = 0.8,
    seed: int = 42,
    isLUT: int = 3,
    device: str = "cpu",
    log_y: bool = True,
    # ---- 互信息后端配置（与 CalMIDAOnce 一致）----
    mi_backend: str = "plugin",
    use_nmi: bool = False,
    mi_normalize: bool = False,
    mi_normalize_eps: float = 1e-6,
    k: int = 5,
    # ---- 稳定性参数 ----
    mi_stab_jitter_scale: float = 1e-3,
    # ---- 置换检验参数 ----
    mi_perm_n: int = 0,
    mi_perm_baseline: str = "p95",
    mi_perm_subtract: bool = True,
    mi_perm_return_details: bool = False,
    mi_denominator: Optional[float] = None,
    # ---- Plugin 专属参数 ----
    mi_n_bins: int = 10,
    mi_bin_strategy: str = "quantile",
    mi_bin_eps: float = 1e-12,
    # ---- 其他参数 ----
    round_v: bool = False,
    dtype: np.dtype | type = np.float32,
    kdtree_eps: float = 0.1,
    print_manual_check: bool = False,
    include_l1_raw: bool = False,
    warn_tol: float = 1e-6,
) -> List[Dict[str, object]]:
    """
    评估手动指定的投影矩阵的联合互信息 I(Z; Y)，其中 Z = log_x @ B。

    参数:
        root_path: 数据根目录
        manual_matrix: 投影系数矩阵，形状为 (n_individuals, n_components * n_features)
            - 每一行是一个独立的待评估个体
            - 每行内部是多个 component 拼接: [comp1_feat1, ..., comp1_featN, comp2_feat1, ..., comp2_featN, ...]
            - n_components 通过 row_length // D.shape[1] 自动计算
            - 例如: n_features=7, n_components=2 时，每行长度为 14

    返回:
        列表，每个元素是一个字典，包含该个体的联合 MI、稀疏度等信息
    """
    set_default_dtype(dtype)
    set_kdtree_eps(kdtree_eps)

    md = ExpData(rate=rate, seed=seed, root_path=root_path, device=device, isLUT=isLUT)
    log_x = np.log(md.x_data)
    y = np.log(md.y_data) if log_y else md.y_data.ravel()

    W_int = smith_normal_form_nullspace(md.D)
    n_features = md.D.shape[1]  # 特征数量（D 的列数）

    print(f"D matrix shape: {md.D.shape}")
    print(f"W_int shape: {W_int.shape}")
    print(f"W_int:\n{W_int}")

    # 确保 manual_matrix 是 2D
    manual_matrix = np.atleast_2d(manual_matrix)
    n_individuals, row_length = manual_matrix.shape

    if row_length % n_features != 0:
        raise ValueError(
            f"Row length ({row_length}) must be divisible by n_features ({n_features})"
        )

    n_components = row_length // n_features
    print(f"\nInput: {n_individuals} individual(s), each with {n_components} component(s) × {n_features} features")

    # 构建与 CalMIDAOnce 一致的 MI 配置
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
    mi_cfg = MIBackendConfig(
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
    mi_func = EstimatorProvider(y, mi_cfg)

    print("\n" + "=" * 80)
    print(f"Evaluating {n_individuals} individual(s)")
    print("=" * 80)

    results: List[Dict[str, object]] = []

    for idx, row in enumerate(manual_matrix):
        # 将这一行 reshape 成 (n_components, n_features)
        components = row.reshape(n_components, n_features)

        if print_manual_check:
            print(f"\nIndividual {idx + 1} components (reshaped):")
            print(components)
            print("Components @ D.T (should be ~0):")
            print(components @ md.D.T)

        # 对每个 component 求解整数向量
        valid_comps = []
        V_list = []
        errors = []

        for i, comp in enumerate(components):
            if np.linalg.norm(comp) < 1e-12:
                continue

            try:
                v, _, _, _ = np.linalg.lstsq(W_int, comp, rcond=None)
                if round_v:
                    v = np.round(v).astype(int)
                reconstructed = W_int @ v
                error = float(np.linalg.norm(reconstructed - comp))
                if error > warn_tol:
                    print(
                        f"  Individual {idx + 1}, Component {i + 1}: reconstruction error {error:.6f}"
                    )
                valid_comps.append(i)
                V_list.append(v)
                errors.append(error)
            except np.linalg.LinAlgError:
                print(f"  Individual {idx + 1}, Component {i + 1}: failed to solve")
                continue

        if len(V_list) == 0:
            results.append({
                "index": idx,
                "MI": 0.0,
                "n_components": 0,
                "valid_components": [],
                "L0_sparsity": 0.0,
                "L1_sparsity": 0.0,
            })
            print(f"Individual {idx + 1:3d} | MI: {'N/A':>8} | No valid components")
            continue

        # V: (k, n_valid_components)
        V = np.column_stack(V_list)
        # B: (n_features, n_valid_components)
        B = W_int @ V
        # Z: (n_samples, n_valid_components)
        Z = log_x @ B

        # 计算联合 MI
        mi = float(mi_func(Z))

        # 计算稀疏度指标
        n_valid = len(V_list)
        l0_sparsity = float(np.count_nonzero(np.abs(B) > 1e-12)) / n_valid
        l1_sparsity = float(np.sum(np.abs(B))) / n_valid

        record: Dict[str, object] = {
            "index": idx,
            "MI": mi,
            "n_components": n_valid,
            "valid_components": valid_comps,
            "L0_sparsity": l0_sparsity,
            "L1_sparsity": l1_sparsity,
            "coefficient_matrix_B": B.tolist(),
            "integer_matrix_V": V.tolist(),
            "reconstruction_errors": errors,
        }

        if include_l1_raw:
            record["L1_raw"] = float(np.sum(np.abs(B)))

        results.append(record)

        if include_l1_raw:
            print(
                f"Individual {idx + 1:3d} | MI: {mi:8.6f} | "
                f"Components: {n_valid}/{n_components} | "
                f"L0: {l0_sparsity:.2f} | L1: {l1_sparsity:.4f} | "
                f"L1_raw: {record['L1_raw']:.3f}"
            )
        else:
            print(
                f"Individual {idx + 1:3d} | MI: {mi:8.6f} | "
                f"Components: {n_valid}/{n_components} | "
                f"L0: {l0_sparsity:.2f} | L1: {l1_sparsity:.4f}"
            )

    print("=" * 80)
    return results
