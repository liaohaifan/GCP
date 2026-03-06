from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from SolMIDA_metrics import (
    BinningConfig,
    EstimatorProvider,
    MIBackendConfig,
    PermutationConfig,
)


def _topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, a.size, b.size)
    if k == 0:
        return 0.0
    idx_a = np.argsort(-a)[:k]
    idx_b = np.argsort(-b)[:k]
    inter = len(set(idx_a.tolist()) & set(idx_b.tolist()))
    return inter / float(k)


def evaluate_plugin_vs_ksg(
    Z_list: Sequence[np.ndarray],
    y: np.ndarray,
    *,
    bin_grid: Iterable[int] = (5, 10, 15),
    strategy: str = "quantile",
    k: int = 6,
    subsample_frac: float = 0.8,
    n_repeats: int = 10,
    top_k: int = 5,
    rng: np.random.Generator | int | None = None,
) -> Tuple[list, dict]:
    """
    Compare plug-in vs KSG ranking consistency on a list of candidate Z values.

    Returns (records, summary), where records contains per-repeat details.
    """
    rng = np.random.default_rng(rng)
    records = []

    for n_bins in bin_grid:
        bin_cfg = BinningConfig(n_bins=int(n_bins), strategy=strategy)
        for _ in range(int(n_repeats)):
            if subsample_frac < 1.0:
                n = len(y)
                m = max(1, int(n * subsample_frac))
                idx = rng.choice(n, size=m, replace=False)
            else:
                idx = slice(None)
            plugin_cfg = MIBackendConfig(
                backend="plugin",
                use_nmi=True,
                bin_cfg=bin_cfg,
                perm_cfg=PermutationConfig(n_perm=0),
            )
            ksg_cfg = MIBackendConfig(
                backend="ksg",
                use_nmi=True,
                k=k,
            )
            plugin_est = EstimatorProvider(y[idx], plugin_cfg)
            ksg_est = EstimatorProvider(y[idx], ksg_cfg)

            plugin_scores = np.array([plugin_est(Z[idx]) for Z in Z_list], dtype=np.float64)
            ksg_scores = np.array([ksg_est(Z[idx]) for Z in Z_list], dtype=np.float64)

            corr = spearmanr(plugin_scores, ksg_scores).correlation
            overlap = _topk_overlap(plugin_scores, ksg_scores, k=top_k)

            y_shuffle = rng.permutation(y[idx])
            plugin_shuffle = EstimatorProvider(y_shuffle, plugin_cfg)
            shuffle_scores = np.array([plugin_shuffle(Z[idx]) for Z in Z_list], dtype=np.float64)

            records.append(
                {
                    "n_bins": int(n_bins),
                    "subsample_frac": float(subsample_frac),
                    "spearman": float(corr) if np.isfinite(corr) else 0.0,
                    "topk_overlap": float(overlap),
                    "plugin_scores": plugin_scores,
                    "ksg_scores": ksg_scores,
                    "shuffle_scores": shuffle_scores,
                }
            )

    summary = {}
    if records:
        summary = {
            "mean_spearman": float(np.mean([r["spearman"] for r in records])),
            "mean_topk_overlap": float(np.mean([r["topk_overlap"] for r in records])),
        }
    return records, summary


def scan_plugin_stability(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    bin_grid: Iterable[int] = (5, 10, 15, 20),
    strategy: str = "quantile",
    subsample_frac: float = 0.8,
    n_repeats: int = 10,
    rng: np.random.Generator | int | None = None,
) -> list:
    """
    For a single Z, scan bin counts and subsampling to assess plug-in NMI stability.
    """
    rng = np.random.default_rng(rng)
    records = []
    for n_bins in bin_grid:
        bin_cfg = BinningConfig(n_bins=int(n_bins), strategy=strategy)

        plugin_cfg = MIBackendConfig(
            backend="plugin",
            use_nmi=True,
            bin_cfg=bin_cfg,
            perm_cfg=PermutationConfig(n_perm=0),
        )
        est = EstimatorProvider(y, plugin_cfg)
        for _ in range(int(n_repeats)):
            if subsample_frac < 1.0:
                n = len(y)
                m = max(1, int(n * subsample_frac))
                idx = rng.choice(n, size=m, replace=False)
            else:
                idx = slice(None)
            score = est(Z[idx])
            records.append(
                {
                    "n_bins": int(n_bins),
                    "score": float(score),
                    "subsample_frac": float(subsample_frac),
                }
            )
    return records