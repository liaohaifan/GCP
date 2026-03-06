from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.special import digamma
from scipy.spatial import cKDTree

import SolMIDA_config as Solcfg

# -----------------------
# Vector/matrix canonicalization and sparsity
# -----------------------

def canonicalize_float_vector(v: np.ndarray, *, tol: float = 1e-12, normalize: bool = False) -> np.ndarray:
    vec = np.asarray(v, dtype=Solcfg.COMPUTE_DTYPE).reshape(-1)
    out = vec.copy()
    if normalize:
        norm = np.linalg.norm(out)
        if norm > tol:
            out /= norm
        else:
            return out
    non_zero_idx = np.flatnonzero(np.abs(out) > tol)
    if non_zero_idx.size > 0 and out[non_zero_idx[0]] < 0:
        out = -out
    return out


def _float_column_sort_order(V: np.ndarray, decimals: int) -> np.ndarray:
    rounded = np.round(V, decimals=decimals)
    keys = tuple(rounded[row] for row in reversed(range(rounded.shape[0])))
    return np.lexsort(keys)


def canonicalize_float_matrix(
    V: np.ndarray,
    *,
    tol: float = 1e-12,
    normalize_columns: bool = True,
    sort_columns: bool = True,
    hash_decimals: int = 12,
) -> np.ndarray:
    mat = np.asarray(V, dtype=Solcfg.COMPUTE_DTYPE)
    if mat.ndim != 2:
        raise ValueError("Input must be a 2D matrix for canonicalization.")
    out = mat.copy()
    for j in range(out.shape[1]):
        out[:, j] = canonicalize_float_vector(out[:, j], tol=tol, normalize=normalize_columns)
    if sort_columns and out.shape[1] > 1:
        order = _float_column_sort_order(out, hash_decimals)
        out = out[:, order]
    return out


def get_matrix_sparsity_func(sparsity: str = "sum_l1") -> Callable[[np.ndarray], float]:
    sp = sparsity.lower()

    if sp in ("mean_l1_per_col", "l1_per_col", "avg_l1", "sum_l1"):
        return lambda W: float(np.sum(np.abs(W)) / max(W.shape[1], 1))

    raise ValueError(f"Unsupported sparsity type: {sparsity}")


# -----------------------
# Stability config
# -----------------------

@dataclass
class MIStabilityConfig:
    jitter_on_ties: bool = True
    jitter_scale: float = 1e-12
    jitter_seed_z: int = 17
    jitter_seed_y: int = 23


@dataclass
class PermutationConfig:
    n_perm: int = 0
    baseline: str = "mean"   # mean | median | p95
    subtract: bool = False
    return_details: bool = False


@dataclass
class BinningConfig:
    n_bins: int = 10
    strategy: str = "quantile"  # "quantile" | "uniform"
    eps: float = 1e-12


@dataclass
class MIBackendConfig:
    backend: str = "ksg"               # "ksg" | "plugin"
    use_nmi: bool = False
    k: int = 6
    normalize: bool = False
    normalize_eps: float = 1e-12
    bin_cfg: BinningConfig = field(default_factory=BinningConfig)
    perm_cfg: PermutationConfig = field(default_factory=PermutationConfig)
    stab_cfg: Optional[MIStabilityConfig] = None
    i_den: Optional[float] = None
    dtype: Optional[np.dtype] = None


def _resolve_stab_cfg(cfg: Optional[MIStabilityConfig]) -> MIStabilityConfig:
    return cfg if cfg is not None else MIStabilityConfig()


# -----------------------
# KSG helpers
# -----------------------

def _zscore_columns(Z: np.ndarray, eps: float) -> np.ndarray:
    Z = np.asarray(Z, dtype=Solcfg.COMPUTE_DTYPE)
    mu = np.mean(Z, axis=0, keepdims=True)
    sd = np.std(Z, axis=0, keepdims=True)
    sd = np.maximum(sd, eps)
    return (Z - mu) / sd


def _check_knn_k(n: int, k: int) -> bool:
    # KSG/KL require N > k (query uses k+1 including self)
    return (n is not None) and (n > k)


def _has_ties_1d(x: np.ndarray) -> bool:
    # If duplicates exist, eps == 0 or counting ambiguity may occur.
    return np.unique(x).size < x.size


def _effective_jitter_scale(x: np.ndarray, cfg: MIStabilityConfig) -> float:
    # Ensure jitter is not smaller than machine epsilon.
    finfo = np.finfo(x.dtype) if np.issubdtype(x.dtype, np.floating) else np.finfo(np.float64)
    return float(max(cfg.jitter_scale, 32.0 * finfo.eps))


def _maybe_jitter_1d(x: np.ndarray, cfg: MIStabilityConfig, seed: int) -> np.ndarray:
    if not cfg.jitter_on_ties:
        return x
    if not _has_ties_1d(x):
        return x

    rng = np.random.default_rng(seed)
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd <= 0.0:
        sd = 1.0

    scale = _effective_jitter_scale(x, cfg) * sd
    x64 = x.astype(np.float64, copy=False)
    noise = rng.standard_normal(x.size).astype(np.float64) * scale
    return (x64 + noise).astype(x.dtype, copy=False)


def _maybe_jitter_cols(X: np.ndarray, cfg: MIStabilityConfig, base_seed: int = 0) -> np.ndarray:
    if not cfg.jitter_on_ties:
        return X
    out: Optional[np.ndarray] = None
    for j in range(X.shape[1]):
        col = X[:, j]
        if not _has_ties_1d(col):
            continue

        if out is None:
            out = X.copy()

        rng = np.random.default_rng(base_seed + j)

        sd = float(np.std(col))
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0

        scale = _effective_jitter_scale(col, cfg) * sd
        col64 = col.astype(np.float64, copy=False)
        noise = rng.standard_normal(col.size).astype(np.float64) * scale
        out[:, j] = (col64 + noise).astype(col.dtype, copy=False)
    return X if out is None else out


# -----------------------
# Plug-in (binning) helpers
# -----------------------

def _digitize_cols_quantile(X: np.ndarray, n_bins: int, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    out = np.empty((n, d), dtype=np.int32)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for j in range(d):
        col = X[:, j]
        lo = np.min(col)
        hi = np.max(col)
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi - lo < eps:
            out[:, j] = 0
            continue
        edges = np.quantile(col, qs)
        edges = np.unique(edges)
        if edges.size == 0:
            out[:, j] = 0
            continue
        out[:, j] = np.digitize(col, edges, right=False)
    return out


def _digitize_cols_uniform(X: np.ndarray, n_bins: int, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    out = np.empty((n, d), dtype=np.int32)
    for j in range(d):
        col = X[:, j]
        lo = np.min(col)
        hi = np.max(col)
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi - lo < eps:
            out[:, j] = 0
            continue
        edges = np.linspace(lo, hi, n_bins + 1)[1:-1]
        out[:, j] = np.digitize(col, edges, right=False)
    return out


def _entropy_plugin(discrete: np.ndarray) -> float:
    discrete = np.asarray(discrete)
    if discrete.ndim == 1:
        discrete = discrete[:, None]
    n = discrete.shape[0]
    if n == 0:
        return 0.0
    a = np.ascontiguousarray(discrete)
    row_dtype = np.dtype((np.void, a.dtype.itemsize * a.shape[1]))
    keys = a.view(row_dtype).ravel()
    _, counts = np.unique(keys, return_counts=True)
    p = counts.astype(np.float64)
    p /= float(p.sum())
    return float(-np.sum(p * np.log(p)))


# -----------------------
# NMI / multivariate MI estimators
# -----------------------

def _entropy_ksg_np(
    X: np.ndarray,
    *,
    k: int = 6,
    stab_cfg: Optional[MIStabilityConfig] = None,
) -> float:
    cfg = _resolve_stab_cfg(stab_cfg)
    X = np.asarray(X, dtype=Solcfg.DEFAULT_DTYPE)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape

    if not _check_knn_k(n, k):
        return 0.0

    X = _maybe_jitter_cols(X, cfg, base_seed=cfg.jitter_seed_z)

    tree = cKDTree(X, leafsize=16)
    dists, _ = tree.query(X, k=k + 1, p=np.inf, workers=Solcfg.KDTree_WORKERS, eps=Solcfg.KDTree_EPS)
    eps = dists[:, k].astype(Solcfg.COMPUTE_DTYPE)

    eps_minus = np.nextafter(eps, 0.0)
    pos = eps[eps > 0]
    if pos.size:
        floor = float(np.quantile(pos, 0.01)) * 1e-6
        floor = max(floor, np.finfo(Solcfg.COMPUTE_DTYPE).eps)
    else:
        floor = np.finfo(Solcfg.COMPUTE_DTYPE).eps
    eps_safe = np.maximum(eps_minus, floor)

    return float(digamma(n) - digamma(k) + d * np.log(2.0 * eps_safe).mean())


class EstimatorProvider:
    """
    Unified MI estimator provider: always returns MultiMI_Estimator.
    """

    def __init__(self, y: np.ndarray, cfg: MIBackendConfig):
        self.cfg = cfg
        c = cfg
        self._est = MultiMI_Estimator(
            y,
            k=c.k,
            use_nmi=c.use_nmi,
            dtype=c.dtype,
            normalize=c.normalize or c.use_nmi,
            normalize_eps=c.normalize_eps,
            stab_cfg=c.stab_cfg,
            perm_cfg=c.perm_cfg,
            i_den=c.i_den,
            backend=c.backend,
            bin_cfg=c.bin_cfg,
        )

    def __call__(self, Z: np.ndarray):
        return self._est(Z)


class MultiMI_Estimator:
    """Multivariate MI/NMI estimator (KSG or plug-in backend)."""

    def __init__(
        self,
        y: np.ndarray,
        *,
        k: int = 6,
        use_nmi: bool = False,
        dtype=None,
        normalize: bool = False,
        normalize_eps: float = 1e-12,
        stab_cfg: Optional[MIStabilityConfig] = None,
        perm_cfg: Optional[PermutationConfig] = None,
        i_den: Optional[float] = None,
        backend: str = "ksg",
        bin_cfg: Optional[BinningConfig] = None,
    ):
        self.k = k
        self.use_nmi = use_nmi
        self.normalize = bool(normalize)
        self.normalize_eps = float(normalize_eps)
        self._stab_cfg = _resolve_stab_cfg(stab_cfg)
        self._work_dtype = np.dtype(dtype) if dtype is not None else Solcfg.DEFAULT_DTYPE
        self.perm_cfg = perm_cfg or PermutationConfig()
        self.i_den = float(i_den) if i_den is not None else None
        self.backend = backend.lower()
        if self.backend not in ("ksg", "plugin"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.bin_cfg = bin_cfg or BinningConfig()

        y_raw = np.asarray(y, dtype=self._work_dtype).ravel()
        y_finite = np.isfinite(y_raw)

        y_out = np.full_like(y_raw, np.nan, dtype=self._work_dtype)
        y_use = y_raw[y_finite]
        if self.normalize:
            y_mu = float(np.mean(y_use)) if y_use.size else 0.0
            y_sd = float(np.std(y_use)) if y_use.size else 0.0
            if y_sd < self.normalize_eps:
                y_out[y_finite] = 0.0
            else:
                y_out[y_finite] = ((y_use - y_mu) / y_sd).astype(self._work_dtype, copy=False)
        else:
            y_out[y_finite] = y_use

        # Jitter-on-ties: used to break exact duplicates for numerical stability.
        # This is beneficial for both KSG (KDTree ties / eps==0 ambiguity) and
        # plug-in binning (quantile edges / bin assignment sensitivity on ties).
        if y_use.size:
            y_out[y_finite] = _maybe_jitter_1d(
                y_out[y_finite],
                self._stab_cfg,
                self._stab_cfg.jitter_seed_y,
            )
        self.y = y_out

        if self.backend == "ksg":
            self._H_y = _entropy_ksg_np(self.y[y_finite], k=k, stab_cfg=self._stab_cfg) if y_use.size else 0.0
            self._yd: Optional[np.ndarray] = None
        else:
            if y_use.size:
                self._yd = self._bin_cols(self.y[y_finite])
                self._H_y = _entropy_plugin(self._yd)
            else:
                self._yd = np.empty((0,), dtype=np.int32)
                self._H_y = 0.0

    def _prepare_Z(self, Z: np.ndarray, cfg: MIStabilityConfig) -> np.ndarray:
        Z = np.asarray(Z, dtype=self._work_dtype)
        if Z.ndim == 1:
            Z = Z[:, None]
        if self.normalize:
            Z = _zscore_columns(Z, eps=self.normalize_eps).astype(self._work_dtype, copy=False)
        # Apply the same jitter-on-ties policy for both backends (see y handling above).
        return _maybe_jitter_cols(Z, cfg, base_seed=cfg.jitter_seed_z)

    def _bin_cols(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X[:, None]
        if self.bin_cfg.strategy == "uniform":
            return _digitize_cols_uniform(X, self.bin_cfg.n_bins, self.bin_cfg.eps)
        return _digitize_cols_quantile(X, self.bin_cfg.n_bins, self.bin_cfg.eps)

    def _call_plugin(self, Z: np.ndarray, y_use: np.ndarray, valid_all: bool):
        cfg = self._stab_cfg

        if Z.shape[0] == 0:
            if not self.perm_cfg.return_details:
                return 0.0
            return {
                "mi": 0.0, "mi_adj": 0.0, "base": 0.0,
                "H_Z": 0.0, "H_Y": 0.0, "H_ZY": 0.0,
                "nmi": 0.0, "nmi_adj": 0.0, "score": 0.0,
                "n_perm": int(self.perm_cfg.n_perm)
            }

        # Plug-in backend: by design we reuse the cached Y discretization and H(Y).
        # If caller cannot provide a fully valid Z aligned with cached Y, it should
        # handle it (e.g. return 0) before calling _call_plugin.
        if self._yd is None:
            # Should not happen for plugin backend with finite y, but keep safe.
            yd = self._bin_cols(y_use)
            H_Y = _entropy_plugin(yd)
        else:
            yd = self._yd
            H_Y = self._H_y

        Z_proc = self._prepare_Z(Z, cfg)
        Zd = self._bin_cols(Z_proc)
        H_Z = _entropy_plugin(Zd)
        H_ZY = _entropy_plugin(np.column_stack([Zd, yd]))
        mi = H_Z + H_Y - H_ZY
        if mi < 0:
            mi = 0.0

        if self.perm_cfg.n_perm <= 0:
            if not self.use_nmi:
                return mi
            if self.i_den is not None:
                denom = float(self.i_den)
                if (not np.isfinite(denom)) or denom <= 0.0:
                    return 0.0
            else:
                denom2 = float(H_Z * H_Y)
                if (not np.isfinite(denom2)) or denom2 <= 0.0:
                    return 0.0
                denom = max(float(np.sqrt(denom2)), 1e-12)
            return float(min(max(mi / denom, 0.0), 1.0)) if self.use_nmi else mi

        rng = np.random.default_rng(202401)
        perm_vals = []
        for _ in range(int(self.perm_cfg.n_perm)):
            yd_perm = rng.permutation(yd)
            H_ZY_perm = _entropy_plugin(np.column_stack([Zd, yd_perm]))
            mi_p = H_Z + H_Y - H_ZY_perm
            if mi_p < 0:
                mi_p = 0.0
            perm_vals.append(mi_p)

        perm_vals = np.array(perm_vals, dtype=self._work_dtype)
        if self.perm_cfg.baseline == "median":
            base = float(np.median(perm_vals))
        elif self.perm_cfg.baseline == "p95":
            base = float(np.quantile(perm_vals, 0.95))
        else:
            base = float(np.mean(perm_vals))

        mi_adj = mi - base if self.perm_cfg.subtract else mi
        mi_adj = max(mi_adj, 0.0)

        if not self.use_nmi:
            return mi_adj if not self.perm_cfg.return_details else {
                "mi": float(mi),
                "mi_adj": float(mi_adj),
                "base": float(base),
                "perm_vals": perm_vals if self.perm_cfg.return_details else None,
                "n_perm": int(self.perm_cfg.n_perm),
                "H_Z": float(H_Z),
                "H_Y": float(H_Y),
                "H_ZY": float(H_ZY),
            }

        if self.i_den is not None:
            denom = float(self.i_den)
            if (not np.isfinite(denom)) or denom <= 0.0:
                if not self.perm_cfg.return_details:
                    return 0.0
                return {
                    "mi": float(mi),
                    "mi_adj": float(mi_adj),
                    "base": float(base),
                    "H_Z": float(H_Z),
                    "H_Y": float(H_Y),
                    "H_ZY": float(H_ZY),
                    "nmi": 0.0,
                    "nmi_adj": 0.0,
                    "score": 0.0,
                    "perm_vals": perm_vals,
                    "n_perm": int(self.perm_cfg.n_perm),
                }
        else:
            denom2 = float(H_Z * H_Y)
            if (not np.isfinite(denom2)) or denom2 <= 0.0:
                if not self.perm_cfg.return_details:
                    return 0.0
                return {
                    "mi": float(mi),
                    "mi_adj": float(mi_adj),
                    "base": float(base),
                    "H_Z": float(H_Z),
                    "H_Y": float(H_Y),
                    "H_ZY": float(H_ZY),
                    "nmi": 0.0,
                    "nmi_adj": 0.0,
                    "score": 0.0,
                    "perm_vals": perm_vals,
                    "n_perm": int(self.perm_cfg.n_perm),
                }
            denom = max(float(np.sqrt(denom2)), 1e-12)
        nmi = float(min(max(mi / denom, 0.0), 1.0))
        nmi_adj = float(min(max(mi_adj / denom, 0.0), 1.0))
        score = nmi_adj

        if not self.perm_cfg.return_details:
            return score

        return {
            "mi": float(mi),
            "mi_adj": float(mi_adj),
            "base": float(base),
            "H_Z": float(H_Z),
            "H_Y": float(H_Y),
            "H_ZY": float(H_ZY),
            "nmi": float(nmi),
            "nmi_adj": float(nmi_adj),
            "score": float(score),
            "perm_vals": perm_vals,
            "n_perm": int(self.perm_cfg.n_perm),
        }

    def __call__(self, Z: np.ndarray):
        cfg = self._stab_cfg
        Z = np.asarray(Z, dtype=self._work_dtype)
        if Z.ndim == 1:
            Z = Z[:, None]

        # Safety: enforce alignment between Z rows and y length
        if Z.shape[0] != self.y.shape[0]:
            raise ValueError(f"Z has {Z.shape[0]} rows but y has length {self.y.shape[0]}.")

        valid_mask = np.all(np.isfinite(Z), axis=1) & np.isfinite(self.y)
        valid_all = bool(valid_mask.all())

        if not valid_mask.any():
            if not self.perm_cfg.return_details:
                return 0.0
            return {
                "mi": 0.0, "mi_adj": 0.0, "base": 0.0,
                "H_Z": 0.0, "H_Y": 0.0,
                "nmi": 0.0, "nmi_adj": 0.0, "score": 0.0,
                "n_perm": int(self.perm_cfg.n_perm)
            }

        if self.backend == "plugin":
            # Enforce "H(Y) computed once": do not evaluate on changing subsets.
            # If any invalid rows exist, return a penalty score (0).
            if not valid_all:
                if not self.perm_cfg.return_details:
                    return 0.0
                return {
                    "mi": 0.0, "mi_adj": 0.0, "base": 0.0,
                    "H_Z": 0.0, "H_Y": float(self._H_y),
                    "H_ZY": 0.0,
                    "nmi": 0.0, "nmi_adj": 0.0, "score": 0.0,
                    "n_perm": int(self.perm_cfg.n_perm)
                }
            # At this point Z and y are fully finite and aligned with cached yd/H_y.
            if (self._yd is not None) and (self._yd.shape[0] != Z.shape[0]):
                raise ValueError("Cached yd length does not match Z rows; check y preprocessing.")
            return self._call_plugin(Z, self.y, True)

        if not valid_all:
            Z = Z[valid_mask]
            y = self.y[valid_mask]
        else:
            y = self.y

        H_Y = self._H_y if valid_all else _entropy_ksg_np(y, k=self.k, stab_cfg=cfg)

        Z_use = self._prepare_Z(Z, cfg)
        H_Z = _entropy_ksg_np(Z_use, k=self.k, stab_cfg=cfg)
        H_ZY = _entropy_ksg_np(np.column_stack([Z_use, y]), k=self.k, stab_cfg=cfg)
        mi = H_Z + H_Y - H_ZY
        if mi < 0:
            mi = 0.0

        if self.perm_cfg.n_perm <= 0:
            if not self.use_nmi:
                return mi
            if self.i_den is not None:
                denom = float(self.i_den)
                if (not np.isfinite(denom)) or denom <= 0.0:
                    return 0.0
            else:
                denom2 = float(H_Z * H_Y)
                if (not np.isfinite(denom2)) or denom2 <= 0.0:
                    return 0.0
                denom = max(float(np.sqrt(denom2)), 1e-12)
            val = float(mi / denom)
            return float(min(max(val, 0.0), 1.0))

        rng = np.random.default_rng(202401)
        perm_vals = []
        for _ in range(int(self.perm_cfg.n_perm)):
            y_perm = rng.permutation(y)
            H_ZY_perm = _entropy_ksg_np(np.column_stack([Z_use, y_perm]), k=self.k, stab_cfg=cfg)
            mi_p = H_Z + H_Y - H_ZY_perm
            if mi_p < 0:
                mi_p = 0.0
            perm_vals.append(mi_p)

        perm_vals = np.array(perm_vals, dtype=self._work_dtype)
        if self.perm_cfg.baseline == "median":
            base = float(np.median(perm_vals))
        elif self.perm_cfg.baseline == "p95":
            base = float(np.quantile(perm_vals, 0.95))
        else:
            base = float(np.mean(perm_vals))

        mi_adj = mi - base if self.perm_cfg.subtract else mi
        mi_adj = max(mi_adj, 0.0)

        if not self.use_nmi:
            return mi_adj if not self.perm_cfg.return_details else {
                "mi": float(mi),
                "mi_adj": float(mi_adj),
                "base": float(base),
                "perm_vals": perm_vals if self.perm_cfg.return_details else None,
                "n_perm": int(self.perm_cfg.n_perm),
                "H_Z": float(H_Z),
                "H_Y": float(H_Y),
            }

        if self.i_den is not None:
            denom = float(self.i_den)
            if (not np.isfinite(denom)) or denom <= 0.0:
                if not self.perm_cfg.return_details:
                    return 0.0
                return {
                    "mi": float(mi),
                    "mi_adj": float(mi_adj),
                    "base": float(base),
                    "H_Z": float(H_Z),
                    "H_Y": float(H_Y),
                    "H_ZY": float(H_ZY),
                    "nmi": 0.0,
                    "nmi_adj": 0.0,
                    "score": 0.0,
                    "perm_vals": perm_vals,
                    "n_perm": int(self.perm_cfg.n_perm),
                }
        else:
            denom2 = float(H_Z * H_Y)
            if (not np.isfinite(denom2)) or denom2 <= 0.0:
                if not self.perm_cfg.return_details:
                    return 0.0
                return {
                    "mi": float(mi),
                    "mi_adj": float(mi_adj),
                    "base": float(base),
                    "H_Z": float(H_Z),
                    "H_Y": float(H_Y),
                    "H_ZY": float(H_ZY),
                    "nmi": 0.0,
                    "nmi_adj": 0.0,
                    "score": 0.0,
                    "perm_vals": perm_vals,
                    "n_perm": int(self.perm_cfg.n_perm),
                }
            denom = max(float(np.sqrt(denom2)), 1e-12)
        nmi = mi / denom
        nmi_adj = mi_adj / denom
        score = nmi_adj

        if not self.perm_cfg.return_details:
            return float(min(max(score, 0.0), 1.0))

        return {
            "mi": float(mi),
            "mi_adj": float(mi_adj),
            "base": float(base),
            "H_Z": float(H_Z),
            "H_Y": float(H_Y),
            "H_ZY": float(H_ZY),
            "nmi": float(nmi),
            "nmi_adj": float(nmi_adj),
            "score": float(score),
            "perm_vals": perm_vals,
            "n_perm": int(self.perm_cfg.n_perm),
        }