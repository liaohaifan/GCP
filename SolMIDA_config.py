from __future__ import annotations

import os
from typing import Any, Dict, Optional, Union

import numpy as np
from hsnf import smith_normal_form
from SolMIDA_metrics import BinningConfig, MIBackendConfig, PermutationConfig

# -----------------------
# Parallel/thread policy (limit library-level threads to avoid oversubscription)
# -----------------------
MODE = os.getenv("SOLMIDA_PARALLEL_MODE", "kdtree").lower()
_RAW_WORKERS = int(os.getenv("SOLMIDA_NUM_THREADS", "1"))
_CPU_COUNT = os.cpu_count() or 1
N_WORKERS = max(1, min(_RAW_WORKERS, _CPU_COUNT))
MI_ESTIMATOR_BACKEND = os.getenv("SOLMIDA_MI_BACKEND", "ksg").lower()


def _int_env(val: Optional[str], default: int) -> int:
    try:
        return int(val) if val is not None else int(default)
    except Exception:
        return int(default)

try:
    from numba import set_num_threads, get_num_threads  # type: ignore
    _has_numba = True
except Exception:
    _has_numba = False

    def set_num_threads(n):
        return None

    def get_num_threads():
        return 1


def _apply_thread_policy(mode: str = MODE, n_workers: int = N_WORKERS) -> int:
    """
    Force low-level numeric libraries to use limited threads to avoid
    oversubscription during parallel evaluation.
    """
    target_workers = max(1, n_workers)

    # Cap BLAS/OMP library threads
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # Keep numba threads to 1 as well
    if _has_numba:
        try:
            set_num_threads(1)
        except Exception:
            pass

    return target_workers


KDTree_WORKERS = min(_apply_thread_policy(), N_WORKERS)

# -----------------------
# Dtype management
# -----------------------
DEFAULT_DTYPE = np.float32
COMPUTE_DTYPE = np.float32
STORAGE_DTYPE = np.float32

# KDTree approximate search parameter
KDTree_EPS = 0.0

# Cache limits (0 disables caching; negative treated as 0)
FI_CACHE_MAX = max(0, _int_env(os.getenv("SOLMIDA_FI_CACHE_MAX"), 20000))
MI_CACHE_MAX = max(0, _int_env(os.getenv("SOLMIDA_MI_CACHE_MAX"), 50000))


def set_default_dtype(dtype: Union[np.dtype, type, str]) -> None:
    global DEFAULT_DTYPE, COMPUTE_DTYPE, STORAGE_DTYPE
    dtype_obj = np.dtype(dtype)
    DEFAULT_DTYPE = dtype_obj
    COMPUTE_DTYPE = dtype_obj
    STORAGE_DTYPE = dtype_obj
    print(f"[Data Type] Set all dtypes to {dtype_obj}")


def set_compute_dtype(dtype: Union[np.dtype, type, str]) -> None:
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = np.dtype(dtype)
    print(f"[Data Type] Set compute dtype to {COMPUTE_DTYPE}")


def set_storage_dtype(dtype: Union[np.dtype, type, str]) -> None:
    global STORAGE_DTYPE
    STORAGE_DTYPE = np.dtype(dtype)
    print(f"[Data Type] Set storage dtype to {STORAGE_DTYPE}")


def get_dtype_info() -> dict:
    return {
        'default_dtype': str(DEFAULT_DTYPE),
        'compute_dtype': str(COMPUTE_DTYPE),
        'storage_dtype': str(STORAGE_DTYPE),
    }


def set_kdtree_eps(eps: float) -> None:
    global KDTree_EPS
    if eps < 0.0:
        raise ValueError("KDTree eps must be non-negative")
    KDTree_EPS = float(eps)
    print(f"[Config] KDTree eps set to {eps} ({'exact' if eps == 0.0 else 'approximate'} search)")


def _coerce_rng(seed_or_rng=None) -> np.random.Generator:
    if seed_or_rng is None:
        return np.random.default_rng()
    if isinstance(seed_or_rng, np.random.Generator):
        return seed_or_rng
    if isinstance(seed_or_rng, (int, np.integer)):
        return np.random.default_rng(int(seed_or_rng))
    if isinstance(seed_or_rng, np.random.RandomState):
        state = seed_or_rng.get_state()
        return np.random.default_rng(np.array(state[1], dtype=np.uint32))
    return np.random.default_rng()


# -----------------------
# Linear algebra helpers
# -----------------------

def smith_normal_form_nullspace(A):
    """
    Compute an integer null-space basis using Smith normal form.
    """
    A = np.array(A, dtype=int)
    m, n = A.shape
    if m == 0 or n == 0:
        return np.array([], dtype=int).reshape(n, 0)
    D, L, R = smith_normal_form(A)
    r = np.count_nonzero(np.diag(D))
    return R[:, r:]


# -----------------------
# Configuration print helpers
# -----------------------

def print_parallel_info() -> None:
    """Print current parallel/thread settings for quick sanity checks."""
    print(f"[Parallel] mode={MODE}, n_workers={N_WORKERS}, kdtree_workers={KDTree_WORKERS}")
    print(
        "[Parallel] OMP_NUM_THREADS="
        f"{os.getenv('OMP_NUM_THREADS')}, "
        "MKL_NUM_THREADS="
        f"{os.getenv('MKL_NUM_THREADS')}, "
        "OPENBLAS_NUM_THREADS="
        f"{os.getenv('OPENBLAS_NUM_THREADS')}"
    )

# -----------------------
# MI backend config loader
# -----------------------

def _bool_env(val: Optional[str], default: bool) -> bool:
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes", "y", "on")


def load_mi_backend_config(env=os.environ, **overrides) -> MIBackendConfig:
    """
    Build MIBackendConfig from env/overrides to avoid duplicated script logic.
    """
    backend = overrides.get("backend", env.get("SOLMIDA_MI_BACKEND", MI_ESTIMATOR_BACKEND)).lower()
    use_nmi = overrides.get("use_nmi", _bool_env(env.get("SOLMIDA_MI_USE_NMI"), False))
    k = int(overrides.get("k", env.get("SOLMIDA_MI_K", "6")))
    n_bins = int(overrides.get("n_bins", env.get("SOLMIDA_MI_BINS", "10")))
    strategy = overrides.get("strategy", env.get("SOLMIDA_MI_STRATEGY", "quantile"))
    normalize = overrides.get("normalize", _bool_env(env.get("SOLMIDA_MI_NORMALIZE"), use_nmi))
    normalize_eps = float(overrides.get("normalize_eps", env.get("SOLMIDA_MI_NORMALIZE_EPS", "1e-12")))
    n_perm = int(overrides.get("n_perm", env.get("SOLMIDA_MI_PERM", "0")))
    baseline = overrides.get("baseline", env.get("SOLMIDA_MI_BASELINE", "mean"))
    subtract = overrides.get("subtract", _bool_env(env.get("SOLMIDA_MI_SUBTRACT"), False))

    bin_cfg = overrides.get("bin_cfg", BinningConfig(n_bins=n_bins, strategy=strategy))
    perm_cfg = overrides.get("perm_cfg", PermutationConfig(n_perm=n_perm, baseline=baseline, subtract=subtract))
    stab_cfg = overrides.get("stab_cfg", None)
    i_den = overrides.get("i_den", None)
    dtype = overrides.get("dtype", None)

    return MIBackendConfig(
        backend=backend,
        use_nmi=use_nmi,
        k=k,
        normalize=normalize,
        normalize_eps=normalize_eps,
        bin_cfg=bin_cfg,
        perm_cfg=perm_cfg,
        stab_cfg=stab_cfg,
        i_den=i_den,
        dtype=dtype,
    )


print(
    "[SolMIDA_config] MODE =", MODE,
    "SOLMIDA_NUM_THREADS =", os.getenv("SOLMIDA_NUM_THREADS"),
    "N_WORKERS =", N_WORKERS,
    "KDTree_WORKERS =", KDTree_WORKERS,
)