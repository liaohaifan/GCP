"""
SolMIDAIntPool.py（无池版本）

决策变量：长度为 k*p 的整数向量（Pymoo 内部 float，使用时 rint->int64），
reshape 为 X ∈ Z^{k×p}，列向量 x_j 为核坐标。

约束与映射：
- B = E @ X ∈ Z^{n×p} 自动满足 D@B=0（E 为 D 的整数右核基）。
- 正交：x_i^T G x_j = 0（G = E^T E），通过可行子空间采样/补全强构造。
- bound：max(|E@x|) <= bound。

算子：
- 初始化：逐列采样可行 x。
- 交叉：合并父代列 -> 贪心保留正交 -> 补全到 p。
- 变异：随机替换一列，新列在对其余列正交的可行子空间内重采样。
- 修复：规范化/去重/贪心正交 -> 补全到 p。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict

import numpy as np
from math import gcd as mgcd
from sage.all import ZZ, matrix

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from SolMIDA_flow import prepare_log_data, build_subsample_indices, run_evolution_with_io
from SolMIDA_metrics import EstimatorProvider, MIBackendConfig
from SolMIDA_config import _coerce_rng, load_mi_backend_config
import SolMIDA_config as cfg

INT_BOUND = 100

# Pymoo 的决策向量存储为 float；float64 只能精确表示到 2^53 的整数。
# 一旦 |x| > 2^53，np.rint / cast 到 int64 可能悄悄改变整数值，进而破坏正交性与可行性。
MAX_SAFE_INT_FLOAT64 = (1 << 53) - 1


# ---------------------------------------------------------------------------
#  Integer utilities
# ---------------------------------------------------------------------------
def _gcd_list(vals: List[int]) -> int:
    g = 0
    for v in vals:
        v = abs(int(v))
        if v == 0:
            continue
        g = v if g == 0 else mgcd(g, v)
        if g == 1:
            return 1
    return g if g != 0 else 1


def canonicalize_X(X: np.ndarray) -> np.ndarray:
    """
    列级规范化：去零列、化为 primitive、首非零正号、去重、按字典序排序。
    返回 (k, q)，q <= p。
    """
    if X.ndim != 2:
        X = X.reshape(X.shape[0], -1)

    k, p = X.shape
    cols: List[np.ndarray] = []
    seen = set()

    for j in range(p):
        x = np.asarray(X[:, j], dtype=np.int64).copy()
        if np.all(x == 0):
            continue
        g = _gcd_list(x.tolist())
        if g > 1:
            x //= g
        nz = np.flatnonzero(x)
        if nz.size > 0 and x[nz[0]] < 0:
            x *= -1
        key = tuple(x.tolist())
        if key in seen:
            continue
        seen.add(key)
        cols.append(x)

    if not cols:
        return np.zeros((k, 0), dtype=np.int64)

    cols.sort(key=lambda c: tuple(c.tolist()))
    return np.stack(cols, axis=1)


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(1 if seed is None else int(seed))


# ---------------------------------------------------------------------------
#  Randomized unimodular transforms + column-LLL helpers
# ---------------------------------------------------------------------------
def _random_unimodular_np(dim: int, rng: np.random.Generator, *, shear: int = 3, steps: Optional[int] = None) -> np.ndarray:
    dim = int(dim)
    steps = 4 * dim if steps is None else int(steps)
    U = np.eye(dim, dtype=np.int64)
    for _ in range(steps):
        op = int(rng.integers(0, 3))
        if op == 0:
            i, j = rng.integers(0, dim, size=2)
            if i != j:
                U[:, [i, j]] = U[:, [j, i]]
        elif op == 1:
            i = int(rng.integers(0, dim))
            U[:, i] *= -1
        else:
            i, j = rng.integers(0, dim, size=2)
            if i == j:
                continue
            a = int(rng.integers(-shear, shear + 1))
            if a == 0:
                continue
            U[:, i] = U[:, i] + a * U[:, j]
    return U


def _col_lll_with_transform(A_sage):
    Acol = A_sage.transpose()
    try:
        res = Acol.LLL(transformation=True)
    except TypeError:
        res = None
    if isinstance(res, tuple) and len(res) == 2:
        Bcol, Urow = res
        return Bcol.transpose(), Urow.transpose()
    Bcol = Acol.LLL()
    return Bcol.transpose(), None


# ---------------------------------------------------------------------------
#  CandidateFactory: integer kernel basis E, Gram G, feasible column completion
# ---------------------------------------------------------------------------
@dataclass
class CandidateFactory:
    D_sage: object
    bound: int
    lll: bool = True
    fi_cache_max: Optional[int] = None

    coeff_bound0: int = 3
    coeff_cap: int = 10**6
    max_tries_per_col: int = 5000
    max_restarts: int = 60
    grow_factor: int = 2

    bank_size: int = 12
    bank_shear: int = 3
    bank_steps_mult: int = 4
    bank_use_bkz: bool = False
    bkz_block_size: int = 20

    # 决策向量以 float 存储时的安全整数上界（默认取 float64 的最大精确整数）
    float_safe_int: int = MAX_SAFE_INT_FLOAT64

    # 运行时统计：用于观测“补全/修复成功率”避免惩罚平原停滞
    stats: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _warned_bkz_bank: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        D = matrix(ZZ, self.D_sage)
        ker = D.right_kernel()
        Bm = ker.basis_matrix()
        E = Bm.transpose()
        if self.lll and E.ncols() > 0:
            E = E.transpose().LLL().transpose()

        self.E_sage = E
        self.G_sage = E.transpose() * E
        self.E = np.array([[int(E[i, j]) for j in range(E.ncols())] for i in range(E.nrows())], dtype=np.int64)
        self.G = np.array([[int(self.G_sage[i, j]) for j in range(self.G_sage.ncols())] for i in range(self.G_sage.nrows())], dtype=np.int64)
        self.E_obj = self.E.astype(object)
        self.G_obj = self.G.astype(object)
        self.n, self.k = self.E.shape
        self.T_bank: List[np.ndarray] = [np.eye(self.k, dtype=np.int64)] if self.k > 0 else []

        # init stats
        self.stats = {
            "sample_calls": 0,
            "sample_success": 0,
            "complete_calls": 0,
            "complete_success": 0,
            "complete_fail": 0,
            "fallback_pad": 0,
        }

        # Cache for feasible bases and their projected matrices:
        # key: bytes representing the set of columns in cols (order-independent)
        self.fi_cache_max = cfg.FI_CACHE_MAX if self.fi_cache_max is None else int(self.fi_cache_max)
        self._Fi_cache: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
        self._M_cache: Dict[bytes, np.ndarray] = {}

    def _cache_enabled(self) -> bool:
        return self.fi_cache_max is None or int(self.fi_cache_max) > 0

    def _cache_get_Fi_M(self, key: bytes) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._cache_enabled():
            return None
        Fi = self._Fi_cache.get(key, None)
        if Fi is None:
            return None
        self._Fi_cache.move_to_end(key)
        M = self._M_cache.get(key, None)
        if M is None:
            return None
        return Fi, M

    def _cache_set_Fi_M(self, key: bytes, Fi: np.ndarray, M: np.ndarray) -> None:
        if not self._cache_enabled():
            return
        self._Fi_cache[key] = Fi
        self._Fi_cache.move_to_end(key)
        self._M_cache[key] = M
        if self.fi_cache_max is not None and int(self.fi_cache_max) > 0:
            while len(self._Fi_cache) > int(self.fi_cache_max):
                old_key, _ = self._Fi_cache.popitem(last=False)
                self._M_cache.pop(old_key, None)

    def build_transform_bank(self, rng: np.random.Generator):
        self.T_bank = [np.eye(self.k, dtype=np.int64)] if self.k > 0 else []
        if self.k <= 0:
            return
        E0 = self.E_sage
        for _ in range(int(self.bank_size)):
            U_np = _random_unimodular_np(self.k, rng, shear=int(self.bank_shear), steps=int(self.bank_steps_mult) * int(self.k))
            U_sage = matrix(ZZ, U_np.tolist())
            A = E0 * U_sage
            B, V = _col_lll_with_transform(A)
            if self.bank_use_bkz:
                # 重要：BKZ 之后若不同时更新 transformation，则 T_sage 的语义会不一致。
                # Sage 的 BKZ(transformation=True) 支持版本不一，这里选择显式禁用以避免误导。
                if not self._warned_bkz_bank:
                    print("[WARN] bank_use_bkz=True 但 BKZ 的 transformation 未被跟踪；已忽略 bank 内 BKZ（保持 LLL 语义一致）。")
                    self._warned_bkz_bank = True
            if V is None:
                continue
            T_sage = U_sage * V
            T_np = np.array([[int(T_sage[i, j]) for j in range(self.k)] for i in range(self.k)], dtype=np.int64)
            self.T_bank.append(T_np)

    def _dot_G(self, x: np.ndarray, y: np.ndarray) -> int:
        return int(x.astype(object) @ (self.G_obj @ y.astype(object)))

    def _max_abs_b(self, x: np.ndarray) -> int:
        b = self.E_obj @ x.astype(object)
        return int(max(abs(int(v)) for v in b))

    def _can_add(self, cols: List[np.ndarray], x: np.ndarray) -> bool:
        for xj in cols:
            if self._dot_G(xj, x) != 0:
                return False
        return self._max_abs_b(x) <= self.bound

    def _cols_key(self, cols: List[np.ndarray]) -> bytes:
        """
        Order-independent key for a set of columns (assumed int64 vectors of length k).
        Only used for caching Fi and M=EFi. Determinism across platforms is not required
        (only equality within a run matters).
        """
        if not cols:
            return b""
        parts = [np.asarray(c, dtype=np.int64).reshape(-1).tobytes() for c in cols]
        parts.sort()
        return b"|".join(parts)

    def _get_Fi_and_M(self, cols: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return Fi (k×d) and M=EFi (n×d). Uses cache for cols != [].
        Note: For cols==[], Fi is identity (caller may replace with T_bank).
        """
        if len(cols) == 0:
            Fi = np.eye(self.k, dtype=np.int64)
            M = (self.E @ Fi).astype(np.int64)
            return Fi, M

        key = self._cols_key(cols)
        cached = self._cache_get_Fi_M(key)
        if cached is not None:
            return cached

        # Compute Fi via Sage integer kernel
        rows = []
        for xj in cols:
            xj_s = matrix(ZZ, self.k, 1, [int(v) for v in np.asarray(xj, dtype=np.int64).tolist()])
            row_s = (self.G_sage * xj_s).transpose()
            rows.append([int(row_s[0, t]) for t in range(self.k)])
        R_sage = matrix(ZZ, rows)
        ker = R_sage.right_kernel()
        Fi_sage = ker.basis_matrix().transpose()

        if Fi_sage.ncols() == 0:
            Fi = np.zeros((self.k, 0), dtype=np.int64)
            M = np.zeros((self.n, 0), dtype=np.int64)
        else:
            Fi = np.array(
                [[int(Fi_sage[r, c]) for c in range(Fi_sage.ncols())] for r in range(Fi_sage.nrows())],
                dtype=np.int64,
            )
            M = (self.E @ Fi).astype(np.int64)

        self._cache_set_Fi_M(key, Fi, M)
        return Fi, M

    def _feasible_basis_Fi(self, cols: List[np.ndarray]) -> np.ndarray:
        Fi, _ = self._get_Fi_and_M(cols)
        return Fi

    def _sample_one_column(self, cols: List[np.ndarray], rng: np.random.Generator, cur_bound: int) -> Optional[np.ndarray]:
        self.stats["sample_calls"] = int(self.stats.get("sample_calls", 0)) + 1

        # Get cached Fi and M=EFi for current constraints
        Fi, M = self._get_Fi_and_M(cols)
        if Fi.shape[1] == 0:
            return None

        # If no existing cols, optionally randomize Fi via bank to increase diversity
        if len(cols) == 0 and getattr(self, "T_bank", None):
            Fi = self.T_bank[int(rng.integers(0, len(self.T_bank)))]
            M = (self.E @ Fi).astype(np.int64)

        d = Fi.shape[1]

        for _ in range(self.max_tries_per_col):
            t = rng.integers(-cur_bound, cur_bound + 1, size=(d,), dtype=np.int64)
            if np.all(t == 0):
                continue

            # x_raw = Fi @ t  (k×d times d)
            x_raw = (Fi @ t.reshape(-1, 1)).reshape(-1).astype(np.int64)
            if np.all(x_raw == 0):
                continue

            # primitive-ize: divide by gcd(x_raw)
            g = _gcd_list(x_raw.tolist())
            if g > 1:
                x = (x_raw // g).astype(np.int64)
            else:
                x = x_raw

            # sign normalization: first nonzero positive
            nz = np.flatnonzero(x)
            if nz.size > 0 and x[nz[0]] < 0:
                x = (-x).astype(np.int64)
                # Note: b also flips sign if we tracked it; abs-bound unaffected.

            if np.all(x == 0):
                continue

            # float64 safe integer range protection (same semantics as before)
            try:
                if int(np.max(np.abs(x.astype(object)))) > int(self.float_safe_int):
                    continue
            except Exception:
                continue

            # bound check using b = E @ x = (E @ Fi) @ t / g = M @ t / g
            b_raw = (M @ t.reshape(-1, 1)).reshape(-1).astype(np.int64)
            if g > 1:
                b = (b_raw // g).astype(np.int64)
            else:
                b = b_raw

            if int(np.max(np.abs(b))) > int(self.bound):
                continue

            # Passed
            self.stats["sample_success"] = int(self.stats.get("sample_success", 0)) + 1
            return x

        return None


# ---------------------------------------------------------------------------
#  X-genome helpers
# ---------------------------------------------------------------------------
def _split_cols(x_flat: np.ndarray, k: int, p: int) -> List[np.ndarray]:
    X = np.rint(np.asarray(x_flat)).astype(np.int64).reshape(k, p)
    return [X[:, j].copy() for j in range(p)]


def _pack_cols(cols: List[np.ndarray], k: int, p: int) -> np.ndarray:
    if len(cols) < p:
        cols = cols + [np.zeros((k,), dtype=np.int64) for _ in range(p - len(cols))]
    X = np.stack(cols[:p], axis=1)
    return X.reshape(-1).astype(float)


def _coerce_init_pop_to_flat_X(
    init_pop: np.ndarray,
    *,
    factory: "CandidateFactory",
    p: int,
    D_int: np.ndarray,
    verbose: bool = False,
    int_tol: float = 0.0,
) -> np.ndarray:
    """
    Convert user-provided init_pop (flattened B) into flattened X vectors (n_ind, k*p).

    Supported inputs:
    - B-form: shape (n_ind, n*p)  (flattened B)   <-- recommended/expected
    - B-form: shape (n_ind, n, p)
    - single individual variants where n_ind is omitted (1D/3D)

    For B-form we check D@B=0 (exact integer) and then solve E@X=B using
    *this run's* factory.E_sage to get integer kernel coordinates X.
    """
    init_pop = np.asarray(init_pop)
    if init_pop.ndim == 1:
        init_pop = init_pop.reshape(1, -1)

    if init_pop.ndim == 3:
        # (n_ind, n, p) -> (n_ind, n*p)
        if init_pop.shape[1] != factory.n or init_pop.shape[2] != p:
            raise ValueError(
                f"init_pop as B must have shape (n_ind, {factory.n}, {p}); got {tuple(init_pop.shape)}"
            )
        init_pop = init_pop.reshape(init_pop.shape[0], -1)

    if init_pop.ndim != 2:
        raise ValueError(f"init_pop must be 1D/2D (flattened B) or 3D (B); got ndim={init_pop.ndim}")

    n_ind = int(init_pop.shape[0])
    nvars = int(init_pop.shape[1])

    # Backward-compat: previously accepted X-form (n_ind, k*p). Now forbidden by design.
    if nvars == int(factory.k) * int(p):
        raise ValueError(
            f"init_pop no longer accepts flattened X (shape (n_ind, {factory.k*p})). "
            f"Please pass flattened B with shape (n_ind, {factory.n*p}) "
            f"(or (n_ind, {factory.n}, {p}))."
        )

    # B-form: (n_ind, n*p)
    if nvars != int(factory.n) * int(p):
        raise ValueError(
            f"init_pop must be flattened B with shape (n_ind, {factory.n*p}) "
            f"(or (n_ind, {factory.n}, {p})). Got (n_ind, {nvars})."
        )

    # Coerce B to int (optionally tolerant for near-integers)
    B_flat = init_pop
    if int_tol <= 0:
        if not np.all(np.equal(B_flat, np.rint(B_flat))):
            max_err = float(np.max(np.abs(B_flat - np.rint(B_flat))))
            raise ValueError(f"init_pop(B) contains non-integer entries (max |x-round(x)|={max_err}).")
    else:
        if not np.allclose(B_flat, np.rint(B_flat), atol=float(int_tol), rtol=0.0):
            max_err = float(np.max(np.abs(B_flat - np.rint(B_flat))))
            raise ValueError(f"init_pop(B) not within int_tol={int_tol} (max |x-round(x)|={max_err}).")

    B_flat_int = np.rint(B_flat).astype(np.int64, copy=False)

    # Check D@B=0 in Z (avoid int64 overflow by using object arithmetic).
    # Flatten convention (FIXED): order="F" (column-major / column-blocked):
    #   bvec = [B[0,0], B[1,0], ..., B[n-1,0], B[0,1], ..., B[n-1,1], ...]
    D_obj = np.asarray(D_int, dtype=object)
    B_int: List[np.ndarray] = []
    for i in range(n_ind):
        bvec = np.asarray(B_flat_int[i], dtype=np.int64).reshape(-1)

        def _max_abs_resid(Bi: np.ndarray) -> int:
            Bi_obj = np.asarray(Bi, dtype=object)
            resid = D_obj @ Bi_obj  # (m, p)
            mx = 0
            for v in np.asarray(resid).reshape(-1).tolist():
                mx = max(mx, abs(int(v)))
                if mx != 0:
                    break
            return int(mx)

        Bi = bvec.reshape(int(factory.n), int(p), order="F")
        mx = _max_abs_resid(Bi)
        if mx != 0:
            raise ValueError(
                f"init_pop(B) failed constraint check at individual {i}: D@B != 0 (max_abs={mx}). "
                "Note: init_pop flatten-B is interpreted with reshape(order='F') (column-major)."
            )
        B_int.append(Bi.astype(np.int64, copy=False))

    # Solve E@X=B for each column (integer coordinates in this run's E basis)
    X_out = np.zeros((n_ind, int(factory.k) * int(p)), dtype=float)
    for i in range(n_ind):
        X_i = np.zeros((int(factory.k), int(p)), dtype=object)
        for j in range(int(p)):
            b_col = matrix(ZZ, int(factory.n), 1, [int(v) for v in np.asarray(B_int[i][:, j], dtype=np.int64).tolist()])
            try:
                x_col = factory.E_sage.solve_right(b_col)  # (k×1) over QQ/ZZ
            except Exception as e:
                raise ValueError(
                    f"init_pop(B)->X solve failed at individual {i}, col {j}: cannot solve E@x=b ({e})."
                )

            # Require integer solution in the lattice coordinates
            for t in range(int(factory.k)):
                val = x_col[t, 0]
                # Sage integers have denominator()==1; rationals may not
                try:
                    den = int(val.denominator())
                except Exception:
                    den = 1
                if den != 1:
                    raise ValueError(
                        f"init_pop(B)->X not integer at individual {i}, col {j}, idx {t}: {val}."
                    )
                X_i[t, j] = int(val)

        # float64 safe integer range protection (Pymoo stores genome as float)
        try:
            max_abs_x = max(abs(int(v)) for v in np.asarray(X_i).reshape(-1).tolist()) if factory.k * p > 0 else 0
        except Exception:
            max_abs_x = 0
        if max_abs_x > int(factory.float_safe_int):
            raise ValueError(
                f"init_pop(B)->X produced |X|>{factory.float_safe_int} (max_abs={max_abs_x}); "
                "cannot safely store as float64 genome."
            )

        X_out[i, :] = np.asarray(X_i, dtype=np.int64).reshape(-1).astype(float, copy=False)

    if verbose:
        print(f"[Init-pop] interpreted as B and converted to flattened X: {X_out.shape}")
    return X_out


def _canonicalize_cols(cols: List[np.ndarray]) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    seen = set()
    for x in cols:
        x = np.asarray(x, dtype=np.int64).reshape(-1)
        x_can = canonicalize_X(x.reshape(-1, 1))
        if x_can.shape[1] != 1:
            continue
        x = x_can[:, 0]
        if np.all(x == 0):
            continue
        key = x.tobytes()
        if key in seen:
            continue
        seen.add(key)
        out.append(x)
    out.sort(key=lambda c: tuple(c.tolist()))
    return out


def _is_mutual_ortho(F: CandidateFactory, cols: List[np.ndarray]) -> bool:
    for i in range(len(cols)):
        for j in range(i):
            if F._dot_G(cols[i], cols[j]) != 0:
                return False
    return True


def _greedy_keep_ortho(F: CandidateFactory, cols: List[np.ndarray], p: int) -> List[np.ndarray]:
    kept: List[np.ndarray] = []
    for x in cols:
        if all(F._dot_G(x, y) == 0 for y in kept):
            kept.append(x)
        if len(kept) >= p:
            break
    return kept


def _complete_cols(
    F: CandidateFactory,
    cols_seed: List[np.ndarray],
    p: int,
    rng: np.random.Generator,
    *,
    start_bound: Optional[int] = None,
) -> List[np.ndarray]:
    F.stats["complete_calls"] = int(F.stats.get("complete_calls", 0)) + 1
    kept = list(cols_seed)
    cur_bound = int(F.coeff_bound0 if start_bound is None else start_bound)
    restarts = 0
    while len(kept) < p and restarts < int(F.max_restarts):
        x_new = F._sample_one_column(kept, rng, cur_bound)
        if x_new is None:
            restarts += 1
            cur_bound = min(int(F.coeff_cap), max(int(F.coeff_bound0), cur_bound) * int(F.grow_factor))
            continue
        kept.append(x_new)
    if len(kept) >= p:
        F.stats["complete_success"] = int(F.stats.get("complete_success", 0)) + 1
    else:
        F.stats["complete_fail"] = int(F.stats.get("complete_fail", 0)) + 1
    return kept[:p]


def _complete_cols_strict(F: CandidateFactory, cols_seed: List[np.ndarray], p: int, rng: np.random.Generator) -> List[np.ndarray]:
    """
    硬约束补全：失败就重启生成，避免大量 [1e9,1e9] 惩罚个体进入种群导致 NSGA2 停滞。
    这里会逐步增大 start_bound（直到 coeff_cap），并在外层做多次重启。
    """
    start = int(F.coeff_bound0)
    # 外层重启次数：相比 max_restarts 更偏“生成个体级别”的重试
    for _ in range(max(5, int(F.max_restarts) // 2)):
        cols = _complete_cols(F, cols_seed, p, rng, start_bound=start)
        if len(cols) == p:
            return cols
        cols_seed = []
        start = min(int(F.coeff_cap), max(int(F.coeff_bound0), start) * int(F.grow_factor))
    return []


def _canonical_key_from_cols(cols: List[np.ndarray]) -> bytes:
    if not cols:
        return b""
    cols_sorted = sorted(cols, key=lambda c: c.tobytes())
    return b"|".join([c.tobytes() for c in cols_sorted])


# ---------------------------------------------------------------------------
#  Problem
# ---------------------------------------------------------------------------
class XKernelMIProblem(ElementwiseProblem):
    def __init__(
        self,
        log_x: np.ndarray,
        y: np.ndarray,
        factory: CandidateFactory,
        *,
        p: int,
        k_nn: int = 6,
        verbose: bool = False,
        hash_cache: bool = True,
        cache_max: Optional[int] = None,
        mi_cfg: Optional[MIBackendConfig] = None,
    ):
        self.log_x = np.asarray(log_x)
        self.y = np.asarray(y)
        self.F = factory
        self.p = int(p)
        self.verbose = bool(verbose)
        self.best_mi = -np.inf
        self.best_sp = np.inf
        self.mi_cfg = mi_cfg or load_mi_backend_config(k=k_nn)
        self.mi_func = EstimatorProvider(y, self.mi_cfg)
        self.cache_max = cfg.MI_CACHE_MAX if cache_max is None else int(cache_max)
        if hash_cache and self.cache_max != 0:
            self._cache: Optional["OrderedDict[bytes, Tuple[float, float]]"] = OrderedDict()
        else:
            self._cache = None
        self._eval_counter = 0
        self._penalty_counter = 0

        # IMPORTANT:
        # - 不要把 xl/xu 绑死在 coeff_cap：真实采样是 x = Fi @ t，Fi 的整数基可能很大
        # - 同时 float64 只能精确表示到 2^53 的整数，因此边界也不应超过安全整数范围
        safe = int(min(int(getattr(self.F, "float_safe_int", MAX_SAFE_INT_FLOAT64)), MAX_SAFE_INT_FLOAT64))
        super().__init__(n_var=self.F.k * self.p, n_obj=2, xl=-safe, xu=safe)

    def _evaluate(self, x_flat: np.ndarray, out, **kwargs):
        self._eval_counter += 1

        # float64 精度保护：|x|>2^53 时 rint/astype 会悄悄改变整数
        x_arr = np.asarray(x_flat)
        if not np.all(np.isfinite(x_arr)) or np.any(np.abs(x_arr) > MAX_SAFE_INT_FLOAT64):
            self._penalty_counter += 1
            out["F"] = [1e9, 1e9]
            return
        cols = _canonicalize_cols(_split_cols(x_flat, self.F.k, self.p))

        if len(cols) != self.p:
            self._penalty_counter += 1
            out["F"] = [1e9, 1e9]
            return
        if self.p > 1 and not _is_mutual_ortho(self.F, cols):
            self._penalty_counter += 1
            out["F"] = [1e9, 1e9]
            return
        for x in cols:
            if self.F._max_abs_b(x) > self.F.bound:
                self._penalty_counter += 1
                out["F"] = [1e9, 1e9]
                return

        key = _canonical_key_from_cols(cols)
        if self._cache is not None and key in self._cache:
            mi, sp = self._cache[key]
            self._cache.move_to_end(key)
        else:
            X = np.stack(cols, axis=1).astype(np.int64)
            B = (self.F.E @ X).astype(np.float64)
            Z = self.log_x @ B
            mi = float(self.mi_func(Z))
            sp = float(np.sum(np.abs(B)) / self.p)
            if self._cache is not None:
                self._cache[key] = (mi, sp)
                self._cache.move_to_end(key)
                if self.cache_max is not None and int(self.cache_max) > 0:
                    while len(self._cache) > int(self.cache_max):
                        self._cache.popitem(last=False)

        self.best_mi = max(self.best_mi, mi)
        self.best_sp = min(self.best_sp, sp)
        out["F"] = [-mi, sp]

        if self.verbose and self._eval_counter % 50 == 0:
            alg = kwargs.get("algorithm", None)
            gen = alg.n_gen if (alg is not None and hasattr(alg, "n_gen")) else "----"
            cc = int(self.F.stats.get("complete_calls", 0))
            cs = int(self.F.stats.get("complete_success", 0))
            sc = int(self.F.stats.get("sample_calls", 0))
            ss = int(self.F.stats.get("sample_success", 0))
            pad = int(self.F.stats.get("fallback_pad", 0))
            succ_complete = (cs / cc) if cc > 0 else 0.0
            succ_sample = (ss / sc) if sc > 0 else 0.0
            pen_rate = (self._penalty_counter / self._eval_counter) if self._eval_counter > 0 else 0.0
            print(
                f"[Gen {gen:>4}] [Eval {self._eval_counter:>6}] | "
                f"MI = {mi:.6f} | Sparsity = {sp:.4f} | "
                f"BestMI = {self.best_mi:.6f} | BestSp = {self.best_sp:.4f} | "
                f"CompleteSucc = {succ_complete:.2%} | SampleSucc = {succ_sample:.2%} | "
                f"PadFallback = {pad} | PenaltyRate = {pen_rate:.2%}"
            )


# ---------------------------------------------------------------------------
#  Operators
# ---------------------------------------------------------------------------
class OrthoXSampling(Sampling):
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = int(p)
        self.rng = _make_rng(seed + 1)

    def _do(self, problem, n_samples, **kwargs):
        Xs = []
        for _ in range(n_samples):
            cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            if len(cols) < self.p:
                # 极端 fallback：避免崩溃，但会导致惩罚个体；统计出来方便用户调参
                self.F.stats["fallback_pad"] = int(self.F.stats.get("fallback_pad", 0)) + 1
                cols = cols + [np.zeros((self.F.k,), dtype=np.int64) for _ in range(self.p - len(cols))]
            Xs.append(_pack_cols(cols, self.F.k, self.p))
        return np.vstack(Xs)


class OrthoXSetCrossover(Crossover):
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__(2, 1)
        self.F = factory
        self.p = int(p)
        self.rng = _make_rng(seed + 11)

    def _do(self, problem, X, **kwargs):
        n_matings = X.shape[1]
        Y = np.full((1, n_matings, problem.n_var), 0.0)

        for m in range(n_matings):
            cols_a = _canonicalize_cols(_split_cols(X[0, m], self.F.k, self.p))
            cols_b = _canonicalize_cols(_split_cols(X[1, m], self.F.k, self.p))
            cand = cols_a + cols_b
            if cand:
                perm = self.rng.permutation(len(cand))
                cand = [cand[i] for i in perm]
            seed_cols = _greedy_keep_ortho(self.F, cand, self.p)
            child_cols = _complete_cols_strict(self.F, seed_cols, self.p, self.rng)
            if len(child_cols) < self.p:
                # 失败则从零重采样一次，尽量别把惩罚个体塞进种群
                child_cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            if len(child_cols) < self.p:
                self.F.stats["fallback_pad"] = int(self.F.stats.get("fallback_pad", 0)) + 1
                child_cols = child_cols + [np.zeros((self.F.k,), dtype=np.int64) for _ in range(self.p - len(child_cols))]
            Y[0, m, :] = _pack_cols(child_cols, self.F.k, self.p)
        return Y


class ReplaceOneColumnMutation(Mutation):
    def __init__(self, factory: CandidateFactory, p: int, prob: float = 0.2, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = int(p)
        self.prob = float(prob)
        self.rng = _make_rng(seed + 21)

    def _do(self, problem, X, **kwargs):
        Xo = X.copy()
        for i in range(Xo.shape[0]):
            if self.rng.random() > self.prob:
                continue
            cols = _canonicalize_cols(_split_cols(Xo[i], self.F.k, self.p))
            cols = _complete_cols_strict(self.F, _greedy_keep_ortho(self.F, cols, self.p), self.p, self.rng)
            if len(cols) < self.p:
                cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            if len(cols) < self.p:
                self.F.stats["fallback_pad"] = int(self.F.stats.get("fallback_pad", 0)) + 1
                cols = cols + [np.zeros((self.F.k,), dtype=np.int64) for _ in range(self.p - len(cols))]
            r = int(self.rng.integers(0, self.p))
            other = [cols[j] for j in range(self.p) if j != r]
            x_new = self.F._sample_one_column(other, self.rng, int(self.F.coeff_bound0))
            if x_new is not None:
                cols[r] = x_new
            Xo[i] = _pack_cols(cols, self.F.k, self.p)
        return Xo


# ---------------------------------------------------------------------------
#  New Operators: Anchor-first crossover/mutation + p>1 columnwise swap crossover
# ---------------------------------------------------------------------------


def _is_float_safe_vec(F: CandidateFactory, x: np.ndarray) -> bool:
    try:
        return int(np.max(np.abs(x.astype(object)))) <= int(getattr(F, "float_safe_int", MAX_SAFE_INT_FLOAT64))
    except Exception:
        return False


def _is_anchor_feasible(F: CandidateFactory, x: np.ndarray) -> bool:
    if x is None:
        return False
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    if x.size != F.k:
        return False
    if np.all(x == 0):
        return False
    if not _is_float_safe_vec(F, x):
        return False
    return F._max_abs_b(x) <= int(F.bound)


def _ensure_full_p_cols(F: CandidateFactory, cols: List[np.ndarray], p: int, rng: np.random.Generator) -> List[np.ndarray]:
    """
    确保列数为 p：不足则严格补全，仍不足则回退到重新生成。
    """
    cols = _canonicalize_cols(cols)
    if len(cols) == p:
        return cols
    if len(cols) > 0:
        cols2 = _complete_cols_strict(F, cols, p, rng)
        if len(cols2) == p:
            return cols2
    cols3 = _complete_cols_strict(F, [], p, rng)
    if len(cols3) == p:
        return cols3
    F.stats["fallback_pad"] = int(F.stats.get("fallback_pad", 0)) + 1
    cols3 = cols3 + [np.zeros((F.k,), dtype=np.int64) for _ in range(p - len(cols3))]
    return cols3[:p]


def _masked_mix_vec(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, swap_prob: float = 0.5) -> np.ndarray:
    """
    元素级 mask 交换。
    """
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    b = np.asarray(b, dtype=np.int64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("masked_mix requires same shape vectors")
    mask = rng.random(a.size) < float(swap_prob)
    x = a.copy()
    x[mask] = b[mask]
    if np.all(x == 0) and a.size > 0:
        idx = int(rng.integers(0, a.size))
        x[idx] = a[idx] if a[idx] != 0 else b[idx]
    return x


def _canonicalize_vec(x: np.ndarray) -> Optional[np.ndarray]:
    x = np.asarray(x, dtype=np.int64).reshape(-1)
    x_can = canonicalize_X(x.reshape(-1, 1))
    if x_can.shape[1] != 1:
        return None
    x2 = x_can[:, 0]
    if np.all(x2 == 0):
        return None
    return x2


def _score_col_small_B(F: CandidateFactory, x: np.ndarray) -> Tuple[int, int, int]:
    """
    越小越优：用于贪心保留前对候选列排序。
    """
    b = (F.E_obj @ x.astype(object))
    max_abs = int(max(abs(int(v)) for v in b))
    l1 = int(sum(abs(int(v)) for v in b))
    l1x = int(np.sum(np.abs(x.astype(object))))
    return (max_abs, l1, l1x)


class AnchorRebuildAndSwapHybridCrossover(Crossover):
    """
    混合交叉：
      - 策略 A（锚列优先，p>=1）：仅锚列元素级混合，剩余列严格补全。
      - 策略 B（列内元素交换，p>1）：对应列元素级混合，贪心保留正交后再严格补全。
    p=1 强制使用策略 A；p>1 按 prob_anchor 在两策略间切换。
    """

    def __init__(
        self,
        factory: CandidateFactory,
        p: int,
        *,
        prob_anchor: float = 0.75,
        swap_prob: float = 0.5,
        anchor_tries: int = 60,
        seed: int = 1,
    ):
        super().__init__(2, 1)
        self.F = factory
        self.p = int(p)
        self.prob_anchor = float(prob_anchor)
        self.swap_prob = float(swap_prob)
        self.anchor_tries = int(anchor_tries)
        self.rng = _make_rng(seed + 31)

    def _extract_full_cols(self, x_flat: np.ndarray) -> List[np.ndarray]:
        cols = _split_cols(x_flat, self.F.k, self.p)
        cols = _canonicalize_cols(cols)
        if len(cols) != self.p:
            cols = _ensure_full_p_cols(self.F, cols, self.p, self.rng)
        return cols

    def _build_child_anchor(self, cols_a: List[np.ndarray], cols_b: List[np.ndarray]) -> List[np.ndarray]:
        if len(cols_a) == 0 or len(cols_b) == 0:
            cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            return _ensure_full_p_cols(self.F, cols, self.p, self.rng)

        xa = cols_a[0]
        xb = cols_b[0]

        for _ in range(self.anchor_tries):
            x_prop = _masked_mix_vec(xa, xb, self.rng, swap_prob=self.swap_prob)
            x0 = _canonicalize_vec(x_prop)
            if x0 is None or not _is_anchor_feasible(self.F, x0):
                continue
            if self.p == 1:
                return [x0]
            cols = _complete_cols_strict(self.F, [x0], self.p, self.rng)
            if len(cols) == self.p:
                return cols

        if self.p == 1:
            x0 = self.F._sample_one_column([], self.rng, int(self.F.coeff_bound0))
            if x0 is not None and _is_anchor_feasible(self.F, x0):
                return [x0]
            cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            return _ensure_full_p_cols(self.F, cols, self.p, self.rng)

        cols = _complete_cols_strict(self.F, [], self.p, self.rng)
        return _ensure_full_p_cols(self.F, cols, self.p, self.rng)

    def _build_child_colswap(self, cols_a: List[np.ndarray], cols_b: List[np.ndarray]) -> List[np.ndarray]:
        if self.p <= 1:
            return self._build_child_anchor(cols_a, cols_b)

        cand: List[np.ndarray] = []
        for j in range(self.p):
            xja = cols_a[j]
            xjb = cols_b[j]
            x_prop = _masked_mix_vec(xja, xjb, self.rng, swap_prob=self.swap_prob)
            xj = _canonicalize_vec(x_prop)
            if xj is None:
                continue
            if _is_anchor_feasible(self.F, xj):
                cand.append(xj)

        cand.sort(key=lambda x: _score_col_small_B(self.F, x))
        seed = _greedy_keep_ortho(self.F, cand, self.p)
        cols = _complete_cols_strict(self.F, seed, self.p, self.rng)
        if len(cols) == self.p:
            return cols

        cols2 = self._build_child_anchor(cols_a, cols_b)
        return _ensure_full_p_cols(self.F, cols2, self.p, self.rng)

    def _do(self, problem, X, **kwargs):
        n_matings = X.shape[1]
        Y = np.full((1, n_matings, problem.n_var), 0.0)

        for m in range(n_matings):
            cols_a = self._extract_full_cols(X[0, m])
            cols_b = self._extract_full_cols(X[1, m])

            if self.p <= 1:
                child_cols = self._build_child_anchor(cols_a, cols_b)
            else:
                if self.rng.random() < self.prob_anchor:
                    child_cols = self._build_child_anchor(cols_a, cols_b)
                else:
                    child_cols = self._build_child_colswap(cols_a, cols_b)

            child_cols = _ensure_full_p_cols(self.F, child_cols, self.p, self.rng)
            Y[0, m, :] = _pack_cols(child_cols, self.F.k, self.p)

        return Y


class AnchorPerturbRebuildMutation(Mutation):
    """
    只扰动锚列元素，随后严格补全其余列（p>=1 通用）。
    """

    def __init__(
        self,
        factory: CandidateFactory,
        p: int,
        *,
        prob: float = 0.2,
        frac: float = 0.25,
        step: int = 2,
        tries: int = 60,
        seed: int = 1,
    ):
        super().__init__()
        self.F = factory
        self.p = int(p)
        self.prob = float(prob)
        self.frac = float(frac)
        self.step = int(step)
        self.tries = int(tries)
        self.rng = _make_rng(seed + 41)

    def _extract_full_cols(self, x_flat: np.ndarray) -> List[np.ndarray]:
        cols = _split_cols(x_flat, self.F.k, self.p)
        cols = _canonicalize_cols(cols)
        if len(cols) != self.p:
            cols = _ensure_full_p_cols(self.F, cols, self.p, self.rng)
        return cols

    def _mutate_anchor(self, x0: np.ndarray) -> Optional[np.ndarray]:
        x0 = np.asarray(x0, dtype=np.int64).reshape(-1)
        k = x0.size
        m = max(1, int(np.ceil(self.frac * k)))
        idx = self.rng.choice(k, size=min(m, k), replace=False)

        x = x0.copy()
        for t in idx:
            delta = int(self.rng.integers(-self.step, self.step + 1))
            if delta == 0:
                delta = 1 if self.rng.random() < 0.5 else -1
            x[int(t)] = int(x[int(t)]) + delta

        x_can = _canonicalize_vec(x)
        if x_can is None:
            return None
        if not _is_anchor_feasible(self.F, x_can):
            return None
        return x_can

    def _do(self, problem, X, **kwargs):
        Xo = X.copy()
        for i in range(Xo.shape[0]):
            if self.rng.random() > self.prob:
                continue

            cols = self._extract_full_cols(Xo[i])
            x0 = cols[0] if len(cols) > 0 else None

            if x0 is None or np.all(x0 == 0):
                x0 = self.F._sample_one_column([], self.rng, int(self.F.coeff_bound0))
                if x0 is None:
                    cols_new = _complete_cols_strict(self.F, [], self.p, self.rng)
                    cols_new = _ensure_full_p_cols(self.F, cols_new, self.p, self.rng)
                    Xo[i] = _pack_cols(cols_new, self.F.k, self.p)
                    continue

            x0_new = None
            for _ in range(self.tries):
                x_try = self._mutate_anchor(x0)
                if x_try is None:
                    continue
                x0_new = x_try
                break

            if x0_new is None:
                x0_new = self.F._sample_one_column([], self.rng, int(self.F.coeff_bound0))
                if x0_new is None or not _is_anchor_feasible(self.F, x0_new):
                    cols_new = _complete_cols_strict(self.F, [], self.p, self.rng)
                    cols_new = _ensure_full_p_cols(self.F, cols_new, self.p, self.rng)
                    Xo[i] = _pack_cols(cols_new, self.F.k, self.p)
                    continue

            if self.p == 1:
                Xo[i] = _pack_cols([x0_new], self.F.k, self.p)
                continue

            cols_new = _complete_cols_strict(self.F, [x0_new], self.p, self.rng)
            cols_new = _ensure_full_p_cols(self.F, cols_new, self.p, self.rng)
            Xo[i] = _pack_cols(cols_new, self.F.k, self.p)

        return Xo


class OrthoXRepair(Repair):
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = int(p)
        self.rng = _make_rng(seed + 101)

    def _do(self, problem, X, **kwargs):
        Xr = X.copy()
        for i in range(Xr.shape[0]):
            cols = _canonicalize_cols(_split_cols(Xr[i], self.F.k, self.p))
            cols = _greedy_keep_ortho(self.F, cols, self.p)
            cols = _complete_cols_strict(self.F, cols, self.p, self.rng)
            if len(cols) < self.p:
                cols = _complete_cols_strict(self.F, [], self.p, self.rng)
            if len(cols) < self.p:
                self.F.stats["fallback_pad"] = int(self.F.stats.get("fallback_pad", 0)) + 1
                cols = cols + [np.zeros((self.F.k,), dtype=np.int64) for _ in range(self.p - len(cols))]
            Xr[i] = _pack_cols(cols, self.F.k, self.p)
        return Xr


class XSetDuplicateElim(ElementwiseDuplicateElimination):
    def __init__(self, factory: CandidateFactory, p: int):
        super().__init__()
        self.F = factory
        self.p = int(p)

    def is_equal(self, a, b):
        cols_a = _canonicalize_cols(_split_cols(a.X, self.F.k, self.p))
        cols_b = _canonicalize_cols(_split_cols(b.X, self.F.k, self.p))
        return _canonical_key_from_cols(cols_a) == _canonical_key_from_cols(cols_b)


# ---------------------------------------------------------------------------
#  Saving
# ---------------------------------------------------------------------------
def _get_save_path(hist_path: Optional[str], pareto_path: Optional[str]) -> Optional[str]:
    return hist_path or pareto_path


def _save_npz_simple(
    save_path: str,
    *,
    F_all: np.ndarray,
    X_all: np.ndarray,
    k: int,
    sparsity: str,
    subsample: Optional[int],
    seed: Optional[int],
    algorithm_name: str,
    metadata: Optional[dict],
    verbose: bool = False,
):
    F_all = np.asarray(F_all)
    X_all = np.asarray(X_all)
    nd_front = NonDominatedSorting().do(F_all, only_non_dominated_front=True)
    nd_idx = np.asarray(nd_front, dtype=int).reshape(-1)

    payload = dict(
        k=np.asarray(int(k), dtype=int),
        sparsity_metric=np.asarray(str(sparsity)),
        subsample=np.asarray(subsample if subsample is not None else -1, dtype=int),
        seed=np.asarray(seed if seed is not None else -1, dtype=int),
        objective_names=np.array(["-MI", "sparsity"]),
        F_all=F_all,
        X_all=X_all,
        nd_idx=nd_idx.astype(int),
        algorithm=np.asarray(str(algorithm_name)),
    )
    if metadata is not None:
        payload["metadata"] = metadata

    np.savez_compressed(save_path, **payload)
    if verbose:
        print(f"[{algorithm_name}] Saved npz -> {save_path}")


# ---------------------------------------------------------------------------
#  Main entry
# ---------------------------------------------------------------------------
def midl_nsga3_integer(
    x_data: np.ndarray,
    y_data: np.ndarray,
    dim_mat: np.ndarray,
    *,
    n_components: Optional[int] = None,
    k: int = 6,
    pop_size: int = 120,
    n_gen: int = 400,
    seed: Optional[int] = 1,
    dim_keep: Optional[List[int]] = None,
    fill_constant: Optional[float] = None,
    log_y: bool = True,
    verbose: bool = False,
    subsample: Optional[int] = None,
    sparsity: str = "l1",
    hist_path: Optional[str] = None,
    pareto_path: Optional[str] = None,
    resume_path: Optional[str] = None,
    merge_resume: bool = True,
    init_pop: Optional[np.ndarray] = None,
    max_abs_v: int = INT_BOUND,
    fi_cache_max: Optional[int] = None,
    mi_cache_max: Optional[int] = None,
    mi_cfg: Optional[MIBackendConfig] = None,
):
    log_x, y_data, dim_mat_pp = prepare_log_data(
        x_data,
        y_data,
        dim_mat,
        dim_keep=dim_keep,
        fill_constant=fill_constant,
        log_y=log_y,
        require_pos_x=True,
    )

    D_raw = np.asarray(dim_mat_pp)
    if np.issubdtype(D_raw.dtype, np.floating):
        D_int = np.rint(D_raw).astype(np.int64)
        if not np.allclose(D_raw, D_int, atol=0, rtol=0):
            raise ValueError("dim_mat is not integer-valued after preprocessing; cannot build integer kernel.")
    else:
        D_int = D_raw.astype(np.int64)

    factory = CandidateFactory(
        D_sage=D_int,
        bound=max_abs_v,
        lll=True,
        fi_cache_max=cfg.FI_CACHE_MAX if fi_cache_max is None else int(fi_cache_max),
    )
    p = int(n_components or factory.k)
    if p > factory.k:
        raise ValueError("n_components cannot exceed kernel dimension.")
    if p <= 0 or factory.k <= 0:
        raise ValueError("invalid p or kernel dimension.")

    factory.build_transform_bank(_make_rng(seed or 1))
    mi_cfg_use = mi_cfg or load_mi_backend_config(k=k)

    perm_cfg_info = None
    if mi_cfg_use.perm_cfg is not None:
        if hasattr(mi_cfg_use.perm_cfg, "to_dict"):
            perm_cfg_info = mi_cfg_use.perm_cfg.to_dict()
        elif hasattr(mi_cfg_use.perm_cfg, "__dict__"):
            perm_cfg_info = dict(mi_cfg_use.perm_cfg.__dict__)
        else:
            perm_cfg_info = str(mi_cfg_use.perm_cfg)

    metadata = {
        "E": factory.E_obj,
        "G": factory.G_obj,
        "D": np.asarray(D_int, dtype=object),
        "p": p,
        "k": factory.k,
        "bound": int(max_abs_v),
        "X_semantics": "direct: genome is flattened integer kernel-coordinate matrix X (k*p,)",
        "objective": {
            "obj1": "-MI(log_x @ (E@X), y)",
            "obj2": "sum(abs(E@X)) / p",
            "mi_k": int(k),
            "use_nmi": mi_cfg_use.use_nmi,
            "mi_denominator": mi_cfg_use.i_den,
            "mi_backend": mi_cfg_use.backend,
            "perm_cfg": perm_cfg_info,
        },
    }

    rng_py = _coerce_rng(seed)
    idx = build_subsample_indices(len(log_x), subsample, rng_py)
    log_x_sub, y_sub = log_x[idx], y_data[idx]

    problem = XKernelMIProblem(
        log_x_sub,
        y_sub,
        factory,
        p=p,
        k_nn=k,
        verbose=verbose,
        hash_cache=True,
        cache_max=cfg.MI_CACHE_MAX if mi_cache_max is None else int(mi_cache_max),
        mi_cfg=mi_cfg_use,
    )

    # Default behavior (align with SolMIDAOnce / SolMIDAIntOnce):
    # do NOT auto-generate init_pop. Let run_evolution_with_io handle:
    # - resume merge
    # - filling up to pop_size via the configured sampling operator
    if init_pop is not None:
        init_pop = _coerce_init_pop_to_flat_X(
            init_pop,
            factory=factory,
            p=p,
            D_int=D_int,
            verbose=verbose,
            int_tol=0.0,
        )
        init_pop = OrthoXRepair(factory, p, seed=seed or 1)._do(problem, init_pop.astype(float, copy=False))

    # 保存格式与 SolMIDAIntOnce.py 保持一致：复用 SolMIDA_flow._save_history_and_pareto
    # 该格式包含关键字段：F/X（Pareto 前沿）、F_all/X_all（最终种群）、nd_idx、objective_names、metadata 等。
    #
    # 注意：仅当 hist_path 非空时才保存演化历史；pareto_path 只控制最终 Pareto 输出。
    hist_path_eff = hist_path
    pareto_path_eff = pareto_path

    res, _, _ = run_evolution_with_io(
        problem,
        algorithm_builder=lambda final_size, initial_pop: NSGA2(
            pop_size=final_size,
            sampling=initial_pop if (initial_pop is not None and len(initial_pop) > 0) else OrthoXSampling(factory, p, seed=seed or 1),
            crossover=AnchorRebuildAndSwapHybridCrossover(
                factory,
                p,
                prob_anchor=0.75,
                swap_prob=0.5,
                anchor_tries=60,
                seed=seed or 1,
            ),
            mutation=AnchorPerturbRebuildMutation(
                factory,
                p,
                prob=0.2,
                frac=0.25,
                step=2,
                tries=60,
                seed=seed or 1,
            ),
            eliminate_duplicates=XSetDuplicateElim(factory, p),
            repair=OrthoXRepair(factory, p, seed=seed or 1),
        ),
        pop_size=pop_size,
        n_gen=n_gen,
        seed=seed,
        verbose=verbose,
        hist_path=hist_path_eff,
        pareto_path=pareto_path_eff,
        resume_path=resume_path,
        merge_resume=merge_resume,
        sparsity=sparsity,
        subsample=subsample,
        k=k,
        algorithm_name="MIDL-INT-X",
        init_pop=init_pop,
        save_suffix=None,
        random_generator=rng_py,
        metadata=metadata,
    )

    F_all = np.asarray(res.pop.get("F"))
    X_all = np.asarray(res.pop.get("X"))
    nds = NonDominatedSorting()
    fronts_or_rank = nds.do(F_all)
    nd_idx = fronts_or_rank[0] if isinstance(fronts_or_rank, (list, tuple)) else np.where(fronts_or_rank == 0)[0]
    mi_nd = -F_all[nd_idx][:, 0]
    best_idx = int(nd_idx[np.argmax(mi_nd)]) if len(nd_idx) > 0 else 0

    best_x = X_all[best_idx] if X_all.shape[0] > 0 else np.zeros((factory.k * p,), dtype=float)
    best_x = OrthoXRepair(factory, p, seed=seed or 1)._do(problem, best_x.reshape(1, -1))[0]

    cols_best = _canonicalize_cols(_split_cols(best_x, factory.k, p))
    cols_best = _complete_cols(factory, _greedy_keep_ortho(factory, cols_best, p), p, _make_rng(seed or 1))
    if len(cols_best) < p:
        cols_best = cols_best + [np.zeros((factory.k,), dtype=np.int64) for _ in range(p - len(cols_best))]

    X_best = np.stack(cols_best[:p], axis=1).astype(np.int64)
    B_pi = (factory.E @ X_best).astype(np.int64)

    info = {
        "F": F_all,
        "X": X_all,
        "nd_idx": nd_idx,
        "best_idx": best_idx,
        "k": k,
        "use_nmi": mi_cfg_use.use_nmi,
        "E": factory.E,
        "G": factory.G,
        "bound": int(max_abs_v),
        "p": p,
        "best_X": X_best,
    }
    return B_pi, info

