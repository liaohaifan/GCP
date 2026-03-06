# ------------------------------------------------------------
#  midl_nsga_int_once.py (NSGA2 integer, strict orthogonality + bound + canonical)
# ------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sage.all import ZZ, gcd, matrix

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from SolMIDA_flow import (
    prepare_log_data,
    build_subsample_indices,
    run_evolution_with_io,
)
from SolMIDA_metrics import (
    EstimatorProvider,
    MIBackendConfig,
)
from SolMIDA_config import _coerce_rng, load_mi_backend_config

INT_BOUND = 100

# Pymoo 的决策向量存储为 float；float64 只能精确表示到 2^53 的整数。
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
        g = v if g == 0 else int(gcd(g, v))
        if g == 1:
            return 1
    return g if g != 0 else 1


def canonicalize_X(X: np.ndarray) -> np.ndarray:
    """
    Column-wise canonicalization:
      - drop zero columns
      - primitive (divide by gcd of entries)
      - sign-fix (first nonzero positive)
      - remove duplicate columns
      - sort columns lexicographically
    Returns: (k, q) with q <= p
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

        key = tuple(int(v) for v in x.tolist())
        if key in seen:
            continue
        seen.add(key)
        cols.append(x)

    if not cols:
        return np.zeros((k, 0), dtype=np.int64)

    cols.sort(key=lambda c: tuple(int(v) for v in c.tolist()))
    return np.stack(cols, axis=1)


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    seed_i = 1 if seed is None else int(seed)
    return np.random.default_rng(seed_i)


# ---------------------------------------------------------------------------
#  CandidateFactory: integer kernel basis E, Gram G, feasible column completion
# ---------------------------------------------------------------------------
@dataclass
class CandidateFactory:
    D_sage: object
    bound: int
    lll: bool = True

    coeff_bound0: int = 3
    coeff_cap: int = 10**6
    max_tries_per_col: int = 5000
    max_restarts: int = 60
    grow_factor: int = 2

    # 决策向量以 float 存储时的安全整数上界
    float_safe_int: int = MAX_SAFE_INT_FLOAT64

    def __post_init__(self):
        D = matrix(ZZ, self.D_sage)

        ker = D.right_kernel()              # Z-module
        Bm = ker.basis_matrix()             # rows are basis vectors in ZZ^n
        E = Bm.transpose()                  # n x k, columns are basis vectors

        if self.lll and E.ncols() > 0:
            E = E.transpose().LLL().transpose()

        self.E_sage = E
        self.G_sage = E.transpose() * E

        # numpy int64 for fast MI multiplication; object for safe checks
        self.E = np.array(
            [[int(E[i, j]) for j in range(E.ncols())] for i in range(E.nrows())],
            dtype=np.int64,
        )
        self.G = np.array(
            [[int(self.G_sage[i, j]) for j in range(self.G_sage.ncols())] for i in range(self.G_sage.nrows())],
            dtype=np.int64,
        )

        self.E_obj = self.E.astype(object)
        self.G_obj = self.G.astype(object)

        self.n, self.k = self.E.shape

    # -------- exact-ish safe primitives (object dtype) --------
    def _dot_G(self, x: np.ndarray, y: np.ndarray) -> int:
        xo = x.astype(object).reshape(-1)
        yo = y.astype(object).reshape(-1)
        return int(xo @ (self.G_obj @ yo))

    def _max_abs_b(self, x: np.ndarray) -> int:
        xo = x.astype(object).reshape(-1)
        b = self.E_obj @ xo
        return int(max(abs(int(v)) for v in b))

    def _can_add(self, cols: List[np.ndarray], x: np.ndarray) -> bool:
        # strict G-orthogonality w.r.t existing columns, and bound on b=E*x
        for xj in cols:
            if self._dot_G(xj, x) != 0:
                return False
        return self._max_abs_b(x) <= self.bound

    # -------- kernel basis for feasible subspace given existing columns --------
    def _feasible_basis_Fi(self, cols: List[np.ndarray]) -> np.ndarray:
        """
        Return Fi (k x d) integer basis for x such that (G*xj)^T x = 0 for all xj in cols.
        If cols empty -> I_k.
        """
        if len(cols) == 0:
            return np.eye(self.k, dtype=np.int64)

        rows = []
        for xj in cols:
            # row = (G*xj)^T in ZZ^k
            xj_s = matrix(ZZ, self.k, 1, [int(v) for v in xj.tolist()])
            row_s = (self.G_sage * xj_s).transpose()  # 1 x k
            rows.append([int(row_s[0, t]) for t in range(self.k)])

        R_sage = matrix(ZZ, rows)  # len(cols) x k
        ker = R_sage.right_kernel()
        Fi_sage = ker.basis_matrix().transpose()  # k x d
        if Fi_sage.ncols() == 0:
            return np.zeros((self.k, 0), dtype=np.int64)

        Fi = np.array(
            [[int(Fi_sage[r, c]) for c in range(Fi_sage.ncols())] for r in range(Fi_sage.nrows())],
            dtype=np.int64,
        )
        return Fi

    def _sample_one_column(self, cols: List[np.ndarray], rng: np.random.Generator, cur_bound: int) -> Optional[np.ndarray]:
        """
        Sample one new column x (k,) that can be appended to cols.
        """
        Fi = self._feasible_basis_Fi(cols)
        if Fi.shape[1] == 0:
            return None

        d = Fi.shape[1]
        for _ in range(self.max_tries_per_col):
            t = rng.integers(-cur_bound, cur_bound + 1, size=(d,), dtype=np.int64)
            if np.all(t == 0):
                continue
            x = (Fi @ t.reshape(-1, 1)).reshape(-1).astype(np.int64)

            # primitive+sign+dedup at column level
            x_can = canonicalize_X(x.reshape(-1, 1))
            if x_can.shape[1] != 1:
                continue
            x = x_can[:, 0]

            if np.all(x == 0):
                continue

            # float64 精度保护：后续会把 X 作为 float genome 存储；超过 2^53 会导致 rint 不可靠
            try:
                if int(np.max(np.abs(x.astype(object)))) > int(self.float_safe_int):
                    continue
            except Exception:
                continue
            if self._can_add(cols, x):
                return x
        return None

    def fill_from_cols(self, cols: List[np.ndarray], p: int, rng: np.random.Generator) -> np.ndarray:
        """
        Given an initial list of columns (already int64 k-vectors),
        try to complete to p columns while maintaining strict orthogonality and bound.
        Returns canonicalized X (k,p).
        """
        # sanitize initial cols: canonicalize, unique, and greedily keep only feasible ones
        kept: List[np.ndarray] = []
        if cols:
            # shuffle input order to avoid deterministic bias
            perm = rng.permutation(len(cols))
            for idx in perm:
                x = cols[idx].astype(np.int64).reshape(-1)
                x_can = canonicalize_X(x.reshape(-1, 1))
                if x_can.shape[1] != 1:
                    continue
                x = x_can[:, 0]
                if np.all(x == 0):
                    continue
                if self._can_add(kept, x):
                    kept.append(x)

        cur = self.coeff_bound0

        for _restart in range(self.max_restarts):
            X_cols = kept.copy()
            cur_bound = cur
            ok = True

            while len(X_cols) < p:
                x_new = self._sample_one_column(X_cols, rng, cur_bound)
                if x_new is None:
                    ok = False
                    break
                X_cols.append(x_new)

            if ok:
                X = np.stack(X_cols[:p], axis=1)
                X = canonicalize_X(X)
                # canonicalize_X can only drop duplicates/zeros; if it drops, try to fill again
                if X.shape[1] == p:
                    return X

                # if canonicalization dropped columns, restart but keep what survived
                kept = [X[:, j].copy() for j in range(X.shape[1])]
                cur = min(self.coeff_cap, max(cur, self.coeff_bound0) * self.grow_factor)
                continue

            # restart with larger coefficient search box
            cur = min(self.coeff_cap, cur * self.grow_factor)

        # final fallback: full resample from scratch (best effort)
        return self.sample_full_X(p, rng)

    def sample_full_X(self, p: int, rng: np.random.Generator) -> np.ndarray:
        return self.fill_from_cols([], p, rng)

    def repair_to_full(self, X_any: np.ndarray, p: int, rng: np.random.Generator) -> np.ndarray:
        """
        Turn an arbitrary X (k,p) into a feasible canonical X (k,p) by:
          canonicalize -> salvage feasible subset -> conditional fill
        """
        Xc = canonicalize_X(X_any)
        cols = [Xc[:, j].copy() for j in range(Xc.shape[1])]
        return self.fill_from_cols(cols, p, rng)

    def X_to_B_safe(self, X: np.ndarray) -> np.ndarray:
        """
        Convert X to B with overflow-safe object multiplication, then cast to int64.
        This assumes feasibility ensures max abs <= bound so cast is safe.
        """
        Xo = X.astype(object)
        Bo = self.E_obj @ Xo
        B = np.array([[int(Bo[i, j]) for j in range(Bo.shape[1])] for i in range(Bo.shape[0])], dtype=np.int64)
        return B

    def canonical_key(self, X: np.ndarray) -> bytes:
        # X expected feasible and canonical; canonicalize again for safety
        return canonicalize_X(X).astype(np.int64).tobytes()


# ---------------------------------------------------------------------------
#  Repair: enforce feasibility deterministically (no random replacement in evaluate)
# ---------------------------------------------------------------------------
class IntOrthoBoundRepair(Repair):
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = p
        self.rng = _make_rng(seed + 101)

    def _do(self, problem, X, **kwargs):
        Xr = X.copy()
        for i in range(Xr.shape[0]):
            Xi = np.rint(Xr[i]).astype(np.int64).reshape(self.F.k, self.p)
            Xi = self.F.repair_to_full(Xi, self.p, self.rng)
            Xr[i] = Xi.reshape(-1).astype(float)
        return Xr


# ---------------------------------------------------------------------------
#  Problem definition (deterministic evaluation)
# ---------------------------------------------------------------------------
class IntegerOrthoMIProblem(ElementwiseProblem):
    def __init__(
        self,
        log_x: np.ndarray,   # (n_samples, n)
        y: np.ndarray,
        factory: CandidateFactory,
        *,
        p: int,
        k_nn: int = 6,
        verbose: bool = False,
        hash_cache: bool = True,
        mi_cfg: Optional[MIBackendConfig] = None,
    ):
        self.log_x = log_x
        self.y = y
        self.F = factory
        self.p = p
        self.k = factory.k
        self.verbose = verbose
        self.best_mi = -np.inf
        self.best_sp = np.inf
        self.mi_cfg = mi_cfg or load_mi_backend_config(k=k_nn)

        self.mi_func = EstimatorProvider(y, self.mi_cfg)

        self._cache: Optional[Dict[bytes, Tuple[float, float]]] = {} if hash_cache else None
        self._eval_counter = 0

        # IMPORTANT:
        # - 不要把 xl/xu 绑死在 coeff_cap 或 bound：真实可行域来自整数核与正交约束
        # - 同时 float64 只能精确表示到 2^53 的整数
        safe = int(min(int(getattr(self.F, "float_safe_int", MAX_SAFE_INT_FLOAT64)), MAX_SAFE_INT_FLOAT64))
        super().__init__(n_var=self.k * self.p, n_obj=2, xl=-safe, xu=safe)

    def _is_feasible_X(self, Xc: np.ndarray) -> bool:
        if Xc.shape != (self.k, self.p):
            return False

        # strict G-orthogonality
        # use object arithmetic to avoid int64 overflow
        for i in range(self.p):
            xi = Xc[:, i]
            for j in range(i):
                if self.F._dot_G(Xc[:, j], xi) != 0:
                    return False

        # bound on B
        # check per-column for early reject
        for i in range(self.p):
            if self.F._max_abs_b(Xc[:, i]) > self.F.bound:
                return False
        return True

    def _evaluate(self, x_flat: np.ndarray, out, **kwargs):
        self._eval_counter += 1

        x_arr = np.asarray(x_flat)
        if not np.all(np.isfinite(x_arr)) or np.any(np.abs(x_arr) > MAX_SAFE_INT_FLOAT64):
            out["F"] = [1e9, 1e9]
            return

        X = np.rint(x_flat).astype(np.int64).reshape(self.k, self.p)
        Xc = canonicalize_X(X)

        # Deterministic: do not resample here. If not feasible, assign a large penalty.
        if Xc.shape != (self.k, self.p) or not self._is_feasible_X(Xc):
            out["F"] = [1e9, 1e9]
            return

        key = self.F.canonical_key(Xc)
        if self._cache is not None and key in self._cache:
            mi, sp = self._cache[key]
        else:
            B = self.F.X_to_B_safe(Xc)  # (n,p) int64
            Z = self.log_x @ B.astype(np.float64)
            mi = float(self.mi_func(Z))
            sp = float(np.sum(np.abs(B)) / self.p)
            if self._cache is not None:
                self._cache[key] = (mi, sp)

        if mi > self.best_mi:
            self.best_mi = mi
        if sp < self.best_sp:
            self.best_sp = sp

        out["F"] = [-mi, sp]

        if self.verbose and self._eval_counter % 50 == 0:
            alg = kwargs.get("algorithm", None)
            gen = alg.n_gen if (alg is not None and hasattr(alg, "n_gen")) else "----"
            print(
                f"[Gen {gen:>4}] [Eval {self._eval_counter:>6}] | "
                f"MI = {mi:.6f} | Sparsity = {sp:.4f} | "
                f"BestMI = {self.best_mi:.6f} | BestSp = {self.best_sp:.4f}"
            )


# ---------------------------------------------------------------------------
#  Operators: feasible sampling / column-wise crossover / true replace-one-column mutation / canonical duplicates
# ---------------------------------------------------------------------------
class FeasibleIntSampling(Sampling):
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = p
        self.rng = _make_rng(seed + 1)

    def _do(self, problem, n_samples, **kwargs):
        Xs = []
        for _ in range(n_samples):
            X = self.F.sample_full_X(self.p, self.rng)
            Xs.append(X.reshape(-1).astype(float))
        return np.vstack(Xs)


class ColumnInheritanceCrossover(Crossover):
    """
    2 parents -> 1 child:
      - collect columns from both parents (shuffled)
      - greedily keep feasible subset
      - conditionally fill to p columns (preserving inherited columns)
    """
    def __init__(self, factory: CandidateFactory, p: int, seed: int = 1):
        super().__init__(2, 1)
        self.F = factory
        self.p = p
        self.rng = _make_rng(seed + 11)

    def _do(self, problem, X, **kwargs):
        n_matings = X.shape[1]
        Y = np.full((1, n_matings, problem.n_var), 0.0)

        for m in range(n_matings):
            Xa = np.rint(X[0, m]).astype(np.int64).reshape(self.F.k, self.p)
            Xb = np.rint(X[1, m]).astype(np.int64).reshape(self.F.k, self.p)

            Xa = canonicalize_X(Xa)
            Xb = canonicalize_X(Xb)

            # gather candidate columns
            cand_cols: List[np.ndarray] = []
            for src in [Xa, Xb]:
                for j in range(src.shape[1]):
                    cand_cols.append(src[:, j].copy())

            # shuffle to increase diversity
            if cand_cols:
                perm = self.rng.permutation(len(cand_cols))
                cand_cols = [cand_cols[i] for i in perm]

            # fill using factory logic (salvage feasible subset then conditionally complete)
            Xnew = self.F.fill_from_cols(cand_cols, self.p, self.rng)
            Y[0, m, :] = Xnew.reshape(-1).astype(float)

        return Y


class ReplaceOneColumnMutation(Mutation):
    """
    True replace-one-column:
      - take current canonical feasible X
      - drop one random column
      - fill back to p conditioned on remaining columns
    """
    def __init__(self, factory: CandidateFactory, p: int, prob: float = 0.2, seed: int = 1):
        super().__init__()
        self.F = factory
        self.p = p
        self.prob = prob
        self.rng = _make_rng(seed + 21)

    def _do(self, problem, X, **kwargs):
        Xo = X.copy()
        for i in range(Xo.shape[0]):
            if self.rng.random() > self.prob:
                continue

            Xi = np.rint(Xo[i]).astype(np.int64).reshape(self.F.k, self.p)
            Xi = self.F.repair_to_full(Xi, self.p, self.rng)  # ensure feasible canonical

            # drop one column
            drop_idx = int(self.rng.integers(0, self.p))
            cols = [Xi[:, j].copy() for j in range(self.p) if j != drop_idx]

            # refill conditioned on remaining
            Xnew = self.F.fill_from_cols(cols, self.p, self.rng)
            Xo[i] = Xnew.reshape(-1).astype(float)
        return Xo


class CanonicalDuplicateElim(ElementwiseDuplicateElimination):
    def __init__(self, factory: CandidateFactory, p: int):
        super().__init__()
        self.F = factory
        self.p = p

    def is_equal(self, a, b):
        Xa = np.rint(a.X).astype(np.int64).reshape(self.F.k, self.p)
        Xb = np.rint(b.X).astype(np.int64).reshape(self.F.k, self.p)
        return self.F.canonical_key(Xa) == self.F.canonical_key(Xb)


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
    init_pop: Optional[np.ndarray] = None,
    merge_resume: bool = True,
    max_abs_v: int = INT_BOUND,
    mi_cfg: Optional[MIBackendConfig] = None,
):
    # ---------- preprocess ----------
    log_x, y_data, dim_mat_pp = prepare_log_data(
        x_data,
        y_data,
        dim_mat,
        dim_keep=dim_keep,
        fill_constant=fill_constant,
        log_y=log_y,
        require_pos_x=True,
    )

    # dim_mat must be integer D. If dim_mat_pp is float-like but near-int, round safely.
    D_raw = np.asarray(dim_mat_pp)
    if np.issubdtype(D_raw.dtype, np.floating):
        D_int = np.rint(D_raw).astype(np.int64)
        if not np.allclose(D_raw, D_int, atol=0, rtol=0):
            raise ValueError("dim_mat is not integer-valued after preprocessing; cannot build integer kernel.")
    else:
        D_int = D_raw.astype(np.int64)

    factory = CandidateFactory(D_sage=D_int, bound=max_abs_v, lll=True)

    p = n_components or factory.k
    if p > factory.k:
        raise ValueError("n_components cannot exceed kernel dimension.")
    if p <= 0:
        raise ValueError("p must be positive.")

    rng_py = _coerce_rng(seed)
    rng_np = _make_rng(seed)
    mi_cfg_use = mi_cfg or load_mi_backend_config(k=k)

    # ---------- metadata for reproducibility ----------
    canonical_spec = {
        "primitive": True,
        "sign": "first_nonzero_positive",
        "column_order": "lexicographic",
    }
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
        "bound": max_abs_v,
        "canonical": canonical_spec,
        "X_semantics": "integer coefficients in kernel basis E (B = E @ X)",
        "objective": {
            "obj1": "-MI(log_x @ B, y)",
            "obj2": "sum(abs(B)) / p",
            "mi_k": k,
            "use_nmi": mi_cfg_use.use_nmi,
            "mi_denominator": mi_cfg_use.i_den,
            "mi_backend": mi_cfg_use.backend,
            "perm_cfg": perm_cfg_info,
        },
        "kernel_method": "sage_right_kernel + LLL",
        "seeds": {
            "ga_seed": seed,
            "numpy_seed": seed,
        },
    }

    # ---------- optional subsample ----------
    idx = build_subsample_indices(len(log_x), subsample, rng_py)
    log_x_sub, y_sub = log_x[idx], y_data[idx]

    # ---------- problem ----------
    problem = IntegerOrthoMIProblem(
        log_x_sub,
        y_sub,
        factory,
        p=p,
        k_nn=k,
        verbose=verbose,
        hash_cache=True,
        mi_cfg=mi_cfg_use,
    )

    # ---------- run evolution ----------
    res, _, _ = run_evolution_with_io(
        problem,
        algorithm_builder=lambda final_size, initial_pop: NSGA2(
            pop_size=final_size,
            sampling=initial_pop if (initial_pop is not None and len(initial_pop) > 0) else FeasibleIntSampling(factory, p, seed=seed or 1),
            crossover=ColumnInheritanceCrossover(factory, p, seed=seed or 1),
            mutation=ReplaceOneColumnMutation(factory, p, prob=0.2, seed=seed or 1),
            eliminate_duplicates=CanonicalDuplicateElim(factory, p),
            repair=IntOrthoBoundRepair(factory, p, seed=seed or 1),
        ),
        pop_size=pop_size,
        n_gen=n_gen,
        seed=seed,
        verbose=verbose,
        hist_path=hist_path,
        pareto_path=pareto_path,
        resume_path=resume_path,
        merge_resume=merge_resume,
        sparsity=sparsity,
        subsample=subsample,
        k=k,
        algorithm_name="MIDL-INT",
        init_pop=init_pop,
        save_suffix=None,
        random_generator=rng_py,
        metadata=metadata,
    )

    # ---------- choose best by MI among ND ----------
    F_all = res.pop.get("F")
    X_all = res.pop.get("X")

    nds = NonDominatedSorting()
    fronts_or_rank = nds.do(F_all)
    if isinstance(fronts_or_rank, (list, tuple)):
        nd_idx = fronts_or_rank[0]
    else:
        nd_idx = np.where(fronts_or_rank == 0)[0]

    mi_nd = -F_all[nd_idx][:, 0]
    best_idx = nd_idx[np.argmax(mi_nd)]

    X_best_raw = np.rint(X_all[best_idx]).astype(np.int64).reshape(factory.k, p)
    X_best = factory.repair_to_full(X_best_raw, p, _make_rng(seed or 1))
    B_pi = factory.X_to_B_safe(X_best)

    info = {
        "F": F_all,
        "X": X_all,
        "nd_idx": nd_idx,
        "best_idx": best_idx,
        "k": k,
        "use_nmi": mi_cfg_use.use_nmi,
        "E": factory.E,
        "G": factory.G,
        "bound": max_abs_v,
        "p": p,
    }
    return B_pi, info
