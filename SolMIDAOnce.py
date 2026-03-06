# ------------------------------------------------------------
#  midl_nsga_once.py (NSGA2) - one-shot optimization with orthonormal columns
# ------------------------------------------------------------
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import null_space

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

# Shared utilities
from SolMIDA_flow import prepare_log_data, build_subsample_indices, run_evolution_with_io
from SolMIDA_metrics import EstimatorProvider, MIBackendConfig
from SolMIDA_config import _coerce_rng, load_mi_backend_config


# ---------------------------------------------------------------------------
#  Orthonormalization helper and repair
# ---------------------------------------------------------------------------

def _fix_column_signs(V: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Canonicalize column signs: make the largest-magnitude entry in each column positive.
    This is continuous except at ties, and avoids global sign flips between generations.
    """
    V = np.asarray(V, dtype=float)
    for j in range(V.shape[1]):
        col = V[:, j]
        k = int(np.argmax(np.abs(col)))
        if np.abs(col[k]) > eps and col[k] < 0:
            V[:, j] = -col
    return V


def _orthonormalize_qr(V_raw: np.ndarray, m: int) -> np.ndarray:
    Q, _ = np.linalg.qr(V_raw, mode="reduced")
    return Q[:, :m]


def _repair_V(
    V_raw: np.ndarray,
    m: int,
    *,
    tol: float = 1e-12,
    Wnull: Optional[np.ndarray] = None,
    sort_mode: str = "none",   # "none" | "w_l1"
) -> np.ndarray:
    V = _orthonormalize_qr(V_raw, m)
    V = _fix_column_signs(V, eps=tol)

    sort_mode = str(sort_mode).lower()
    if sort_mode == "w_l1":
        if Wnull is None:
            raise ValueError("sort_mode='w_l1' requires Wnull to be provided.")
        W = np.asarray(Wnull, dtype=float) @ V
        scores = np.sum(np.abs(W), axis=0)
        order = np.argsort(scores, kind="mergesort")  # stable on ties
        V = V[:, order]
        V = _fix_column_signs(V, eps=tol)
    elif sort_mode != "none":
        raise ValueError(f"Unknown sort_mode: {sort_mode}")

    return V


class OrthonormRepair(Repair):
    """
    Force each individual X (flattened V) to have orthonormal columns, and optionally
    impose a stable column ordering tied to W = Wnull @ V.
    """
    def __init__(
        self,
        n_indep: int,
        m: int,
        *,
        Wnull: Optional[np.ndarray] = None,
        sort_mode: str = "none",     # "none" | "w_l1"
        tol: float = 1e-12,
        hash_decimals: int = 12,     # kept for backward-compat; not used for sorting here
    ):
        super().__init__()
        self.ni = n_indep
        self.m = m
        self.Wnull = None if Wnull is None else np.asarray(Wnull, dtype=float)
        self.sort_mode = str(sort_mode)
        self.tol = tol
        self.hash_decimals = hash_decimals

    def _do(self, problem, X, **kwargs):
        Xr = np.asarray(X, dtype=float).copy()
        for i in range(Xr.shape[0]):
            V_raw = Xr[i].reshape(self.ni, self.m)
            V = _repair_V(
                V_raw,
                self.m,
                tol=self.tol,
                Wnull=self.Wnull,
                sort_mode=self.sort_mode,
            )
            Xr[i] = V.reshape(-1)
        return Xr


# ---------------------------------------------------------------------------
#  init_pop helpers: accept W_pi instead of V
# ---------------------------------------------------------------------------
def _coerce_init_pop_to_flat_V_from_Wpi(
    init_pop: np.ndarray,
    *,
    Wnull: np.ndarray,
    m: int,
    verbose: bool = False,
    projection_tol: float = 1e-8,
) -> np.ndarray:
    """
    Convert user-provided init_pop (W_pi) into flattened V vectors (n_ind, n_indep*m).

    Fixed flatten convention for W_pi:
    - order="F" (column-major / column-blocked):
        wvec = [W[0,0], W[1,0], ..., W[p-1,0], W[0,1], ..., W[p-1,1], ...]

    Supported inputs:
    - W_pi-form: shape (n_ind, p*m)  (flattened W_pi)
    - W_pi-form: shape (n_ind, p, m)
    - single individual variants where n_ind is omitted (1D/2D)

    Backward-compat: previously accepted flattened V (n_ind, n_indep*m). Now forbidden by design.
    """
    Wnull = np.asarray(Wnull, dtype=float)
    if Wnull.ndim != 2:
        raise ValueError("Wnull must be 2D.")
    p = int(Wnull.shape[0])
    n_indep = int(Wnull.shape[1])
    m = int(m)

    init_pop = np.asarray(init_pop)
    if init_pop.ndim == 1:
        init_pop = init_pop.reshape(1, -1)

    if init_pop.ndim == 3:
        if init_pop.shape[1] != p or init_pop.shape[2] != m:
            raise ValueError(f"init_pop as W_pi must have shape (n_ind, {p}, {m}); got {tuple(init_pop.shape)}")
        init_pop = init_pop.reshape(init_pop.shape[0], -1)

    if init_pop.ndim != 2:
        raise ValueError(f"init_pop must be 1D/2D (flattened W_pi) or 3D (W_pi); got ndim={init_pop.ndim}")

    n_ind = int(init_pop.shape[0])
    nvars = int(init_pop.shape[1])

    if nvars == n_indep * m:
        raise ValueError(
            f"init_pop no longer accepts flattened V (shape (n_ind, {n_indep*m})). "
            f"Please pass flattened W_pi with shape (n_ind, {p*m}) (or (n_ind, {p}, {m}))."
        )

    if nvars != p * m:
        raise ValueError(
            f"init_pop must be flattened W_pi with shape (n_ind, {p*m}) "
            f"(or (n_ind, {p}, {m})). Got (n_ind, {nvars})."
        )

    V_out = np.zeros((n_ind, n_indep * m), dtype=float)
    WT = Wnull.T  # (n_indep, p)

    for i in range(n_ind):
        wvec = np.asarray(init_pop[i], dtype=float).reshape(-1)
        W = wvec.reshape(p, m, order="F")

        # Project to nullspace coordinates: W ≈ Wnull @ V  ->  V = Wnull.T @ W  (since cols(Wnull) orthonormal)
        V = WT @ W  # (n_indep, m)

        # Validate W is (numerically) in span(Wnull)
        W_proj = Wnull @ V
        denom = float(np.linalg.norm(W)) if np.isfinite(np.linalg.norm(W)) and np.linalg.norm(W) > 0 else 1.0
        rel = float(np.linalg.norm(W - W_proj) / denom)
        if not np.isfinite(rel) or rel > float(projection_tol):
            raise ValueError(
                f"init_pop(W_pi) not in nullspace span at individual {i}: "
                f"||W - Wnull@V||/||W|| = {rel:.3e} > tol={projection_tol}. "
                "Check that your W_pi satisfies dim_mat @ W_pi ≈ 0 and uses the same dim_mat."
            )

        V_out[i, :] = V.reshape(-1)

    if verbose:
        print(f"[Init-pop] interpreted as W_pi (order='F') and converted to flattened V: {V_out.shape}")

    return V_out


# ---------------------------------------------------------------------------
#  Continuous Stiefel operators: blend crossover + tangent mutation
# ---------------------------------------------------------------------------

class StiefelBlendCrossover(Crossover):
    """
    Continuous crossover on V:
      V_raw = (1-a)*Va + a*Vb + noise
    Repair enforces orthonormality + stable ordering.
    """

    def __init__(
        self,
        ni: int,
        m: int,
        *,
        rng: np.random.Generator,
        noise_sigma: float = 1e-3,
    ):
        super().__init__(2, 1)
        self.ni = int(ni)
        self.m = int(m)
        self.rng = rng
        self.noise_sigma = float(noise_sigma)

    def _do(self, problem, X, **kwargs):
        n_matings = X.shape[1]
        Y = np.full((1, n_matings, problem.n_var), 0.0)

        for t in range(n_matings):
            Va = np.asarray(X[0, t], dtype=float).reshape(self.ni, self.m)
            Vb = np.asarray(X[1, t], dtype=float).reshape(self.ni, self.m)

            a = float(self.rng.random())
            V_raw = (1.0 - a) * Va + a * Vb

            if self.noise_sigma > 0:
                V_raw = V_raw + self.rng.normal(scale=self.noise_sigma, size=V_raw.shape)

            Y[0, t, :] = V_raw.reshape(-1)

        return Y


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


class StiefelTangentMutation(Mutation):
    """
    Manifold-aware mutation:
      - sample Gaussian noise G
      - project to tangent space at V: G_tan = G - V @ sym(V^T G)
      - V_raw = V + sigma * G_tan
    Repair enforces exact orthonormality + stable ordering.
    """

    def __init__(
        self,
        ni: int,
        m: int,
        *,
        rng: np.random.Generator,
        prob: float = 0.2,
        sigma: float = 0.05,
    ):
        super().__init__()
        self.ni = int(ni)
        self.m = int(m)
        self.rng = rng
        self.prob = float(prob)
        self.sigma = float(sigma)

    def _do(self, problem, X, **kwargs):
        Xo = np.asarray(X, dtype=float).copy()
        for i in range(Xo.shape[0]):
            if self.rng.random() > self.prob:
                continue

            V = Xo[i].reshape(self.ni, self.m)
            G = self.rng.normal(size=V.shape)
            G_tan = G - V @ _sym(V.T @ G)
            V_raw = V + self.sigma * G_tan
            Xo[i] = V_raw.reshape(-1)

        return Xo


# ---------------------------------------------------------------------------
#  One-shot optimization problem
# ---------------------------------------------------------------------------
class MultiMIWeightProblem(ElementwiseProblem):
    """
    Decision vector: x_flat -> V_raw (n_indep x m), then orthonormalize V via QR.
    Objectives     : [-MI(Z;Y), sparsity(W)]

    Sparsity metric:
    - sum_l1 (and aliases): sum of per-column L1 norms of W = Wnull @ V,
      averaged by column count.
    """

    def __init__(
        self,
        log_pi: np.ndarray,      # (n, n_indep) == log_x @ Wnull
        y: np.ndarray,
        Wnull: np.ndarray,       # (p, n_indep)
        *,
        n_components: int,
        sparsity: str = "l1",
        verbose: bool = False,
        hash_decimals: int = 12,
        repair_sort_mode: str = "none",
        mi_cfg: Optional[MIBackendConfig] = None,
    ):
        self.X = log_pi
        self.y = y
        self.Wnull = Wnull
        self.ni = Wnull.shape[1]
        self.m = n_components
        self.verbose = verbose
        self.mi_cfg = mi_cfg or load_mi_backend_config()

        # Sparsity metric on W = Wnull @ V (sum of per-column L1 norms)
        from SolMIDA_metrics import get_matrix_sparsity_func
        self.sp = get_matrix_sparsity_func(sparsity)

        self.mi_provider = EstimatorProvider(y, self.mi_cfg)
        self.mi_func = self.mi_provider

        super().__init__(n_var=self.ni * self.m, n_obj=2, xl=-1.0, xu=1.0)
        self._eval_counter = 0
        self.best: Tuple[float, Optional[np.ndarray]] = (-np.inf, None)
        self.best_sp: Tuple[float, Optional[np.ndarray]] = (np.inf, None)
        self._tol = 1e-12
        self._hash_decimals = hash_decimals
        self._repair_sort_mode = str(repair_sort_mode)

    def _evaluate(self, x_flat: np.ndarray, out, **kwargs):
        self._eval_counter += 1
        V_raw = x_flat.reshape(self.ni, self.m)
        # X is expected to be repaired by OrthonormRepair already.
        # Add a cheap guard: only fallback to QR if clearly not orthonormal.
        G = V_raw.T @ V_raw
        I = np.eye(self.m, dtype=G.dtype)
        if np.max(np.abs(G - I)) > 1e-3:
            V = _repair_V(
                V_raw,
                self.m,
                tol=self._tol,
                Wnull=self.Wnull,
                sort_mode=self._repair_sort_mode,
            )
        else:
            V = V_raw

        W = self.Wnull @ V              # (p, m)
        Z = self.X @ V                  # (n, m)
        mi = self.mi_func(Z)
        sparsity = self.sp(W)

        out["F"] = [-mi, sparsity]

        if mi > self.best[0]:
            self.best = (mi, V.copy())

        if sparsity < self.best_sp[0]:
            self.best_sp = (float(sparsity), V.copy())

        if self.verbose and self._eval_counter % 50 == 0:
            alg = kwargs.get("algorithm", None)
            gen = alg.n_gen if (alg is not None and hasattr(alg, "n_gen")) else "----"
            print(
                f"[Gen {gen:>4}] [Eval {self._eval_counter:>6}] | "
                f"MI = {mi:.6f} | Sparsity = {sparsity:.4f} | "
                f"Best MI = {self.best[0]:.6f} | Best Sp = {self.best_sp[0]:.4f}"
            )


# ---------------------------------------------------------------------------
#  Main solver (one-shot, supports resume/init/history/Pareto I/O)
# ---------------------------------------------------------------------------

def midl_nsga3_once(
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
    hash_decimals: int = 12,
    mi_cfg: Optional[MIBackendConfig] = None,
):
    """
    Simultaneously optimizes all m = n_indep (or user-specified) groups.

    Parameters:
    - n_components: number of projection directions; if None, use all independent directions.
    - sparsity: sparsity metric (currently sum_l1 and aliases).
    - mi_cfg: optional MIBackendConfig (perm_cfg/i_den/stab_cfg should be set there).

    Returns: (W_pi, info) where info includes saved Pareto/ND info if paths provided.
    """

    # ---------- data preprocessing ----------
    log_x, y_data, dim_mat = prepare_log_data(
        x_data, y_data, dim_mat, dim_keep=dim_keep, fill_constant=fill_constant,
        log_y=log_y, require_pos_x=True
    )

    # ---------- null-space ----------
    Wnull = null_space(dim_mat)  # (p, n_indep)
    n_indep = Wnull.shape[1]
    m = n_components or n_indep
    if m > n_indep:
        raise ValueError("n_components cannot exceed null-space dimension.")

    rng = _coerce_rng(seed)

    # ---------- design matrix for V ----------
    log_pi_full = log_x @ Wnull  # (n, n_indep)

    # ---------- optional subsample for speed ----------
    idx = build_subsample_indices(len(log_pi_full), subsample, rng)
    log_pi, y = log_pi_full[idx], y_data[idx]

    # ---------- Problem ----------
    mi_cfg_use = mi_cfg or load_mi_backend_config(k=k)

    problem = MultiMIWeightProblem(
        log_pi, y, Wnull,
        n_components=m,
        sparsity=sparsity,
        verbose=verbose,
        hash_decimals=hash_decimals,
        repair_sort_mode="w_l1",
        mi_cfg=mi_cfg_use,
    )

    # Repair：建议使用按 W 的列 L1 排序，使 col0 语义稳定（最稀疏列）
    repair_op = OrthonormRepair(
        n_indep, m,
        Wnull=Wnull,
        sort_mode="w_l1",
        tol=problem._tol,
        hash_decimals=problem._hash_decimals,
    )

    # init_pop now expects W_pi (not flattened V). Convert to V coordinates in this run's Wnull basis.
    if init_pop is not None:
        init_pop = _coerce_init_pop_to_flat_V_from_Wpi(
            init_pop,
            Wnull=Wnull,
            m=m,
            verbose=verbose,
            projection_tol=1e-8,
        )
        init_pop = repair_op._do(problem, init_pop.astype(float, copy=False))

    res, _, _ = run_evolution_with_io(
        problem,
        algorithm_builder=lambda final_size, initial_pop: NSGA2(
            pop_size=final_size,
            sampling=initial_pop if (initial_pop is not None and len(initial_pop) > 0) else FloatRandomSampling(),
            crossover=StiefelBlendCrossover(
                problem.ni, problem.m,
                rng=rng,
                noise_sigma=1e-3,
            ),
            mutation=StiefelTangentMutation(
                problem.ni, problem.m,
                rng=rng,
                prob=0.2,
                sigma=0.05,
            ),
            eliminate_duplicates=True,
            repair=repair_op,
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
        algorithm_name="MIDL-ONCE",
        init_pop=init_pop,
        random_generator=rng,
    )

    # ---------- Choose best by MI among ND ----------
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
    V_best = X_all[best_idx].reshape(n_indep, m)
    V_best = repair_op._do(problem, V_best.reshape(1, -1))[0].reshape(n_indep, m)

    W_pi = Wnull @ V_best

    # Return history-like info for convenience
    info = {
        "F": F_all,
        "X": X_all,
        "nd_idx": nd_idx,
        "best_idx": best_idx,
        "k": k,
        "sparsity_metric": sparsity,
        "use_nmi": mi_cfg_use.use_nmi,
    }
    return W_pi, info