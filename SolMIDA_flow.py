from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

import numpy as np
from pymoo.core.population import Population
from pymoo.core.individual import Individual
from pymoo.core.evaluator import Evaluator
from pymoo.optimize import minimize

from SolMIDA_config import _coerce_rng, print_parallel_info
import SolMIDA_config as cfg

# Print parallel/thread info on import
print_parallel_info()

# -----------------------
# Data preprocessing
# -----------------------

def _validate_input_data(
    x_data: np.ndarray,
    y_data: np.ndarray,
    dim_mat: np.ndarray,
    dim_keep: Optional[List[int]] = None,
    fill_constant: Optional[float] = None,
    log_y: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if y_data.ndim == 2 and y_data.shape[1] == 1:
        y_data = y_data.ravel()
    if log_y:
        if np.any(y_data <= 0):
            raise ValueError("y_data contains non-positive values; cannot take log.")
        y_data = np.log(y_data)

    if dim_keep is not None:
        dim_mat = dim_mat[:, dim_keep]
        x_data = x_data[:, dim_keep]

    n_phys_needed = dim_mat.shape[1]
    if x_data.shape[1] < n_phys_needed:
        if fill_constant is None:
            raise ValueError("x_data has fewer columns than dim_mat and no fill_constant provided.")
        pad = np.full((x_data.shape[0], n_phys_needed - x_data.shape[1]), fill_constant)
        x_data = np.hstack([x_data, pad])
    elif x_data.shape[1] > n_phys_needed:
        raise ValueError("x_data has more columns than dim_mat; use dim_keep to trim.")

    x_data = np.asarray(x_data, dtype=cfg.DEFAULT_DTYPE)
    y_data = np.asarray(y_data, dtype=cfg.DEFAULT_DTYPE)
    return x_data, y_data, dim_mat


# -----------------------
# Common preprocessing/sampling helpers
# -----------------------

def prepare_log_data(
    x_data: np.ndarray,
    y_data: np.ndarray,
    dim_mat: np.ndarray,
    *,
    dim_keep: Optional[List[int]] = None,
    fill_constant: Optional[float] = None,
    log_y: bool = True,
    require_pos_x: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate inputs and return log_x (if needed) with processed y and dim_mat.
    If require_pos_x=True, x_data must be strictly positive before log.
    """
    x_data, y_data, dim_mat = _validate_input_data(x_data, y_data, dim_mat, dim_keep, fill_constant, log_y)
    if require_pos_x and np.any(x_data <= 0):
        raise ValueError("x_data contains non-positive values; cannot take log.")
    log_x = np.log(x_data)
    return log_x, y_data, dim_mat


def build_subsample_indices(n: int, subsample: Optional[int], rng) -> slice:
    return rng.choice(n, subsample, replace=False) if subsample and subsample < n else slice(None)


# -----------------------
# Population creation and re-evaluation
# -----------------------

def _create_initial_population(
    problem,
    resume_path: Optional[str],
    init_pop: Optional[np.ndarray],
    pop_size: int,
    merge_resume: bool = True,
    verbose: bool = False,
    random_generator=None,
    load_history: bool = False,
):
    from pymoo.core.population import Population
    random_generator = _coerce_rng(random_generator)
    initial_individuals = []
    history_info = None

    # Resume
    if resume_path:
        try:
            data = np.load(resume_path, allow_pickle=True)
            if "X_all" in data and "F_all" in data:
                X_r = data["X_all"]; F_r = data["F_all"]
                if verbose:
                    print(f"[Resume] Found complete population data: {len(X_r)} individuals")
            elif "X" in data and "F" in data:
                X_r = data["X"]; F_r = data["F"]
                if verbose:
                    print(f"[Resume] Found Pareto front data: {len(X_r)} individuals")
            else:
                if verbose:
                    print(f"[Resume] No valid population data found")
                X_r = None; F_r = None

            if X_r is not None and X_r.shape[1] == problem.n_var:
                if F_r is not None and len(F_r) == len(X_r):
                    rest = [Individual(X=X_r[i], F=F_r[i]) for i in range(len(X_r))]
                else:
                    rest = [Individual(X=X_r[i]) for i in range(len(X_r))]
                initial_individuals.extend(rest)
                if verbose:
                    print(f"[Resume] loaded {len(rest)} individuals")
            elif X_r is not None and verbose:
                print(f"[Resume] skipped (vars mismatch {X_r.shape[1]} vs {problem.n_var})")

            if load_history and "gen" in data and "best_mi" in data and "best_sparsity" in data:
                history_info = {
                    "gen": data["gen"],
                    "best_mi": data["best_mi"],
                    "best_sparsity": data["best_sparsity"],
                    "k": data.get("k", None),
                    "sparsity_metric": data.get("sparsity_metric", None),
                    "n_gen": data.get("n_gen", None),
                    "seed": data.get("seed", None)
                }
                if verbose:
                    print(f"[Resume] loaded history data: {len(history_info['gen'])} generations")
        except FileNotFoundError:
            if verbose:
                print(f"[Resume] file '{resume_path}' not found")
        except Exception as e:
            if verbose:
                print(f"[Resume] error loading file: {e}")

    # Init population
    if init_pop is not None:
        if not merge_resume:
            initial_individuals = []
        X0 = np.asarray(init_pop, dtype=float)
        if X0.ndim == 1:
            X0 = X0.reshape(1, -1)
        if X0.shape[1] == problem.n_var:
            initial_individuals.extend([Individual(X=x) for x in X0])
            if verbose:
                print(f"[Init-pop] added {len(X0)} individuals")
        elif verbose:
            print(f"[Init-pop] skipped (vars mismatch {X0.shape[1]} vs {problem.n_var})")

    initial_pop = Population.create(*initial_individuals) if initial_individuals else Population()

    # If nothing was provided (no resume, no init_pop), keep the population empty.
    # The algorithm's configured sampling operator will generate a proper initial population.
    if len(initial_pop) == 0:
        return initial_pop, int(pop_size), history_info

    # Fill (do NOT trim yet; we want to re-evaluate everyone first)
    # IMPORTANT:
    # - pop_size is the hard target size for the optimizer
    # - if resume/init_pop loads more than pop_size, keep them for now
    #   so we can re-evaluate all and then select the best pop_size deterministically.
    cur_size = len(initial_pop)
    final_size = int(pop_size)
    if cur_size < final_size:
        random_pop = Population.new(
            X=random_generator.uniform(problem.xl, problem.xu, (final_size - cur_size, problem.n_var))
        )
        initial_pop = Population.merge(initial_pop, random_pop)
        if verbose:
            print(f"[Population] added {final_size - cur_size} random individuals")
    elif cur_size > final_size and verbose:
        print(
            f"[Population] loaded {cur_size} individuals (target: {final_size}); "
            f"will re-evaluate all then select best {final_size}"
        )

    for ind in initial_pop:
        ind.F = None
        if hasattr(ind, "G"):
            try:
                ind.G = None
            except Exception:
                pass
        if hasattr(ind, "H"):
            try:
                ind.H = None
            except Exception:
                pass
        if hasattr(ind, "CV"):
            try:
                ind.CV = None
            except Exception:
                pass
        if hasattr(ind, "has_f"):
            try:
                ind.has_f = False
            except Exception:
                pass

    if verbose:
        print(f"[Population] final population size: {len(initial_pop)} (target: {pop_size})")

    return initial_pop, final_size, history_info


def _trim_population_after_eval(population: Population, final_size: int, verbose: bool = False, tag: str = "Population") -> Population:
    """
    Trim a (re-)evaluated population down to final_size.
    Use non-dominated sorting to properly handle multi-objective selection.
    """
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    if population is None:
        return population
    if len(population) <= final_size:
        return population

    if verbose:
        print(f"[{tag}] selecting {final_size} best individuals from {len(population)} evaluated individuals (using NDS)")

    # Collect valid individuals with fitness
    valid_indices = [
        i for i in range(len(population))
        if (population[i].F is not None and np.size(population[i].F) >= 2)
    ]

    if len(valid_indices) == 0:
        # No valid fitness — fallback to slice
        return population[:final_size]

    # Extract F matrix for valid individuals
    F_valid = np.array([population[i].F for i in valid_indices])

    # Non-dominated sorting returns list of fronts (each front is array of indices into F_valid)
    fronts = NonDominatedSorting().do(F_valid)

    # Greedily select individuals front-by-front until we reach final_size
    selected_valid_idx = []
    for front in fronts:
        if len(selected_valid_idx) + len(front) <= final_size:
            selected_valid_idx.extend(front.tolist())
        else:
            # Last front: randomly sample to fill remaining slots
            remaining = final_size - len(selected_valid_idx)
            if remaining > 0:
                import random as _random
                selected_valid_idx.extend(_random.sample(front.tolist(), remaining))
            break

    # Map back to original population indices
    selected_indices = [valid_indices[i] for i in selected_valid_idx]

    # If still not enough (edge case), supplement with invalid ones
    if len(selected_indices) < final_size:
        import random as _random
        remaining_pool = [j for j in range(len(population)) if j not in selected_indices]
        supplement_count = min(final_size - len(selected_indices), len(remaining_pool))
        if supplement_count > 0:
            selected_indices.extend(_random.sample(remaining_pool, supplement_count))

    return Population.create(*[population[i] for i in selected_indices])


# -----------------------
# Unified evolution runner and persistence
# -----------------------

def run_evolution_with_io(
    problem,
    *,
    algorithm_builder: Callable[[int, Population], object],
    pop_size: int,
    n_gen: int,
    seed: Optional[int],
    verbose: bool,
    hist_path: Optional[str],
    pareto_path: Optional[str],
    resume_path: Optional[str],
    merge_resume: bool,
    sparsity: str,
    subsample: Optional[int],
    k: int,
    algorithm_name: str,
    init_pop: Optional[np.ndarray] = None,
    save_suffix: Optional[str] = None,
    random_generator=None,
    metadata: Optional[dict] = None,
):
    """
    Unified wrapper: create/resume population -> evaluate -> run algorithm -> save history/Pareto.
    algorithm_builder: receives (final_size, initial_pop) and returns a runnable algorithm instance.
    """
    evaluator = Evaluator()
    rng = _coerce_rng(random_generator or seed)

    initial_pop, final_size, history_info = _create_initial_population(
        problem, resume_path, init_pop, pop_size, merge_resume, verbose,
        random_generator=rng, load_history=True
    )

    _reevaluate_population(evaluator, problem, initial_pop, verbose=verbose, tag="Population")
    # If we loaded more than pop_size (e.g., resume/init_pop), now we have fresh F for all.
    # Select the best pop_size individuals after evaluation to avoid order-based truncation.
    initial_pop = _trim_population_after_eval(initial_pop, final_size, verbose=verbose, tag="Population")

    algorithm = algorithm_builder(final_size, initial_pop)
    algorithm.evaluator = evaluator

    res = minimize(
        problem,
        algorithm,
        termination=("n_gen", n_gen),
        seed=seed,
        verbose=verbose,
        save_history=hist_path is not None,
    )

    save_path = hist_path or pareto_path
    if save_path:
        if save_suffix:
            base, ext = os.path.splitext(save_path)
            save_path = f"{base}{save_suffix}{ext}"
        actual_resume_path = resume_path if merge_resume and resume_path else None
        _save_history_and_pareto(
            res, save_path, k, sparsity, subsample, seed, verbose, algorithm_name,
            resume_path=actual_resume_path, metadata=metadata,
            problem=problem, evaluator=evaluator,
        )

    return res, history_info, final_size


def _reevaluate_population(evaluator, problem, population, verbose: bool = False, tag: str = "Population"):
    if population is None or len(population) == 0:
        return
    evaluator.eval(problem, population)
    if verbose:
        print(f"[{tag}] re-evaluated {len(population)} individuals")


def _save_history_and_pareto(
    res,
    save_path: Optional[str],
    k: int,
    sparsity: str,
    subsample: Optional[int],
    seed: Optional[int],
    verbose: bool = False,
    algorithm_name: str = "MIDL",
    resume_path: Optional[str] = None,
    metadata: Optional[dict] = None,
    problem=None,
    evaluator=None,
):
    """
    Save history and Pareto front to npz file.

    IMPORTANT: When merging with resume_path, old Pareto solutions (X_prev) are
    re-evaluated using the current problem/evaluator to ensure MI consistency.
    This avoids mixing fitness values computed with different MI configurations.
    """
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    if save_path is None:
        return

    # NOTE: History records (best_mi/best_sparsity) from previous runs are NOT
    # re-evaluated. They represent the best values at each generation *as computed
    # at that time*. This is intentional for tracking historical progress.
    # Only the Pareto front (F/X) is re-evaluated for consistency in final output.
    prev_gens, prev_best_mi_hist, prev_best_sp_hist = [], [], []
    if resume_path and os.path.exists(resume_path):
        try:
            prev_data = np.load(resume_path, allow_pickle=True)
            if 'gen' in prev_data and 'best_mi' in prev_data and 'best_sparsity' in prev_data:
                prev_gens = prev_data['gen'].tolist()
                prev_best_mi_hist = prev_data['best_mi'].tolist()
                prev_best_sp_hist = prev_data['best_sparsity'].tolist()
                if verbose:
                    print(f"[{algorithm_name}] Loaded {len(prev_gens)} previous generations from {resume_path}")
        except Exception as e:
            if verbose:
                print(f"[{algorithm_name}] Warning: Could not load previous history: {e}")

    current_gens, current_best_mi_hist, current_best_sp_hist = [], [], []
    history_list = res.history if res.history is not None else []
    for i, state in enumerate(history_list):
        F = state.pop.get("F")
        if F is None or F.size == 0:
            continue
        mi_vals = -F[:, 0]
        sp_vals = F[:, 1]
        idx_mi = np.argmax(mi_vals)
        idx_sp = np.argmin(sp_vals)
        gen_num = len(prev_gens) + i
        current_gens.append(gen_num)
        current_best_mi_hist.append((float(mi_vals[idx_mi]), state.pop.get("X")[idx_mi]))
        current_best_sp_hist.append((float(sp_vals[idx_sp]), state.pop.get("X")[idx_sp]))

    all_gens = prev_gens + current_gens
    all_best_mi_hist = prev_best_mi_hist + current_best_mi_hist
    all_best_sp_hist = prev_best_sp_hist + current_best_sp_hist

    F_fin = res.pop.get("F")
    X_fin = res.pop.get("X")

    # If resume_path exists, merge previous Pareto solutions and re-run ND sorting.
    # CRITICAL FIX: Re-evaluate old Pareto solutions using the current problem/evaluator
    # to ensure all F values are computed with the same MI configuration.
    F_stack, X_stack = F_fin, X_fin
    if resume_path and os.path.exists(resume_path):
        try:
            prev = np.load(resume_path, allow_pickle=True)
            if "F" in prev and "X" in prev:
                F_prev, X_prev = prev["F"], prev["X"]
                if X_prev.size > 0 and X_prev.shape[1] == X_fin.shape[1]:
                    # Re-evaluate old Pareto solutions with current MI configuration
                    if problem is not None and evaluator is not None:
                        pop_prev = Population.new(X=X_prev)
                        evaluator.eval(problem, pop_prev)
                        F_prev_new = pop_prev.get("F")
                        if verbose:
                            print(f"[{algorithm_name}] Re-evaluated {len(X_prev)} old Pareto solutions with current MI config")
                        F_stack = np.vstack([F_stack, F_prev_new])
                    else:
                        # Fallback: use old F values (not recommended, will warn)
                        if verbose:
                            print(f"[{algorithm_name}] WARNING: No problem/evaluator provided; "
                                  f"using old F values without re-evaluation (may cause MI inconsistency)")
                        F_stack = np.vstack([F_stack, F_prev])
                    X_stack = np.vstack([X_stack, X_prev])
        except Exception as e:
            if verbose:
                print(f"[{algorithm_name}] Warning: Could not merge previous Pareto: {e}")

    nd_front = NonDominatedSorting().do(F_stack, only_non_dominated_front=True)
    nd_idx = np.asarray(nd_front, dtype=int).reshape(-1)
    F_nd = F_stack[nd_idx] if nd_idx.size > 0 else np.empty((0, F_stack.shape[1]))
    X_nd = X_stack[nd_idx] if nd_idx.size > 0 else np.empty((0, X_stack.shape[1]))

    save_payload = dict(
        gen=np.asarray(all_gens, dtype=int),
        best_mi=np.asarray(all_best_mi_hist, dtype=object),
        best_sparsity=np.asarray(all_best_sp_hist, dtype=object),
        k=k,
        sparsity_metric=sparsity,
        subsample=subsample,
        seed=seed,
        F=F_nd,
        X=X_nd,
        objective_names=np.array(["-MI", "sparsity"]),
        nd_idx=nd_idx.astype(int),
        F_all=F_fin,
        X_all=X_fin,
        algorithm=algorithm_name,
    )

    if metadata is not None:
        save_payload["metadata"] = metadata

    np.savez_compressed(save_path, **save_payload)
    if verbose:
        print(f"[{algorithm_name}] Saved history and pareto to {save_path}")


# -----------------------
# Data loading and visualization
# -----------------------

def load_solmid_data(file_path: str, load_history: bool = True):
    try:
        data = np.load(file_path, allow_pickle=True)
        result = {'pareto': {}, 'metadata': {}, 'population': {}}
        metadata = {}

        if 'metadata' in data:
            raw_meta = data['metadata']
            try:
                loaded_meta = raw_meta.item() if hasattr(raw_meta, 'item') else raw_meta
                if isinstance(loaded_meta, dict):
                    metadata.update(loaded_meta)
                else:
                    metadata["metadata"] = loaded_meta
            except Exception:
                metadata["metadata"] = raw_meta
        if 'F' in data and 'X' in data and 'nd_idx' in data:
            result['pareto'] = {
                'F': data['F'],
                'X': data['X'],
                'nd_idx': data['nd_idx'],
                'objective_names': data.get('objective_names', np.array(["-MI", "sparsity"]))
            }
        for key in ['k', 'sparsity_metric', 'n_gen', 'seed', 'subsample']:
            if key in data:
                if key not in metadata:
                    metadata[key] = data[key].item() if hasattr(data[key], 'item') else data[key]
        if 'F_all' in data and 'X_all' in data:
            result['population'] = {'F_all': data['F_all'], 'X_all': data['X_all']}
        if load_history and 'gen' in data and 'best_mi' in data and 'best_sparsity' in data:
            result['history'] = {
                'gen': data['gen'],
                'best_mi': data['best_mi'],
                'best_sparsity': data['best_sparsity']
            }
        result['metadata'] = metadata
        return result
    except Exception as e:
        raise RuntimeError(f"Error loading data from {file_path}: {e}")


def plot_optimization_history(
    history_data,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
):
    import matplotlib.pyplot as plt
    if 'history' not in history_data:
        print("No history data available for plotting")
        return
    gen = history_data['history']['gen']
    best_mi = history_data['history']['best_mi']
    best_sparsity = history_data['history']['best_sparsity']
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
    ax1.plot(gen, [mi for mi, _ in best_mi], linewidth=2, label='Best MI')
    ax1.set_xlabel('Generation'); ax1.set_ylabel('Mutual Information')
    ax1.set_title('Optimization History - Mutual Information')
    ax1.grid(True, alpha=0.3); ax1.legend()
    ax2.plot(gen, [sp for _, sp in best_sparsity], linewidth=2, label='Best Sparsity')
    ax2.set_xlabel('Generation'); ax2.set_ylabel('Sparsity')
    ax2.set_title('Optimization History - Sparsity')
    ax2.grid(True, alpha=0.3); ax2.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"History plot saved to {save_path}")
    plt.show()


def analyze_pareto_front(
    pareto_data,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
):
    import matplotlib.pyplot as plt
    if 'pareto' not in pareto_data or not pareto_data['pareto']:
        print("No Pareto data available for analysis")
        return
    F = pareto_data['pareto']['F']
    plt.figure(figsize=figsize)
    plt.scatter(F[:, 1], -F[:, 0], c='b', label='Pareto Front')
    plt.xlabel('Sparsity'); plt.ylabel('Mutual Information')
    plt.title('Pareto Front Analysis')
    plt.grid(True, alpha=0.3)
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Pareto plot saved to {save_path}")
    plt.show()


import matplotlib.pyplot as plt

def plot_component_scatter(
        x_data: np.ndarray,
        y_raw: np.ndarray,
        W_pi: np.ndarray,
        *,
        component_idx: int = 0,
        save=None,
):
    """Quick scatter of log-π_k vs log-response."""
    if component_idx < 0 or component_idx >= W_pi.shape[1]:
        raise IndexError("component_idx out of range")
    if np.any(y_raw <= 0):
        raise ValueError("y_raw contains non-positive values; cannot take log")

    proj = np.log(x_data) @ W_pi[:, component_idx]
    y_log = np.log(y_raw.ravel())

    if save is not None:
        np.savetxt(save, np.concatenate([proj[:, None], y_log[:, None]], axis=1), delimiter=",",
                   header="proj, y_log", comments="")

    plt.figure(figsize=(6, 4))
    plt.scatter(proj, y_log, s=10, alpha=0.5)
    plt.xlabel(f"ln(π_{component_idx + 1})")
    plt.ylabel("ln(response)")
    plt.title(f"Scatter: π_{component_idx + 1} vs response")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

