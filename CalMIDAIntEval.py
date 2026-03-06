"""
CalMIDAIntEval.py
-----------------
整数版本的结果评估/绘图脚本：与 `CalMIDAEval.py` 的处理方式保持一致，
但面向 `SolMIDAIntOnce.py`（MIDL-INT）生成的 `.npz` 结果文件。

核心差异：
- 连续版通常用 W @ V 还原系数；
- 整数版在 npz 的 metadata 中保存了整数核基 E（以及 Gram 矩阵 G 等），满足：
    B = E @ X
  其中 X 是在核基上的整数系数（shape = (k, p)），B 是真实的整数系数（shape = (n, p)）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import matplotlib.pyplot as plt

from dataExp import ExpData
from SolMIDA_flow import load_solmid_data, plot_component_scatter
from figsave import FigSaver


def _as_int64_matrix(a: Any) -> np.ndarray:
    """
    Convert array-like to int64 matrix when safe.
    For object arrays (python ints), astype(int64) is usually fine.
    """
    arr = np.asarray(a)
    if arr.dtype == np.int64:
        return arr
    try:
        return arr.astype(np.int64)
    except Exception:
        # Fallback: explicit python-int conversion (keeps shape)
        flat = [int(v) for v in arr.reshape(-1).tolist()]
        return np.asarray(flat, dtype=np.int64).reshape(arr.shape)


def _xvec_to_X(x_vec: np.ndarray, k: int, p: int) -> np.ndarray:
    """X in npz is stored as float vector; here we round -> int64 and reshape to (k, p)."""
    x_vec = np.asarray(x_vec)
    return np.rint(x_vec).astype(np.int64).reshape(k, p)


def _B_from_EX(E: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute B = E @ X with int64 output (best-effort)."""
    E_i64 = _as_int64_matrix(E)
    X_i64 = _as_int64_matrix(X)
    try:
        return (E_i64 @ X_i64).astype(np.int64)
    except Exception:
        # object-safe matmul then cast back
        Bo = E_i64.astype(object) @ X_i64.astype(object)
        flat = [int(v) for v in np.asarray(Bo, dtype=object).reshape(-1).tolist()]
        return np.asarray(flat, dtype=np.int64).reshape(Bo.shape)


def _save_csv(data: np.ndarray, path: str, header: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=header, comments="")


def _infer_k_p(meta: Dict[str, Any], X_pareto: np.ndarray) -> Tuple[int, int]:
    """
    Prefer k/p in metadata; otherwise infer p from X length and E shape.
    """
    if "k" in meta and "p" in meta:
        return int(meta["k"]), int(meta["p"])

    # Fallback inference (less robust)
    if "E" not in meta:
        raise ValueError("metadata does not contain 'E'; cannot infer k/p.")
    E = np.asarray(meta["E"])
    k = int(E.shape[1])
    x_len = int(np.asarray(X_pareto).shape[1])
    if x_len % k != 0:
        raise ValueError(f"Cannot infer p: len(X)={x_len} not divisible by k={k}")
    p = x_len // k
    return k, p


if __name__ == "__main__":
    # === Set paths and load data ===
    ROOT = Path(__file__).resolve().parent

    # 默认选一个整数结果文件；你可以按需改成任意 model_MIDAInt 下的 npz
    data_path = str(ROOT / "model_MIDAInt" / "results_251219_test.npz")

    saver = FigSaver(root=str(ROOT), subdir="results_pic", ext="png", dpi=200)

    data = load_solmid_data(data_path, load_history=True)
    pareto_data = data.get("pareto", {})
    history_data = data.get("history", {})
    metadata = data.get("metadata", {}) or {}

    if not pareto_data or "F" not in pareto_data or "X" not in pareto_data:
        raise RuntimeError(f"npz 中未找到 Pareto 数据（F/X）。文件：{data_path}")

    F = np.asarray(pareto_data["F"])
    X = np.asarray(pareto_data["X"])

    if "E" not in metadata:
        raise RuntimeError(
            "metadata 中未包含 'E'。请确认该 npz 来自 `SolMIDAIntOnce.py`（MIDL-INT）并带有 metadata 保存。"
        )

    E = metadata["E"]
    k, p = _infer_k_p(metadata, X)

    # === Initialize experiment data (for plotting component scatter) ===
    md = ExpData(rate=0.8, seed=42, root_path=str(ROOT), device="cpu", isLUT=3)

    # === 1. Plot history -> save as history.png ===
    mi_values, sparsity_values = None, None
    if history_data:
        plt.figure(figsize=(12, 8))

        plt.subplot(2, 1, 1)
        mi_values = [mi for mi, _ in history_data["best_mi"]]
        plt.plot(history_data["gen"], mi_values, "b-", linewidth=2, label="Best MI")
        plt.xlabel("Generation")
        plt.ylabel("Mutual Information")
        plt.legend()
        plt.grid()
        plt.title("Best MI History")

        plt.subplot(2, 1, 2)
        sparsity_values = [sp for _, sp in history_data["best_sparsity"]]
        plt.plot(history_data["gen"], sparsity_values, "r-", linewidth=2, label="Best Sparsity")
        plt.xlabel("Generation")
        plt.ylabel("Sparsity")
        plt.legend()
        plt.grid()
        plt.title("Best Sparsity History")

        saver.save("history")

    # === 2. Pareto front plot -> save as pareto.png ===
    plt.figure(figsize=(10, 8))
    plt.scatter(F[:, 1], -F[:, 0], s=30, alpha=0.7)
    plt.xlabel("Sparsity")
    plt.ylabel("Mutual Information")
    plt.grid(True, alpha=0.3)
    plt.title("Pareto Front (MI vs Sparsity)")
    saver.save("pareto")

    # === 3. Best MI component visualization -> save as component_<idx>.png ===
    component_idx = 1
    best_idx = int(np.argmin(F[:, 0]))  # F[:,0] = -MI
    best_xvec = X[best_idx]
    X_best = _xvec_to_X(best_xvec, k=k, p=p)    # (k,p) int
    B_best = _B_from_EX(E, X_best)              # (n,p) int
    if p > 1:
        gram = B_best.T @ B_best
        print(f"[check] p>1 Gram diag? offdiag_norm={float(np.linalg.norm(gram - np.diag(np.diag(gram)))):.3e}")

    print("\n[Visualisation] Plotting best MI solution (integer):")
    print(f"  MI: {-float(F[best_idx, 0]):.6f}")
    print(f"  Sparsity: {float(F[best_idx, 1]):.6f}")
    print(f"  k (kernel dim): {k} | p (components): {p} | n (vars): {B_best.shape[0]}")

    plot_component_scatter(md.x_data, md.y_data, B_best, component_idx=component_idx)
    saver.save(f"component_{component_idx}")

    # === 4. Save CSV files (fixed headers, keep consistent with CalMIDAEval) ===
    if history_data and mi_values is not None and sparsity_values is not None:
        hist_csv = data_path.replace(".npz", "_history.csv")
        hist_data = np.column_stack([history_data["gen"], mi_values, sparsity_values])
        _save_csv(hist_data, hist_csv, "Generation,Best_MI,Best_Sparsity")
        print(f"[csv] History saved -> {hist_csv}")

    # Save Pareto solutions + alpha (here alpha == flattened B = E@X)
    alpha_all = []
    for i in range(X.shape[0]):
        Xi = _xvec_to_X(X[i], k=k, p=p)
        Bi = _B_from_EX(E, Xi)  # (n,p)
        print(f"[solution {i}] MI={-float(F[i,0]):.6f}, Sparsity={float(F[i,1]):.6f}, X_int={Xi.tolist()}")
        # 按列依次拼接，避免不同列交错
        alpha_all.append(np.concatenate([Bi[:, j] for j in range(p)], axis=0))
    alpha_all = np.asarray(alpha_all, dtype=np.int64)

    pareto_csv = data_path.replace(".npz", "_pareto.csv")
    alpha_header = ",".join([f"alpha_{i}" for i in range(alpha_all.shape[1])])

    F_save = F.copy()
    F_save[:, 0] = -F_save[:, 0]  # -MI -> MI
    _save_csv(np.column_stack([F_save, alpha_all]), pareto_csv, f"MI,Sparsity,{alpha_header}")
    print(f"[csv] Pareto solutions saved -> {pareto_csv}")
    print(f"Each solution contains {p} components, each with {B_best.shape[0]} alpha coefficients (flattened).")

    # === 5. Find extreme solutions in a sparsity range (same logic) ===
    def find_extreme(F_: np.ndarray, s_range=(1, 8), focus="MI"):
        mask = (F_[:, 1] >= s_range[0]) & (F_[:, 1] <= s_range[1])
        F_sub = F_[mask]
        if len(F_sub) == 0:
            print(f"\nNo solutions found in sparsity range {s_range}")
            return
        if focus == "MI":
            idx_max_mi = int(np.argmin(F_sub[:, 0]))
            idx_min_mi = int(np.argmax(F_sub[:, 0]))
            print(f"\nIn sparsity range {s_range}:")
            print(f"  Max MI = {-float(F_sub[idx_max_mi, 0]):.6f} (Sparsity={float(F_sub[idx_max_mi, 1]):.4f})")
            print(f"  Min MI = {-float(F_sub[idx_min_mi, 0]):.6f} (Sparsity={float(F_sub[idx_min_mi, 1]):.4f})")
        else:
            idx_max_sp = int(np.argmax(F_sub[:, 1]))
            idx_min_sp = int(np.argmin(F_sub[:, 1]))
            print(f"\nIn sparsity range {s_range}:")
            print(f"  Max Sparsity = {float(F_sub[idx_max_sp, 1]):.4f} (MI={-float(F_sub[idx_max_sp, 0]):.6f})")
            print(f"  Min Sparsity = {float(F_sub[idx_min_sp, 1]):.4f} (MI={-float(F_sub[idx_min_sp, 0]):.6f})")

    find_extreme(F, s_range=(1, 6), focus="MI")

    # === 6. Print metadata (keep behavior) ===
    if metadata:
        print("\n=== Metadata ===")
        for key, value in metadata.items():
            # avoid dumping huge matrices too noisily
            if key in {"E", "G", "D"}:
                arr = np.asarray(value)
                print(f"{key}: array shape={arr.shape}, dtype={arr.dtype}")
            else:
                print(f"{key}: {value}")


