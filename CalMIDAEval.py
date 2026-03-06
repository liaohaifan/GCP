# analysis_view.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from dataExp import ExpData
from SolMIDA_config import smith_normal_form_nullspace
from SolMIDA_flow import plot_component_scatter
from SolMIDA_flow import load_solmid_data

from figsave import FigSaver

# Optional: remove if unused

# === Set paths and load data ===
root = "/home/kuang4cloud/vsFold/UnifiedCHF_GCP"
data_path = root + "/model_MIDAOnce/results_once_251219_2.npz"

# Create a unified figure saver (outputs to <root>/results_pic/)
saver = FigSaver(root=root, subdir="results_pic", ext="png", dpi=200)

# Load with the new helper
data = load_solmid_data(data_path, load_history=True)

# Extract data
pareto_data = data['pareto']
history_data = data['history']
metadata = data['metadata']

F, X = pareto_data['F'], pareto_data['X']

# === Initialize experiment data and projection directions ===
md = ExpData(rate=0.8, seed=42, root_path=root, device="cpu", isLUT=3)
W = smith_normal_form_nullspace(md.D)  # integer constraint
# W = null_space(md.D)  # non-integer (if needed)

# === 1. Plot history -> save as history.png ===
if history_data:
    plt.figure(figsize=(12, 8))

    # Subplot 1: Best MI
    plt.subplot(2, 1, 1)
    mi_values = [mi for mi, _ in history_data['best_mi']]
    plt.plot(history_data['gen'], mi_values, 'b-', linewidth=2, label="Best MI")
    plt.xlabel("Generation"); plt.ylabel("Mutual Information")
    plt.legend(); plt.grid(); plt.title("Best MI History")

    # Subplot 2: Best Sparsity
    plt.subplot(2, 1, 2)
    sparsity_values = [sp for _, sp in history_data['best_sparsity']]
    plt.plot(history_data['gen'], sparsity_values, 'r-', linewidth=2, label="Best Sparsity")
    plt.xlabel("Generation"); plt.ylabel("Sparsity")
    plt.legend(); plt.grid(); plt.title("Best Sparsity History")

    # Overwrite save (no accumulation)
    saver.save("history")

# === 2. Pareto front plot -> save as pareto.png ===
plt.figure(figsize=(10, 8))
# Plot actual MI (-F[:,0]) rather than F[:,0]
plt.scatter(F[:, 1], -F[:, 0], s=30, alpha=0.7)
plt.xlabel("Sparsity"); plt.ylabel("Mutual Information")
plt.grid(True, alpha=0.3); plt.title("Pareto Front (MI vs Sparsity)")
saver.save("pareto")

# === 3. Best MI component visualization -> save as component_<idx>.png ===
component_idx = 1  # selected component index (0, 1, 2, ...)
# F[:, 0] is -MI, so argmin corresponds to max MI
best_idx = np.argmin(F[:, 0])
best_X = X[best_idx]
print("\n[Visualisation] Plotting best MI solution:")
print(f"  MI: {-F[best_idx, 0]:.6f}")
print(f"  Sparsity: {F[best_idx, 1]:.6f}")

n_indep = W.shape[1]              # null-space dimension
n_components = len(best_X) // n_indep  # number of components
V_reshaped = best_X.reshape(n_indep, n_components)

# This function typically draws/updates the current figure
plot_component_scatter(md.x_data, md.y_data, W @ V_reshaped, component_idx=component_idx)
saver.save(f"component_{component_idx}")

# === 4. Save CSV files (fixed headers) ===
def save_csv(data, path, header):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=header, comments="")

# Save history
if history_data:
    hist_csv = data_path.replace(".npz", "_history.csv")
    hist_data = np.column_stack([history_data['gen'], mi_values, sparsity_values])
    save_csv(hist_data, hist_csv, "Generation,Best_MI,Best_Sparsity")
    print(f"[csv] History saved -> {hist_csv}")

# Save Pareto solutions + alpha (handle multiple components)
alpha_all = []
for i in range(X.shape[0]):
    X_i = X[i].reshape(n_indep, n_components)
    alpha_i = []
    for j in range(n_components):
        alpha_j = W @ X_i[:, j]
        alpha_i.extend(alpha_j)
    alpha_all.append(alpha_i)

alpha_all = np.array(alpha_all)
pareto_csv = data_path.replace(".npz", "_pareto.csv")
alpha_header = ",".join([f"alpha_{i}" for i in range(alpha_all.shape[1])])
# Convert -MI to MI before saving
F_save = F.copy()
F_save[:, 0] = -F_save[:, 0]
save_csv(np.column_stack([F_save, alpha_all]), pareto_csv, f"MI,Sparsity,{alpha_header}")
print(f"[csv] Pareto solutions saved -> {pareto_csv}")
print(
    f"Each solution contains {n_components} components, "
    f"each with {W.shape[0]} alpha coefficients"
)

# === 5. Find extreme solutions in a sparsity range (fixed logic) ===
def find_extreme(F, X, W, s_range=(1, 8), focus="MI"):
    mask = (F[:, 1] >= s_range[0]) & (F[:, 1] <= s_range[1])
    F_sub, X_sub = F[mask], X[mask]
    if len(F_sub) == 0:
        print(f"\nNo solutions found in sparsity range {s_range}")
        return

    if focus == "MI":
        # F[:, 0] is -MI, so argmin gives max MI, argmax gives min MI
        idx_max_mi = np.argmin(F_sub[:, 0])
        idx_min_mi = np.argmax(F_sub[:, 0])

        print(f"\nIn sparsity range {s_range}:")
        print(f"  Max MI = {-F_sub[idx_max_mi, 0]:.6f} (Sparsity={F_sub[idx_max_mi, 1]:.4f})")
        print(f"  Min MI = {-F_sub[idx_min_mi, 0]:.6f} (Sparsity={F_sub[idx_min_mi, 1]:.4f})")
    else:
        idx_max_sp = np.argmax(F_sub[:, 1])
        idx_min_sp = np.argmin(F_sub[:, 1])
        print(f"\nIn sparsity range {s_range}:")
        print(f"  Max Sparsity = {F_sub[idx_max_sp, 1]:.4f} (MI={-F_sub[idx_max_sp, 0]:.6f})")
        print(f"  Min Sparsity = {F_sub[idx_min_sp, 1]:.4f} (MI={-F_sub[idx_min_sp, 0]:.6f})")

find_extreme(F, X, W, s_range=(1, 6), focus="MI")

# === 6. Print metadata (unchanged) ===
if metadata:
    print("\n=== Metadata ===")
    for key, value in metadata.items():
        print(f"{key}: {value}")