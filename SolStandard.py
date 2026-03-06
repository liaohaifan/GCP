import os
import pandas as pd
import numpy as np

from dataExp import ExpData

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

np.set_printoptions(threshold=np.inf, linewidth=np.inf)  # show full matrices

# root_path = "/home/kuang4cloud/vsFold/UnifiedCHF_GCP"
root_path = "D:/Ayangkuang/CursorFold/UnifiedCHF_GCP_251217"

md = ExpData(rate=0.8, seed=888, root_path=root_path, isLUT=3)
print(md.D)
z_file = root_path + '/model_MIDAInt/results_251219_test_pareto.csv'

# Default W_st matrix
# [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh, 9cpf, 10cpg,
#  11kf, 12kg, 13eta, 14G, 15g, 16d(rhof/rhog)/dP, 17dTsat/dP]
W_st_default = np.array([[+0, +1, +2, +3, +4, +5, +6, +7, +8, +9, +0, +1, +2, +3, +4, +5, +6, +7],
                         [+0, +0, -1, +0, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0],  # drho/rhof
                         [-1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0],  # Lh/d
                         [+0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0],  # mug/muf
                         [+0, +0, -2, +0, +0, +0, +0, -1, +0, +0, +0, +0, +0, +0, +2, +0, +0, +0],  # Ev=G**2/rho_f**2/h_fg
                         [+0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0],  # 1-x
                         [+0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0],  # rhog/rhof
                         [+0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0, +0, +0],  # cpg/cpf
                         [+0, +0, +0, +0, +0, +1, +0, +0, +0, +1, +0, -1, +0, +0, +0, +0, +0, +0],  # Prf
                         [+0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +1, +0, +0, +0, +0, +0],  # kg/kf
                         [+1, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, -1, +2, +0, +0, +0],  # Wed
                         [+1, +0, +0, +0, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +1, +0, +0, +0],  # Re
                         [+2, +0, +0, +0, +1, +0, +0, +0, +0, +0, +0, +0, +0, -1, +0, +1, +0, +0],  # Eo
                         [+0, +0, -1, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +0, +2, +0, +1, +0],  # Barett number=G*gamma**(1/2)/rho_f**(1/2)
                         [+0, +0, +0, +0, +0, +0, +0, -1, +0, +1, +0, +0, +0, +0, +0, +0, -1, +1]  # Sat temp number
                         ])

W_st = W_st_default[1:, :].T

# Check whether W_st columns are linearly independent
rank_W_st = np.linalg.matrix_rank(W_st)
print(f"W_st rank: {rank_W_st}, columns: {W_st.shape[1]}")
if rank_W_st == W_st.shape[1]:
    print("W_st columns are linearly independent")
else:
    print(f"W_st columns are linearly dependent; redundant columns: {W_st.shape[1] - rank_W_st}")

print(md.D @ W_st)

# Z matrix data - target vectors to be decomposed by W_st
# Try to load additional Z data from file
df_z = pd.read_csv(z_file)
df_z_sorted = df_z.sort_values(by=df_z.columns[1], ascending=False)  # sort by sparsity descending

# Determine number of components based on data columns
m = W_st.shape[0]  # number of rows in W_st (18)
data_cols = df_z_sorted.shape[1] - 2  # total data columns (excluding MI and sparsity)
n_component = data_cols // m  # number of components

if n_component < 1 or data_cols % m != 0:
    raise ValueError(f"Data columns ({data_cols}) must be a positive multiple of W_st rows ({m})")

print(f"Detected {n_component} component(s), each with {m} columns")

# Process each component and solve
all_X = []
all_Z = []

for comp in range(n_component):
    start_col = 2 + comp * m
    end_col = 2 + (comp + 1) * m
    z_component = df_z_sorted.iloc[:, start_col:end_col].values.T  # shape (m, n_rows)
    all_Z.append(z_component)
    
    # Solve least squares for this component
    X_comp = []
    for i in range(z_component.shape[1]):
        x, residuals, rank, s = np.linalg.lstsq(W_st, z_component[:, i], rcond=None)
        X_comp.append(x)
    X_comp = np.array(X_comp).T  # shape (k, n_rows)
    all_X.append(X_comp)
    print(f"Component {comp}: Z shape {z_component.shape}, X shape {X_comp.shape}")

# Concatenate all components
Z = np.vstack(all_Z)  # shape (m * n_component, n_rows)
X = np.vstack(all_X)  # shape (k * n_component, n_rows)

print(f"Combined: W_st shape: {W_st.shape}, Z shape: {Z.shape}, X shape: {X.shape}")
print(Z.T.astype(int))

# Extract MI and sparsity data
mi_values = df_z_sorted.iloc[:, 0].values
sparsity_values = df_z_sorted.iloc[:, 1].values

# Build results DataFrame with component-aware column names
results_dict = {
    'MI': mi_values,
    'sparsity': sparsity_values,
}
# Add X columns for each component
for comp in range(n_component):
    k = all_X[comp].shape[0]  # number of variables per component
    for i in range(k):
        col_name = f'X_{comp}_{i}' if n_component > 1 else f'X_{i}'
        results_dict[col_name] = all_X[comp][i, :]
# Add Z columns for each component
for comp in range(n_component):
    for i in range(m):
        col_name = f'Z_{comp}_{i}' if n_component > 1 else f'Z_{i}'
        results_dict[col_name] = all_Z[comp][i, :]

results_df = pd.DataFrame(results_dict)

# Save to CSV
pareto_filename = os.path.basename(z_file).replace('_pareto.csv', '')
results_file = root_path + f'/results/{pareto_filename}_solution.csv'
os.makedirs(os.path.dirname(results_file), exist_ok=True)
results_df.to_csv(results_file, index=False, float_format='%.4f')
print(f"Results saved to: {results_file}")

print(f"X matrix (integer form):\n{X.T.astype(int)}")
np.set_printoptions(threshold=1000, linewidth=75)  # restore default print options