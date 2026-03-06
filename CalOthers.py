import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from SolOthers import other_model as om

root_path = os.path.dirname(os.path.abspath(__file__))

mydata = om(root_path=root_path, rate=0.8, seed=888, isLUT=3)  # , num=[1, 38]
# mydata = om(root_path=root_path, rate=0.8, seed=888, isLUT=3, fluid=["helium"])

#summary = mydata.eval_all(indices=[0, 1, 2, 4, 5, 6, 7, 11, 12], target="qw",
#                          save_csv=os.path.join(root_path, "results", "calothers_predictions.csv"))
# 导出 m_Kuang_2026 热图网格数据（函数值）
"""
grid = mydata.m_Kuang_2026_heatmap_grid(
    n=200,
    margin=0.1,
    output="Bo_star",
    save_path=os.path.join(root_path, "results", "Kuang2026_heatmap_grid.csv"),
    csv_format="xyz",
)
"""
"""
# 导出 m_Kuang_2026_C7 热图网格数据（函数值）
grid_c7 = mydata.m_Kuang_2026_C7_heatmap_grid(
    n=200,
    margin=0.1,
    output="Bo_star",
    save_path=os.path.join(root_path, "results", "Kuang2026_C7_heatmap_matrix.csv"),
    csv_format="matrix",
)

"""
"""
# 导出 m_Kuang_2026 各网格单元内数据的 MAPE 误差
mape_grid = mydata.m_Kuang_2026_mape_grid(
    n=15,
    margin=0.1,
    save_path=os.path.join(root_path, "results", "Kuang2026_mape_grid.csv"),
    csv_format="matrix",
)
"""
"""
# 导出 m_Kuang_2026_C7 各网格单元内数据的 MAPE 误差
mape_grid_c7 = mydata.m_Kuang_2026_C7_mape_grid(
    n=15,
    margin=0.1,
    save_path=os.path.join(root_path, "results", "Kuang2026_C7_mape_grid.csv"),
    csv_format="matrix",
)
"""
"""
# 按流体评估各模型性能（5 个指标矩阵输出到同一 CSV）
dfs = mydata.eval_all_byfluid(
    indices=[0, 1, 2, 4, 5, 6, 7, 11, 12],
    target="qw",
    save_csv=os.path.join(root_path, "results", "byfluid_metrics_C7.csv"),
)
"""
"""
# Cr–Ca 空间分区分析（低/中/高 Bo* 三区）
seg = mydata.m_kuang_2026_seg(
    save_path=os.path.join(root_path, "results", "Kuang2026_seg.csv"),
    plot=True,
    save_pic=os.path.join(root_path, "results_pic", "Kuang2026_seg_CrCa.png"),
    n_bo_bins=50,
    n_err_bins=50,
)
"""

# Cr–Ca 空间分区分析（C7 版）
seg_c7 = mydata.m_kuang_2026_c7_seg(
    save_path=os.path.join(root_path, "results", "Kuang2026_C7_seg.csv"),
    plot=True,
    save_pic=os.path.join(root_path, "results_pic", "Kuang2026_C7_seg_CrCa.png"),
    n_bo_bins=50,
    n_err_bins=50,
)
