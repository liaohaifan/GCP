import os

import numpy as np

from matrix_eval_utils import run_matrix_eval

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


root_path = "D:/Ayangkuang/CursorFold/UnifiedCHF"

manual_matrix = np.array(
    [
        [0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # drho/rhof
        [-1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Lh/d
        [0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # mug/muf
        [0, 0, -2, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0],  # Ev=G**2/rho_f**2/h_fg
        [0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # rhog/rhof
        [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0],  # cpg/cpf
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0],  # Prg
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, 0],  # kg/kf
        [1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 2, 0, 0, 0],  # Wed
        [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # Re
        [2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0],  # Eo
        [0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0],  # Barett number
        [0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, -1, 1],  # Sat temp number
    ]
)

run_matrix_eval(
    root_path,
    manual_matrix,
    log_y=False,
    use_nmi=False,
    k=5,
    max_abs_v=30,
    round_v=True,
    dtype=np.float32,
    kdtree_eps=0.1,
    print_manual_check=False,
    include_l1_raw=True,
)
