"""
SolFitNN.py — 以 MAPE 为目标，梯度下降求解 7 参数表达式
  a = b10 + b11*x1 + b12*x2
  c = b20 + b21*x1 + b22*x2
  z = softplus(a) - logaddexp(b30, c)
  y = sigmoid(z)
"""
import os, copy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from SolFit import load_xy, calc_metrics, to_C_from_helmet2


class Helmet2C7(nn.Module):
    def __init__(self, b10=0., b11=0., b12=0., b20=0., b21=0., b22=0., b30=0.):
        super().__init__()
        for name, val in dict(b10=b10, b11=b11, b12=b12,
                               b20=b20, b21=b21, b22=b22, b30=b30).items():
            setattr(self, name, nn.Parameter(torch.tensor(val, dtype=torch.float64)))

    def forward(self, x):
        x1, x2 = x[:, 0], x[:, 1]
        a = self.b10 + self.b11 * x1 + self.b12 * x2
        c = self.b20 + self.b21 * x1 + self.b22 * x2
        z = torch.nn.functional.softplus(a) - torch.logaddexp(self.b30.expand_as(c), c)
        return torch.sigmoid(z)


if __name__ == "__main__":
    np.random.seed(42); torch.manual_seed(42)

    # ---- 数据 ----
    X, y = load_xy("results/results_int_260109_nc02_g030020_num18_data.csv",
                   [18, 19], 21, skiprows=1)
    y = np.exp(y)

    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)

    # ---- 模型 & 优化器 ----
    model = Helmet2C7(b10=-1., b20=1.).double()
    opt   = optim.Adam(model.parameters(), lr=1e-3)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=100, min_lr=1e-8)

    # ---- 训练 ----
    best_loss, best_sd, patience, no_improve = float("inf"), None, 500, 0
    for ep in range(1, 50001):
        loss = torch.mean(torch.abs((model(Xt) - yt) / (yt.abs() + 1e-8)))
        opt.zero_grad(); loss.backward(); opt.step()
        sched.step(loss)
        if loss.item() < best_loss:
            best_loss, best_sd, no_improve = loss.item(), copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"  [early stop] ep={ep}, MAPE={best_loss*100:.4f}%"); break
        if ep % 200 == 0 or ep == 1:
            print(f"  ep {ep:>5}  MAPE={loss.item()*100:.4f}%  lr={opt.param_groups[0]['lr']:.2e}")

    model.load_state_dict(best_sd); model.eval()

    # ---- 报告 ----
    with torch.no_grad():
        yp = model(Xt).numpy()

    P = {n: p.item() for n, p in model.named_parameters()}
    pnames, popt = list(P.keys()), np.array(list(P.values()))
    print("\n" + "=" * 60)
    print("Fit result (MAPE-optimized)")
    for n, v in P.items():
        print(f"  {n} = {v:.10g}")
    m = calc_metrics(y, yp)
    print(f"  R²={m['R2']:.6f}  RMSE={m['RMSE']:.6g}  MAPE={m['MAPE']:.4f}%  MRE={m['MRE']:.4f}%")
    rel = np.abs((y - yp) / np.maximum(np.abs(y), 1e-12))
    for pct in (0.10, 0.20, 0.30):
        print(f"  |RE|<{pct*100:.0f}%: {np.mean(rel < pct)*100:.2f}%")

    C = to_C_from_helmet2(pnames, popt, None)
    if C:
        print("\n  odds = (1 + C1*pi1**C2*pi2**C3) / (C7 + C4*pi1**C5*pi2**C6)")
        for k in ("C1","C2","C3","C4","C5","C6","C7"):
            if k in C: print(f"  {k} = {C[k]:.10g}")
    print("=" * 60)

    # ---- 曲面图 & 热图 ----
    x1l = np.linspace(X[:,0].min(), X[:,0].max(), 80)
    x2l = np.linspace(X[:,1].min(), X[:,1].max(), 80)
    X1g, X2g = np.meshgrid(x1l, x2l)
    with torch.no_grad():
        Zg = model(torch.tensor(np.column_stack([X1g.ravel(), X2g.ravel()]),
                                dtype=torch.float64)).numpy().reshape(X1g.shape)

    os.makedirs("results_pic", exist_ok=True)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X1g, X2g, Zg, cmap="viridis", alpha=0.45, edgecolor="none")
    ax.scatter(X[:,0], X[:,1], y, c="crimson", s=12, alpha=0.5, edgecolors="k", linewidths=0.3)
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
    ax.set_title("Helmet2C7 (MAPE-optimized)")
    fig.savefig("results_pic/SolFitNN_surface.png", dpi=200, bbox_inches="tight")
    plt.show(); plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(9, 7))
    im = ax2.pcolormesh(X1g, X2g, Zg, cmap="viridis", shading="auto")
    cs = ax2.contour(X1g, X2g, Zg, levels=10, colors="k", linewidths=0.6, alpha=0.7)
    ax2.clabel(cs, inline=True, fontsize=8, fmt="%.3g")
    ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
    fig2.colorbar(im, ax=ax2, label="y", shrink=0.85)
    fig2.savefig("results_pic/SolFitNN_heatmap.png", dpi=200, bbox_inches="tight")
    plt.show(); plt.close(fig2)
