import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataExp import ExpData


class other_model:
    # =========================================================================
    # 18 个物性列的名称（与 dataExp 18prop / matrixeval_f 对应）
    # [0d, 1L, 2rhof, 3rhog, 4drho, 5muf, 6mug, 7hfg, 8dh,
    #  9cpf, 10cpg, 11kf, 12kg, 13eta, 14G, 15g, 16dRhodP, 17dTsatdP]
    # =========================================================================
    PROP_NAMES = [
        "d", "L", "rhof", "rhog", "drho", "muf", "mug", "hfg", "dh",
        "cpf", "cpg", "kf", "kg", "eta", "G", "g", "dRhodP", "dTsatdP"
    ]

    # Origin 数据列名 [0d, 1Lh, 2xin, 3P/Pc, 4P, 5G, 6qw, 7Bo]
    ORIGIN_NAMES = ["d", "Lh", "xin", "P_Pc", "P", "G", "qw", "Bo"]

    def __init__(self, root_path, *, rate=0.8, seed=42, isLUT=3, device="cpu", num=None, fluid=None):
        # 加载数据（参考 matrixeval_f 的方式，内部创建 ExpData）
        md = ExpData(
            rate=rate, seed=seed, root_path=root_path,
            device=device, isLUT=isLUT, num=num, fluid=fluid
        )
        data = np.asarray(md.x_data)
        origin_data = np.asarray(md.data_origin)

        # 构建命名索引映射（避免魔法数字）
        _p = {name: i for i, name in enumerate(self.PROP_NAMES)}
        _o = {name: i for i, name in enumerate(self.ORIGIN_NAMES)}

        # 物性数据（通过命名索引访问）
        self.d = data[:, [_p["d"]]]
        self.L = data[:, [_p["L"]]]
        self.rhof = data[:, [_p["rhof"]]]
        self.rhog = data[:, [_p["rhog"]]]
        self.drho = data[:, [_p["drho"]]]
        self.muf = data[:, [_p["muf"]]]
        self.mug = data[:, [_p["mug"]]]
        self.hfg = data[:, [_p["hfg"]]]
        self.dh = data[:, [_p["dh"]]]
        self.cpf = data[:, [_p["cpf"]]]
        self.cpg = data[:, [_p["cpg"]]]
        self.kf = data[:, [_p["kf"]]]
        self.kg = data[:, [_p["kg"]]]
        self.sig = data[:, [_p["eta"]]]   # 表面张力 σ（matrixeval_f 中命名为 eta）
        self.G = data[:, [_p["G"]]]
        self.g = data[:, [_p["g"]]]

        # 计算导出量
        self.alphaf = self.kf / self.rhof / self.cpf  # 热扩散系数

        # Origin 数据（通过命名索引访问）
        self.Pr = origin_data[:, [_o["P_Pc"]]]   # P / Pc
        self.P = origin_data[:, [_o["P"]]]
        self.xin = origin_data[:, [_o["xin"]]]
        self.Bo = origin_data[:, [_o["Bo"]]]
        self.qw = origin_data[:, [_o["qw"]]]

        # 导出量
        self.Bo_star = self.Bo * 4 * self.L / self.d / (1 - self.xin)
        self.xout = self.xin + 4 * self.L / self.d * self.Bo

        # 流体名称
        self.fluid_names = md.fluid_names

        # 打印数据范围
        self._print_data_range(data, origin_data)

    def _print_data_range(self, data, origin_data):
        """打印加载数据中各参数的范围，便于检查数据一致性。"""
        n = data.shape[0]
        print(f"\n[other_model] 数据加载完成，样本数: {n}")

        # 物性参数
        print(f"  {'物性参数':-<50s}")
        for i, name in enumerate(self.PROP_NAMES):
            if i >= data.shape[1]:
                break
            col = data[:, i]
            print(f"  [{i:2d}] {name:<10s}: {col.min():.4g}  ~  {col.max():.4g}")

        # Origin 参数
        print(f"  {'Origin 参数':-<50s}")
        for i, name in enumerate(self.ORIGIN_NAMES):
            if i >= origin_data.shape[1]:
                break
            col = origin_data[:, i]
            print(f"  [{i}] {name:<8s}: {col.min():.4g}  ~  {col.max():.4g}")

        # 导出量
        print(f"  {'导出量':-<50s}")
        for name, arr in [("Bo_star", self.Bo_star),
                          ("xout", self.xout),
                          ("alphaf", self.alphaf)]:
            v = np.asarray(arr).flatten()
            print(f"      {name:<10s}: {v.min():.4g}  ~  {v.max():.4g}")
        print()

    def Trans2BoStar(self, Bo):
        Bo_star = Bo * 4 * self.L / self.d / (1 - self.xin)
        return Bo_star

    def Trans2Qw(self, Bo):
        Qw = Bo * self.hfg * self.G
        return Qw

    def m_Katto_1984(self):
        # 预定义常量
        C = np.where(self.L / self.d < 50, 0.25,
                     np.where((self.L / self.d >= 50) & (self.L / self.d <= 150),
                              0.25 + 0.0009 * (self.L / self.d - 50), 0.34))

        rho_g_rho_f = self.rhog / self.rhof
        We_L = self.G ** 2 * self.L / (self.rhof * self.sig)

        # q_co
        Boco2 = C * We_L ** (-0.043) * (self.d / self.L)
        Boco3 = 0.1 * rho_g_rho_f ** 0.133 * We_L ** (-1 / 3) / (1 + 0.0031 * (self.L / self.d)) * self.G * self.hfg
        Boco4 = (0.098 * rho_g_rho_f ** 0.133 * We_L ** (-0.433) * (self.L / self.d) ** 0.27
                 / (1 + 0.0031 * (self.L / self.d)))
        Boco5 = 0.0384 * rho_g_rho_f ** 0.6 * We_L ** (-0.173) / (1 + 0.28 * We_L ** (-0.233) *
                                                                  (self.L / self.d))
        Boco13 = (0.234 * rho_g_rho_f ** 0.513 * We_L ** (-0.433) * (self.L / self.d) ** 0.27 /
                  (1 + 0.0031 * (self.L / self.d)))

        # K6, K7
        K6 = 1.043 / (4 * C) * We_L ** 0.043
        K7 = (5 / 6) * (0.0124 + self.d / self.L) * rho_g_rho_f ** (-0.133) * We_L ** (1 / 3)
        K9 = 1.12 * (1.52 * We_L ** (-0.233) + self.d / self.L) * rho_g_rho_f ** (-0.6) * We_L ** 0.173

        # K选择
        K = np.where(rho_g_rho_f < 0.15,
                     np.maximum(K6, K7),
                     np.where(K6 > K7, K6, np.minimum(K7, K9)))

        # qCHF_x=0
        Bo_x0 = np.where(rho_g_rho_f < 0.15,
                         np.where(Boco2 < Boco3, Boco2, np.minimum(Boco3, Boco4)),
                         np.where(Boco2 < Boco13, Boco2, np.maximum(Boco5, Boco13)))

        # 最终 qCHF
        BoCHF = Bo_x0 * (1 - K * self.xin)
        return BoCHF

    def m_shah_1987(self, g=9.81, max_iter=500, tol_bo=1e-6):
        """
        Shah (1987) vertical upflow CHF correlation (Appendix A1–A17 as in your images).

        Assumptions / mapping:
        - self.d is D_HP
        - self.L is the heated length from inlet to CHF location (L_CHF)
        - self.alphaf is liquid thermal diffusivity (k / (rho*cp)), so (G*d)/(rho*alpha)=G*d*cp/k
        - Bo is the boiling number at CHF: Bo = q'' / (G * h_fg)
        """

        # ---- correlating parameter Y (A2) ----
        Y = ((self.G * self.d / (self.rhof * self.alphaf)) *
            (self.G**2 / (self.rhof**2 * g * self.d))**0.4 *
            (self.muf / self.mug)**0.6)

        Bo_pre = np.zeros_like(self.d, dtype=float)

        def bo0_from_Y_Pr(Yi, Pri):
            # Bo0 is the highest of (A9)-(A11)
            return max(
                15.0 * Yi**(-0.612),
                0.082 * Yi**(-0.3) * (1.0 + 1.45 * Pri**4.03),
                0.00024 * Yi**(-0.105) * (1.0 + 1.15 * Pri**3.39),
            )

        def n_ucc(Yi, d, Le, fluid, x_ie):
            # (A3)-(A5)
            if Yi <= 1e4:
                return 0.0
            if fluid == "helium":
                return (d / Le)**0.33
            if Yi <= 1e6:
                return (d / Le)**0.54
            return 0.12 / (1.0 - x_ie)**0.5

        def ucc_solve(Yi, d, L, Pri, fluid, x_in):
            """
            Returns (Bo_ucc, Le_ucc, x_ie) using (A1)-(A6).
            For x_in > 0, Le = L_B and is implicit via (A6), solved by fixed-point iteration.
            """
            if x_in <= 0.0:
                Le = float(L)
                x_ie = float(x_in)
                n = n_ucc(Yi, d, Le, fluid, x_ie)
                Bo = 0.124 * (d / Le)**0.89 * (1e4 / Yi)**n * (1.0 - x_ie)
                return Bo, Le, x_ie

            # x_in > 0: x_ie = 0, Le = L_B = L + x_in*d/(4*Bo) (A6) -> implicit
            x_ie = 0.0

            # initial guess: use Le≈L once
            Le0 = float(L)
            n0 = n_ucc(Yi, d, Le0, fluid, x_ie)
            Bo = 0.124 * (d / Le0)**0.89 * (1e4 / Yi)**n0 * (1.0 - x_ie)
            Bo = max(Bo, 1e-10)

            for _ in range(max_iter):
                Bo_old = Bo
                Le = float(L) + float(x_in) * float(d) / (4.0 * (Bo_old + 1e-30))  # (A6)
                n = n_ucc(Yi, d, Le, fluid, x_ie)
                Bo = 0.124 * (d / Le)**0.89 * (1e4 / Yi)**n * (1.0 - x_ie)
                if abs(Bo - Bo_old) < tol_bo:
                    break

            return Bo, Le, x_ie

        def lcc_solve(Yi, d, L, Pri, x_in):
            """
            Returns Bo_lcc using (A7)-(A17), solving implicit coupling via x_c and (optionally) L_E for x_in>0.
            """
            Bo0 = bo0_from_Y_Pr(Yi, Pri)

            # Pr threshold exponent switch (A12, A14)
            c = 0.0 if Pri <= 0.6 else 1.0
            b = 0.0 if Pri <= 0.6 else 1.0

            # initial guess
            Bo = max(Bo0, 1e-10)

            for _ in range(max_iter):
                Bo_old = Bo

                # effective length L_E: for x_in>0, L_E = L_B = L + x_in*d/(4*Bo) (A6)
                if x_in <= 0.0:
                    Le = float(L)
                else:
                    Le = float(L) + float(x_in) * float(d) / (4.0 * (Bo_old + 1e-30))

                # entrance factor F_E (A8), with floor at 1
                F_e = max(1.0, 1.54 - 0.032 * (Le / d))

                # local quality at CHF location (uniform heating): x_c = x_in + 4*(L/d)*Bo
                x_c = float(x_in) + 4.0 * (float(L) / float(d)) * Bo_old

                # F_x (A12)-(A17)
                if x_c <= 0.0:
                    Ycap = min(float(Yi), 1.4e7)
                    F1 = 1.0 + 0.0052 * ((-x_c)**0.88) * (Ycap**0.41)  # (A15)
                    F2 = (F1**(-0.42)) if F1 <= 4.0 else 0.55         # (A16)-(A17)

                    bracket = 1.0 - (1.0 - F2) * (float(Pri) - 0.6) / 0.35  # (A14)
                    # avoid negative due to numerical/edge cases
                    bracket = max(bracket, 1e-12)
                    F_x = F1 * (bracket**b)
                else:
                    F3 = (1.25e5 / float(Yi))**(0.833 * x_c)          # (A13)
                    bracket = 1.0 + (F3**(-0.29) - 1.0) * (float(Pri) - 0.6) / 0.35  # (A12)
                    bracket = max(bracket, 1e-12)
                    F_x = F3 * (bracket**c)

                Bo = F_e * F_x * Bo0  # (A7)

                if abs(Bo - Bo_old) < tol_bo:
                    break

            return Bo

        for i in range(len(self.d)):
            d_i = float(self.d[i])
            L_i = float(self.L[i])
            Pr_i = float(self.Pr[i])
            fluid_i = str(self.fluid_names[i]).lower()
            xin_i = float(self.xin[i])
            Y_i = float(Y[i])

            # helium: always UCC
            Bo_ucc, Le_ucc, _ = ucc_solve(Y_i, d_i, L_i, Pr_i, fluid_i, xin_i)
            if fluid_i == "helium":
                Bo_pre[i] = Bo_ucc
                continue

            # for all other fluids:
            # Y <= 1e6: use UCC
            if Y_i <= 1e6:
                Bo_pre[i] = Bo_ucc
                continue

            # Y > 1e6: choose lower Bo between UCC and LCC, except use UCC if L_E > 160/Pr^1.14
            # Note: in the appendix text L_E is used; it is consistent to interpret the criterion as (L_E/D_HP) > 160/Pr^1.14.
            if (Le_ucc / d_i) > (160.0 / (Pr_i**1.14)):
                Bo_pre[i] = Bo_ucc
            else:
                Bo_lcc = lcc_solve(Y_i, d_i, L_i, Pr_i, xin_i)
                Bo_pre[i] = min(Bo_ucc, Bo_lcc)

        return Bo_pre

    def m_HandM_2000(self):
        We = self.d * self.G ** 2 / (self.sig * self.rhof)
        DR = self.rhof / self.rhog
        LR = self.L / self.d

        c1, c2, c3, c4, c5 = 0.0722, -0.312, -0.644, 0.9, 0.724
        Bopre = c1 * We ** c2 * DR ** c3 * (1 - c4 * DR ** c5 * self.xin) / \
                (1 + 4 * c1 * c4 * We ** c2 * DR ** (c3 + c5) * LR)
        return Bopre

    def m_sarama_2006(self):
        Re = self.d * self.G / self.muf
        Pr = self.muf / (self.rhof * self.alphaf)
        LR = self.d / self.L

        Bo_pre = 0.118 * Re ** (-0.23) * Pr ** 0.2 * LR ** 0.45 * (-self.xin)
        return Bo_pre

    def m_Callizo_2010(self):
        We = self.d * self.G ** 2 / (self.sig * self.rhof)
        rhof_rhog = self.rhof / self.rhog
        Bopre = 0.3216 * rhof_rhog ** (-0.084) * We ** (-0.034) * (self.L / self.d) ** (-0.942)
        return Bopre

    def m_Mikie_2013(self):
        We = self.d * self.G ** 2 / (self.sig * self.rhof)
        rhof_rhog = self.rhof / self.rhog
        Bopre = 0.62 * rhof_rhog ** 0.02 * We ** (-0.05) * (self.L / self.d) ** (-1.17)
        return Bopre

    def m_anwar_2015(self):
        Bopre = 0.27 * (self.d / self.L)
        return Bopre

    def m_Ganesan_2021(self):
        We = self.d * self.G ** 2 / (self.sig * self.rhof)
        rhof_rhog = self.rhof / self.rhog

        # 第一组系数
        C11, C12, C13, C14, C15 = 0.17, -0.21, -0.32, 1.07, 0.59
        Bo_star1 = C11 * rhof_rhog ** C13 * We ** C12 * (1 - self.xin) ** C14 * (self.L / self.d) ** C15
        xc1 = self.xin + Bo_star1 * (1 - self.xin)
        alpha1 = 1 / (1 + (1 - xc1) / xc1 * rhof_rhog ** (2 / 3))

        # 第二组系数
        C21, C22, C23, C24, C25 = 0.9, -0.22, -0.19, 1.68, 0.21
        Bo_star2 = C21 * rhof_rhog ** C23 * We ** C22 * (1 - self.xin) ** C24 * (self.L / self.d) ** C25
        xc2 = self.xin + Bo_star2 * (1 - self.xin)
        alpha2 = 1 / (1 + (1 - xc2) / xc2 * rhof_rhog ** (2 / 3))

        result = np.zeros_like(self.Bo)

        # 使用掩码来选择不同条件的结果
        mask1 = alpha1 < 0.6
        mask2 = alpha2 >= 0.6

        result[mask1] = Bo_star1[mask1] * (1 - self.xin[mask1]) / (4 * self.L[mask1] / self.d[mask1])
        result[mask2] = Bo_star2[mask2] * (1 - self.xin[mask2]) / (4 * self.L[mask2] / self.d[mask2])

        return result

    def m_Kuang_2025(self, extra=None):
        L_d = self.L / self.d
        xin = self.xin
        drho_rhof = self.drho / self.rhof
        Ev = self.sig / (self.rhof * self.hfg * self.d)
        Peg = self.G * self.d * self.cpg / self.kg

        pi = ((Ev * Peg ** 2) / ((1 - xin) ** 6 * L_d ** 4 * drho_rhof ** 2)) ** 0.1

        a = 1.3792
        b = 1.4629
        c = 3.2679
        d = -1.0430
        e = 1.4551
        f = 0.0324
        g = 1.2209
        # Bo_star = (1 + C1 * pi_CHF ** C2) / (C3 + C4 * pi_CHF ** C5)
        alpha = (1 + a * pi ** b * (1 - xin) ** c) / (d + e * pi ** f * (1 - xin) ** g)
        Bo_star = 1 / (1 + alpha ** 2)

        Bo = Bo_star * (1 - self.xin) / (4 * self.L / self.d)
        if extra is None:
            return Bo
        else:
            return Bo, pi, xin

    def m_Kuang_2025_HMT_2dim(self):
        L_d = self.L / self.d
        xin = self.xin
        drho_rhof = self.drho / self.rhof
        mug_muf = self.mug / self.muf
        Ev = self.sig / (self.rhof * self.hfg * self.d)
        Wed = self.d * self.G ** 2 / (self.sig * self.rhof)
        Su = self.muf**2 / (self.sig * self.d * self.rhof)

        a=-0.9220
        b=0.0898
        c=4.0031
        d=-4.8005
        e=2.4121
        f=0.0028
        pi = (drho_rhof**(0.3) * L_d**(0.27) * mug_muf**(0.29)
              * Ev**(-0.23) * (1-xin)**(0.54) * Wed**(-0.21) * Su**(0.14))
        T1, T2 = pi**a*(1-xin)**b, pi**c*(1-xin)**d
        alpha = e**2 * T1 / (1 + f**2 * T2)
        Bo_star = 1 / (1 + alpha ** 2)
        return Bo_star * (1 - self.xin) / (4 * self.L / self.d)

    def m_Kuang_2025_HMT_1dim(self):
        L_d = self.L / self.d
        xin = self.xin
        drho_rhof = self.drho / self.rhof
        mug_muf = self.mug / self.muf
        Ev = self.sig / (self.rhof * self.hfg * self.d)
        Wed = self.d * self.G ** 2 / (self.sig * self.rhof)
        Su = self.muf ** 2 / (self.sig * self.d * self.rhof)

        a = -0.9138
        c = 2.4210

        pi = (drho_rhof ** 0.3 * L_d ** 0.27 * mug_muf ** 0.29 *
              Ev ** -0.23 * (1 - xin) ** 0.54 * Wed ** -0.21 * Su ** 0.14)

        alpha = c ** 2 * pi ** a
        Bo_star = 1 / (1 + alpha ** 2)
        return Bo_star * (1 - self.xin) / (4 * self.L / self.d)

    def m_shah_2024(self):
        Y = ((self.G * self.d / (self.rhof * self.alphaf)) *
             (self.G ** 2 / (self.rhof ** 2 * 9.81 * self.d)) ** 0.4 *
             (self.muf / self.mug) ** 0.6)

        # 饱和池沸腾CHF
        q_pool = 0.151 * self.rhog ** 0.5 * self.hfg * (self.sig * self.g * self.drho) ** 0.25 * (
                1 + 0.065 * (self.rhof / self.rhog) ** 0.8 * (-self.xin)
        )
        Bo_pool = q_pool / self.hfg / self.G

        mask = (self.L / self.d <= 1) & (Y < 1e6)

        Bo_chf = self.m_shah_1987()
        Bo_chf[mask] = np.maximum(Bo_pool[mask], Bo_chf[mask])

        return Bo_chf
    
    def m_Kuang_2026_C7(self):
        xin = self.xin
        drho_rhof = self.drho / self.rhof
        Ref = self.d * self.G / self.muf
        Reg = self.d * self.G / self.mug
        Ev_new = (self.rhof * self.hfg * self.L) / self.sig
        Wed = self.d * self.G ** 2 / (self.sig * self.rhof)
        
        Cr = (1-xin)**2*drho_rhof/Ref*Ev_new
        Ca = Wed/Reg
        
        C1 = 4.89e-4
        C2 = 0.31
        C3 = -0.68
        C4 = 1636.74
        C5 = -0.60
        C6 = -0.33
        C7 = 0.95
        
        phi = (1 + C1*Cr**C2*Ca**C3)/(C7 + C4*Cr**C5*Ca**C6)
        Bo_star = phi / (1 + phi)
        return Bo_star * (1 - self.xin) / (4 * self.L / self.d)

    def m_Kuang_2026(self):
        xin = self.xin
        drho_rhof = self.drho / self.rhof
        Ref = self.d * self.G / self.muf
        Reg = self.d * self.G / self.mug
        Ev_new = (self.rhof * self.hfg * self.L) / self.sig
        Wed = self.d * self.G ** 2 / (self.sig * self.rhof)

        Cr = (1-xin)**2*drho_rhof/Ref*Ev_new
        Ca = Wed/Reg
        
        C1 = 0.0038
        C2 = 0.17
        C3 = -0.87
        C4 = 284.19
        C5 = -0.51
        C6 = -0.61

        phi = (1 + C1*Cr**C2*Ca**C3)/(1 + C4*Cr**C5*Ca**C6)

        Bo_star = phi / (1 + phi)
        return Bo_star * (1 - self.xin) / (4 * self.L / self.d)

    @staticmethod
    def _k2026_phi(Cr, Ca):
        """在给定 Cr、Ca 网格上计算 phi（纯函数，无需 self）。"""
        C1, C2, C3, C4, C5, C6 = 0.0038, 0.17, -0.87, 284.19, -0.51, -0.61
        return (1 + C1 * Cr**C2 * Ca**C3) / (1 + C4 * Cr**C5 * Ca**C6)

    @staticmethod
    def _k2026_c7_phi(Cr, Ca):
        """在给定 Cr、Ca 网格上计算 C7 版 phi（纯函数，无需 self）。"""
        C1, C2, C3, C4, C5, C6, C7 = 4.89e-4, 0.31, -0.68, 1636.74, -0.60, -0.33, 0.95
        return (1 + C1 * Cr**C2 * Ca**C3) / (C7 + C4 * Cr**C5 * Ca**C6)

    def _k2026_grid_axes(self, n: int, margin: float):
        """
        计算数据库中各点的 Cr、Ca，以及在对数空间内向两侧拓宽后的均匀网格向量。

        返回
        ----
        logCr_vec   : shape (n,)，log10(Cr) 均匀一维向量
        logCa_vec   : shape (n,)，log10(Ca) 均匀一维向量
        Cr_valid    : 过滤后的 Cr 数据点（正值）
        Ca_valid    : 过滤后的 Ca 数据点（正值）
        valid_mask  : 原始数据的布尔掩码（与 self.xin 等等长）
        """
        xin       = np.asarray(self.xin).flatten()
        drho_rhof = np.asarray(self.drho / self.rhof).flatten()
        Ref       = np.asarray(self.d * self.G / self.muf).flatten()
        Reg       = np.asarray(self.d * self.G / self.mug).flatten()
        Ev_new    = np.asarray((self.rhof * self.hfg * self.L) / self.sig).flatten()
        Wed       = np.asarray(self.d * self.G ** 2 / (self.sig * self.rhof)).flatten()

        Cr_data = (1 - xin)**2 * drho_rhof / Ref * Ev_new
        Ca_data = Wed / Reg

        valid = (Cr_data > 0) & (Ca_data > 0)
        Cr_valid = Cr_data[valid]
        Ca_valid = Ca_data[valid]

        logCr_min = np.log10(Cr_valid.min())
        logCr_max = np.log10(Cr_valid.max())
        logCa_min = np.log10(Ca_valid.min())
        logCa_max = np.log10(Ca_valid.max())

        span_Cr = logCr_max - logCr_min
        span_Ca = logCa_max - logCa_min

        logCr_vec = np.linspace(logCr_min - margin * span_Cr,
                                logCr_max + margin * span_Cr, n)
        logCa_vec = np.linspace(logCa_min - margin * span_Ca,
                                logCa_max + margin * span_Ca, n)

        return logCr_vec, logCa_vec, Cr_valid, Ca_valid, valid

    @staticmethod
    def _save_matrix_csv(save_path, logCr_vec, logCa_vec, Z, col_label, csv_format):
        """将 n×n 矩阵 Z 以 matrix 或 xyz 格式写入 CSV 文件。"""
        import csv
        if csv_format == "matrix":
            with open(save_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["log10Cr\\log10Ca"] + [f"{v:.6g}" for v in logCa_vec])
                for i, logCr_val in enumerate(logCr_vec):
                    row = [f"{logCr_val:.6g}"]
                    for v in Z[i, :]:
                        row.append("" if np.isnan(v) else f"{v:.6g}")
                    writer.writerow(row)
        else:  # xyz
            with open(save_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["log10Cr", "log10Ca", col_label])
                for i, logCr_val in enumerate(logCr_vec):
                    for j, logCa_val in enumerate(logCa_vec):
                        v = Z[i, j]
                        writer.writerow([f"{logCr_val:.6g}", f"{logCa_val:.6g}",
                                         "" if np.isnan(v) else f"{v:.6g}"])

    def _heatmap_grid_impl(
        self,
        phi_func,
        log_prefix: str,
        n: int,
        margin: float,
        output: str,
        save_path,
        csv_format: str,
    ):
        """
        通用热图网格实现：在 log(Cr)–log(Ca) 均匀 n×n 网格上用 phi_func 计算输出值。

        参数
        ----
        phi_func   : 可调用，签名 phi_func(Cr, Ca) → ndarray，计算 phi 的纯函数。
        log_prefix : 日志前缀（方法名），用于打印信息。
        n          : 每个方向网格点数。
        margin     : 对数空间两端各扩展的比例。
        output     : 'Bo_star' 或 'phi'。
        save_path  : .npz 或 .csv 保存路径；None 不保存。
        csv_format : 'matrix' 或 'xyz'。

        返回
        ----
        dict，包含 logCr_vec, logCa_vec, Cr_grid, Ca_grid, Z, Cr_data_range, Ca_data_range。
        """
        if output not in ("Bo_star", "phi"):
            raise ValueError(f"output={output!r} 无效，可选 'Bo_star' 或 'phi'")
        if csv_format not in ("matrix", "xyz"):
            raise ValueError(f"csv_format={csv_format!r} 无效，可选 'matrix' 或 'xyz'")

        logCr_vec, logCa_vec, Cr_valid, Ca_valid, _ = self._k2026_grid_axes(n, margin)

        logCr_grid, logCa_grid = np.meshgrid(logCr_vec, logCa_vec, indexing="ij")
        Cr_grid = 10.0 ** logCr_grid
        Ca_grid = 10.0 ** logCa_grid

        phi_grid = phi_func(Cr_grid, Ca_grid)
        Z = phi_grid if output == "phi" else phi_grid / (1.0 + phi_grid)

        print(f"\n[{log_prefix}] n={n}, margin={margin}, output='{output}'")
        print(f"  Cr 数据范围: [{Cr_valid.min():.4g}, {Cr_valid.max():.4g}]")
        print(f"  Ca 数据范围: [{Ca_valid.min():.4g}, {Ca_valid.max():.4g}]")
        print(f"  网格 log10(Cr): [{logCr_vec[0]:.3f}, {logCr_vec[-1]:.3f}]  "
              f"log10(Ca): [{logCa_vec[0]:.3f}, {logCa_vec[-1]:.3f}]")
        print(f"  Z ({output}) 范围: [{np.nanmin(Z):.4g}, {np.nanmax(Z):.4g}]")

        result = {
            "logCr_vec":     logCr_vec,
            "logCa_vec":     logCa_vec,
            "Cr_grid":       Cr_grid,
            "Ca_grid":       Ca_grid,
            "Z":             Z,
            "Cr_data_range": (Cr_valid.min(), Cr_valid.max()),
            "Ca_data_range": (Ca_valid.min(), Ca_valid.max()),
        }

        if save_path is not None:
            if save_path.endswith(".npz"):
                np.savez(save_path, logCr_vec=logCr_vec, logCa_vec=logCa_vec,
                         Cr_grid=Cr_grid, Ca_grid=Ca_grid, Z=Z)
                print(f"  已保存 .npz: {save_path}")
            elif save_path.endswith(".csv"):
                self._save_matrix_csv(save_path, logCr_vec, logCa_vec, Z, output, csv_format)
                print(f"  已保存 .csv ({csv_format}): {save_path}")
            else:
                raise ValueError("save_path 仅支持 .npz 或 .csv 后缀")

        return result

    def m_Kuang_2026_heatmap_grid(
        self,
        n: int = 100,
        margin: float = 0.1,
        output: str = "Bo_star",
        save_path: str = None,
        csv_format: str = "matrix",
    ):
        """
        在 log(Cr)–log(Ca) 均匀网格上导出 m_Kuang_2026 的函数值，用于绘制热图。

        参数
        ----
        n          : 网格每个方向的点数（生成 n×n 的矩阵），默认 100。
        margin     : 向网格两侧各扩展的比例（相对于对数空间总跨度），默认 0.1。
        output     : 输出量，可选 'Bo_star'（默认）或 'phi'。
        save_path  : 若提供文件路径（.npz 或 .csv），则同时保存结果文件；None 表示不保存。
        csv_format : CSV 保存格式，仅对 .csv 有效：
                     'matrix'（默认）— n×n 矩阵，首行为 log10(Ca)，首列为 log10(Cr)；
                     'xyz'          — 三列展开格式：log10Cr, log10Ca, <output>。

        返回
        ----
        dict，包含 logCr_vec, logCa_vec, Cr_grid, Ca_grid, Z, Cr_data_range, Ca_data_range。
        """
        return self._heatmap_grid_impl(
            self._k2026_phi, "m_Kuang_2026_heatmap_grid",
            n, margin, output, save_path, csv_format,
        )

    def m_Kuang_2026_C7_heatmap_grid(
        self,
        n: int = 100,
        margin: float = 0.1,
        output: str = "Bo_star",
        save_path: str = None,
        csv_format: str = "matrix",
    ):
        """
        在 log(Cr)–log(Ca) 均匀网格上导出 m_Kuang_2026_C7 的函数值，用于绘制热图。

        参数与返回值含义同 m_Kuang_2026_heatmap_grid，区别仅在于使用 C7 版 phi 公式。
        """
        return self._heatmap_grid_impl(
            self._k2026_c7_phi, "m_Kuang_2026_C7_heatmap_grid",
            n, margin, output, save_path, csv_format,
        )

    def _mape_grid_impl(
        self,
        phi_func,
        log_prefix: str,
        n: int,
        margin: float,
        save_path,
        csv_format: str,
    ):
        """
        通用 MAPE 网格实现：在 log(Cr)–log(Ca) 均匀 n×n 网格上统计每格数据点的 MAPE(%)。

        参数
        ----
        phi_func   : 可调用，签名 phi_func(Cr, Ca) → ndarray，计算 phi 的纯函数。
        log_prefix : 日志前缀（方法名），用于打印信息。
        n          : 每个方向网格点数。
        margin     : 对数空间两端各扩展的比例。
        save_path  : .csv 保存路径；None 不保存。
        csv_format : 'matrix' 或 'xyz'。

        返回
        ----
        dict，包含 logCr_vec, logCa_vec, MAPE (n×n, %), count (n×n)。
        """
        if csv_format not in ("matrix", "xyz"):
            raise ValueError(f"csv_format={csv_format!r} 无效，可选 'matrix' 或 'xyz'")

        # ---------- 获取网格轴与数据点 ----------
        logCr_vec, logCa_vec, Cr_valid, Ca_valid, valid_mask = \
            self._k2026_grid_axes(n, margin)

        # ---------- 真实 Bo_star 与预测 Bo_star（仅有效点） ----------
        Bo_true = np.asarray(self.Bo_star).flatten()[valid_mask]
        phi_valid = phi_func(Cr_valid, Ca_valid)
        Bo_pred = phi_valid / (1.0 + phi_valid)

        # ---------- 确定每个数据点所在的网格单元 ----------
        def bin_edges(vec):
            mid = 0.5 * (vec[:-1] + vec[1:])
            left  = vec[0]  - (vec[1]  - vec[0])  / 2
            right = vec[-1] + (vec[-1] - vec[-2]) / 2
            return np.concatenate([[left], mid, [right]])

        edges_Cr = bin_edges(logCr_vec)
        edges_Ca = bin_edges(logCa_vec)

        logCr_valid = np.log10(Cr_valid)
        logCa_valid = np.log10(Ca_valid)

        idx_Cr = np.digitize(logCr_valid, edges_Cr) - 1
        idx_Ca = np.digitize(logCa_valid, edges_Ca) - 1

        # ---------- 逐格统计 MAPE ----------
        MAPE  = np.full((n, n), np.nan)
        COUNT = np.zeros((n, n), dtype=int)

        for i in range(n):
            for j in range(n):
                mask = (idx_Cr == i) & (idx_Ca == j)
                cnt = np.sum(mask)
                COUNT[i, j] = cnt
                if cnt == 0:
                    continue
                y_t = Bo_true[mask]
                y_p = Bo_pred[mask]
                nz = y_t != 0
                if not np.any(nz):
                    continue
                MAPE[i, j] = np.mean(np.abs((y_t[nz] - y_p[nz]) / y_t[nz])) * 100

        total_cells = n * n
        filled = np.sum(~np.isnan(MAPE))

        # ---------- 总体误差统计 ----------
        nz_mask = Bo_true != 0
        rel_err = np.abs((Bo_true[nz_mask] - Bo_pred[nz_mask]) / Bo_true[nz_mask])
        global_mape = rel_err.mean() * 100
        global_w10  = np.mean(rel_err <= 0.10) * 100
        global_w20  = np.mean(rel_err <= 0.20) * 100
        global_w30  = np.mean(rel_err <= 0.30) * 100

        print(f"\n[{log_prefix}] n={n}, margin={margin}")
        print(f"  有效数据点: {int(valid_mask.sum())}  |  含数据网格: {filled}/{total_cells}")
        print(f"  网格 MAPE 范围: [{np.nanmin(MAPE):.2f}%, {np.nanmax(MAPE):.2f}%]  "
              f"网格均值: {np.nanmean(MAPE):.2f}%")
        print(f"  总体 MAPE: {global_mape:.2f}%  "
              f"|err|≤10%: {global_w10:.2f}%  "
              f"|err|≤20%: {global_w20:.2f}%  "
              f"|err|≤30%: {global_w30:.2f}%")

        result = {
            "logCr_vec": logCr_vec,
            "logCa_vec": logCa_vec,
            "MAPE":      MAPE,
            "count":     COUNT,
        }

        if save_path is not None:
            if not save_path.endswith(".csv"):
                raise ValueError(f"{log_prefix} 仅支持 .csv 保存")
            self._save_matrix_csv(save_path, logCr_vec, logCa_vec, MAPE, "MAPE(%)", csv_format)
            print(f"  已保存 MAPE .csv ({csv_format}): {save_path}")
            count_path = save_path[:-4] + "_count.csv"
            COUNT_float = COUNT.astype(float)
            COUNT_float[COUNT == 0] = np.nan
            self._save_matrix_csv(count_path, logCr_vec, logCa_vec, COUNT_float, "count", csv_format)
            print(f"  已保存 count .csv ({csv_format}): {count_path}")

        return result

    def m_Kuang_2026_mape_grid(
        self,
        n: int = 100,
        margin: float = 0.1,
        save_path: str = None,
        csv_format: str = "matrix",
    ):
        """
        在与 m_Kuang_2026_heatmap_grid 相同的 log(Cr)–log(Ca) 均匀 n×n 网格上，
        统计每个网格单元内数据点的 MAPE（%），无数据的单元输出空值。

        参数
        ----
        n          : 每个方向的网格点数，默认 100。
        margin     : 同 m_Kuang_2026_heatmap_grid，默认 0.1。
        save_path  : .csv 保存路径；None 表示不保存。
        csv_format : 'matrix'（默认）或 'xyz'，含义同 m_Kuang_2026_heatmap_grid。

        返回
        ----
        dict，包含:
            'logCr_vec' : shape (n,)
            'logCa_vec' : shape (n,)
            'MAPE'      : shape (n,n)，单位 %，无数据处为 np.nan
            'count'     : shape (n,n)，每格数据点数
        """
        return self._mape_grid_impl(
            self._k2026_phi, "m_Kuang_2026_mape_grid",
            n, margin, save_path, csv_format,
        )

    def m_Kuang_2026_C7_mape_grid(
        self,
        n: int = 100,
        margin: float = 0.1,
        save_path: str = None,
        csv_format: str = "matrix",
    ):
        """
        在 log(Cr)–log(Ca) 均匀 n×n 网格上统计 m_Kuang_2026_C7 的每格 MAPE(%)。

        参数与返回值含义同 m_Kuang_2026_mape_grid，区别仅在于使用 C7 版 phi 公式。
        """
        return self._mape_grid_impl(
            self._k2026_c7_phi, "m_Kuang_2026_C7_mape_grid",
            n, margin, save_path, csv_format,
        )

    def _seg_impl(
        self,
        phi_func,
        log_prefix: str,
        title: str,
        save_path,
        plot: bool,
        save_pic,
        n_bo_bins: int,
        n_err_bins: int,
        mask_func=None,
        line_func=None,
    ):
        """
        通用分区实现：在 Cr–Ca 参数空间将数据分为低/中/高 Bo* 三区，统计误差，输出图和 CSV。

        默认分区规则（K1=2.93e4, K2=1.55e16, K3=1.59e7）：
          低 Bo* 区  (Region 1): Cr*Ca < K1  AND  Cr/Ca^0.4 < K3
          中 Bo* 区  (Region 2): Cr*Ca > K1  AND  Cr/Ca^5   < K2
          高 Bo* 区  (Region 3): 其余

        参数
        ----
        phi_func   : 可调用，签名 phi_func(Cr, Ca) → ndarray，计算 phi 的纯函数。
        log_prefix : 日志前缀（方法名），用于打印信息。
        title      : 散点图标题字符串。
        save_path  : CSV 保存路径；None 不保存。
        plot       : 是否绘制散点图。
        save_pic   : 散点图保存路径；None 不保存。
        n_bo_bins  : Bo* 直方图分格数，区间 [0, 1]。
        n_err_bins : 相对误差直方图分格数，区间 [-100%, 100%]。
        mask_func  : 可调用，签名 mask_func(Cr, Ca) → (mask1, mask2, mask3)；
                     None 则使用默认 K1/K2/K3 规则。
        line_func  : 可调用，签名 line_func(logCr_line) → list of (line_logCa, style, label)；
                     None 则使用默认三条边界线绘制。

        返回
        ----
        dict，包含 'region1'/'region2'/'region3'（各为 dict）和 'labels'（整数数组 1/2/3）。
        """
        import csv as _csv

        # ---------- 计算 Cr 和 Ca ----------
        xin       = np.asarray(self.xin).flatten()
        drho_rhof = np.asarray(self.drho / self.rhof).flatten()
        Ref       = np.asarray(self.d * self.G / self.muf).flatten()
        Reg       = np.asarray(self.d * self.G / self.mug).flatten()
        Ev_new    = np.asarray((self.rhof * self.hfg * self.L) / self.sig).flatten()
        Wed       = np.asarray(self.d * self.G ** 2 / (self.sig * self.rhof)).flatten()

        Cr = (1 - xin)**2 * drho_rhof / Ref * Ev_new
        Ca = Wed / Reg

        # ---------- 分区掩码 ----------
        if mask_func is not None:
            mask1, mask2, mask3 = mask_func(Cr, Ca)
        else:
            K1, K2, K3 = 2.93e4, 1.55e16, 1.59e7
            mask1 = (Cr * Ca < K1)  & (Cr / Ca**0.4 < K3)
            mask2 = (Cr * Ca > K1)  & (Cr / Ca**5   < K2)
            mask3 = ~mask1 & ~mask2

        labels = np.where(mask1, 1, np.where(mask2, 2, 3))

        n1, n2, n3 = mask1.sum(), mask2.sum(), mask3.sum()
        print(f"\n[{log_prefix}] 数据分区统计:")
        print(f"  低 Bo* Region 1: {n1} 条  ({100*n1/len(Cr):.1f}%)")
        print(f"  中 Bo* Region 2: {n2} 条  ({100*n2/len(Cr):.1f}%)")
        print(f"  高 Bo* Region 3: {n3} 条  ({100*n3/len(Cr):.1f}%)")

        # ---------- 真实 Bo* 和预测 Bo* ----------
        Bo_star_true = np.asarray(self.Bo_star).flatten()
        phi_all      = phi_func(Cr, Ca)
        Bo_star_pred = phi_all / (1.0 + phi_all)

        rel_err_all = np.where(
            Bo_star_true != 0,
            (Bo_star_pred - Bo_star_true) / Bo_star_true,
            np.nan,
        )

        log10Cr = np.log10(np.where(Cr > 0, Cr, np.nan))
        log10Ca = np.log10(np.where(Ca > 0, Ca, np.nan))

        def _region_dict(mask):
            return {
                "log10cr":     log10Cr[mask],
                "log10ca":     log10Ca[mask],
                "Bo_star":     Bo_star_true[mask],
                "Bo_star_pre": Bo_star_pred[mask],
                "rel_err":     rel_err_all[mask],
            }

        result = {
            "region1": _region_dict(mask1),
            "region2": _region_dict(mask2),
            "region3": _region_dict(mask3),
            "labels":  labels,
        }

        # ---------- 各区统计打印 ----------
        bo_bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        region_info = [
            ("低 Bo* Region 1", mask1),
            ("中 Bo* Region 2", mask2),
            ("高 Bo* Region 3", mask3),
        ]
        for rname, rmask in region_info:
            bs  = Bo_star_true[rmask]
            err = rel_err_all[rmask]
            err_valid = err[np.isfinite(err)]
            n_r = rmask.sum()
            print(f"\n  ── {rname} (n={n_r}) ──")

            print(f"    Bo* 分布 (bins: 0~0.2~0.4~0.6~0.8~1.0):")
            for lo, hi in zip(bo_bins[:-1], bo_bins[1:]):
                cnt = np.sum((bs >= lo) & (bs < hi))
                bar = "█" * int(cnt / max(n_r, 1) * 40)
                print(f"      [{lo:.1f}, {hi:.1f}): {cnt:5d} ({100*cnt/max(n_r,1):5.1f}%)  {bar}")
            print(f"    Bo* 统计: min={bs.min():.4f}  max={bs.max():.4f}  "
                  f"mean={bs.mean():.4f}  median={np.median(bs):.4f}")

            print(f"    相对误差 (rel_err = (pred-true)/true) 统计:")
            if len(err_valid) > 0:
                print(f"      min={err_valid.min():.4f}  max={err_valid.max():.4f}  "
                      f"mean={err_valid.mean():.4f}  std={err_valid.std():.4f}")
                abs_err = np.abs(err_valid)
                qw_true_all = np.asarray(self.qw).flatten()
                Bo_pred_all = Bo_star_pred * np.asarray(1 - self.xin).flatten() / (
                    4 * np.asarray(self.L).flatten() / np.asarray(self.d).flatten()
                )
                qw_pred_all = Bo_pred_all * np.asarray(self.hfg).flatten() * np.asarray(self.G).flatten()
                mae = np.mean(np.abs(qw_true_all[rmask] - qw_pred_all[rmask]))
                print(f"      MAE(qw)={mae:.2f} W/m²  MAPE={abs_err.mean()*100:.2f}%  "
                      f"|err|≤10%: {100*np.mean(abs_err<=0.10):.2f}%  "
                      f"|err|≤20%: {100*np.mean(abs_err<=0.20):.2f}%  "
                      f"|err|≤30%: {100*np.mean(abs_err<=0.30):.2f}%")
            else:
                print("      （无有效数据）")

        # ---------- 保存 CSV ----------
        if save_path is not None:
            cols = ["log10cr", "log10ca", "Bo_star", "Bo_star_pre", "rel_err"]
            suffix = ["_R1", "_R2", "_R3"]
            header_15 = [c + s for s in suffix for c in cols]

            r1 = [result["region1"][c] for c in cols]
            r2 = [result["region2"][c] for c in cols]
            r3 = [result["region3"][c] for c in cols]

            bo_edges = np.linspace(0.0, 1.0, n_bo_bins + 1)
            bo_hists = []
            for rmask in (mask1, mask2, mask3):
                bs = Bo_star_true[rmask]
                cnt, _ = np.histogram(bs, bins=bo_edges)
                bo_hists.append(cnt.astype(float))

            err_edges = np.linspace(-1.0, 1.0, n_err_bins + 1)
            err_hists = []
            for rmask in (mask1, mask2, mask3):
                ev = rel_err_all[rmask]
                ev_valid = ev[np.isfinite(ev)]
                cnt, _ = np.histogram(ev_valid, bins=err_edges)
                err_hists.append(cnt.astype(float))

            bo_header  = [f"Bo_cnt_{s}[0~1,n={n_bo_bins}]"          for s in ("R1", "R2", "R3")]
            err_header = [f"err_cnt_{s}[-100%~100%,n={n_err_bins}]"  for s in ("R1", "R2", "R3")]
            header = header_15 + bo_header + err_header

            nmax  = max(n1, n2, n3)
            nrows = max(nmax, n_bo_bins, n_err_bins)

            def _pad(arr, length):
                arr = np.asarray(arr, dtype=float)
                if len(arr) >= length:
                    return arr[:length]
                return np.concatenate([arr, np.full(length - len(arr), np.nan)])

            all_cols = (
                [_pad(a, nrows) for a in (r1 + r2 + r3)]
                + [_pad(h, nrows) for h in bo_hists]
                + [_pad(h, nrows) for h in err_hists]
            )
            rows_data = np.column_stack(all_cols)

            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            with open(save_path, "w", newline="") as f:
                writer = _csv.writer(f)
                writer.writerow(header)
                for row in rows_data:
                    writer.writerow([
                        "" if (isinstance(v, float) and np.isnan(v)) else f"{v:.8g}"
                        for v in row
                    ])
            print(f"  已保存 CSV ({nrows} 行 × {len(header)} 列): {save_path}")

        # ---------- 散点图 ----------
        if plot:
            fig, ax = plt.subplots(figsize=(8, 6))

            colors = ["#e05252", "#4c9be8", "#3dba6e"]
            labels_str = ["Low Bo* (R1)", "Mid Bo* (R2)", "High Bo* (R3)"]

            for mask, color, lbl in zip([mask1, mask2, mask3], colors, labels_str):
                ax.scatter(
                    log10Cr[mask], log10Ca[mask],
                    s=4, alpha=0.4, color=color, edgecolors="none", label=lbl,
                )

            valid = np.isfinite(log10Cr) & np.isfinite(log10Ca)
            cr_min_log = np.nanmin(log10Cr[valid])
            cr_max_log = np.nanmax(log10Cr[valid])
            logCr_line = np.linspace(cr_min_log - 0.3, cr_max_log + 0.3, 400)

            if line_func is not None:
                for line_logCa, style, lbl in line_func(logCr_line):
                    ax.plot(logCr_line, line_logCa, style, lw=1.4, label=lbl)
            else:
                K1, K2, K3 = 2.93e4, 1.55e16, 1.59e7
                line1_logCa = np.log10(K1) - logCr_line
                line2_logCa = (logCr_line - np.log10(K2)) / 5.0
                line3_logCa = (logCr_line - np.log10(K3)) / 0.4
                ax.plot(logCr_line, line1_logCa, "k-",  lw=1.4, label=r"$Cr \cdot Ca = K_1$")
                ax.plot(logCr_line, line2_logCa, "k--", lw=1.4, label=r"$Cr / Ca^5 = K_2$")
                ax.plot(logCr_line, line3_logCa, "k:",  lw=1.4, label=r"$Cr / Ca^{0.4} = K_3$")

            ca_min_log = np.nanmin(log10Ca[valid])
            ca_max_log = np.nanmax(log10Ca[valid])
            ax.set_xlim(cr_min_log - 0.5, cr_max_log + 0.5)
            ax.set_ylim(ca_min_log - 0.5, ca_max_log + 0.5)

            ax.set_xlabel(r"$\log_{10}(Cr)$", fontsize=12)
            ax.set_ylabel(r"$\log_{10}(Ca)$", fontsize=12)
            ax.set_title(title, fontsize=13)
            ax.legend(fontsize=9, markerscale=2)
            ax.grid(True, linewidth=0.4, alpha=0.4)
            fig.tight_layout()

            if save_pic is not None:
                os.makedirs(os.path.dirname(os.path.abspath(save_pic)), exist_ok=True)
                fig.savefig(save_pic, dpi=200, bbox_inches="tight")
                print(f"  已保存散点图: {save_pic}")
            plt.close(fig)

        return result

    def m_kuang_2026_seg(
        self,
        save_path: str = None,
        plot: bool = True,
        save_pic: str = None,
        n_bo_bins: int = 10,
        n_err_bins: int = 20,
    ):
        """
        根据 Cr–Ca 参数空间将整个数据集划分为三个区域（不作 CHF 预测），
        同时使用 m_Kuang_2026 的预测值计算各区误差，并输出散点图和 CSV。

        分区规则（K1=2.93e4, K2=1.55e16, K3=1.59e7）：
          低 Bo* 区  (Region 1): cr*ca < K1  AND  cr/ca^0.4 < K3
          中 Bo* 区  (Region 2): cr*ca > K1  AND  cr/ca^5   < K2
          高 Bo* 区  (Region 3): 其余

        参数
        ----
        save_path  : str | None — CSV 保存路径；None 不保存。
        plot       : bool       — 是否绘制 log10Cr–log10Ca 散点图（含三条边界线）。
        save_pic   : str | None — 散点图保存路径；None 不保存（仅当 plot=True 有效）。
        n_bo_bins  : int        — Bo* 直方图分格数，区间 [0, 1]，默认 10。
        n_err_bins : int        — 相对误差直方图分格数，区间 [-100%, 100%]，默认 20。

        返回
        ----
        dict，包含:
            'region1' / 'region2' / 'region3': 各区的 dict，内含
                log10cr, log10ca, Bo_star, Bo_star_pre, rel_err (均为 1-D ndarray)
            'labels': 与原始数据等长的整数数组（1/2/3）
        """
        return self._seg_impl(
            self._k2026_phi, "m_kuang_2026_seg",
            "Kuang 2026 Segmentation in Cr–Ca Space",
            save_path, plot, save_pic, n_bo_bins, n_err_bins,
        )

    def m_kuang_2026_c7_seg(
        self,
        save_path: str = None,
        plot: bool = True,
        save_pic: str = None,
        n_bo_bins: int = 10,
        n_err_bins: int = 20,
    ):
        """
        使用 C7 专用边界条件将数据划分为三个区域，并使用 m_Kuang_2026_C7 的预测值
        计算各区误差，输出散点图和 CSV。

        分区规则：
          低 Bo* 区 (Region 1): Cr/Ca^0.4 < 6.27e6  AND  Cr*Ca^0.5 < 7.12e4
          高 Bo* 区 (Region 3): Cr/Ca^0.4 > 4.07e7  AND  Cr/Ca^2   > 2.19e11
                                （优先级低于低 Bo* 区）
          中 Bo* 区 (Region 2): 其余

        参数与返回值含义同 m_kuang_2026_seg。
        """
        return self._seg_impl(
            self._k2026_c7_phi, "m_kuang_2026_c7_seg",
            "Kuang 2026-C7 Segmentation (C7 Boundaries) in Cr–Ca Space",
            save_path, plot, save_pic, n_bo_bins, n_err_bins,
            mask_func=self._C7_seg_masks,
            line_func=self._C7_seg_lines,
        )

    @staticmethod
    def _C7_seg_masks(Cr, Ca):
        """
        m_kuang_2026_C7_seg 专用分区掩码。

        低 Bo* (Region 1): Cr/Ca^0.4 < 6.27e6  AND  Cr*Ca^0.5 < 7.12e4
        高 Bo* (Region 3): Cr/Ca^0.4 < 4.07e7  AND  Cr/Ca^2   < 2.19e11
                           （排除已属于低 Bo* 的点）
        中 Bo* (Region 2): 其余
        """
        mask1 = (Cr / Ca**0.4 < 6.27e6) & (Cr * Ca**0.5 < 7.12e4)
        mask3 = (Cr / Ca**0.4 > 4.07e7) & (Cr / Ca**2   > 2.19e11) & ~mask1
        mask2 = ~mask1 & ~mask3
        return mask1, mask2, mask3

    @staticmethod
    def _C7_seg_lines(logCr_line):
        """
        m_kuang_2026_C7_seg 散点图边界线列表，返回 [(line_logCa, style, label), ...]。

        四条边界线：
          低 Bo* 线 1: Cr / Ca^0.4 = 6.27e6  → logCa = (logCr - log10(6.27e6)) / 0.4
          低 Bo* 线 2: Cr * Ca^0.5 = 7.12e4  → logCa = 2 * (log10(7.12e4) - logCr)
          高 Bo* 线 1: Cr / Ca^0.4 = 4.07e7  → logCa = (logCr - log10(4.07e7)) / 0.4
          高 Bo* 线 2: Cr / Ca^2   = 2.19e11 → logCa = (logCr - log10(2.19e11)) / 2
        """
        line_low1  = (logCr_line - np.log10(6.27e6)) / 0.4
        line_low2  = 2.0 * (np.log10(7.12e4) - logCr_line)
        line_high1 = (logCr_line - np.log10(4.07e7)) / 0.4
        line_high2 = (logCr_line - np.log10(2.19e11)) / 2.0
        return [
            (line_low1,  "r-",  r"$Cr/Ca^{0.4}=6.27\times10^6$ (Low)"),
            (line_low2,  "r--", r"$Cr \cdot Ca^{0.5}=7.12\times10^4$ (Low)"),
            (line_high1, "b-",  r"$Cr/Ca^{0.4}=4.07\times10^7$ (High)"),
            (line_high2, "b--", r"$Cr/Ca^{2}=2.19\times10^{11}$ (High)"),
        ]

    def m_kuang_2026_C7_seg(
        self,
        save_path: str = None,
        plot: bool = True,
        save_pic: str = None,
        n_bo_bins: int = 10,
        n_err_bins: int = 20,
    ):
        """
        使用 C7 专用边界条件将数据划分为三个区域，并使用 m_Kuang_2026_C7 的预测值
        计算各区误差，输出散点图和 CSV。

        分区规则：
          低 Bo* 区 (Region 1): Cr/Ca^0.4 < 6.27e6  AND  Cr*Ca^0.5 < 7.12e4
          高 Bo* 区 (Region 3): Cr/Ca^0.4 < 4.07e7  AND  Cr/Ca^2   < 2.19e11
                                （优先级低于低 Bo* 区）
          中 Bo* 区 (Region 2): 其余

        参数
        ----
        save_path  : str | None — CSV 保存路径；None 不保存。
        plot       : bool       — 是否绘制 log10Cr–log10Ca 散点图（含四条边界线）。
        save_pic   : str | None — 散点图保存路径；None 不保存（仅当 plot=True 有效）。
        n_bo_bins  : int        — Bo* 直方图分格数，区间 [0, 1]，默认 10。
        n_err_bins : int        — 相对误差直方图分格数，区间 [-100%, 100%]，默认 20。

        返回
        ----
        dict，包含:
            'region1' / 'region2' / 'region3': 各区的 dict，内含
                log10cr, log10ca, Bo_star, Bo_star_pre, rel_err (均为 1-D ndarray)
            'labels': 与原始数据等长的整数数组（1/2/3）
        """
        return self._seg_impl(
            self._k2026_c7_phi, "m_kuang_2026_C7_seg",
            "Kuang 2026-C7 Segmentation (C7 Boundaries) in Cr–Ca Space",
            save_path, plot, save_pic, n_bo_bins, n_err_bins,
            mask_func=self._C7_seg_masks,
            line_func=self._C7_seg_lines,
        )

    def solveall(self, indices):
        model_dict = {
            0:  ('Katto_1984',         self.m_Katto_1984),
            1:  ('Shah_1987',          self.m_shah_1987),
            2:  ('HandM_2000',         self.m_HandM_2000),
            3:  ('Sarama_2006',        self.m_sarama_2006),
            4:  ('Callizo_2010',       self.m_Callizo_2010),
            5:  ('Anwar_2015',         self.m_anwar_2015),
            6:  ('Mikie_2013',         self.m_Mikie_2013),
            7:  ('Ganesan_2021',       self.m_Ganesan_2021),
            8:  ('Shah_2024',          self.m_shah_2024),
            9:  ('Kuang_2025',         self.m_Kuang_2025),
            10: ('Kuang_2025_HMT',     self.m_Kuang_2025_HMT_1dim),
            11: ('Kuang_2026',         self.m_Kuang_2026),
            12: ('Kuang_2026_C7',      self.m_Kuang_2026_C7),
        }

        results = []
        results_name = []

        for idx in indices:
            if idx in model_dict:
                name, func = model_dict[idx]
                results.append(func())  # 延迟调用
                results_name.append(name)
            else:
                raise IndexError(f"Index {idx} is not valid. Valid indices are: {list(model_dict.keys())}")

        return results, results_name

    # =========================================================================
    # 评估工具
    # =========================================================================

    _TARGET_LABEL = {
        "Bo_star": "Bo*",
        "Bo":      "Bo",
        "qw":      "q_w  (W/m²)",
    }

    def _get_y_true(self, target: str) -> np.ndarray:
        """返回指定因变量的真实值（flatten 后的 1-D 数组）。"""
        if target == "Bo_star":
            return np.asarray(self.Bo_star).flatten()
        elif target == "Bo":
            return np.asarray(self.Bo).flatten()
        elif target == "qw":
            return np.asarray(self.qw).flatten()
        else:
            raise ValueError(f"未知 target={target!r}，可选: 'Bo_star', 'Bo', 'qw'")

    def _convert_bo(self, bo_pred, target: str) -> np.ndarray:
        """将模型输出的 Bo 预测值转换为目标因变量。"""
        if target == "Bo_star":
            return np.asarray(self.Trans2BoStar(bo_pred)).flatten()
        elif target == "Bo":
            return np.asarray(bo_pred).flatten()
        elif target == "qw":
            return np.asarray(self.Trans2Qw(bo_pred)).flatten()
        else:
            raise ValueError(f"未知 target={target!r}，可选: 'Bo_star', 'Bo', 'qw'")

    @staticmethod
    def evaluate(y_true, y_pred):
        """
        评估预测值与真实值的各项指标（纯 numpy 实现）。

        参数:
        - y_true: ndarray, 真实值
        - y_pred: ndarray, 预测值

        返回:
        - dict, 包含 MAE, MAPE(%), R2, Within 20%(%), Within 30%(%)
        """
        y = np.asarray(y_true).flatten()
        yp = np.asarray(y_pred).flatten()

        mask = y != 0
        mae = np.mean(np.abs(y - yp))
        mape = np.mean(np.abs((y[mask] - yp[mask]) / y[mask])) * 100

        ss_res = np.sum((y - yp) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else np.nan

        rel_err = np.abs((y[mask] - yp[mask]) / y[mask])
        w10 = np.mean(rel_err <= 0.10) * 100
        w20 = np.mean(rel_err <= 0.20) * 100
        w30 = np.mean(rel_err <= 0.30) * 100

        return {
            "MAE": mae,
            "MAPE (%)": mape,
            "R2": r2,
            "Within 10% (%)": w10,
            "Within 20% (%)": w20,
            "Within 30% (%)": w30,
        }

    def eval_all(self, indices=None, save_dir=None, error_band=0.3, target="Bo_star", save_csv=None):
        """
        评估所有（或指定的）模型，逐个打印指标，并生成 parity 散点组图保存到文件。

        参数:
        - indices:    list[int] 或 None，要评估的模型索引列表，None 表示全部 (0-10)
        - save_dir:   str 或 None，组图保存目录，None 则默认为 root_path/results_pic
        - error_band: float，散点图误差带比例（默认 0.3 即 ±30%）
        - target:     str，误差计算的因变量，可选 'Bo_star'（默认）、'Bo'、'qw'
        - save_csv:   str 或 None，若提供文件路径，则将真值与各模型预测值导出为 CSV
                      （第一列为真值，后续每列为各模型预测值，列名为模型名称）

        返回:
        - summary: list[dict], 每个模型的评估指标
        """
        valid_targets = ("Bo_star", "Bo", "qw")
        if target not in valid_targets:
            raise ValueError(f"target={target!r} 无效，可选: {valid_targets}")

        if indices is None:
            indices = list(range(11))

        results, results_name = self.solveall(indices)

        n_models = len(results)
        y_true = self._get_y_true(target)
        label = self._TARGET_LABEL[target]

        # ---------- 创建子图布局 ----------
        max_per_row = 4
        n_rows = int(np.ceil(n_models / max_per_row))
        n_cols = min(n_models, max_per_row)
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5 * n_cols, 4.5 * n_rows),
            squeeze=False,
        )

        # 公共参考线
        vmin, vmax = y_true.min(), y_true.max()
        ref = np.logspace(np.log10(vmin * 0.8), np.log10(vmax * 1.2), 200)

        # ---------- 逐模型评估 ----------
        summary = []
        all_preds = []  # 收集各模型预测值，用于 CSV 导出
        header = (
            f"{'Model':<30s} {'MAE':>10s} {'MAPE(%)':>10s} "
            f"{'R2':>8s} {'W10(%)':>10s} {'W20(%)':>10s} {'W30(%)':>10s}"
        )
        print(f"\n所有模型评估结果 ({label}):")
        print("-" * len(header))
        print(header)
        print("-" * len(header))

        for i in range(n_models):
            y_pred = self._convert_bo(results[i], target)
            all_preds.append((results_name[i], y_pred))

            # 评估并立即打印
            m = self.evaluate(y_true, y_pred)
            m["Model"] = results_name[i]
            summary.append(m)
            print(
                f"{results_name[i]:<30s} {m['MAE']:>10.6f} {m['MAPE (%)']:>10.2f} "
                f"{m['R2']:>8.4f} {m['Within 10% (%)']:>10.2f} {m['Within 20% (%)']:>10.2f} {m['Within 30% (%)']:>10.2f}"
            )

            # ---------- 绘制子图 ----------
            row, col = divmod(i, max_per_row)
            ax = axes[row, col]
            ax.scatter(y_true, y_pred, s=2, alpha=0.35, edgecolors="none", c="#1f77b4")
            ax.plot(ref, ref, "k-", linewidth=0.8)
            ax.plot(ref, ref * (1 + error_band), "r--", linewidth=0.6)
            ax.plot(ref, ref * (1 - error_band), "r--", linewidth=0.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(vmin * 0.7, vmax * 1.4)
            ax.set_ylim(vmin * 0.7, vmax * 1.4)
            ax.set_xlabel(f"True {label}", fontsize=9)
            ax.set_ylabel(f"Predicted {label}", fontsize=9)
            ax.set_title(
                f"{results_name[i]}\nMAPE={m['MAPE (%)']:.1f}%", fontsize=9
            )
            ax.tick_params(labelsize=7)
            ax.grid(True, linewidth=0.3, alpha=0.4)

        print("-" * len(header))

        # 隐藏多余子图
        for j in range(n_models, n_rows * n_cols):
            r, c = divmod(j, max_per_row)
            axes[r, c].set_visible(False)

        fig.suptitle(
            f"All Models — Parity Plot ({label})",
            fontsize=14, fontweight="bold", y=1.01,
        )
        fig.tight_layout()

        # ---------- 保存组图 ----------
        if save_dir is None:
            save_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "results_pic"
            )
        os.makedirs(save_dir, exist_ok=True)
        pic_path = os.path.join(save_dir, f"all_models_parity_{target}.png")
        fig.savefig(pic_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"\n组图已保存: {pic_path}")

        # ---------- 导出预测值 CSV ----------
        if save_csv is not None:
            import pandas as pd
            csv_data = {label: y_true.ravel()}
            for model_name, y_pred in all_preds:
                csv_data[model_name] = np.array(y_pred).ravel()
            df_csv = pd.DataFrame(csv_data)
            os.makedirs(os.path.dirname(os.path.abspath(save_csv)), exist_ok=True)
            df_csv.to_csv(save_csv, index=False)
            print(f"预测值 CSV 已保存: {save_csv}")

        return summary

    def eval_all_byfluid(
        self,
        indices=None,
        target: str = "Bo_star",
        save_csv: str = None,
    ):
        """
        按流体种类评估每个模型的预测性能，输出 5 个指标矩阵（行=流体，列=模型）
        到同一个 CSV 文件中（各矩阵之间以空行和标题行分隔）。

        5 个指标矩阵：
            MAE          — 平均绝对误差
            MAPE(%)      — 平均绝对百分比误差
            Within10(%)  — 误差在 10% 以内的比例
            Within20(%)  — 误差在 20% 以内的比例
            Within30(%)  — 误差在 30% 以内的比例

        参数
        ----
        indices  : list[int] | None，要评估的模型索引，None 表示全部
        target   : str，因变量，可选 'Bo_star'（默认）、'Bo'、'qw'
        save_csv : str | None，CSV 输出路径；None 则不保存

        返回
        ----
        dict，键为指标名，值为 DataFrame（行=流体，列=模型）
        """
        import pandas as pd

        valid_targets = ("Bo_star", "Bo", "qw")
        if target not in valid_targets:
            raise ValueError(f"target={target!r} 无效，可选: {valid_targets}")

        if indices is None:
            indices = list(range(11))

        # ---------- 运行所有模型 ----------
        results, results_name = self.solveall(indices)

        # 各模型转换为目标因变量的预测值
        y_preds = [self._convert_bo(r, target) for r in results]
        y_true  = self._get_y_true(target)

        # ---------- 确定唯一流体列表（统一小写，按首字母排序） ----------
        fluid_arr = np.array([f.lower() for f in np.asarray(self.fluid_names).flatten()])
        unique_fluids = sorted(set(fluid_arr))

        model_labels = results_name

        # ---------- 逐流体逐模型计算指标 ----------
        metric_keys = ["MAE", "MAPE (%)", "Within 10% (%)", "Within 20% (%)", "Within 30% (%)"]
        # 存储结构：{metric_key: {fluid: {model: value}}}
        data = {k: {f: {} for f in unique_fluids} for k in metric_keys}

        print(f"\n[eval_all_byfluid] target={target!r}, 流体数={len(unique_fluids)}, 模型数={len(model_labels)}")
        print(f"  流体: {unique_fluids}")

        for fluid in unique_fluids:
            mask = fluid_arr == fluid
            n_f = mask.sum()
            yt_f = y_true[mask]

            for j, (label, yp) in enumerate(zip(model_labels, y_preds)):
                yp_f = yp[mask]
                m = self.evaluate(yt_f, yp_f)
                data["MAE"][fluid][label]             = m["MAE"]
                data["MAPE (%)"][fluid][label]         = m["MAPE (%)"]
                data["Within 10% (%)"][fluid][label]   = m["Within 10% (%)"]
                data["Within 20% (%)"][fluid][label]   = m["Within 20% (%)"]
                data["Within 30% (%)"][fluid][label]   = m["Within 30% (%)"]

            print(f"  {fluid:<20s}: n={n_f}")

        # ---------- 计算汇总行指标（在完整/去水数据集上直接评估） ----------
        overall_label  = "ALL"
        nowater_label  = "ALL(no water)"
        nowater_mask   = fluid_arr != "water"

        overall_data  = {k: {} for k in metric_keys}
        nowater_data  = {k: {} for k in metric_keys}

        for label, yp in zip(model_labels, y_preds):
            m_all = self.evaluate(y_true, yp)
            overall_data["MAE"][label]             = m_all["MAE"]
            overall_data["MAPE (%)"][label]         = m_all["MAPE (%)"]
            overall_data["Within 10% (%)"][label]   = m_all["Within 10% (%)"]
            overall_data["Within 20% (%)"][label]   = m_all["Within 20% (%)"]
            overall_data["Within 30% (%)"][label]   = m_all["Within 30% (%)"]

            m_nw = self.evaluate(y_true[nowater_mask], yp[nowater_mask])
            nowater_data["MAE"][label]             = m_nw["MAE"]
            nowater_data["MAPE (%)"][label]         = m_nw["MAPE (%)"]
            nowater_data["Within 10% (%)"][label]   = m_nw["Within 10% (%)"]
            nowater_data["Within 20% (%)"][label]   = m_nw["Within 20% (%)"]
            nowater_data["Within 30% (%)"][label]   = m_nw["Within 30% (%)"]

        # ---------- 构建 DataFrame，并在最后一列附加末位模型的名次 ----------
        # MAE/MAPE 越小越好（ascending）；Within*% 越大越好（descending）
        rank_ascending = {
            "MAE":            True,
            "MAPE (%)":       True,
            "Within 10% (%)": False,
            "Within 20% (%)": False,
            "Within 30% (%)": False,
        }
        last_model = model_labels[-1]
        rank_col   = f"Rank({last_model})"

        # 各流体及汇总行的样本数
        fluid_counts = {f: int((fluid_arr == f).sum()) for f in unique_fluids}
        fluid_counts[nowater_label] = int(nowater_mask.sum())
        fluid_counts[overall_label] = len(fluid_arr)

        dfs = {}
        for k in metric_keys:
            df = pd.DataFrame(data[k], index=model_labels).T  # 行=流体，列=模型
            df.index.name = "Fluid"

            # 追加 ALL(no water) 行（去除 water 数据点后在剩余数据上直接评估）
            df.loc[nowater_label] = nowater_data[k]

            # 追加 ALL 行（总体指标，在完整数据集上计算）
            df.loc[overall_label] = overall_data[k]

            asc = rank_ascending[k]
            # 对每个流体（行）在所有模型间排名，rank=1 表示最优
            df[rank_col] = df.rank(axis=1, ascending=asc, method="min")[last_model].astype(int)

            # 追加样本数列（放在最末列）
            df["N"] = pd.Series(fluid_counts)

            dfs[k] = df

        # ---------- 打印到控制台 ----------
        for k, df in dfs.items():
            print(f"\n── {k} ──")
            print(df.to_string(float_format=lambda x: f"{x:.4f}"))

        # ---------- 保存 CSV ----------
        if save_csv is not None:
            os.makedirs(os.path.dirname(os.path.abspath(save_csv)), exist_ok=True)
            matrix_titles = {
                "MAE":           "Matrix 1: MAE",
                "MAPE (%)":      "Matrix 2: MAPE (%)",
                "Within 10% (%)":"Matrix 3: Within 10% (%)",
                "Within 20% (%)":"Matrix 4: Within 20% (%)",
                "Within 30% (%)":"Matrix 5: Within 30% (%)",
            }
            with open(save_csv, "w", newline="", encoding="utf-8-sig") as f:
                for i, (k, df) in enumerate(dfs.items()):
                    if i > 0:
                        f.write("\n")
                    f.write(matrix_titles[k] + "\n")
                    df.to_csv(f, float_format="%.6g")
            print(f"\n[eval_all_byfluid] 5 个指标矩阵已保存: {save_csv}")

        return dfs

    @staticmethod
    def bin_evaluate(x, y_true, y_pred, bins):
        """
        在不同的 x 区间内对模型性能分箱评估。

        参数:
        - x:      ndarray，分箱依据（如 Pr）
        - y_true: ndarray，真实值
        - y_pred: ndarray，预测值
        - bins:   list/ndarray，分箱边界

        返回:
        - list[dict]，每项含 bin_range, count 及 evaluate() 的所有指标
        """
        x      = np.asarray(x).flatten()
        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        results = []
        for lower, upper in zip(bins[:-1], bins[1:]):
            mask = (x >= lower) & (x < upper)
            count = int(mask.sum())
            if count == 0:
                entry = {"bin_range": (lower, upper), "count": 0,
                         "MAE": np.nan, "MAPE (%)": np.nan, "R2": np.nan,
                         "Within 10% (%)": np.nan,
                         "Within 20% (%)": np.nan, "Within 30% (%)": np.nan}
            else:
                m = other_model.evaluate(y_true[mask], y_pred[mask])
                entry = {"bin_range": (lower, upper), "count": count, **m}
            results.append(entry)
        return results
