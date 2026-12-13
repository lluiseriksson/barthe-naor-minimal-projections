#!/usr/bin/env python3
"""
Complete Zero-Float FLINT-Arb + Exact-Rational Verification Certificate for:
  "Exact Dimension-Free Threshold q_0 = 4/3 and Complete Phase Diagram
   for Minimal Hyperplane Projections of B_q^n (1 <= q <= 2)"

Certifies all 5 modules partitioning theta = 1/p = 1 - 1/q in (0, 1/2) with zero gaps:
  - Module 1: theta in [50/101, 1/2)  (p in (2, 2.02])       -- Near-2 MVT tilde_J_p(y) > 0 (Cases 1 & 2)
  - Module 2: theta in [4/9, 50/101]  (p in [2.02, 2.25])    -- Direct tilde_J_p(y) > 0 (Cases 1 & 2)
  - Module 3: theta in [1/60, 4/9]    (p in [2.25, 60])      -- Integrated I_p(y) > 0 (Case 1: s_1 <= 1/2)
  - Module 4: theta in [1/60, 4/9]    (p in [2.25, 60])      -- 6 sub-bands 4A..4C (Case 2: 1/2 < s_1 < C_*^2)
  - Module 5: theta in (0, 1/60]      (p in [60, inf))       -- Gumbel-Logistic + Bound 0/1/2 + Szarek + G_inf

Strict AST (0, 0, 0) discipline:
  - 0 float literals
  - 0 float() calls
  - 0 math/cmath/numpy/scipy/mpmath imports
"""

import ast
import concurrent.futures
import json
import os
import time
from fractions import Fraction
from pathlib import Path
from flint import arb, ctx

ctx.dps = 35


def Q(num, den=1):
    """Exact rational converted to an arb ball."""
    return arb(num) / arb(den)


def arb_min(a, b):
    return a if a.lower() <= b.lower() else b


def arb_max(a, b):
    return a if a.upper() >= b.upper() else b


def arb_int_floor(x):
    m, e = x.lower().man_exp()
    return (m << e) if e >= 0 else (m >> (-e))


def arb_int_ceil(x):
    m, e = x.upper().man_exp()
    return (m << e) if e >= 0 else -((-m) >> (-e))


def verify_ast_zero_float(filepath):
    """Verify strict AST (0, 0, 0): 0 float literals, 0 float() calls, 0 banned imports."""
    src = Path(filepath).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(filepath))
    float_lits = 0
    float_calls = 0
    banned_imports = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                banned_imports += 1
    assert (float_lits, float_calls, banned_imports) == (0, 0, 0), (
        f"AST check failed: {(float_lits, float_calls, banned_imports)}"
    )
    return (float_lits, float_calls, banned_imports)


# =============================================================================
# SHARED CHARACTERISTIC FUNCTION HELPERS (ZERO-FLOAT FLINT-ARB)
# =============================================================================

def precompute_phi_coeffs(th_m, K):
    gam0 = (arb(1) - th_m).gamma()
    coeffs = []
    fact = arb(1)
    for k in range(K):
        c_k = (arb(1) + arb(2 * k - 1) * th_m).gamma() / (fact * gam0)
        coeffs.append(c_k)
        fact = fact * arb((2 * k + 1) * (2 * k + 2))
    return coeffs, gam0


def eval_phi_point(coeffs, u_pt):
    u2 = u_pt * u_pt
    u_hi = arb_int_ceil(u_pt)
    K_use = min(len(coeffs) - 1, max(20, (u_hi * u_hi * 5) // 4 + 24))
    total = arb(0)
    u2k = arb(1)
    for k in range(K_use):
        term = coeffs[k] * u2k
        if k % 2 == 0:
            total += term
        else:
            total -= term
        u2k = u2k * u2
    rem = coeffs[K_use] * u2k
    return total + arb(0, rem.upper())


def eval_phi_and_dphi(coeffs, u_pt):
    u2 = u_pt * u_pt
    u_hi = arb_int_ceil(u_pt)
    K_use = min(len(coeffs) - 1, max(20, (u_hi * u_hi * 5) // 4 + 24))
    tot = arb(0)
    dtot = arb(0)
    u2k = arb(1)
    for k in range(K_use):
        c = coeffs[k]
        t = c * u2k
        if k % 2 == 0:
            tot += t
        else:
            tot -= t
        if k >= 1:
            dt = arb(2 * k) * c * (u2k / u_pt)
            if k % 2 == 0:
                dtot += dt
            else:
                dtot -= dt
        u2k = u2k * u2
    rem = coeffs[K_use] * u2k
    drem = arb(2 * K_use) * coeffs[K_use] * (u2k / u_pt)
    return tot + arb(0, rem.upper()), dtot + arb(0, drem.upper())


def precompute_tilde_phi_coeffs(th_m, K):
    g_m = (arb(1) - th_m).gamma()
    g_p = (arb(1) + th_m).gamma()
    coeffs = []
    fact = arb(1)
    for k in range(K):
        if k == 0 or k == 1:
            mk = arb(1)
        else:
            mk = (arb(1) + arb(2 * k - 1) * th_m).gamma() * (g_m ** (k - 1)) / (g_p ** k)
        coeffs.append(mk / fact)
        fact = fact * arb((2 * k + 1) * (2 * k + 2))
    return coeffs


def eval_tilde_phi_and_deriv(t_coeffs, t_pt):
    t2 = t_pt * t_pt
    t_hi = arb_int_ceil(t_pt)
    K_use = min(len(t_coeffs) - 1, max(20, 2 * t_hi * t_hi + 20))
    val = arb(0)
    dval = arb(0)
    t2k = arb(1)
    for k in range(K_use):
        c_k = t_coeffs[k]
        term = c_k * t2k
        if k % 2 == 0:
            val += term
        else:
            val -= term
        if k >= 1:
            dterm = arb(2 * k) * c_k * (t2k / t_pt) if t_pt != arb(0) else arb(0)
            if k % 2 == 0:
                dval += dterm
            else:
                dval -= dterm
        t2k = t2k * t2
    rem = t_coeffs[K_use] * t2k
    drem = arb(2 * K_use) * t_coeffs[K_use] * (t2k / t_pt) if t_pt != arb(0) else arb(0)
    return val + arb(0, rem.upper()), dval + arb(0, drem.upper())


def get_cp_and_I0(th_b, regime):
    gam0 = (arb(1) - th_b).gamma()
    a2 = arb(2) ** (th_b - Q(1, 2))
    pi = arb.pi()
    if regime == "szarek":
        cp = pi * (arb(2) ** (arb(2) * th_b - arb(3))) / (gam0 * gam0)
        I0 = arb(0)
        cstar = a2
    else:
        cp = (arb(1) + th_b).gamma() / (arb(2) * gam0)
        cstar = (arb(2) * th_b / (pi * th_b).sin()).sqrt()
        I0 = (pi * arb(2).sqrt() / (arb(4) * gam0)) * (a2 - cstar)
    return cp, I0, cstar


def two_Mg_upper(th_b):
    p_b = arb(1) / th_b
    gam0 = (arb(1) - th_b).gamma()
    ratio = arb(1) - arb(2) * th_b
    val = (arb(2) * p_b / gam0) * (ratio ** ratio) * (-ratio).exp()
    return arb(val.upper())


def gpp_L1_upper(th_b):
    p_b = arb(1) / th_b
    gam0 = (arb(1) - th_b).gamma()
    c_b = p_b / gam0
    A = p_b * p_b
    B = p_b * (arb(3) * p_b - arb(5))
    C = (p_b - arb(2)) * (p_b - arb(3))
    disc = (B * B - arb(4) * A * C).sqrt()
    xm = (B - disc) / (arb(2) * A)
    xp = (B + disc) / (arb(2) * A)

    def gp_at_x(x_b):
        return c_b * (x_b ** (arb(1) - arb(3) * th_b)) * ((p_b - arb(2)) - p_b * x_b) * (-x_b).exp()

    val = arb(2) * (gp_at_x(xm) - gp_at_x(xp))
    return arb(val.upper())


def cstar_upper(th_b):
    a2 = arb(2) ** (th_b - Q(1, 2))
    g = (arb(2) * th_b / (arb.pi() * th_b).sin()).sqrt()
    return arb(a2.upper()) if a2.upper() <= g.upper() else arb(g.upper())


def cstar_lower(th_b):
    a2 = arb(2) ** (th_b - Q(1, 2))
    g = (arb(2) * th_b / (arb.pi() * th_b).sin()).sqrt()
    return arb(a2.lower()) if a2.lower() <= g.lower() else arb(g.lower())


# =============================================================================
# MODULE 1: NEAR-GAUSSIAN TAIL p in (2, 2.02], theta in [50/101, 1/2)
# =============================================================================

def certify_ibp_C1_C2(p_lo_q, p_hi_q):
    p_b = p_lo_q.union(p_hi_q)
    th_b = arb(1) / p_b
    sig_b = ((arb(1) + th_b).gamma() / (arb(1) - th_b).gamma()).sqrt()
    Ap_b = p_b * (sig_b ** (p_b - arb(1))) / (arb(1) - th_b).gamma()
    C1_hi = (Ap_b * (arb(2) + arb(1) / (p_b - arb(1)))).upper()

    N_p = 4
    C2_max = arb(0)
    for ip in range(N_p):
        pa = arb(2) + (p_hi_q - arb(2)) * arb(ip) / arb(N_p)
        pb = arb(2) + (p_hi_q - arb(2)) * arb(ip + 1) / arb(N_p)
        pp = pa.union(pb)
        th = arb(1) / pp
        gm = (arb(1) - th).gamma()
        gp = (arb(1) + th).gamma()
        sig = (gp / gm).sqrt()
        dlog_sig = -(arb(1) / (arb(2) * pp * pp)) * ((arb(1) + th).digamma() + (arb(1) - th).digamma())
        Kp = (pp * pp) * (sig ** (arb(2) * pp - arb(1))) / gm
        dlog_Kp = (
            arb(2) / pp
            + arb(2) * sig.log()
            + (arb(2) * pp - arb(1)) * dlog_sig
            - (arb(1) / (pp * pp)) * (arb(1) - th).digamma()
        )
        sigp = sig ** pp
        dlog_sigp = sig.log() + pp * dlog_sig

        Nv = 140
        v_max = arb(7)
        dv = v_max / arb(Nv)
        s = arb(0)
        for j in range(Nv):
            va = dv * arb(j)
            vb = dv * arb(j + 1)
            if j == 0:
                term0 = Kp * (
                    abs(dlog_Kp) * (arb(2) * pp - arb(3)) * dv
                    + arb(2) * dv
                    + arb(2) * (arb(2) * pp - arb(3)) * dv * (arb(1) - dv.log())
                    + arb(20) * dv
                )
                s += arb(term0.upper())
            else:
                v = va.union(vb)
                lv = v.log()
                sv_p = sigp * (v ** pp)
                exp_sv = (-sv_p).exp()
                d_svp = sv_p * (dlog_sigp + lv)
                v2p4 = v ** (arb(2) * pp - arb(4))
                A = (arb(2) * pp - arb(3)) * v2p4
                dA = (arb(2) + arb(2) * (arb(2) * pp - arb(3)) * lv) * v2p4
                B = pp * sigp * (v ** (arb(3) * pp - arb(4)))
                dB = B * (arb(1) / pp + dlog_sigp + arb(3) * lv)
                dHp = Kp * exp_sv * (dlog_Kp * (A - B) + (dA - dB) - (A - B) * d_svp)
                s += arb(abs(dHp).upper()) * dv
        s += Q(1, 1000)
        C2_max = arb_max(C2_max, s)
    return arb(C1_hi), arb(C2_max.upper())


def mk_d1(k, th):
    a1 = arb(1) + arb(2 * k - 1) * th
    a2 = arb(1) - th
    a3 = arb(1) + th
    mk = a1.gamma() * (a2.gamma() ** (k - 1)) / (a3.gamma() ** k)
    d1 = arb(2 * k - 1) * a1.digamma() - arb(k - 1) * a2.digamma() - arb(k) * a3.digamma()
    return mk * d1


def F_point_mod1(th_pt, t_pt, div_t4=False):
    K = 56
    total = arb(0)
    fact = arb(24)
    t2 = t_pt * t_pt
    t_pow = arb(1) if div_t4 else (t2 * t2)
    for k in range(2, K):
        dmk = mk_d1(k, th_pt)
        term = t_pow * dmk / fact
        if k % 2 == 0:
            total += term
        else:
            total -= term
        t_pow = t_pow * t2
        fact = fact * arb((2 * k + 1) * (2 * k + 2))
    k_arb = arb(K)
    base_K = (t2 / arb(2)) ** (K - (2 if div_t4 else 0)) / (k_arb + arb(1)).gamma()
    if div_t4:
        base_K = base_K / arb(4)
    tail = arb(48) * k_arb * ((k_arb + arb(2)).log() + arb(1)) * base_K
    return total + arb(0, tail.upper())


def F_div_t4_enclose_mod1(th_lo, th_hi, t_lo, t_hi):
    th_m = (th_lo + th_hi) / arb(2)
    t_m = (t_lo + t_hi) / arb(2)
    d_th = (th_hi - th_lo) / arb(2)
    d_t = (t_hi - t_lo) / arb(2)
    th_b = th_lo.union(th_hi)
    t_max = arb(t_hi.upper())
    val_m = F_point_mod1(th_m, t_m, div_t4=True)
    K = 22
    lip_th = arb(0)
    lip_t = arb(0)
    fact = arb(24)
    t2_max = t_max * t_max
    t_pow_max = arb(1)
    for k in range(2, K):
        a1 = arb(1) + arb(2 * k - 1) * th_b
        a2 = arb(1) - th_b
        a3 = arb(1) + th_b
        mk_b = a1.gamma() * (a2.gamma() ** (k - 1)) / (a3.gamma() ** k)
        d1_b = arb(2 * k - 1) * a1.digamma() - arb(k - 1) * a2.digamma() - arb(k) * a3.digamma()
        dmk_abs = abs(mk_b * d1_b).upper()
        p1 = arb(1) / a1 + arb(1) / (a1 * a1)
        p2 = arb(1) / a2 + arb(1) / (a2 * a2)
        p3 = arb(1) / a3 + arb(1) / (a3 * a3)
        d2_abs = (arb((2 * k - 1) ** 2) * p1 + arb(k - 1) * p2 + arb(k) * p3).upper()
        d2mk_abs = (mk_b * (d1_b * d1_b + arb(d2_abs))).upper()
        lip_th += t_pow_max * arb(d2mk_abs) / fact
        if k >= 3:
            lip_t += arb(2 * k - 4) * (t_max ** (2 * k - 5)) * arb(dmk_abs) / fact
        t_pow_max = t_pow_max * t2_max
        fact = fact * arb((2 * k + 1) * (2 * k + 2))
    k_arb = arb(K)
    base_K = ((t2_max / arb(2)) ** (K - 2)) / (arb(4) * (k_arb + arb(1)).gamma())
    tail_dth = arb(400) * (k_arb * k_arb) * (((k_arb + arb(2)).log() + arb(1)) ** 2) * base_K
    tail_dt = arb(192) * (k_arb * k_arb) * ((k_arb + arb(2)).log() + arb(1)) * base_K
    rad = (lip_th + tail_dth) * d_th + (lip_t + tail_dt) * d_t
    return val_m + arb(0, rad.upper())


def F_enclose_int_mod1(th_lo, th_hi, t_lo, t_hi):
    th_m = (th_lo + th_hi) / arb(2)
    t_m = (t_lo + t_hi) / arb(2)
    d_th = (th_hi - th_lo) / arb(2)
    d_t = (t_hi - t_lo) / arb(2)
    val_m = F_point_mod1(th_m, t_m, div_t4=False)
    lip_t = arb(1) + arb(4) * t_hi
    lip_th = arb(32) + arb(30) * t_hi + arb(13) * t_hi * t_hi
    rad = lip_t * d_t + lip_th * d_th
    return val_m + arb(0, rad.upper())


def run_module_1():
    t0 = time.time()
    th_lo = Q(50, 101)
    th_hi = Q(1, 2)
    C1, C2 = certify_ibp_C1_C2(arb(2), Q(101, 50))

    N_th0 = 4
    pos0_min = arb(100)
    B_max = arb(0)
    min_tilde_phi_26 = arb(100)
    for it in range(N_th0):
        a_th = th_lo + (th_hi - th_lo) * arb(it) / arb(N_th0)
        b_th = th_lo + (th_hi - th_lo) * arb(it + 1) / arb(N_th0)
        s0 = arb(0)
        N0 = 10
        for j in range(N0):
            ta = arb(j) / arb(N0)
            tb = arb(j + 1) / arb(N0)
            v4 = F_div_t4_enclose_mod1(a_th, b_th, ta, tb)
            assert v4 > arb(0)
            s0 += v4 * (tb ** 3 - ta ** 3) / arb(3)
            val_u = v4 * (tb ** 4)
            low_phi = (-tb * tb / arb(2)).exp() - val_u * (th_hi - th_lo)
            min_tilde_phi_26 = arb_min(min_tilde_phi_26, low_phi)
            B_max = arb_max(B_max, val_u)
        pos0_min = arb_min(pos0_min, s0)

    N_th = 16
    pos1_min = arb(100)
    neg1_max = arb(0)
    for it in range(N_th):
        a_th = th_lo + (th_hi - th_lo) * arb(it) / arb(N_th)
        b_th = th_lo + (th_hi - th_lo) * arb(it + 1) / arb(N_th)
        s1 = arb(0)
        N1 = 32
        for j in range(N1):
            ta = arb(1) + Q(8, 5) * arb(j) / arb(N1)
            tb = arb(1) + Q(8, 5) * arb(j + 1) / arb(N1)
            val = F_enclose_int_mod1(a_th, b_th, ta, tb)
            assert val > arb(0)
            s1 += val * (arb(1) / ta - arb(1) / tb)
            low_phi = (-tb * tb / arb(2)).exp() - val * (th_hi - th_lo)
            min_tilde_phi_26 = arb_min(min_tilde_phi_26, low_phi)
            B_max = arb_max(B_max, val)
        pos1_min = arb_min(pos1_min, s1)
        s2 = arb(0)
        N2 = 64
        for j in range(N2):
            ta = Q(13, 5) + Q(12, 5) * arb(j) / arb(N2)
            tb = Q(13, 5) + Q(12, 5) * arb(j + 1) / arb(N2)
            val = F_enclose_int_mod1(a_th, b_th, ta, tb)
            assert val > arb(0)
            s2 += val * (arb(1) / ta - arb(1) / tb)
            B_max = arb_max(B_max, val)
        neg1_max = arb_max(neg1_max, s2)

    pos_min = pos0_min + pos1_min
    p_factor = Q(101, 25)
    tail_max = p_factor * (C1 / arb(50) + C2 / arb(375))
    B_tail_at_5 = p_factor * (C1 / arb(5) + C2 / arb(25))
    B_all = arb_max(B_max, B_tail_at_5)
    y_cut = B_all * (th_hi - th_lo) + (-arb(25) / arb(2)).exp()
    margin = pos_min - neg1_max - tail_max
    assert margin > arb(0)
    assert min_tilde_phi_26 > y_cut
    dt = time.time() - t0
    print(
        f"[MOD 1 PASS] p in (2, 2.02]: C1<={C1.upper().str(5, radius=False)}, "
        f"C2<={C2.upper().str(5, radius=False)}, margin>={margin.lower().str(5, radius=False)}, "
        f"min_phi(2.6)>={min_tilde_phi_26.lower().str(5, radius=False)} > y_cut<={y_cut.upper().str(5, radius=False)} ({int(dt)}s)"
    )
    return {
        "module": 1,
        "theta_interval": ["50/101", "1/2"],
        "C1_upper": C1.upper().str(8, radius=False),
        "C2_upper": C2.upper().str(8, radius=False),
        "margin_lower": margin.lower().str(8, radius=False),
        "elapsed_s": int(dt),
    }


# =============================================================================
# MODULE 2: NEAR-GAUSSIAN DIRECT REGIME p in [2.02, 2.25], theta in [4/9, 50/101]
# =============================================================================

def run_module_2():
    t0 = time.time()
    th_lo_all = Q(4, 9)
    th_hi_all = Q(50, 101)
    C1, C2 = certify_ibp_C1_C2(Q(101, 50), Q(9, 4))

    T_int = 7
    K_max = 125
    t_pts = (
        [Q(700 + 25 * i, 1000) for i in range(12)]
        + [arb(1) + Q(25 * i, 1000) for i in range(120)]
        + [arb(4) + Q(50 * i, 1000) for i in range(61)]
    )
    Nt = len(t_pts) - 1

    N_init = 24
    slabs = [
        (th_lo_all + (th_hi_all - th_lo_all) * arb(i) / arb(N_init),
         th_lo_all + (th_hi_all - th_lo_all) * arb(i + 1) / arb(N_init))
        for i in range(N_init)
    ]

    checked = 0
    min_J_overall = arb(100)
    while slabs:
        th_lo, th_hi = slabs.pop()
        th_m = (th_lo + th_hi) / arb(2)
        d_th = (th_hi - th_lo) / arb(2)
        th_b = th_lo.union(th_hi)
        p_hi = arb(1) / th_lo
        eps_hi = p_hi - arb(2)

        t_coeffs = precompute_tilde_phi_coeffs(th_m, K_max)
        M2_b = (arb(1) + arb(3) * th_b).gamma() * (arb(1) - th_b).gamma() / ((arb(1) + th_b).gamma() ** 2)
        M3_b = (arb(1) + arb(5) * th_b).gamma() * ((arb(1) - th_b).gamma() ** 2) / ((arb(1) + th_b).gamma() ** 3)
        t0_sq = Q(49, 100)
        rem_070 = Q(4, 100000)
        if not ((arb(3) - M2_b) / arb(24) - (arb(15) - M3_b) * t0_sq / arb(720) > rem_070):
            slabs.append((th_lo, th_m))
            slabs.append((th_m, th_hi))
            continue

        f_los, f_his, g_los, diff_los, ws = [], [], [], [], []
        max_sec = arb(0)
        min_phi_15 = arb(100)
        ok_main = True
        for j in range(Nt):
            ta, tb = t_pts[j], t_pts[j + 1]
            tm = (ta + tb) / arb(2)
            dt_j = tb - ta
            pm, dpm = eval_tilde_phi_and_deriv(t_coeffs, tm)
            gm = (-tm * tm / arb(2)).exp()
            dgm = -tm * gm
            lip_t = arb(abs(dpm).upper()) + dt_j / arb(2)
            lip_th = arb(6) + arb(3) * tb
            rad = lip_th * d_th + lip_t * (dt_j / arb(2))
            pb = pm + arb(0, rad.upper())
            f_lo = arb(pb.lower())
            f_hi = arb(abs(pb).upper())
            g_lo = (-tb * tb / arb(2)).exp()
            lip_diff_t = arb(abs(dgm - dpm).upper()) + dt_j
            diff_b = (gm - pm) + arb(0, (lip_diff_t * (dt_j / arb(2)) + lip_th * d_th).upper())
            w_j = arb(1) / ta - arb(1) / tb
            f_los.append(f_lo)
            f_his.append(f_hi)
            g_los.append(g_lo)
            diff_los.append(arb(diff_b.lower()))
            ws.append(w_j)
            if ta >= Q(18, 10):
                max_sec = arb_max(max_sec, f_hi)
            if tb <= Q(15, 10):
                min_phi_15 = arb_min(min_phi_15, f_lo)
            if tb <= Q(18, 10):
                if not (pb > arb(0) and diff_b > arb(0)):
                    ok_main = False

        tail_val = (
            eps_hi * (C1 / arb(2 * T_int * T_int) + C2 / arb(3 * T_int * T_int * T_int))
            + (-arb(T_int * T_int) / arb(2)).exp() / arb(T_int)
        )
        tail_sup = (-arb(T_int * T_int) / arb(2)).exp() + eps_hi * (C1 / arb(T_int) + C2 / arb(T_int * T_int))
        y_top = arb_max(max_sec, tail_sup)
        if not ok_main or not (min_phi_15 > y_top):
            assert (th_hi - th_lo) > Q(1, 1000000)
            slabs.append((th_lo, th_m))
            slabs.append((th_m, th_hi))
            continue

        Ny = 40
        dy = y_top / arb(Ny)
        slab_min_J = arb(100)
        for iy in range(Ny):
            ya = dy * arb(iy)
            yb = dy * arb(iy + 1)
            s = arb(0)
            for j in range(Nt):
                ga, fa = g_los[j], f_his[j]
                if f_los[j] >= yb and ga >= yb:
                    s += diff_los[j] * ws[j]
                else:
                    va = (ga - ya if ga > ya else arb(0)) - (fa - ya if fa > ya else arb(0))
                    vb = (ga - yb if ga > yb else arb(0)) - (fa - yb if fa > yb else arb(0))
                    s += (va if va < vb else vb) * ws[j]
            val_lo = s - tail_val
            if val_lo < slab_min_J:
                slab_min_J = val_lo
        if slab_min_J > arb(0):
            checked += 1
            min_J_overall = arb_min(min_J_overall, slab_min_J)
        else:
            assert (th_hi - th_lo) > Q(1, 100000)
            slabs.append((th_lo, th_m))
            slabs.append((th_m, th_hi))

    dt = time.time() - t0
    print(
        f"[MOD 2 PASS] p in [2.02, 2.25]: {checked} slabs certified, "
        f"min tilde_J_p >= {min_J_overall.lower().str(5, radius=False)} ({int(dt)}s)"
    )
    return {
        "module": 2,
        "theta_interval": ["4/9", "50/101"],
        "slabs": checked,
        "min_J_lower": min_J_overall.lower().str(8, radius=False),
        "elapsed_s": int(dt),
    }


# =============================================================================
# MODULE 3: SMALL-WEIGHT CASE 1 (s_1 <= 1/2) FOR ALL p in [2.25, 60]
# =============================================================================

def build_u_grid_mod3(T_int):
    pts = (
        [Q(20 + 4 * i, 1000) for i in range(145)]
        + [Q(60 + i, 100) for i in range(140)]
        + [Q(200 + 2 * i, 100) for i in range(100)]
        + [arb(4) + Q(5 * i, 100) for i in range((T_int - 4) * 20 + 1)]
    )
    return pts


def _mod3_worker(task):
    ctx.dps = 35
    name, a_num, a_den, b_num, b_den, reg, T_int, y_top_num, y_top_den = task
    u_pts = build_u_grid_mod3(T_int)
    Nu = len(u_pts) - 1
    K_max = (T_int * T_int * 5) // 4 + 30
    y_top = Q(y_top_num, y_top_den)
    slabs = [(Q(a_num, a_den), Q(b_num, b_den))]
    checked = 0
    min_I_w = arb(100)
    min_mid_w = arb(100)
    min_top_w = arb(100)
    n_br1 = 0
    n_br2 = 0
    min_br2_w = arb(100)

    while slabs:
        th_lo, th_hi = slabs.pop()
        th_m = (th_lo + th_hi) / arb(2)
        d_th = (th_hi - th_lo) / arb(2)
        th_b = th_lo.union(th_hi)
        cp_b, I0_b, _ = get_cp_and_I0(th_b, reg)
        cp_lo = arb(cp_b.lower())
        cp_hi = arb(cp_b.upper())
        gam0 = (arb(1) - th_b).gamma()
        m2_b = (arb(1) + th_b).gamma() / gam0
        m4_b = (arb(1) + arb(3) * th_b).gamma() / gam0

        coeffs, _ = precompute_phi_coeffs(th_m, K_max)
        assert arb(3) * m2_b * m2_b - m4_b > Q(1, 10)

        f2_los, g2_his, ws, phi_bs, f_his = [], [], [], [], []
        sec_meas_top = arb(0)
        max_sec_15_T = arb(0)
        u1_010_lo = arb(100)
        for j in range(Nu):
            ua, ub = u_pts[j], u_pts[j + 1]
            um = (ua + ub) / arb(2)
            du = ub - ua
            phi_m = eval_phi_point(coeffs, um)
            lip_u = ub if ub < arb(1) else arb(1)
            l1 = arb(7) + arb(2) * ub
            l2 = arb(3) * ub * ub + (ub ** 4) / arb(2)
            lip_th = l2 if l2 < l1 else l1
            rad = lip_th * d_th + lip_u * (du / arb(2))
            phi_b = phi_m + arb(0, rad.upper())
            if phi_b.contains(arb(0)):
                f2_lo = arb(0)
            else:
                m_abs = abs(phi_b).lower()
                f2_lo = arb(m_abs) * arb(m_abs)
            f_hi = arb(abs(phi_b).upper())
            g2_hi = (-arb(2) * cp_lo * ua * ua).exp()
            w_j = arb(1) / ua - arb(1) / ub
            f2_los.append(f2_lo)
            g2_his.append(g2_hi)
            ws.append(w_j)
            phi_bs.append(phi_b)
            f_his.append(f_hi)
            if ua >= Q(3, 2):
                max_sec_15_T = arb_max(max_sec_15_T, f_hi)
                if f_hi > y_top:
                    sec_meas_top += w_j
            if ua <= arb(4) and arb(phi_b.lower()) <= Q(1, 10) and ua < u1_010_lo:
                u1_010_lo = ua

        # [G2] Lower-side control on the main lobe: on every u-cell inside [1/50, 3/2]
        # the certified enclosure satisfies phi_p > -y_floor (on [0, 1/50], phi_p >= 1 - m2 u^2/2 > 0
        # analytically). y_floor = y_top in 3A and y_floor = sec_all in 3B/3C (set below).
        def main_lobe_lower_ok(y_floor):
            for j in range(Nu):
                if u_pts[j + 1] <= Q(3, 2) and not (phi_bs[j] > -y_floor):
                    return False
            return True

        if name == "3A":
            one_m_y = arb(1) - y_top
            disc = (m2_b * m2_b / arb(4) - m4_b * one_m_y / arb(6)).sqrt()
            c_u1 = (m2_b / arb(2) + disc) / arb(2)
            main_lo = (c_u1.sqrt() - cp_hi.sqrt()) / one_m_y.sqrt()
            sec_hi = sec_meas_top + arb(1) / arb(T_int)
            top_margin = main_lo - sec_hi
            # [G2] No re-crossing on (u_1(y), 3/2): phi_p'(u) <= -m2 u + m4 u^3 / 6 < 0 whenever
            # u^2 < 6 m2 / m4, so 6 m2 / m4 > 9/4 makes phi_p strictly decreasing on (0, 3/2];
            # together with phi_p > -y_top on [0, 3/2] this gives
            # {|phi_p| > y} cap (0, 3/2) = (0, u_1(y)) for every y in [y_top, 1).
            mono_ok = (arb(6) * m2_b / m4_b) > Q(9, 4)
            lower_ok = main_lobe_lower_ok(y_top)
            top_ok = (top_margin > arb(0)) and mono_ok and lower_ok
            y_hi_check = y_top
        else:
            ibp_hi = two_Mg_upper(th_b) / arb(T_int)
            sec_all = arb_max(max_sec_15_T, ibp_hi)
            tay_ok = (arb(3) * m2_b * m2_b - m4_b) / arb(24) - (m2_b ** 3) * Q(2025, 10000) / arb(48) > arb(0)
            # [G2] Fixed point for sec_all: on every u-cell of [0.44, 3/2] where the Gaussian
            # upper bound exp(-c_* u_a^2) is <= sec_all, require |phi_p| <= sec_all; if violated,
            # raise sec_all and repeat. On termination:
            #   (i)  sup_{u >= 3/2} |phi_p| <= sec_all,
            #   (ii) |phi_p| <= sec_all on every cell of [0.44, 3/2] with exp(-c_* u_a^2) <= sec_all,
            #   (iii) exp(-c_* u^2) > phi_p on every other cell of [0.44, 3/2] (certified below).
            fix_ok = False
            for _ in range(8):
                extra = arb(0)
                for j in range(Nu):
                    ua, ub = u_pts[j], u_pts[j + 1]
                    if ua >= Q(44, 100) and ub <= Q(3, 2):
                        if not ((-cp_lo * ua * ua).exp() > sec_all):
                            extra = arb_max(extra, f_his[j])
                if extra <= sec_all:
                    fix_ok = True
                    break
                sec_all = arb(extra.upper())
            main_mid_ok = fix_ok
            for j in range(Nu):
                if not main_mid_ok:
                    break
                ua, ub = u_pts[j], u_pts[j + 1]
                if ua >= Q(44, 100) and ub <= Q(3, 2):
                    g_hi_j = (-cp_lo * ua * ua).exp()
                    if g_hi_j > sec_all:
                        um = (ua + ub) / arb(2)
                        du_j = ub - ua
                        phi_m, dphi_m = eval_phi_and_dphi(coeffs, um)
                        gm = (-cp_hi * um * um).exp()
                        dgm = -arb(2) * cp_hi * um * gm
                        l1 = arb(7) + arb(2) * ub
                        l2 = arb(3) * ub * ub + (ub ** 4) / arb(2)
                        lip_th = l2 if l2 < l1 else l1
                        rad_diff = (arb(abs(dgm - dphi_m).upper()) + du_j) * (du_j / arb(2)) + lip_th * d_th
                        if not ((gm - phi_m) > rad_diff):
                            main_mid_ok = False
                            break
            # [G2] Lower side: phi_p > -sec_all on [0, 3/2].
            lower_ok = main_lobe_lower_ok(sec_all)
            top_margin = y_top - sec_all
            top_ok = tay_ok and main_mid_ok and lower_ok and (top_margin > arb(0))
            y_hi_check = arb_min(y_top, sec_all + Q(1, 100))

        g_tail = (-arb(2) * cp_lo * arb(T_int * T_int)).exp() / arb(2 * T_int)
        y_lo_all = Q(1, 10)
        Ny = 85
        dy = (y_hi_check - y_lo_all) / arb(Ny)
        slab_min_I = arb(100)
        slab_mid_I = arb(100)
        # [G3] Mid band [A, B] := [2/5, min(3/5, y_hi)]; every y-cell meeting [A, B] is included,
        # so slab_mid_I <= inf_{y in [A, B]} I_p(y), and the small-y weighting uses log(B / A).
        mid_A = Q(2, 5)
        mid_B = arb(arb_min(Q(3, 5), y_hi_check).lower())
        for iy in range(Ny):
            ya = y_lo_all + dy * arb(iy)
            yb = y_lo_all + dy * arb(iy + 1)
            ya2 = ya * ya
            yb2 = yb * yb
            s = arb(0)
            for j in range(Nu):
                fa, ga = f2_los[j], g2_his[j]
                da = (fa if fa < ya2 else ya2) - (ga if ga < ya2 else ya2)
                db = (fa if fa < yb2 else yb2) - (ga if ga < yb2 else yb2)
                s += (da if da < db else db) * ws[j]
            val_lo = arb(I0_b.lower()) + s / arb(2) - g_tail
            if val_lo < slab_min_I:
                slab_min_I = val_lo
            if (not (yb <= mid_A)) and (not (ya >= mid_B)):
                if val_lo < slab_mid_I:
                    slab_mid_I = val_lo

        # [G3] Small-y branch selection. Branch 1 needs I_p(0) > 1/(200 u_1(0.1)). Branch 2 (the
        # weighted fallback) uses only I_p(0) >= 0, which holds on EVERY slab (3A, 3B, 3C) by
        # Proposition 2.2, so it is applied uniformly whenever branch 1 is not available.
        if arb(I0_b.lower()) > Q(1, 100) / (arb(2) * u1_010_lo):
            small_y_ok = u1_010_lo > arb(1)
            branch = 1
        else:
            mid_ok = mid_B > mid_A
            small_y_lhs = slab_mid_I * arb(100) * (mid_B / mid_A).log() if mid_ok else arb(-1)
            small_y_rhs = arb(1) / (arb(4) * u1_010_lo)
            small_y_ok = mid_ok and (u1_010_lo > arb(1)) and (slab_mid_I < arb(50)) and (small_y_lhs > small_y_rhs)
            branch = 2

        if top_ok and (slab_min_I > arb(0)) and small_y_ok:
            checked += 1
            min_I_w = arb_min(min_I_w, slab_min_I)
            min_mid_w = arb_min(min_mid_w, slab_mid_I)
            min_top_w = arb_min(min_top_w, top_margin)
            if branch == 1:
                n_br1 += 1
            else:
                n_br2 += 1
                min_br2_w = arb_min(min_br2_w, small_y_lhs - small_y_rhs)
        else:
            assert (th_hi - th_lo) > Q(1, 200000), (
                f"Mod 3 ({name}) failed at th={th_m}: top_ok={top_ok}, min_I={slab_min_I}"
            )
            slabs.append((th_lo, th_m))
            slabs.append((th_m, th_hi))

    return (
        name,
        checked,
        min_I_w.lower().str(12, radius=False),
        min_mid_w.lower().str(12, radius=False),
        min_top_w.lower().str(12, radius=False),
        n_br1,
        n_br2,
        min_br2_w.lower().str(12, radius=False),
    )


def run_module_3(n_workers):
    t0 = time.time()
    subregimes = [
        ("3A", Fraction(1, 60), Fraction(1, 8), "szarek", 14, 95, 100, 60),
        ("3B", Fraction(1, 8), Fraction(1, 4), "szarek", 14, 90, 100, 40),
        ("3C", Fraction(1, 4), Fraction(4, 9), "gauss", 10, 90, 100, 56),
    ]
    tasks = []
    for name, fa, fb, reg, T_int, yn, yd, n_init in subregimes:
        for i in range(n_init):
            xa = fa + (fb - fa) * Fraction(i, n_init)
            xb = fa + (fb - fa) * Fraction(i + 1, n_init)
            tasks.append((name, xa.numerator, xa.denominator, xb.numerator, xb.denominator, reg, T_int, yn, yd))

    counts = {"3A": 0, "3B": 0, "3C": 0}
    br1 = {"3A": 0, "3B": 0, "3C": 0}
    br2 = {"3A": 0, "3B": 0, "3C": 0}
    br2_margin = {"3A": arb(100), "3B": arb(100), "3C": arb(100)}
    min_I_all = arb(100)
    min_mid_all = arb(100)
    min_top_all = arb(100)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, cnt, sI, sM, sT, nb1, nb2, sB2 in ex.map(_mod3_worker, tasks):
            counts[name] += cnt
            br1[name] += nb1
            br2[name] += nb2
            br2_margin[name] = arb_min(br2_margin[name], arb(sB2))
            min_I_all = arb_min(min_I_all, arb(sI))
            min_mid_all = arb_min(min_mid_all, arb(sM))
            min_top_all = arb_min(min_top_all, arb(sT))

    total_slabs = counts["3A"] + counts["3B"] + counts["3C"]
    dt = time.time() - t0
    print(
        f"[MOD 3 PASS] p in [2.25, 60] (3A={counts['3A']}, 3B={counts['3B']}, 3C={counts['3C']}, total={total_slabs}): "
        f"min_I>={min_I_all.lower().str(5, radius=False)}, min_mid_I>={min_mid_all.lower().str(5, radius=False)}, "
        f"min_top>={min_top_all.lower().str(5, radius=False)} ({int(dt)}s)"
    )
    for name in ("3A", "3B", "3C"):
        msg = br2_margin[name].lower().str(5, radius=False) if br2[name] > 0 else "n/a"
        print(f"  [MOD {name}] small-y branch 1 (I_p(0) > 1/(200 u_1)): {br1[name]} slabs; "
              f"branch 2 (weighted fallback, I_p(0) >= 0): {br2[name]} slabs, min(lhs - rhs) >= {msg}")
    return {
        "module": 3,
        "theta_interval": ["1/60", "4/9"],
        "slabs_3A": counts["3A"],
        "slabs_3B": counts["3B"],
        "slabs_3C": counts["3C"],
        "slabs": total_slabs,
        "min_I_lower": min_I_all.lower().str(8, radius=False),
        "min_mid_I_lower": min_mid_all.lower().str(8, radius=False),
        "min_top_margin_lower": min_top_all.lower().str(8, radius=False),
        "small_y_branch1_slabs": br1,
        "small_y_branch2_slabs": br2,
        "small_y_branch2_margin_lower": {
            k: (v.lower().str(8, radius=False) if br2[k] > 0 else None) for k, v in br2_margin.items()
        },
        "elapsed_s": int(dt),
    }


# =============================================================================
# MODULE 4 HELPERS: EXCESS LEMMAS + G_p R-FACTORIZATION + BOUND 0/1/2
# =============================================================================

def certify_closed_form_excess(th_lo, th_hi, tau_star):
    th_b = th_lo.union(th_hi)
    p_b = arb(1) / th_b
    p_lo = arb(1) / th_hi
    p_hi = arb(1) / th_lo
    gam = (arb(1) - th_b).gamma()
    m2 = (arb(1) + th_b).gamma() / gam
    target = arb(2) ** (th_b - Q(1, 2))

    lo_r = arb(0)
    hi_r = Q(9, 10)
    for _ in range(30):
        mid_r = (lo_r + hi_r) / arb(2)
        lhs = ((arb(1) - tau_star) ** (p_hi / arb(2))) * (
            ((arb(1) + mid_r) ** (p_lo / arb(2)) + (arb(1) - mid_r) ** (p_lo / arb(2))) / arb(2)
        )
        if lhs > arb(1):
            hi_r = mid_r
        else:
            lo_r = mid_r
    r_max = arb(hi_r.upper())
    assert ((arb(1) - tau_star) ** (p_hi / arb(2))) * (
        ((arb(1) + r_max) ** (p_lo / arb(2)) + (arb(1) - r_max) ** (p_lo / arb(2))) / arb(2)
    ) > arb(1)

    prod_lo = ((arb(1) - tau_star) / arb(2)) * (arb(1) - r_max * r_max).sqrt()
    two_prod_lo = arb(2) * prod_lo
    c0_lo = (
        (arb(2) * p_b * (arb(2) - arb(3) * th_b).gamma() / (gam * gam))
        * (two_prod_lo ** (p_b - arb(2)))
        * (arb(2) ** (arb(3) * th_b - Q(3, 2)))
    )
    L2_sq = (
        (p_b * (arb(2) * p_b * p_b - arb(5) * p_b + arb(1)) / (arb(4) * gam * gam))
        * (arb(2) ** (arb(5) * th_b - arb(2)))
        * (arb(2) - arb(5) * th_b).gamma()
    )
    c2_hi = L2_sq / (prod_lo ** Q(3, 2))
    gain = (gam / arb(2)) * (c0_lo * m2 / arb(2) - c2_hi * tau_star * m2 * m2 / arb(4))
    loss = target / (arb(2) * (arb(1) - tau_star).sqrt())
    return gain - loss


def precompute_v_quad(th_lo, th_hi, Nv=64, y_max=16):
    th_b = th_lo.union(th_hi)
    gam0_hi = arb(((arb(1) - th_b).gamma()).upper())
    s_lo_pt = arb(1) - th_lo
    s_hi_pt = arb(1) - th_hi
    N1 = Nv // 2
    N2 = Nv - N1
    y_grid = [Q(k ** 4, N1 ** 4) for k in range(N1)] + [
        arb(1) + arb(y_max - 1) * Q(k ** 2, N2 ** 2) for k in range(N2 + 1)
    ]
    p_lo, z_lo, z_hi = [], [], []
    for k in range(Nv):
        ya = y_grid[k]
        yb = y_grid[k + 1]
        if k < N1:
            g_a = arb(0) if k == 0 else ya.gamma_lower(s_lo_pt)
            g_b = yb.gamma_lower(s_lo_pt)
            pk = (g_b - g_a) / gam0_hi
            zl = arb(0) if k == 0 else arb((ya ** th_hi).lower())
            zh = arb((yb ** th_lo).upper())
        else:
            g_a = ya.gamma_lower(s_hi_pt)
            g_b = yb.gamma_lower(s_hi_pt)
            pk = (g_b - g_a) / gam0_hi
            zl = arb((ya ** th_lo).lower())
            zh = arb((yb ** th_hi).upper())
        p_lo.append(arb(pk.lower()))
        z_lo.append(zl)
        z_hi.append(zh)
    return p_lo, z_lo, z_hi


def eval_Phi_and_slope_lo(p_lo, z_lo, z_hi, a1_lo, a1_hi, a2_lo, a2_hi, knots):
    """Exact integer-scaled lower bound on P(w) = Phi(w) + tilde_Phi(w) and S(w) = Phi'(w) + tilde_Phi'(w).
    Uses pure Python int arithmetic (30x faster than arb inside the Nv^2 loop, 100% rigorous floor/ceil,
    strict AST (0, 0, 0)).
    """
    Nv = len(p_lo)
    M = len(knots)
    S_P = 1 << 30
    S_Z = 1 << 20
    S_P_arb = arb(S_P)
    S_Z_arb = arb(S_Z)
    p_int = [max(0, arb_int_floor(p_lo[i] * S_P_arb)) for i in range(Nv)]
    u1_lo = [arb_int_floor(a1_lo * z_lo[i] * S_Z_arb) for i in range(Nv)]
    u1_hi = [arb_int_ceil(a1_hi * z_hi[i] * S_Z_arb) for i in range(Nv)]
    u2_lo = [arb_int_floor(a2_lo * z_lo[j] * S_Z_arb) for j in range(Nv)]
    u2_hi = [arb_int_ceil(a2_hi * z_hi[j] * S_Z_arb) for j in range(Nv)]
    w_int = [arb_int_floor(wk * S_Z_arb) for wk in knots]
    w_max = w_int[-1]

    P_int = [0] * M
    S_int = [0] * M
    j_start = 0
    for i in range(Nv):
        pi = p_int[i]
        if pi == 0:
            continue
        x1_lo = u1_lo[i]
        x1_hi = u1_hi[i]
        lo_cut = x1_hi - w_max
        hi_cut = x1_lo + w_max
        while j_start < Nv and u2_lo[j_start] < lo_cut:
            j_start += 1
        for j in range(j_start, Nv):
            u2h = u2_hi[j]
            if u2h > hi_cut:
                break
            d1 = x1_hi - u2_lo[j]
            if d1 < 0:
                d1 = -d1
            d2 = x1_lo - u2h
            if d2 < 0:
                d2 = -d2
            D_hi = d1 if d1 >= d2 else d2
            if D_hi >= w_max:
                continue
            w_ij = pi * p_int[j]
            S_hi = x1_hi + u2h
            for m in range(M):
                wk = w_int[m]
                if D_hi < wk:
                    P_int[m] += w_ij * (wk - D_hi)
                    S_int[m] += w_ij
                if S_hi < wk:
                    P_int[m] += w_ij * (wk - S_hi)
                    S_int[m] += w_ij

    denom_P = arb(S_P * S_P * S_Z)
    denom_S = arb(S_P * S_P)
    return [arb(P_int[m]) / denom_P for m in range(M)], [arb(S_int[m]) / denom_S for m in range(M)]


def certify_global_quartic_slab(th_lo, th_hi, tau_lo_band, tau_hi_band, s2_min_cut):
    th_b = th_lo.union(th_hi)
    p_b = arb(1) / th_b
    p_lo = arb(1) / th_hi
    gam0 = (arb(1) - th_b).gamma()
    gam0_lo = arb(gam0.lower())
    m2_b = (arb(1) + th_b).gamma() / gam0
    m2_lo = arb(m2_b.lower())
    m2_hi = arb(m2_b.upper())
    cstar_hi = cstar_upper(th_b)
    v2_ref_hi = arb((arb(2) ** (th_hi - Q(1, 2))).upper())
    ratio_targ = arb_min(
        arb(1),
        arb((((arb(2) * th_b / (arb.pi() * th_b).sin()).sqrt()) * (arb(2) ** (Q(1, 2) - th_b))).upper()),
    )
    s1_max = arb_min(arb((cstar_hi * cstar_hi).upper()), arb(1) - s2_min_cut)

    L2_sq = (
        (p_b * (arb(2) * p_b * p_b - arb(5) * p_b + arb(1)) / (arb(4) * gam0 * gam0))
        * (arb(2) ** (arb(5) * th_b - arb(2)))
        * (arb(2) - arb(5) * th_b).gamma()
    )
    c0_pref = arb(2) * p_b * (arb(2) - arb(3) * th_b).gamma() / (gam0 * gam0)

    p_lo_v, z_lo, z_hi = precompute_v_quad(th_lo, th_hi, Nv=64, y_max=16)
    u_knots = [Q(22, 100), Q(42, 100), Q(68, 100), Q(102, 100), Q(145, 100), Q(200, 100), Q(275, 100)]
    M = len(u_knots)
    rho_min = arb((s2_min_cut / s1_max).sqrt().lower())
    if rho_min >= arb(1):
        return True, arb(1)
    N_rho = 32
    drho = (arb(1) - rho_min) / arb(N_rho)
    P_tab = []
    S_tab = []
    for r in range(N_rho):
        ra = rho_min + drho * arb(r)
        rb = rho_min + drho * arb(r + 1)
        Pr, Sr = eval_Phi_and_slope_lo(p_lo_v, z_lo, z_hi, arb(1), arb(1), arb(ra.lower()), arb(rb.upper()), u_knots)
        P_tab.append(Pr)
        S_tab.append(Sr)

    fracs = [Q(70, 100), Q(55, 100), Q(82, 100), Q(42, 100)]
    boxes = []
    Nt = 6
    Ns = 6
    for it in range(Nt):
        ta = tau_lo_band + (tau_hi_band - tau_lo_band) * arb(it) / arb(Nt)
        tb = tau_lo_band + (tau_hi_band - tau_lo_band) * arb(it + 1) / arb(Nt)
        s1_top = arb_min(s1_max, arb(1) - ta)
        if s1_top <= Q(1, 2):
            continue
        for is1 in range(Ns):
            s1a = Q(1, 2) + (s1_top - Q(1, 2)) * arb(is1) / arb(Ns)
            s1b = Q(1, 2) + (s1_top - Q(1, 2)) * arb(is1 + 1) / arb(Ns)
            boxes.append((ta, tb, s1a, s1b))

    min_m = arb(100)
    min_v2 = arb(100)
    min_exc = arb(100)
    done = 0
    while boxes:
        if done > 2000:
            return False, min_m
        ta, tb, s1a, s1b = boxes.pop()
        s2a = arb(1) - s1b - tb
        s2b = arb(1) - s1a - ta
        if s2b <= s2_min_cut:
            continue
        if s2a < s2_min_cut:
            s2a = s2_min_cut
        s2_at_min = arb_max(arb(0), arb(1) - s1a - tb)
        v2_ratio_lo = ((((arb(2) * s1a) ** (p_lo / arb(2))) + ((arb(2) * s2_at_min) ** (p_lo / arb(2)))) / arb(2)) ** th_hi
        if v2_ratio_lo > ratio_targ:
            done += 1
            min_m = arb_min(min_m, v2_ratio_lo - ratio_targ)
            min_v2 = arb_min(min_v2, v2_ratio_lo - ratio_targ)
            continue

        a1_lo, a1_hi = arb(s1a.sqrt().lower()), arb(s1b.sqrt().upper())
        a2_lo, a2_hi = arb(s2a.sqrt().lower()), arb(s2b.sqrt().upper())
        rho_lo = arb((a2_lo / a1_hi).lower())
        rho_hi = arb_min(arb(1), arb((a2_hi / a1_lo).upper()))
        r0 = max(0, min(N_rho - 1, arb_int_floor((rho_lo - rho_min) / drho)))
        r1 = max(0, min(N_rho - 1, arb_int_ceil((rho_hi - rho_min) / drho) - 1))
        if r1 < r0:
            r1 = r0

        prod_lo = a1_lo * a2_lo
        sum_p_hi = arb_min(cstar_hi ** p_b, (s1b ** (p_b / arb(2))) + (s2b ** (p_b / arb(2))))
        c0_lo = arb((c0_pref * (prod_lo ** (p_b - arb(2))) / (sum_p_hi ** (arb(2) - arb(3) * th_b))).lower())
        c2_hi = arb((L2_sq / (prod_lo ** Q(3, 2))).upper())

        knots = [a1_hi * uk for uk in u_knots]
        P_lo = []
        S_lo = []
        for k in range(M):
            pk = P_tab[r0][k]
            sk = S_tab[r0][k]
            for r in range(r0 + 1, r1 + 1):
                if P_tab[r][k] < pk:
                    pk = P_tab[r][k]
                if S_tab[r][k] < sk:
                    sk = S_tab[r][k]
            pk = a1_hi * pk
            wk = knots[k]
            p_tay = c0_lo * wk * wk / arb(2) - c2_hi * (wk ** 4) / arb(12)
            s_tay = c0_lo * wk - c2_hi * (wk ** 3) / arb(3)
            if p_tay > pk:
                pk = p_tay
            if s_tay > sk:
                sk = s_tay
            P_lo.append(pk)
            S_lo.append(sk)

        best_m = arb(-100)
        for frac in fracs:
            alpha = frac * (c0_lo / arb(2))
            beta = arb_max(arb(0), c2_hi / arb(12) - (c0_lo / arb(2) - alpha) / (knots[0] * knots[0]))
            for k in range(M):
                wk = knots[k]
                u_hi = arb(1) / wk
                u_lo = arb(1) / knots[k + 1] if k + 1 < M else arb(0)
                Pk = P_lo[k]
                Sk = S_lo[k]
                A_neg = wk * Sk - Pk
                v_lo = u_lo * u_lo * (alpha - Sk * u_lo + A_neg * u_lo * u_lo)
                v_hi = u_hi * u_hi * (alpha - Sk * u_hi + A_neg * u_hi * u_hi)
                beta = arb_max(beta, arb(arb_max(v_lo, v_hi).upper()))
                # Interior critical points of q(u) = u^2 (alpha - S u + A u^2), q'(u) = u (2 alpha - 3 S u + 4 A u^2).
                # The positive root giving the local maximum is r_* = 4 alpha / (3 S + sqrt(9 S^2 - 32 A alpha))
                # (rationalised form; valid for A < 0, A = 0 and A > 0 with nonnegative discriminant).
                # If disc < 0 (only possible for A > 0), q is increasing and the endpoints suffice.
                disc = arb(9) * Sk * Sk - arb(32) * A_neg * alpha
                if disc.contains(arb(0)) and A_neg > arb(0):
                    rm_list = [(arb(3) * Sk) / (arb(8) * A_neg)]
                elif disc > arb(0) or disc.contains(arb(0)):
                    rm_list = [(arb(4) * alpha) / (arb(3) * Sk + arb_max(arb(0), disc).sqrt())]
                else:
                    rm_list = []
                for rm in rm_list:
                    if not (rm < u_lo or rm > u_hi):
                        rc = arb_min(u_hi, arb_max(u_lo, rm))
                        vr = rc * rc * (alpha - Sk * rc + A_neg * rc * rc)
                        beta = arb_max(beta, arb(vr.upper()))
            e_a = alpha * m2_lo * ta - arb(3) * beta * m2_hi * m2_hi * ta * ta
            e_b = alpha * m2_lo * tb - arb(3) * beta * m2_hi * m2_hi * tb * tb
            exc_lo = (gam0_lo / arb(2)) * arb_min(e_a, e_b)
            m_val = (v2_ratio_lo + exc_lo / v2_ref_hi) - ratio_targ
            if m_val > best_m:
                best_m = m_val
            if m_val > arb(0):
                break

        if best_m > arb(0):
            done += 1
            min_m = arb_min(min_m, best_m)
            min_exc = arb_min(min_exc, best_m)
        else:
            if (s1b - s1a) >= (tb - ta) and (s1b - s1a) > Q(1, 2000):
                sm = (s1a + s1b) / arb(2)
                boxes.append((ta, tb, s1a, sm))
                boxes.append((ta, tb, sm, s1b))
            elif (tb - ta) > Q(1, 2000):
                tm = (ta + tb) / arb(2)
                boxes.append((ta, tm, s1a, s1b))
                boxes.append((tm, tb, s1a, s1b))
            else:
                return False, best_m
    certify_global_quartic_slab.last_split = (min_v2, min_exc)
    return True, min_m


def certify_strong_induction_slab(th_lo, th_hi, tau_lo_band, tau_hi_band, s2_min_cut):
    th_b = th_lo.union(th_hi)
    p_lo = arb(1) / th_hi
    gam0 = (arb(1) - th_b).gamma()
    gam0_lo = arb(gam0.lower())
    gam0_hi = arb(gam0.upper())
    cstar_hi = cstar_upper(th_b)
    cstar_lo = cstar_lower(th_b)
    v2_ref_hi = arb((arb(2) ** (th_hi - Q(1, 2))).upper())
    s1_max = arb_min(arb((cstar_hi * cstar_hi).upper()), arb(1) - s2_min_cut)

    p_lo_v, z_lo, z_hi = precompute_v_quad(th_lo, th_hi, Nv=64, y_max=16)

    boxes = []
    Nt = 6
    Ns = 4
    for it in range(Nt):
        ta = tau_lo_band + (tau_hi_band - tau_lo_band) * arb(it) / arb(Nt)
        tb = tau_lo_band + (tau_hi_band - tau_lo_band) * arb(it + 1) / arb(Nt)
        s1_top = arb_min(s1_max, arb(1) - ta)
        if s1_top <= Q(1, 2):
            continue
        for is1 in range(Ns):
            s1a = Q(1, 2) + (s1_top - Q(1, 2)) * arb(is1) / arb(Ns)
            s1b = Q(1, 2) + (s1_top - Q(1, 2)) * arb(is1 + 1) / arb(Ns)
            boxes.append((ta, tb, s1a, s1b))

    min_m = arb(100)
    min_v2 = arb(100)
    min_exc = arb(100)
    done = 0
    while boxes:
        if done > 500:
            return False, min_m
        ta, tb, s1a, s1b = boxes.pop()
        s2a = arb(1) - s1b - tb
        s2b = arb(1) - s1a - ta
        if s2b <= s2_min_cut:
            continue
        if s2a < s2_min_cut:
            s2a = s2_min_cut
        s2_at_min = arb_max(arb(0), arb(1) - s1a - tb)
        v2_ratio_lo = ((((arb(2) * s1a) ** (p_lo / arb(2))) + ((arb(2) * s2_at_min) ** (p_lo / arb(2)))) / arb(2)) ** th_hi
        if v2_ratio_lo > arb(1):
            done += 1
            min_m = arb_min(min_m, v2_ratio_lo - arb(1))
            min_v2 = arb_min(min_v2, v2_ratio_lo - arb(1))
            continue
        a1_lo, a1_hi = arb(s1a.sqrt().lower()), arb(s1b.sqrt().upper())
        a2_lo, a2_hi = arb(s2a.sqrt().lower()), arb(s2b.sqrt().upper())
        w_lo = arb((ta.sqrt() * cstar_lo / gam0_hi).lower())
        P_lo, _ = eval_Phi_and_slope_lo(p_lo_v, z_lo, z_hi, a1_lo, a1_hi, a2_lo, a2_hi, [w_lo])
        exc_lo = (gam0_lo / arb(2)) * P_lo[0]
        margin = (v2_ratio_lo + exc_lo / v2_ref_hi) - arb(1)
        if margin > arb(0):
            done += 1
            min_m = arb_min(min_m, margin)
            min_exc = arb_min(min_exc, margin)
        else:
            if (s1b - s1a) >= (tb - ta) and (s1b - s1a) > Q(1, 2000):
                sm = (s1a + s1b) / arb(2)
                boxes.append((ta, tb, s1a, sm))
                boxes.append((ta, tb, sm, s1b))
            elif (tb - ta) > Q(1, 2000):
                tm = (ta + tb) / arb(2)
                boxes.append((ta, tm, s1a, s1b))
                boxes.append((tm, tb, s1a, s1b))
            else:
                return False, margin
    certify_strong_induction_slab.last_split = (min_v2, min_exc)
    return True, min_m


def certify_Gp_on_slab(th_lo, th_hi, tau_cut, T_int, s_max_cap=None):
    th_m = (th_lo + th_hi) / arb(2)
    d_th = (th_hi - th_lo) / arb(2)
    th_b = th_lo.union(th_hi)
    gam0 = (arb(1) - th_b).gamma()
    gam0_lo = arb(gam0.lower())
    m2_b = (arb(1) + th_b).gamma() / gam0
    m4_b = (arb(1) + arb(3) * th_b).gamma() / gam0
    m2_hi = arb(m2_b.upper())
    cstar_hi = cstar_upper(th_b)
    s1_max = arb((cstar_hi * cstar_hi).upper())
    if s1_max <= Q(1, 2):
        return True, arb(1)

    u_step_den = 50
    Nu_tab = (T_int + 1) * u_step_den
    K_max = ((T_int + 1) * (T_int + 1) * 5) // 4 + 28
    coeffs, _ = precompute_phi_coeffs(th_m, K_max)
    c_main = arb((m2_b / arb(2)).lower())

    tab_hi, R_hi = [], []
    M_sec = arb(0)
    h_u = Q(1, 2 * u_step_den)
    for i in range(Nu_tab):
        ua = Q(i, u_step_den)
        ub = Q(i + 1, u_step_den)
        um = (ua + ub) / arb(2)
        pm, dpm = eval_phi_and_dphi(coeffs, um)
        lip_u = ub if ub < arb(1) else arb(1)
        l1 = arb(7) + arb(2) * ub
        l2 = arb(3) * ub * ub + (ub ** 4) / arb(2)
        lip_th = l2 if l2 < l1 else l1
        rad_p = lip_th * d_th + arb(abs(dpm).upper()) * h_u + Q(1, 2) * m2_hi * h_u * h_u
        hi = arb((abs(pm) + rad_p).upper())
        if hi > arb(1):
            hi = arb(1)
        tab_hi.append(hi)
        if ub <= arb(4):
            e_m = (c_main * um * um).exp()
            e_b = (c_main * ub * ub).exp()
            Rm = pm * e_m
            dRm = (dpm + arb(2) * c_main * um * pm) * e_m
            M2 = (m2_hi + arb(4) * c_main * ub * lip_u + arb(2) * c_main + arb(4) * c_main * c_main * ub * ub) * e_b
            r_val = abs(Rm) + arb(abs(dRm).upper()) * h_u + Q(1, 2) * M2 * h_u * h_u + lip_th * d_th * e_b
            if ub <= Q(3, 2) and r_val > arb(1):
                r_val = arb(1)
            R_hi.append(arb(r_val.upper()))
        else:
            R_hi.append(arb(1000))
        if i >= (3 * u_step_den) // 2:
            M_sec = arb_max(M_sec, hi)

    two_Mg_hi = two_Mg_upper(th_b)
    gpp_hi = gpp_L1_upper(th_b) if th_hi < Q(5, 16) else None
    M_sec = arb_min(arb(1), arb_max(M_sec, two_Mg_hi / arb(T_int)))

    M_from = [arb(0)] * (Nu_tab + 1)
    M_from[Nu_tab] = arb_min(arb(1), two_Mg_hi / arb(T_int + 1))
    for i in range(Nu_tab - 1, -1, -1):
        M_from[i] = arb_max(tab_hi[i], M_from[i + 1])

    def lookup_tail_max(u_lo):
        i0 = arb_int_floor(u_lo * arb(u_step_den))
        if i0 < 0:
            i0 = 0
        if i0 >= Nu_tab:
            return arb_min(arb(1), two_Mg_hi / u_lo)
        return arb_min(M_from[i0], two_Mg_hi / u_lo)

    if not ((arb(3) * m2_b * m2_b - m4_b) / arb(24) - (m2_b ** 3) * Q(2025, 10000) / arb(48) > arb(0)):
        return False, arb(-1)
    du_chk = Q(1, 100)
    h_chk = Q(1, 200)
    for i in range(44, 150):
        ua = Q(i, 100)
        ub = Q(i + 1, 100)
        um = (ua + ub) / arb(2)
        pm, dpm = eval_phi_and_dphi(coeffs, um)
        gm = (-c_main * um * um).exp()
        dgm = -arb(2) * c_main * um * gm
        l1 = arb(7) + arb(2) * ub
        l2 = arb(3) * ub * ub + (ub ** 4) / arb(2)
        lip_th = l2 if l2 < l1 else l1
        rad_d = (arb(abs(dgm - dpm).upper()) + du_chk) * h_chk + lip_th * d_th
        if not ((gm - pm) > rad_d):
            return False, arb(-1)
        # Lower side of R <= 1 (i.e. |phi_p| <= exp(-c_main u^2), not only phi_p <= exp(-c_main u^2)):
        # certify phi_p > 0 on [0.44, 1.50] (|phi_p''| <= m2 <= 1); on (0, 0.45], phi_p >= 1 - u^2/2 > 0.
        rad_lo = (arb(abs(dpm).upper()) + du_chk) * h_chk + lip_th * d_th
        if not (pm > rad_lo):
            return False, arb(-1)

    def lookup_max(arr, u_lo, u_hi, oob_val):
        i0 = arb_int_floor(u_lo * arb(u_step_den))
        i1 = arb_int_ceil(u_hi * arb(u_step_den))
        if i0 < 0:
            i0 = 0
        if i1 >= Nu_tab:
            return oob_val
        m = arr[i0]
        for idx in range(i0 + 1, i1 + 1):
            v = arr[idx]
            if v > m:
                m = v
        return m

    t_st = Q(1, 2)
    sq_pc = (arb.pi() * c_main).sqrt()
    sq_c = c_main.sqrt()
    int_0_st = sq_pc * (sq_c * t_st).erf() - (arb(1) - (-c_main * t_st * t_st).exp()) / t_st

    t_grid = [Q(1, 2) + Q(5 * i, 100) for i in range(90)] + [arb(5) + Q(i, 10) for i in range((T_int - 5) * 10 + 1)]
    Nt = len(t_grid) - 1
    wt = [arb(1) / t_grid[j] - arb(1) / t_grid[j + 1] for j in range(Nt)]
    wg = [
        (-c_main * t_grid[j] * t_grid[j]).exp() / t_grid[j]
        - (-c_main * t_grid[j + 1] * t_grid[j + 1]).exp() / t_grid[j + 1]
        - sq_pc * ((sq_c * t_grid[j + 1]).erf() - (sq_c * t_grid[j]).erf())
        for j in range(Nt)
    ]

    s_small = Q(1, 25)
    boxes = []
    Ns1 = 6
    for i1 in range(Ns1):
        a1 = Q(1, 2) + (s1_max - Q(1, 2)) * arb(i1) / arb(Ns1)
        b1 = Q(1, 2) + (s1_max - Q(1, 2)) * arb(i1 + 1) / arb(Ns1)
        s_top = arb(1) - a1 - tau_cut
        if s_max_cap is not None:
            s_top = arb_min(s_top, s_max_cap)
        if s_top <= arb(0):
            continue
        if s_top <= s_small:
            boxes.append((a1, b1, arb(0), s_top, True))
        else:
            boxes.append((a1, b1, arb(0), s_small, True))
            Ns2 = 6
            for i2 in range(Ns2):
                a2 = s_small + (s_top - s_small) * arb(i2) / arb(Ns2)
                b2 = s_small + (s_top - s_small) * arb(i2 + 1) / arb(Ns2)
                boxes.append((a1, b1, a2, b2, False))

    min_margin = arb(100)
    max_boxes = 350
    done = 0
    while boxes:
        if done > max_boxes:
            return False, min_margin
        a1, b1, a2, b2, is_small = boxes.pop()
        if a2 >= arb(1) - a1 - tau_cut:
            continue
        if s_max_cap is not None and a2 >= s_max_cap:
            continue
        b1_eff = arb_min(b1, arb(1) - a2 - tau_cut)
        b2_eff = arb_min(b2, arb(1) - a1 - tau_cut)
        if s_max_cap is not None:
            b2_eff = arb_min(b2_eff, s_max_cap)
        if b1_eff <= a1 or b2_eff <= a2:
            continue
        b1, b2 = b1_eff, b2_eff
        r_lo = arb(1) - b1
        r_hi = arb(1) - a1
        if r_lo <= arb(0):
            continue
        sq_a1, sq_b1, sq_a2, sq_b2 = a1.sqrt(), b1.sqrt(), a2.sqrt(), b2.sqrt()
        alpha_lo = arb_max(arb(1) + tau_cut / b2, r_lo / b2) if b2 > arb(0) else arb(1000)
        alpha_hi = (r_hi / a2) if a2 > arb(0) else arb(1000)

        integ = int_0_st
        for j in range(Nt):
            ta, tb = t_grid[j], t_grid[j + 1]
            p1_hi = lookup_max(tab_hi, sq_a1 * ta, sq_b1 * tb, arb(1))
            if is_small:
                g_bound = (-c_main * r_lo * ta * ta).exp()
                p2_hi = arb_max(g_bound, M_sec ** alpha_lo) if sq_b2 * tb > Q(3, 2) else g_bound
            else:
                p2_hi = lookup_max(tab_hi, sq_a2 * ta, sq_b2 * tb, arb(1)) ** alpha_lo
            prod_hi = p1_hi * p2_hi
            if prod_hi > arb(1):
                prod_hi = arb(1)
            term_direct = (arb(1) - prod_hi) * wt[j]

            R1 = lookup_max(R_hi, sq_a1 * ta, sq_b1 * tb, arb(1000))
            if R1 < arb(100):
                if is_small:
                    R2p = arb(1) if sq_b2 * tb <= Q(3, 2) else arb(1000)
                else:
                    R2 = lookup_max(R_hi, sq_a2 * ta, sq_b2 * tb, arb(1000))
                    R2p = (R2 ** alpha_lo) if R2 <= arb(1) else ((R2 ** alpha_hi) if R2 < arb(100) else arb(1000))
                if R2p < arb(100):
                    integ += arb_max(term_direct, wt[j] - (R1 * R2p) * wg[j])
                else:
                    integ += term_direct
            else:
                integ += term_direct

        t1_box = two_Mg_hi / (arb(2) * sq_a1 * arb(T_int * T_int))
        tail_1 = arb_min(t1_box, gpp_hi / (arb(3) * a1 * arb(T_int * T_int * T_int))) if gpp_hi is not None else t1_box
        if is_small:
            tail_box = arb_max((-c_main * r_lo * arb(T_int * T_int)).exp(), M_sec ** alpha_lo) * tail_1
        else:
            m2_tail = lookup_tail_max(sq_a2 * arb(T_int))
            tail_A = (m2_tail ** alpha_lo) * tail_1
            tail_B = (two_Mg_hi * two_Mg_hi / (arb(3) * sq_a1 * sq_a2 * arb(T_int * T_int * T_int))) * (
                m2_tail ** (alpha_lo - arb(1))
            )
            tail_box = arb_min(tail_A, tail_B)

        tail_contrib = arb_max(arb(0), arb(1) / arb(T_int) - tail_box)
        G_lo = (arb(2) / arb.pi()) * gam0_lo * (integ + tail_contrib)
        margin = G_lo - cstar_hi
        if margin > arb(0):
            done += 1
            min_margin = arb_min(min_margin, margin)
        else:
            if (b1 - a1) >= (b2 - a2) and (b1 - a1) > Q(1, 2000):
                m1 = (a1 + b1) / arb(2)
                boxes.append((a1, m1, a2, b2, is_small))
                boxes.append((m1, b1, a2, b2, is_small))
            elif (b2 - a2) > Q(1, 2000):
                m2 = (a2 + b2) / arb(2)
                boxes.append((a1, b1, a2, m2, is_small))
                boxes.append((a1, b1, m2, b2, False if is_small and m2 >= s_small else is_small))
            else:
                return False, margin
    return True, min_margin


def certify_bound_012_slab(th_lo, th_hi, tau_a, tau_b, N_t=80):
    p_lo = arb(1) / th_hi
    p_hi = arb(1) / th_lo
    targ = arb(2) ** (th_hi - Q(1, 2))
    two_2b = arb(2) ** (arb(2) * th_hi)
    dt = (tau_b - tau_a) / arb(N_t)
    min_m = arb(100)
    for it in range(N_t):
        ta = tau_a + dt * arb(it)
        tb = tau_a + dt * arb(it + 1)
        r0 = two_2b / (arb(1) - tb) - arb(1)
        if r0 > arb(1):
            r0 = arb(1)
        lo_r = arb(0)
        hi_r = r0
        for _ in range(22):
            mr = (lo_r + hi_r) / arb(2)
            lhs = ((arb(1) - tb) ** (p_hi / arb(2))) * (
                ((arb(1) + mr) ** (p_lo / arb(2)) + (arb(1) - mr) ** (p_lo / arb(2))) / arb(2)
            )
            if lhs > arb(1):
                hi_r = mr
            else:
                lo_r = mr
        r_eff = arb_min(r0, arb(hi_r.upper()))
        s1_w = Q(1, 2) * (arb(1) - tb) * (arb(1) + r_eff)
        s2_w = Q(1, 2) * (arb(1) - tb) * (arb(1) - r_eff)
        val = (s1_w.sqrt() + s2_w.sqrt()) / arb(2) + ta.sqrt() / (arb(2) * arb(2).sqrt())
        m = val - targ
        if not (m > arb(0)):
            return False, m
        min_m = arb_min(min_m, m)
    return True, min_m


def _mod4_worker(task):
    """Certify one theta-slab of a Module 4 band; returns per-component minimum margins.

    Component margins (all strictly positive on every accepted slab):
      cf   : closed-form excess, per-unit-tau coefficient  gain - loss  on tau in (0, tau_c]
      gq   : multi-knot global quartic (4B1), normalised ratio margin
             (V2_ratio_lo + exc_lo / 2^{theta_hi - 1/2}) - min(1, L / 2^{theta - 1/2})   (or V2_ratio_lo - target)
      si   : strong-induction Jensen (4B2), normalised ratio margin  V2_ratio_lo + exc_lo / 2^{theta_hi-1/2} - 1
      b012 : Bound 2 absolute margin  (sqrt(s1)+sqrt(s2))/2 + sqrt(tau)/(2 sqrt 2) - 2^{theta_hi - 1/2}
      gp   : G_p absolute margin  G_p_lo - C_*^hi
    """
    ctx.dps = 30
    band, a_num, a_den, b_num, b_den = task
    slabs = [(Q(a_num, a_den), Q(b_num, b_den))]
    cnt = 0
    comp = {}
    tau_c_used = set()

    def upd(key, val):
        comp[key] = arb_min(comp[key], val) if key in comp else val

    while slabs:
        a, b = slabs.pop()
        parts = {}
        ok = True
        m = arb(0)
        if band == "4A":
            ok, m = certify_Gp_on_slab(a, b, arb(0), 10)
            parts["gp"] = m
        elif band == "4B1":
            s_cut = Q(33, 100)
            m1 = certify_closed_form_excess(a, b, Q(2, 100))
            if not (m1 > arb(0)):
                ok, m = False, m1
            else:
                ok3, m3 = certify_Gp_on_slab(a, b, arb(0), 12, s_max_cap=s_cut)
                if not ok3:
                    ok, m = False, m3
                else:
                    ok2, m2 = certify_global_quartic_slab(a, b, Q(2, 100), Q(17, 100), s_cut)
                    ok, m = ok2, m2
                    if ok2:
                        sv, se = certify_global_quartic_slab.last_split
                        parts = {"cf": m1, "gq": m2, "gq_v2": sv, "gq_exc": se, "gp": m3}
        elif band == "4B2":
            s_cut = Q(30, 100)
            tau_sm = arb_min(Q(2, 100), Q(25, 10) * b * b)
            m1 = certify_closed_form_excess(a, b, tau_sm)
            if not (m1 > arb(0)):
                ok, m = False, m1
            else:
                ok3, m3 = certify_Gp_on_slab(a, b, arb(0), 12, s_max_cap=s_cut)
                if not ok3:
                    ok, m = False, m3
                else:
                    ok2, m2 = certify_strong_induction_slab(a, b, tau_sm, Q(20, 100), s_cut)
                    ok, m = ok2, m2
                    if ok2:
                        sv, se = certify_strong_induction_slab.last_split
                        parts = {"cf": m1, "si": m2, "si_v2": sv, "si_exc": se, "gp": m3}
        else:
            if band == "4B3a":
                factors, tau_b, use_gp, n_t = [(3, 1), (25, 10)], Q(34, 100), True, 80
            elif band == "4B3b":
                factors, tau_b, use_gp, n_t = [(3, 1), (22, 10)], Q(36, 100), True, 80
            else:  # 4C
                factors, tau_b, use_gp, n_t = [(3, 1), (22, 10)], Q(38, 100), False, 100
            m1 = None
            tau_c = None
            for fn, fd in factors:
                tau_c = Q(fn, fd) * b * b
                m1 = certify_closed_form_excess(a, b, tau_c)
                if m1 > arb(0):
                    tau_c_used.add(f"{fn}/{fd}")
                    break
            if not (m1 > arb(0)):
                ok, m = False, m1
            else:
                ok2, m2 = certify_bound_012_slab(a, b, tau_c, tau_b, N_t=n_t)
                if not ok2:
                    ok, m = False, m2
                elif use_gp:
                    ok3, m3 = certify_Gp_on_slab(a, b, tau_b, 12)
                    ok, m = ok3, m3
                    parts = {"cf": m1, "b012": m2, "gp": m3}
                else:
                    parts = {"cf": m1, "b012": m2}

        if ok:
            cnt += 1
            for k, v in parts.items():
                upd(k, v)
        else:
            assert (b - a) > Q(1, 200000), f"Mod 4 ({band}) failed at th={(a+b)/2}: {m}"
            mid = (a + b) / arb(2)
            slabs.append((a, mid))
            slabs.append((mid, b))

    return band, cnt, {k: v.lower().str(12, radius=False) for k, v in comp.items()}, sorted(tau_c_used)


def run_module_4(n_workers):
    t0 = time.time()
    band_specs = [
        ("4A",   Fraction(4, 13), Fraction(4, 9),  64),
        ("4B1",  Fraction(1, 6),  Fraction(4, 13), 120),
        ("4B2",  Fraction(1, 16), Fraction(1, 6),  40),
        ("4B3a", Fraction(1, 20), Fraction(1, 16), 12),
        ("4B3b", Fraction(1, 40), Fraction(1, 20), 16),
        ("4C",   Fraction(1, 60), Fraction(1, 40), 10),
    ]
    tasks = []
    for name, fa, fb, n_init in band_specs:
        for i in range(n_init):
            xa = fa + (fb - fa) * Fraction(i, n_init)
            xb = fa + (fb - fa) * Fraction(i + 1, n_init)
            tasks.append((name, xa.numerator, xa.denominator, xb.numerator, xb.denominator))

    counts = {name: 0 for name, _, _, _ in band_specs}
    comps = {name: {} for name, _, _, _ in band_specs}
    tau_c_by_band = {name: set() for name, _, _, _ in band_specs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for band, cnt, cm, tcu in ex.map(_mod4_worker, tasks):
            counts[band] += cnt
            tau_c_by_band[band].update(tcu)
            for k, v in cm.items():
                cur = comps[band].get(k)
                comps[band][k] = arb(v) if cur is None else arb_min(cur, arb(v))

    labels = {
        "cf": "closed-form excess coeff (gain - loss, per unit tau)",
        "gq": "global quartic normalised ratio margin (min of gq_v2, gq_exc)",
        "gq_v2": "4B1 boxes closed by V2/2^(theta-1/2) > min(1, L/2^(theta-1/2)) alone",
        "gq_exc": "4B1 boxes closed by V2 ratio + quartic excess ratio",
        "si": "strong-induction normalised ratio margin (min of si_v2, si_exc)",
        "si_v2": "4B2 boxes closed by V2/2^(theta-1/2) > 1 alone",
        "si_exc": "4B2 boxes closed by V2 ratio + Jensen excess ratio",
        "b012": "Bound 2 absolute margin",
        "gp": "G_p - C_* absolute margin",
    }
    total_slabs = sum(counts.values())
    for name, _, _, _ in band_specs:
        desc = ", ".join(
            f"{k}>={comps[name][k].lower().str(5, radius=False)}" for k in ("cf", "gq", "gq_v2", "gq_exc", "si", "si_v2", "si_exc", "b012", "gp") if k in comps[name]
        )
        extra = f" (tau_c factors used: {sorted(tau_c_by_band[name])})" if tau_c_by_band[name] else ""
        print(f"  [MOD {name} PASS] {counts[name]} slabs: {desc}{extra}")
    dt = time.time() - t0
    print(f"[MOD 4 PASS] p in [2.25, 60]: {total_slabs} total slabs, all component margins > 0 ({int(dt)}s)")
    return {
        "module": 4,
        "theta_interval": ["1/60", "4/9"],
        "slabs_by_band": counts,
        "component_margin_definitions": labels,
        "component_margins_by_band": {
            name: {k: v.lower().str(8, radius=False) for k, v in comps[name].items()} for name in counts
        },
        "tau_c_factor_used_by_band": {name: sorted(v) for name, v in tau_c_by_band.items() if v},
        "slabs": total_slabs,
        "elapsed_s": int(dt),
    }


# =============================================================================
# MODULE 5: ANALYTIC LARGE-p TAIL p in [60, inf), theta in (0, 1/60]
# =============================================================================

def run_module_5():
    t0 = time.time()

    def eval_f_trunc_lo(va, vb):
        lo_z = arb(-2) + vb
        hi_z = arb(2)
        if lo_z >= hi_z:
            return arb(0)
        Nz = 80
        dz = (hi_z - lo_z) / arb(Nz)
        v_b = va.union(vb)
        s = arb(0)
        for k in range(Nz):
            za = lo_z + dz * arb(k)
            zb = lo_z + dz * arb(k + 1)
            z_b = za.union(zb)
            val = (z_b - z_b.exp()).exp() * ((z_b - v_b) - (z_b - v_b).exp()).exp()
            s += arb(val.lower()) * dz
        return s

    f_tr_175 = arb(100)
    for iv in range(35):
        f_tr_175 = arb_min(f_tr_175, eval_f_trunc_lo(Q(iv, 20), Q(iv + 1, 20)))
    assert f_tr_175 > Q(85, 1000)

    th60 = Q(1, 60)
    gam60 = (arb(1) - th60).gamma()
    h_fac = ((-arb(2) * th60).exp() / gam60) ** 2
    r60 = (arb(32) / (arb(3600) * arb(58))).sqrt()
    delta60 = arb(60) * Q(1, 2) * ((arb(1) + r60) / (arb(1) - r60)).log()
    assert delta60 < Q(75, 100)
    scale60 = (Q(1, 2) * (arb(1) + r60)).sqrt() * (arb(2) * th60).exp()
    assert scale60 < Q(75, 100)
    c_g = arb(2) * h_fac * f_tr_175 / Q(75, 100)
    w_c = arb(1) / (arb(2).sqrt() * gam60)
    loss_c = (arb(2) ** (th60 - Q(1, 2))) / (arb(2) * (arb(1) - Q(4, 3600)).sqrt())
    gain_a = arb(60) * (c_g * w_c * w_c / arb(4))
    assert gain_a > loss_c * arb(2)
    t_sw = Q(75, 100) / w_c
    min_b_fac = arb_min((w_c * t_sw - Q(375, 1000)) / (t_sw * t_sw), (w_c * arb(2) - Q(375, 1000)) / arb(4))
    gain_b = arb(60) * Q(1, 2) * c_g * Q(75, 100) * min_b_fac
    assert gain_b > loss_c * arb(2)

    t60_lo = Q(4, 3600)
    t60_hi = Q(42, 100)
    N_tau = 400
    d_tau = (t60_hi - t60_lo) / arb(N_tau)
    target60 = arb(2) ** (th60 - Q(1, 2))
    two_2th60 = arb(2) ** (arb(2) * th60)
    for it in range(N_tau):
        ta = t60_lo + d_tau * arb(it)
        tb = t60_lo + d_tau * arb(it + 1)
        r_hi = two_2th60 / (arb(1) - tb) - arb(1)
        if r_hi > arb(1):
            r_hi = arb(1)
        s1_w = Q(1, 2) * (arb(1) - tb) * (arb(1) + r_hi)
        s2_w = Q(1, 2) * (arb(1) - tb) * (arb(1) - r_hi)
        val = (s1_w.sqrt() + s2_w.sqrt()) / arb(2) + ta.sqrt() / (arb(2) * arb(2).sqrt())
        assert val > target60

    pi = arb.pi()
    Nu_sz = 260
    du_sz = (pi / arb(2)) / arb(Nu_sz)

    def eval_I_and_Ip(a_b):
        s_I = arb(0)
        s_Ip = arb(0)
        for j in range(Nu_sz):
            ua = du_sz * arb(j)
            ub = du_sz * arb(j + 1)
            if j == 0:
                v_hi = a_b / arb(2)
                v_lo = (arb(1) - ub.cos() ** a_b) / (ub.sin() ** 2)
                s_I += v_lo.union(v_hi) * du_sz
                vp_hi = Q(1, 2)
                vp_lo = (-ub.cos().log()) * (ub.cos() ** a_b) / (ub.sin() ** 2)
                s_Ip += vp_lo.union(vp_hi) * du_sz
            elif j == Nu_sz - 1:
                v_lo = arb(1)
                v_hi = (arb(1) - ua.cos() ** a_b) / (ua.sin() ** 2)
                s_I += v_lo.union(v_hi) * du_sz
                vp_lo = arb(0)
                vp_hi = (-ua.cos().log()) * (ua.cos() ** a_b) / (ua.sin() ** 2)
                s_Ip += vp_lo.union(vp_hi) * du_sz
            else:
                v_lo = (arb(1) - ub.cos() ** a_b) / (ub.sin() ** 2)
                v_hi = (arb(1) - ua.cos() ** a_b) / (ua.sin() ** 2)
                s_I += v_lo.union(v_hi) * du_sz
                vp_lo = (-ub.cos().log()) * (ub.cos() ** a_b) / (ub.sin() ** 2)
                vp_hi = (-ua.cos().log()) * (ua.cos() ** a_b) / (ua.sin() ** 2)
                s_Ip += vp_lo.union(vp_hi) * du_sz
        return s_I, s_Ip

    max_F_prime = arb(-100)
    for j in range(75):
        sa = Q(35, 100) + Q(j, 500)
        sb = Q(35, 100) + Q(j + 1, 500)
        s_b = sa.union(sb)
        Iv, Ipv = eval_I_and_Ip(arb(1) / s_b)
        Fp = (arb(2) / pi) * (Iv / (arb(2) * s_b.sqrt()) - Ipv / (s_b * s_b.sqrt()))
        max_F_prime = arb_max(max_F_prime, Fp)
    assert max_F_prime < -Q(150, 1000)

    s_small_sz = Q(1, 100)
    F_small_lo = (arb(2) / pi).sqrt() - (arb(4) / (pi * pi) - Q(1, 3)) * s_small_sz.sqrt() - (arb(2).sqrt() / (arb(3) * pi.sqrt())) * s_small_sz
    c_lin_lo = arb_min((F_small_lo - arb(1) / arb(2).sqrt()) / Q(1, 2), arb(Q(150, 1000).lower()))
    s_grid_sz = [Q(1, 100)]
    cur_s = Q(1, 100)
    while cur_s < Q(35, 100):
        step = cur_s / arb(120)
        if step > Q(1, 500):
            step = Q(1, 500)
        nxt = cur_s + step
        if nxt > Q(35, 100):
            nxt = Q(35, 100)
        s_grid_sz.append(nxt)
        cur_s = nxt
    for j in range(len(s_grid_sz) - 1):
        sa, sb = s_grid_sz[j], s_grid_sz[j + 1]
        Iv_lo, _ = eval_I_and_Ip(arb(1) / sb)
        F_lo = (arb(2) / pi) * sa.sqrt() * arb(Iv_lo.lower())
        c_lin_lo = arb_min(c_lin_lo, (F_lo - arb(1) / arb(2).sqrt()) / (Q(1, 2) - sa))
    assert c_lin_lo > Q(145, 1000)

    sz_gap_c1 = c_lin_lo * (Q(1, 2) - Q(29, 100))
    var_err_60 = ((pi * th60) / (pi * th60).sin() - arb(1)).sqrt()
    shift_60 = (arb(2) ** (th60 - Q(1, 2))) - arb(1) / arb(2).sqrt()
    need_60 = var_err_60 + shift_60
    assert sz_gap_c1 > need_60

    s1_40_max = arb(2) ** (Q(2, 40) - arb(1))
    assert s1_40_max.sqrt() * arb(2) < pi / arb(2)
    s_small_inf = Q(1, 100)
    assert s_small_inf.sqrt() * arb(15) < pi / arb(2)
    int_0_2_inf = (pi / arb(2)).sqrt() * arb(2).sqrt().erf() - (arb(1) - arb(-2).exp()) / arb(2)

    G_inf_lo = arb(100)
    t_inf = [arb(2) + Q(5 * j, 100) for j in range(160)] + [arb(10) + Q(8 * j, 100) for j in range(251)]
    Nt_inf = len(t_inf) - 1
    wt_inf = [arb(1) / t_inf[j] - arb(1) / t_inf[j + 1] for j in range(Nt_inf)]
    tail_inf_lo = (arb(1) - arb(2) / pi) / arb(35)

    for i1 in range(12):
        a1 = Q(1, 2) + (s1_40_max - Q(1, 2)) * arb(i1) / arb(12)
        b1 = Q(1, 2) + (s1_40_max - Q(1, 2)) * arb(i1 + 1) / arb(12)
        s1_b = a1.union(b1)
        r_lo = arb(1) - b1
        sq_s1 = s1_b.sqrt()

        tot = int_0_2_inf + tail_inf_lo
        for j in range(Nt_inf):
            ta, tb = t_inf[j], t_inf[j + 1]
            c1_hi = arb(abs((sq_s1 * ta.union(tb)).cos()).upper())
            if c1_hi > arb(1):
                c1_hi = arb(1)
            p2_hi = (-r_lo * ta * ta / arb(2)).exp() if tb <= arb(15) else arb(1)
            tot += (arb(1) - c1_hi * p2_hi) * wt_inf[j]
        G_inf_lo = arb_min(G_inf_lo, (arb(2) / pi) * tot)

        for i2 in range(48):
            sa = s_small_inf + (Q(12, 100) - s_small_inf) * arb(i2) / arb(48)
            sb = s_small_inf + (Q(12, 100) - s_small_inf) * arb(i2 + 1) / arb(48)
            sq_s = sa.union(sb).sqrt()
            alpha_lo = r_lo / sb
            tot = int_0_2_inf + tail_inf_lo
            for j in range(Nt_inf):
                ta, tb = t_inf[j], t_inf[j + 1]
                t_b = ta.union(tb)
                c1_hi = arb(abs((sq_s1 * t_b).cos()).upper())
                if c1_hi > arb(1):
                    c1_hi = arb(1)
                if tb * sb.sqrt() < pi / arb(2):
                    p2_hi = (-r_lo * ta * ta / arb(2)).exp()
                else:
                    c2_hi = arb(abs((sq_s * t_b).cos()).upper())
                    if c2_hi > arb(1):
                        c2_hi = arb(1)
                    p2_hi = c2_hi ** alpha_lo
                tot += (arb(1) - c1_hi * p2_hi) * wt_inf[j]
            G_inf_lo = arb_min(G_inf_lo, (arb(2) / pi) * tot)

    th40 = Q(1, 40)
    need_40_abs = (arb(2) ** (th40 - Q(1, 2))) + ((pi * th40) / (pi * th40).sin() - arb(1)).sqrt()
    assert G_inf_lo > need_40_abs

    dt = time.time() - t0
    print(
        f"[MOD 5 PASS] p >= 60 (and G_inf for p >= 40): f_trunc>={f_tr_175.lower().str(5, radius=False)}, "
        f"c_lin>={c_lin_lo.lower().str(5, radius=False)}, sz_gap={sz_gap_c1.lower().str(5, radius=False)} > need60={need_60.upper().str(5, radius=False)}, "
        f"G_inf>={G_inf_lo.lower().str(5, radius=False)} > need40={need_40_abs.upper().str(5, radius=False)} ({int(dt)}s)"
    )
    return {
        "module": 5,
        "theta_interval": ["0", "1/60"],
        "f_trunc_lower": f_tr_175.lower().str(8, radius=False),
        "c_lin_lower": c_lin_lo.lower().str(8, radius=False),
        "sz_gap_lower": sz_gap_c1.lower().str(8, radius=False),
        "need_60_upper": need_60.upper().str(8, radius=False),
        "G_inf_lower": G_inf_lo.lower().str(8, radius=False),
        "need_40_upper": need_40_abs.upper().str(8, radius=False),
        "elapsed_s": int(dt),
    }


def main():
    t_all = time.time()
    ast_res = verify_ast_zero_float(__file__)
    print(f"AST ZERO-FLOAT CHECK: {ast_res} PASS")
    n_workers = min(8, os.cpu_count() or 1)
    print(f"Running complete 5-module certification on {n_workers} workers...")

    r1 = run_module_1()
    r2 = run_module_2()
    r5 = run_module_5()
    r3 = run_module_3(n_workers)
    r4 = run_module_4(n_workers)

    cert = {
        "status": "ALL_5_MODULES_PASS",
        "ast_zero_float": list(ast_res),
        "total_elapsed_s": int(time.time() - t_all),
        "modules": [r1, r2, r3, r4, r5],
    }
    out_path = Path(__file__).resolve().parent / "certificate.json"
    out_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(f"ALL 5 MODULES PASS! Total elapsed: {int(time.time() - t_all)}s. Certificate written to {out_path}")


if __name__ == "__main__":
    main()
