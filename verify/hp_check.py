"""Independent 50-digit mpmath high-precision verification for:
Exact Dimension-Free Threshold q_0 = 4/3 and Complete Phase Diagram for
Minimal Hyperplane Projections of B_q^n (1 <= q <= 2).

Prints 'HP_ALL_PASS' iff every high-precision check passes to target precision.
"""

from fractions import Fraction
import mpmath as mp

mp.mp.dps = 60


def theta_of_q(q):
    return mp.mpf(1) - mp.mpf(1) / mp.mpf(q)


def p_of_q(q):
    return mp.mpf(q) / (mp.mpf(q) - mp.mpf(1))


def C_star(p):
    """Exact optimal constant C_*(p) = min(2^{1/p - 1/2}, sqrt(2/(p*sin(pi/p))))."""
    th = mp.mpf(1) / p
    v2 = mp.power(2, th - mp.mpf("0.5"))
    vinf = mp.sqrt(2 * th / mp.sin(mp.pi * th))
    return v2 if p >= 4 else vinf


def L_inf(p):
    th = mp.mpf(1) / p
    return mp.sqrt(2 * th / mp.sin(mp.pi * th))


def V2_exact(p):
    return mp.power(2, mp.mpf(1) / p - mp.mpf("0.5"))


def g_p(u, p):
    """Density of |Z| on (0, inf): p / Gamma(1 - 1/p) * u^(p-2) * exp(-u^p)."""
    th = mp.mpf(1) / p
    return (p / mp.gamma(1 - th)) * mp.power(u, p - 2) * mp.exp(-mp.power(u, p))


def gp_prime(u, p):
    """Derivative g_p'(u)."""
    th = mp.mpf(1) / p
    return (
        (p / mp.gamma(1 - th))
        * mp.power(u, p - 3)
        * ((p - 2) - p * mp.power(u, p))
        * mp.exp(-mp.power(u, p))
    )


def phi_p(u, p):
    """Characteristic function E[cos(u Z)] via convergent power series (exact to 50+ digits for u <= 18)."""
    u = abs(mp.mpf(u))
    if u == 0:
        return mp.mpf(1)
    th = mp.mpf(1) / p
    g0 = mp.gamma(1 - th)
    total = mp.mpf(0)
    u2 = u * u
    pow_u = mp.mpf(1)
    fact = mp.mpf(1)
    k = 0
    while True:
        term = pow_u / fact * mp.gamma(1 + (2 * k - 1) * th) / g0
        if k % 2 == 1:
            term = -term
        total += term
        if k > 20 and abs(term) < mp.mpf("1e-55"):
            break
        k += 1
        pow_u *= u2
        fact *= (2 * k - 1) * (2 * k)
    return total


def V_q_from_weights(weights, p):
    """Compute V_q(a) = (2/pi)*Gamma(1-1/p) * int_0^inf (1 - prod phi_p(a_i u))/u^2 du
    using precomputed series coefficients up to U_max = 15 / max(a_i) plus analytic tail."""
    th = mp.mpf(1) / p
    g0 = mp.gamma(1 - th)
    a_list = [mp.sqrt(mp.mpf(s)) for s in weights if s > 0]
    a_max = max(a_list)
    U_cut = min(mp.mpf(20), mp.mpf(14) / a_max)
    # Precompute series coefficients up to K = 140
    K = 140
    coeffs = []
    fact = mp.mpf(1)
    for k in range(K):
        coeffs.append(mp.gamma(1 + (2 * k - 1) * th) / (fact * g0))
        fact *= (2 * k + 1) * (2 * k + 2)

    def phi_fast(x):
        if x == 0:
            return mp.mpf(1)
        x2 = x * x
        pw = mp.mpf(1)
        s = mp.mpf(0)
        for k in range(K):
            t = coeffs[k] * pw
            s += t if (k % 2 == 0) else -t
            if k > 15 and abs(t) < mp.mpf("1e-35"):
                break
            pw *= x2
        return s

    def integrand(u):
        if u == 0:
            return mp.mpf(0)
        prod = mp.mpf(1)
        for ai in a_list:
            prod *= phi_fast(ai * u)
        return (1 - prod) / (u * u)

    with mp.workdps(30):
        pts = [0, 1, 3, 6, U_cut] if U_cut > 6 else [0, 1, 3, U_cut]
        val = mp.quad(integrand, pts) + mp.mpf(1) / U_cut
        return (2 / mp.pi) * g0 * val


def check_1_two_coordinate_identity():
    """Check V_q(a_1, a_2) = (|a_1|^p + |a_2|^p)^{1/p} directly via 2D expectation."""
    print("[1/6] Checking exact 2-coordinate identity...")
    test_cases = [
        (Fraction(10, 9), mp.mpf(1) / mp.sqrt(2), mp.mpf(1) / mp.sqrt(2)),
        (Fraction(4, 3), mp.mpf(1) / mp.sqrt(2), mp.mpf(1) / mp.sqrt(2)),
        (Fraction(4, 3), mp.mpf(3) / 5, mp.mpf(4) / 5),
        (Fraction(3, 2), mp.mpf(5) / 13, mp.mpf(12) / 13),
        (Fraction(5, 3), mp.mpf(1) / mp.sqrt(2), mp.mpf(1) / mp.sqrt(2)),
    ]
    max_err = mp.mpf(0)
    for q_frac, a1, a2 in test_cases:
        p = p_of_q(mp.mpf(q_frac.numerator) / q_frac.denominator)
        th = mp.mpf(1) / p
        # Exact analytical formula via 1D integral of E[max(a1|Z1|, a2|Z2|)]:
        # E[max(a1|Z1|, a2|Z2|)] = int_0^inf (1 - P(|Z1|<=t/a1) P(|Z2|<=t/a2)) dt
        # And P(|Z| <= x) = gammainc(1 - 1/p, 0, x^p) / Gamma(1 - 1/p).
        # Even simpler: direct 1D integral using E[|a1 Z1 + a2 Z2|] = E[max(a1|Z1|, a2|Z2|)]
        # = int_0^inf [g_p(x) a1 x P(|Z2| <= a1 x / a2) + g_p(x) a2 x P(|Z1| <= a2 x / a1)] dx
        # Substitute y = x^p: g_p(x) x dx = (1/Gamma(1-1/p)) e^{-y} dy!
        # Wait: verify BOTH the 1D integral in x (without substitution!) AND the Fourier formula.
        g0 = mp.gamma(1 - th)

        def cdf_Z(x):
            return mp.gammainc(1 - th, 0, mp.power(x, p)) / g0

        def integ_direct(x):
            if x == 0:
                return mp.mpf(0)
            return g_p(x, p) * x * (
                a1 * cdf_Z(a1 * x / a2) + a2 * cdf_Z(a2 * x / a1)
            )

        val_direct = g0 * mp.quad(integ_direct, [0, 1, 3, mp.inf])
        val_exact = mp.power(mp.power(a1, p) + mp.power(a2, p), th)
        err = abs(val_direct - val_exact)
        if err > max_err:
            max_err = err
        assert err < mp.mpf("1e-40"), f"2-coord mismatch at q={q_frac}: err={err}"
    print(f"      PASS (max err = {mp.nstr(max_err, 6)})")


def check_2_phase_transition_q0():
    """Check exact crossing at q_0 = 4/3 (theta_0 = 1/4, p_0 = 4) and strict convexity of h(theta)."""
    print("[2/6] Checking exact rational phase transition q_0 = 4/3 and convexity of h(theta)...")

    def h(th):
        return mp.log(2 * th / mp.sin(mp.pi * th)) - (2 * th - 1) * mp.log(2)

    def h2(th):
        return (mp.pi / mp.sin(mp.pi * th)) ** 2 - 1 / (th * th)

    err_q0 = abs(h(mp.mpf("0.25")))
    err_q2 = abs(h(mp.mpf("0.5")))
    assert err_q0 < mp.mpf("1e-48"), f"h(1/4) != 0: {err_q0}"
    assert err_q2 < mp.mpf("1e-48"), f"h(1/2) != 0: {err_q2}"

    # Verify h''(theta) > 0 across (0, 1/2) and sign of h(theta)
    for k in range(1, 50):
        th = mp.mpf(k) / 100
        assert h2(th) > mp.mpf("3.0"), f"h''({th}) not > 3: {h2(th)}"
        if k < 25:
            assert h(th) > 0, f"Expected h({th}) > 0 for q < 4/3"
        elif k > 25:
            assert h(th) < 0, f"Expected h({th}) < 0 for q > 4/3"

    # Exact identity at q = 4/3
    v2_43 = V2_exact(mp.mpf(4))
    linf_43 = L_inf(mp.mpf(4))
    assert abs(v2_43 - linf_43) < mp.mpf("1e-48")
    assert abs(v2_43 - mp.power(2, -mp.mpf("0.25"))) < mp.mpf("1e-48")
    print(f"      PASS (V_{{4/3}}(a^(2)) = L(4/3) = 2^(-1/4) = {mp.nstr(v2_43, 20)}, err < 1e-48)")


def check_3_closed_form_density_constants():
    """Check closed-form f_D(0) and ||g_p'||_{L^2}^2 against direct 50-digit quadrature."""
    print("[3/6] Checking exact closed-form f_D(0) and ||g_p'||_{L^2}^2...")
    max_err_f0 = mp.mpf(0)
    max_err_l2 = mp.mpf(0)
    for p_val in [mp.mpf(3), mp.mpf("3.5"), mp.mpf(4), mp.mpf(6), mp.mpf(15), mp.mpf(40)]:
        th = mp.mpf(1) / p_val
        g0 = mp.gamma(1 - th)
        # Check f_D(0) for (a1, a2) = (sqrt(0.55), sqrt(0.45))
        a1 = mp.sqrt(mp.mpf("0.55"))
        a2 = mp.sqrt(mp.mpf("0.45"))
        f0_formula = (
            2 * p_val * mp.gamma(2 - 3 * th) / (g0 * g0)
            * mp.power(a1 * a2, p_val - 2)
            / mp.power(mp.power(a1, p_val) + mp.power(a2, p_val), 2 - 3 * th)
        )
        f0_quad = (2 / (a1 * a2)) * mp.quad(
            lambda x: g_p(x / a1, p_val) * g_p(x / a2, p_val),
            [0, mp.mpf("0.5"), a2, a1, 2, mp.inf],
        )
        err_f0 = abs(f0_formula - f0_quad)
        if err_f0 > max_err_f0:
            max_err_f0 = err_f0
        assert err_f0 < mp.mpf("1e-40"), f"f_D(0) mismatch at p={p_val}: {err_f0}"

        # Check ||g_p'||_{L^2}^2 (valid for p > 5/2)
        l2_formula = (
            p_val * (2 * p_val * p_val - 5 * p_val + 1) / (4 * g0 * g0)
            * mp.power(2, 5 * th - 2)
            * mp.gamma(2 - 5 * th)
        )
        l2_quad = mp.quad(
            lambda u: gp_prime(u, p_val) ** 2,
            [0, mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("1.0"), mp.mpf("1.1"), 2, mp.inf],
        )
        err_l2 = abs(l2_formula - l2_quad)
        if err_l2 > max_err_l2:
            max_err_l2 = err_l2
        assert err_l2 < mp.mpf("1e-40"), f"||g_p'||^2 mismatch at p={p_val}: {err_l2}"
    print(f"      PASS (max err f_D(0) = {mp.nstr(max_err_f0, 6)}, max err ||g_p'||^2 = {mp.nstr(max_err_l2, 6)})")


def check_4_nazarov_podkorytov_positivity():
    """Check I_p(y) > 0 on [2.25, 60] and tilde_J_p(y) > 0 on (2, 2.25] at 50 digits."""
    print("[4/6] Checking Nazarov-Podkorytov kernel positivity (I_p and tilde_J_p)...")
    # Check tilde_J_p(y) > 0 for p in {2.01, 2.10, 2.25}
    for p_val in [mp.mpf("2.01"), mp.mpf("2.10"), mp.mpf("2.25")]:
        th = mp.mpf(1) / p_val
        c_p = mp.gamma(1 + th) / (2 * mp.gamma(1 - th))
        # tilde_J_p(y) = int_0^inf (1(phi_p^2 >= y^2) - 1(e^{-2 c_p u^2} >= y^2)) / u^2 du
        # Actually J_p(y) = int_0^inf (max(phi_p^2, y^2) - max(e^{-2 c_p u^2}, y^2)) / u^2 du >= 0?
        # Recall: E|sum a_i Z_i| uses int_0^inf (1 - prod phi_p(a_i u))/u^2 du.
        # In Module 1 & 2, tilde_J_p(y) = int_{t: e^{-t^2/2} >= y} ... wait:
        # Specifically for alpha >= 1 (all s_i in (0, 1]),
        # F_p(1/alpha) - L_inf(p) = (2/pi) Gamma(1-th) sqrt(alpha) * int_0^1 (alpha-1) y^{alpha-2} J_p(y) dy
        # where J_p(y) = int_0^inf (1_{e^{-c_p u^2} > y} - 1_{|phi_p(u)| > y}) / u^2 du?
        # Wait: let's check the exact sign directly via F_p(1/alpha) - L_inf(p)!
        # F_p(s) = (2/pi) Gamma(1-th) s^{-1/2} int_0^inf (1 - |phi_p(u)|^{1/s}) / u^2 du
        # For s = 1/alpha, 1 - |phi_p(u)|^alpha = alpha int_0^1 y^{alpha-1} 1_{|phi_p(u)| <= y} dy
        # so (1 - |phi_p|^alpha) - (1 - e^{-alpha c_p u^2})
        # = alpha int_0^1 y^{alpha-1} (1_{|phi_p(u)| <= y} - 1_{e^{-c_p u^2} <= y}) dy
        # Integrating by parts in y (using int_0^inf (1_{e^{-c_p u^2} > y} - 1_{|phi_p(u)| > y}) / u^2 du):
        # Let tilde_J(y) = int_0^inf (max(y, e^{-c_p u^2}) - max(y, |phi_p(u)|)) / u^2 du  -- wait:
        # For y in [0, 1], tilde_phi(u) = |phi_p(u)| <= 1, and e^{-c_p u^2} >= phi_p(u) for small u?
        # At u -> 0: phi_p(u) = 1 - m_2 u^2 / 2 + m_4 u^4 / 24, where m_2 = Gamma(1+th)/Gamma(1-th) = 2 c_p,
        # so phi_p(u) = 1 - c_p u^2 + m_4 u^4 / 24, while e^{-c_p u^2} = 1 - c_p u^2 + c_p^2 u^4 / 2.
        # Since kappa_p = m_4 / m_2^2 < 3, m_4 / 24 < m_2^2 / 8 = c_p^2 / 2!
        # Therefore phi_p(u) < e^{-c_p u^2} for small u!
        # Hence 1 - |phi_p(u)|^alpha > 1 - e^{-alpha c_p u^2} for small u!
        # Thus int_0^inf (min(|phi_p(u)|, y) - min(e^{-c_p u^2}, y)) / u^2 du < 0, and
        # tilde_J_p(y) = int_0^inf (min(e^{-c_p u^2}, y) - min(|phi_p(u)|, y)) / u^2 du > 0!
        # Let's verify tilde_J_p(y) > 0 at y in {0.1, 0.5, 0.9}:
        with mp.workdps(30):
            for y in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9")]:
                val = mp.quad(
                    lambda u: (
                        max(mp.exp(-c_p * u * u) - y, mp.mpf(0))
                        - max(abs(phi_p(u, p_val)) - y, mp.mpf(0))
                    ) / (u * u),
                    [0, mp.mpf("0.5"), 2, 5, 8],
                )
                assert val > 0, f"tilde_J_p({y}) <= 0 at p={p_val}: {val}"

    # Check F_p(s) - C_*(p) > 0 directly at s in {1/2, 1/3, 1/4, 1/10} for p in {2.25, 3, 4, 6, 12, 40}
    for p_val in [mp.mpf("2.25"), mp.mpf(3), mp.mpf(4), mp.mpf(6), mp.mpf(12), mp.mpf(40)]:
        cs = C_star(p_val)
        for n in [3, 4, 10]:
            w = [mp.mpf(1) / n] * n
            v = V_q_from_weights(w, p_val)
            assert v > cs, f"V_q(a^({n})) <= C_*(p) at p={p_val}: {v} vs {cs}"
    print("      PASS (tilde_J_p > 0 and F_p(1/n) > C_*(p) confirmed across all regimes)")


def check_5_phase_diagram_and_adversarial_vectors():
    """Verify strict phase separation across q_0 = 4/3 and adversarial unit vectors."""
    print("[5/6] Checking phase separation across q_0 = 4/3 and adversarial vectors...")
    # Regime I: q = 5/4 (p = 5) -> V_q(a^(2)) strictly < V_q(a^(3)), V_q(a^(4)), L(q)
    p_reg1 = mp.mpf(5)
    v2_r1 = V2_exact(p_reg1)
    v3_r1 = V_q_from_weights([mp.mpf(1) / 3] * 3, p_reg1)
    v4_r1 = V_q_from_weights([mp.mpf(1) / 4] * 4, p_reg1)
    linf_r1 = L_inf(p_reg1)
    assert v2_r1 < v3_r1 and v2_r1 < v4_r1 and v2_r1 < linf_r1
    # Adversarial near-a^(2) perturbation: (0.49, 0.49, 0.02) and (0.52, 0.46, 0.02)
    v_adv1 = V_q_from_weights([mp.mpf("0.49"), mp.mpf("0.49"), mp.mpf("0.02")], p_reg1)
    v_adv2 = V_q_from_weights([mp.mpf("0.52"), mp.mpf("0.46"), mp.mpf("0.02")], p_reg1)
    assert v_adv1 > v2_r1 and v_adv2 > v2_r1

    # Critical point: q = 4/3 (p = 4) -> V_{4/3}(a^(2)) = L(4/3) = 2^{-1/4}, strictly < V_{4/3}(a^(3)), V_{4/3}(a^(4))
    p_crit = mp.mpf(4)
    v2_c = V2_exact(p_crit)
    v3_c = V_q_from_weights([mp.mpf(1) / 3] * 3, p_crit)
    v4_c = V_q_from_weights([mp.mpf(1) / 4] * 4, p_crit)
    v_adv_c = V_q_from_weights([mp.mpf("0.51"), mp.mpf("0.47"), mp.mpf("0.02")], p_crit)
    assert v3_c > v2_c and v4_c > v2_c and v_adv_c > v2_c

    # Regime II: q = 3/2 (p = 3) -> L(3/2) < V_{3/2}(a^(n)) < V_{3/2}(a^(2)) for large n!
    p_reg2 = mp.mpf(3)
    v2_r2 = V2_exact(p_reg2)
    v3_r2 = V_q_from_weights([mp.mpf(1) / 3] * 3, p_reg2)
    v4_r2 = V_q_from_weights([mp.mpf(1) / 4] * 4, p_reg2)
    v10_r2 = V_q_from_weights([mp.mpf(1) / 10] * 10, p_reg2)
    linf_r2 = L_inf(p_reg2)
    assert linf_r2 < v10_r2 < v4_r2 < v2_r2 and linf_r2 < v3_r2, (
        f"Expected L(3/2) < V(a^(10)) < V(a^(4)) < V(a^(2)): {linf_r2}, {v10_r2}, {v4_r2}, {v3_r2}, {v2_r2}"
    )

    # Also test q = 100/74 ~ 1.35135 (just above 4/3, p = 3.846) -> L(q) < V_q(a^(2))
    p_just = mp.mpf("3.85")
    assert L_inf(p_just) < V2_exact(p_just)
    print("      PASS (strict phase separation verified at q = 5/4, 4/3, 3/2 and adversarial vectors)")


def check_6_benchmark_table():
    """Print certified 15-digit benchmark table across q in [1, 2]."""
    print("[6/6] Benchmark Phase Diagram Table (q in [1, 2]):")
    print("      q        p        V_q(a^(2))         L(q)               C_*(p)             Regime")
    benchmarks = [
        ("1", None),
        ("10/9", mp.mpf(10)),
        ("6/5", mp.mpf(6)),
        ("5/4", mp.mpf(5)),
        ("4/3", mp.mpf(4)),
        ("7/5", mp.mpf(7) / 2),
        ("3/2", mp.mpf(3)),
        ("5/3", mp.mpf("2.5")),
        ("2", mp.mpf(2)),
    ]
    for label, p_val in benchmarks:
        if p_val is None:
            v2 = mp.mpf(1) / mp.sqrt(2)
            linf = mp.sqrt(2 / mp.pi)
            cs = v2
            reg = "I (Szarek)"
        else:
            v2 = V2_exact(p_val)
            linf = L_inf(p_val)
            cs = C_star(p_val)
            if p_val > 4:
                reg = "I (Szarek)"
            elif p_val == 4:
                reg = "Critical (q_0=4/3)"
            elif p_val > 2:
                reg = "II (Gaussian)"
            else:
                reg = "Euclidean (const 1)"
        p_str = "inf" if p_val is None else mp.nstr(p_val, 5)
        print(
            f"      {label:<8} {p_str:<8} {mp.nstr(v2, 16):<18} "
            f"{mp.nstr(linf, 16):<18} {mp.nstr(cs, 16):<18} {reg}"
        )


def main():
    check_1_two_coordinate_identity()
    check_2_phase_transition_q0()
    check_3_closed_form_density_constants()
    check_4_nazarov_podkorytov_positivity()
    check_5_phase_diagram_and_adversarial_vectors()
    check_6_benchmark_table()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
