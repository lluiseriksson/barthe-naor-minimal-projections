"""Pytest verification and adversarial negative-control suite for:
Exact Dimension-Free Threshold q_0 = 4/3 and Complete Phase Diagram for
Minimal Hyperplane Projections of B_q^n (1 <= q <= 2).
"""

import ast
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_ZF = REPO_ROOT / "verify" / "verify_zero_float.py"
LEAN_FILE = REPO_ROOT / "lean" / "BartheNaorMinimalProjections.lean"


def _phi_p_mp(u, p, dps=35):
    with mp.workdps(dps):
        u = abs(mp.mpf(u))
        if u == 0:
            return mp.mpf(1)
        th = mp.mpf(1) / mp.mpf(p)
        g0 = mp.gamma(1 - th)
        u2 = u * u
        pw = mp.mpf(1)
        fact = mp.mpf(1)
        total = mp.mpf(0)
        for k in range(130):
            term = pw / fact * mp.gamma(1 + (2 * k - 1) * th) / g0
            total += term if (k % 2 == 0) else -term
            if k > 20 and abs(term) < mp.mpf("1e-32"):
                break
            pw *= u2
            fact *= (2 * k + 1) * (2 * k + 2)
        return total


def _Vq_weights_mp(weights, p, dps=30):
    with mp.workdps(dps):
        th = mp.mpf(1) / mp.mpf(p)
        g0 = mp.gamma(1 - th)
        a_list = [mp.sqrt(mp.mpf(w)) for w in weights if w > 0]
        U_cut = min(mp.mpf(16), mp.mpf(11) / max(a_list))

        def integrand(u):
            if u == 0:
                return mp.mpf(0)
            prod = mp.mpf(1)
            for ai in a_list:
                prod *= _phi_p_mp(ai * u, p, dps=dps + 10)
            return (1 - prod) / (u * u)

        pts = [0, 1, 3, 6, U_cut] if U_cut > 6 else [0, 1, 3, U_cut]
        val = mp.quad(integrand, pts) + mp.mpf(1) / U_cut
        return (2 / mp.pi) * g0 * val


def test_ast_zero_float_strict():
    """Verify verify/verify_zero_float.py has AST counts (0, 0, 0)."""
    assert VERIFY_ZF.exists(), f"Missing {VERIFY_ZF}"
    src = VERIFY_ZF.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(VERIFY_ZF))
    float_lits = 0
    float_calls = 0
    banned_imports = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "float"
        ):
            float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                banned_imports += 1
    assert (float_lits, float_calls, banned_imports) == (0, 0, 0)


def test_exact_rational_stitching():
    """Verify exact zero-gap rational stitching of all 5 modules and sub-bands on (0, 1/2)."""
    top_bands = [
        (Fraction(0, 1), Fraction(1, 60)),      # Module 5
        (Fraction(1, 60), Fraction(4, 9)),      # Modules 3 & 4
        (Fraction(4, 9), Fraction(50, 101)),    # Module 2
        (Fraction(50, 101), Fraction(1, 2)),    # Module 1
    ]
    assert top_bands[0][0] == Fraction(0, 1)
    assert top_bands[-1][1] == Fraction(1, 2)
    for (_, b), (c, _) in zip(top_bands, top_bands[1:]):
        assert b == c and b > 0

    mod3_bands = [
        (Fraction(1, 60), Fraction(1, 8)),      # 3A
        (Fraction(1, 8), Fraction(1, 4)),       # 3B
        (Fraction(1, 4), Fraction(4, 9)),       # 3C
    ]
    assert mod3_bands[0][0] == Fraction(1, 60)
    assert mod3_bands[-1][1] == Fraction(4, 9)
    for (_, b), (c, _) in zip(mod3_bands, mod3_bands[1:]):
        assert b == c

    mod4_bands = [
        (Fraction(1, 60), Fraction(1, 40)),     # 4C
        (Fraction(1, 40), Fraction(1, 20)),     # 4B3b
        (Fraction(1, 20), Fraction(1, 16)),     # 4B3a
        (Fraction(1, 16), Fraction(1, 6)),      # 4B2
        (Fraction(1, 6), Fraction(4, 13)),      # 4B1
        (Fraction(4, 13), Fraction(4, 9)),      # 4A
    ]
    assert mod4_bands[0][0] == Fraction(1, 60)
    assert mod4_bands[-1][1] == Fraction(4, 9)
    for (_, b), (c, _) in zip(mod4_bands, mod4_bands[1:]):
        assert b == c


def test_exact_two_coordinate_identity():
    """Verify V_q(a1, a2) = (|a1|^p + |a2|^p)^{1/p} on symmetric and asymmetric unit vectors."""
    with mp.workdps(40):
        for q_frac, (s1, s2) in [
            (Fraction(6, 5), (Fraction(1, 2), Fraction(1, 2))),
            (Fraction(4, 3), (Fraction(9, 25), Fraction(16, 25))),
            (Fraction(3, 2), (Fraction(1, 2), Fraction(1, 2))),
        ]:
            q = mp.mpf(q_frac.numerator) / q_frac.denominator
            p = q / (q - 1)
            th = 1 / p
            g0 = mp.gamma(1 - th)
            a1 = mp.sqrt(mp.mpf(s1.numerator) / s1.denominator)
            a2 = mp.sqrt(mp.mpf(s2.numerator) / s2.denominator)

            def cdf(x):
                return mp.gammainc(1 - th, 0, mp.power(x, p)) / g0

            def gp(x):
                return (p / g0) * mp.power(x, p - 2) * mp.exp(-mp.power(x, p))

            val = g0 * mp.quad(
                lambda x: 0 if x == 0 else gp(x) * x * (a1 * cdf(a1 * x / a2) + a2 * cdf(a2 * x / a1)),
                [0, 1, 3, mp.inf],
            )
            exact = mp.power(mp.power(a1, p) + mp.power(a2, p), th)
            assert abs(val - exact) < mp.mpf("1e-30")


def test_exact_rational_threshold_q0_four_thirds():
    """Verify h(theta) = log(2*theta/sin(pi*theta)) - (2*theta - 1)*log(2) has unique interior zero at 1/4."""
    with mp.workdps(40):
        def h(th):
            return mp.log(2 * th / mp.sin(mp.pi * th)) - (2 * th - 1) * mp.log(2)

        def h2(th):
            return (mp.pi / mp.sin(mp.pi * th)) ** 2 - 1 / (th * th)

        assert abs(h(mp.mpf("0.25"))) < mp.mpf("1e-38")
        assert abs(h(mp.mpf("0.5"))) < mp.mpf("1e-38")
        for num in range(1, 25):
            th = mp.mpf(num) / 50
            assert h2(th) > 3
            if num * 2 < 25:
                assert h(th) > 0
            elif num * 2 > 25:
                assert h(th) < 0


def test_adversarial_negative_control_szarek_fails_above_4_over_3():
    """NEGATIVE CONTROL: For q > 4/3 (e.g. q = 3/2, p = 3), Szarek's hyperplane a^(2) is NOT minimal;
    a^(4) and a^(10) achieve strictly smaller projection volume, approaching L(q) < V_q(a^(2))."""
    with mp.workdps(30):
        p = mp.mpf(3)  # q = 3/2 > 4/3
        v2 = mp.power(2, mp.mpf(1) / 3 - mp.mpf("0.5"))
        linf = mp.sqrt(mp.mpf(2) / (3 * mp.sin(mp.pi / 3)))
        v4 = _Vq_weights_mp([mp.mpf(1) / 4] * 4, p)
        v10 = _Vq_weights_mp([mp.mpf(1) / 10] * 10, p)
        assert linf < v10 < v4 < v2


def test_adversarial_negative_control_nonmonotonicity_in_n():
    """NEGATIVE CONTROL: n |-> V_q(a^(n)) is NOT monotone in n; at q = 4/3 and q = 3/2,
    V_q(a^(3)) > V_q(a^(2)) strictly even though lim_{n->inf} V_q(a^(n)) <= V_q(a^(2))."""
    with mp.workdps(30):
        for p_val in [mp.mpf(4), mp.mpf(3)]:
            v2 = mp.power(2, 1 / p_val - mp.mpf("0.5"))
            v3 = _Vq_weights_mp([mp.mpf(1) / 3] * 3, p_val)
            assert v3 > v2 + mp.mpf("1e-3")


def test_adversarial_negative_control_naive_s1_gt_half_fails():
    """NEGATIVE CONTROL: Replacing phi_p by |phi_p| in F_p(1) gives F_p(1) < C_*(p) at p = 4,
    proving the naive Case-1 Young/Holder reduction fails for s_1 > 1/2."""
    with mp.workdps(25):
        p = mp.mpf(4)
        th = mp.mpf("0.25")
        g0 = mp.gamma(1 - th)
        cstar = mp.power(2, -th)
        f1 = (2 / mp.pi) * g0 * (
            mp.quad(lambda u: 0 if u == 0 else (1 - abs(_phi_p_mp(u, p, dps=30))) / (u * u), [0, 1, 3, 7])
            + mp.mpf(1) / 7
        )
        assert f1 < cstar - mp.mpf("0.01")


def test_adversarial_ordered_sum_sq_tightness_and_violation():
    """Verify sum s_i^2 <= 29/100 under s_1 <= 1/2, s_1 + s_2 <= 58/100, and negative control above 58/100."""
    # Tight admissible vector: s1 = 1/2, s2 = 8/100, plus 5 copies of 8/100 and 1 copy of 2/100
    adm = [Fraction(50, 100)] + [Fraction(8, 100)] * 6 + [Fraction(2, 100)]
    assert sum(adm) == 1
    assert adm[0] <= Fraction(1, 2)
    assert adm[0] + adm[1] <= Fraction(58, 100)
    assert sum(x * x for x in adm) <= Fraction(29, 100)

    # Negative control: violate s1 + s2 <= 58/100 with s1 = 1/2, s2 = 10/100 (sum = 60/100)
    bad = [Fraction(50, 100)] + [Fraction(10, 100)] * 5
    assert sum(bad) == 1
    assert bad[0] <= Fraction(1, 2)
    assert bad[0] + bad[1] == Fraction(60, 100) > Fraction(58, 100)
    assert sum(x * x for x in bad) == Fraction(30, 100) > Fraction(29, 100)


def test_lean_source_hygiene():
    """Verify Lean 4.36.0 file is Init-only with zero sorry/admit/native_decide/custom axioms."""
    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    txt = LEAN_FILE.read_text(encoding="utf-8")
    for forbidden in ["sorry", "admit", "native_decide", "import Mathlib", "axiom "]:
        assert forbidden not in txt, f"Forbidden token {forbidden!r} found in {LEAN_FILE}"
    assert "theorem five_modules_cover_open_half" in txt
    assert "theorem ordered_sum_sq_le_29_over_100" in txt
    assert "theorem horizontal_cut_dichotomy" in txt


def _dtheta_phi_mp(th, u, dps=40):
    """d/dtheta of phi(theta, u) = E cos(u Y^theta) / ... via the exact Gamma integral (central difference)."""
    with mp.workdps(dps):
        th = mp.mpf(th)
        u = mp.mpf(u)

        def phi(t):
            g0 = mp.gamma(1 - t)
            return mp.quad(lambda y: y ** (-t) * mp.exp(-y) * mp.cos(u * y ** t), [0, 1, 10, mp.inf]) / g0

        h = mp.mpf("1e-12")
        return (phi(th + h) - phi(th - h)) / (2 * h)


def test_E1_theta_lipschitz_quartic_branch():
    """E1: |d_theta phi(theta, u)| <= min(7 + 2u, 3u^2 + u^4/2) (the corrected quartic small-u branch)."""
    for th in ["0.02", "0.125", "0.25", "0.4", "0.49"]:
        for u in ["0.1", "0.5", "1.0", "1.5", "2.0"]:
            val = abs(_dtheta_phi_mp(th, u))
            uu = mp.mpf(u)
            assert val <= min(7 + 2 * uu, 3 * uu ** 2 + uu ** 4 / 2)


def test_E2_negative_control_mean_bound():
    """E2: E[X] = sqrt(sin(pi theta)/(pi theta)) exceeds 0.80 at theta = 50/101 (old claim false) but is <= 0.81."""
    with mp.workdps(30):
        th = mp.mpf(50) / 101
        ex = mp.sqrt(mp.sin(mp.pi * th) / (mp.pi * th))
        assert ex > mp.mpf("0.80")
        assert ex < mp.mpf("0.8019") < mp.mpf("0.81")
        alpha = mp.sqrt(mp.gamma(1 - th) / mp.gamma(1 + th))
        assert abs(alpha / mp.gamma(1 - th) - ex) < mp.mpf("1e-25")


def test_global_quartic_critical_point_negative_control():
    """For A < 0 the maximiser of q(u) = u^2 (alpha - S u + A u^2) is r_* = 4 alpha / (3S + sqrt(9S^2 - 32 A alpha)),
    strictly below 2 alpha / (3S); evaluating q only at 2 alpha / (3S) can underestimate the interval maximum."""
    with mp.workdps(30):
        alpha, S, A = mp.mpf("0.5"), mp.mpf("1.0"), mp.mpf("-2.0")
        q = lambda u: u * u * (alpha - S * u + A * u * u)
        r_star = 4 * alpha / (3 * S + mp.sqrt(9 * S * S - 32 * A * alpha))
        assert abs(4 * A * r_star ** 2 - 3 * S * r_star + 2 * alpha) < mp.mpf("1e-25")
        r_old = 2 * alpha / (3 * S)
        assert r_star < r_old
        assert q(r_star) > q(r_old) + mp.mpf("1e-3")
        # On an interval [u_lo, u_hi] containing r_star but not r_old, the old rule saw only endpoints.
        u_lo, u_hi = r_star / 2, (r_star + r_old) / 2
        assert max(q(u_lo), q(u_hi)) < q(r_star)


def test_certificate_component_margins_positive():
    """Every Module 4 component margin and every Module 3 small-y branch margin in certificate.json is > 0."""
    import json

    cert = json.loads((REPO_ROOT / "verify" / "certificate.json").read_text(encoding="utf-8"))
    assert cert["status"] == "ALL_5_MODULES_PASS"
    mods = {m["module"]: m for m in cert["modules"]}
    for band, comps in mods[4]["component_margins_by_band"].items():
        assert comps, band
        for name, val in comps.items():
            assert mp.mpf(val) > 0, (band, name, val)
    for name, val in mods[3]["small_y_branch2_margin_lower"].items():
        if val is not None:
            assert mp.mpf(val) > 0, (name, val)
    assert mods[3]["small_y_branch2_slabs"]["3C"] > 0  # branch 2 is genuinely used on 3C


def test_lean_polish_theorems_present():
    txt = LEAN_FILE.read_text(encoding="utf-8")
    for name in [
        "e1_small_u_coefficients",
        "e2_dtF_linear_bound",
        "e4_gumbel_tangent_identity",
        "quartic_critical_point_identity",
    ]:
        assert f"theorem {name}" in txt
        assert f"#print axioms BartheNaor.{name}" in txt
