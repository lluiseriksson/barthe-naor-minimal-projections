# Barthe-Naor Minimal Hyperplane Projections of $B_q^n$ ($1 \le q \le 2$)

Complete resolution of the dimension-free minimal hyperplane projection problem for the $\ell_q^n$ unit balls $B_q^n$ across $1 \le q \le 2$, establishing the exact rational phase transition at $q_0 = 4/3$ ($p_0 = 4$, $\theta_0 = 1/4$) and the complete dimension-free phase diagram for all $q \in [1, \infty]$.

## Main Theorem

For $q \in [1, 2]$, $n \ge 2$, and $a \in S^{n-1}$, define $V_q(a) := \operatorname{vol}_{n-1}(P_{a^\perp} B_q^n) / \operatorname{vol}_{n-1}(B_q^{n-1})$. Then
$$\inf_{n \ge 2}\inf_{a \in S^{n-1}} V_q(a) = \min\!\left(2^{\frac{1}{2}-\frac{1}{q}},\;\sqrt{\frac{2(1-1/q)}{\sin(\pi(1-1/q))}}\right),$$
with unique phase transition at $q_0 = 4/3$ where both branches equal $2^{-1/4}$:
- **Regime I ($1 \le q \le 4/3$):** $V_q(a) \ge 2^{1/2 - 1/q}$ for all $n \ge 2$ and all $a \in S^{n-1}$, with equality if and only if $a = (\pm e_i \pm e_j)/\sqrt{2}$ (Szarek's hyperplane).
- **Regime II ($4/3 < q < 2$):** $V_q(a) > \sqrt{\frac{2(1-1/q)}{\sin(\pi(1-1/q))}}$ strictly for every finite $n \ge 2$ and every $a \in S^{n-1}$, attained asymptotically by $a^{(n)} = (1,\dots,1)/\sqrt{n}$ as $n \to \infty$.

## Five-Layer Verification Artifact

| Layer | File | Description | Command |
| :--- | :--- | :--- | :--- |
| 1 | `verify/verify_zero_float.py` | Zero-float AST `(0, 0, 0)` FLINT-Arb certification of all 5 modules on $\theta \in (0, 1/2)$ | `python -u verify/verify_zero_float.py` |
| 2 | `verify/hp_check.py` | Independent 60-digit `mpmath` verification (`HP_ALL_PASS`) | `python -u verify/hp_check.py` |
| 3 | `tests/test_barthe_naor.py` | `pytest -W error` suite including adversarial negative controls | `pytest -v -W error tests/` |
| 4 | `lean/BartheNaorMinimalProjections.lean` | Lean 4.36.0 `Init`-only formalization (16 audited elementary theorems, 0 `sorry`, axioms $\subseteq \{\text{propext}, \text{Quot.sound}\}$) | `cd lean && lake build` |
| 5 | `paper/main.tex` | Manuscript stating every certified inequality (Props. 4.1, 4.2, 4.4, 5.4), compiling cleanly (`0` warnings/overfull/underfull) | `cd paper && pdflatex main.tex` |

## License

MIT License (see `LICENSE`).
