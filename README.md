# Unconditional Resolution of the Grudka-Horodecki-Klobus-Pankowski Two-vs-Two Mutual Uncertainty Conjecture via Mixed-Norm Interpolation

**Author:** Lluis Eriksson (`editor@airr.science`)  
**License:** MIT

This repository accompanies the manuscript *Unconditional Resolution of the Grudka-Horodecki-Klobus-Pankowski Two-vs-Two Mutual Uncertainty Conjecture via Mixed-Norm Interpolation*, which resolves unconditionally in all finite dimensions $d_A, d_B \ge 2$ and for all bipartite quantum states $\rho_{AB}$ (pure or mixed) the open two-vs-two mutual uncertainty conjecture of Grudka, M. Horodecki, P. Horodecki, R. Horodecki, Klobus, and Pankowski (*Phys. Rev. A* **88**, 032106, 2013; `arXiv:1210.8317v2`, Eq. (8)):

$$I(A^{(1)} : B^{(1)})_{\rho} + I(A^{(2)} : B^{(2)})_{\rho} \le 2 \log d + \log c'.$$

## Main Results

1. **Theorem 1 (Exact Closed Form of $c'$):** $c' = \cos^2(\max\{0,\, \alpha_{\min} - \theta(U)\})$, characterizing the exact non-triviality threshold $c' < 1 \iff \operatorname{arc}(\operatorname{spec}(U)) < 2\alpha_{\min}$.
2. **Theorem 2 (Universal Dual Arimoto-Rényi Conditional Uncertainty):** Via a self-contained Hadamard three-lines interpolation on mixed-norm matrix spaces $\ell_2(\ell_p)$, a tensor-product Fubini-Study embedding, and Minkowski/reverse-Minkowski convexity,
   $$H_\alpha^{\mathrm{Ar}}(B^{(1)} | A^{(1)})_\rho + H_\beta^{\mathrm{Ar}}(B^{(2)} | A^{(2)})_\rho \ge -\log c_{\mathrm{op}} \ge -\log c'_{\min} \ge -\log c'(U)$$
   for all bipartite states $\rho_{AB}$ and all dual Rényi orders $1/\alpha + 1/\beta = 2$ ($\alpha, \beta \in [1/2, \infty]$).
3. **Theorem 3 (Unconditional Resolution & Sharpenings):** Taking $\alpha \to 1$ proves the conjectured two-vs-two mutual uncertainty bound in all dimensions $d_A, d_B \ge 2$, together with phase- and permutation-invariant and Alice-Bob symmetrized sharpenings.
4. **Theorem 4 (Exact All-Dimension Strict Separation):** On $U_t = R_t \oplus I_{d-2}$, $\mathcal{B}^{(2)} = F_d \mathcal{B}^{(1)}$ ($t \in (0, \pi/4)$), $U_t$ is globally phase- and permutation-optimal for $c'$, $c_{\mathrm{op}} = c'_{\min}$ at $d = 2$, and $c_{\mathrm{op}} < c'_{\min}$ strictly for all $d \ge 3$ with unbounded logarithmic gain $\log(c'_{\min}/c_{\mathrm{op}}) = \log d + O_t(1) \to +\infty$.

## Verification Layers & Exact Scope Partition

- `verify/verify_zero_float.py`: Pure Python stdlib (`AST_AUDIT=(0, 0, 0)`) certifying exact rational entries of Table 1 ($d \in \{2, 10, 26, 50, 82\}$, $c_{\mathrm{op}}$ for $d \in \{4, 6\}$, $c'_{\min}$ for $d = 5$), the exact $d = 4$ integer-squared bracket, diagonal phase-invariance ratios, and exact rational Fubini-Study and Arimoto-Rényi exponent identities.
- `verify/hp_check.py`: 50-digit `mpmath` verification of all decimal and transcendental Table 1 entries (including odd $d \in \{3, 5, 7\}$, $d = 6$, irrational $c'_{\min}$ at $d = 4$, and all nat/bit gains), 50-digit brute-force $2 \times 2$ block operator norms ($d \in \{2, 3, 4, 5, 6\}$), all three $c'$-attainment regimes, and mixed-state uncertainty checks.
- `tests/test_all.py`: `pytest -W error` suite with adversarial negative controls (violation of the naive one-vs-two Hall bound in the two-vs-two regime; violation of the Rényi bound for non-dual $(\infty, \infty)$).
- `lean/TwoVsTwoUncertainty/Basic.lean` & `Audit.lean`: Lean 4.36.0 pure-`Init` (`-DwarningAsError=true`) machine-checking 12 exact `Int`-arithmetic theorems with standard axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$.
- `paper/main.tex` & `paper/main.pdf`: Clean 0-warning, 0-overfull LaTeX manuscript.

## Reproduction

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error tests/test_all.py
cd lean && lake build
```
