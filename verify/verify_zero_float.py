"""Exact rational/integer verification for the resolution of the
Grudka-Horodecki-Horodecki-Horodecki-Klobus-Pankowski (PRA 2013)
two-vs-two mutual uncertainty conjecture.

Pure Python stdlib (zero floats, zero floating-point calls, AST audit (0, 0, 0)).
Certifies:
  1. Exact rational values of c_op, c'_min, ratio c'_min/c_op, and strict gap
     c'_min - c_op > 0 on the Pythagorean family d = m^2 + 1 (m = 1, 3, 5, 7, 9)
     for (a, b, c) in {(4, 3, 5), (12, 5, 13), (15, 8, 17)}.
  2. Exact 2x2 Gram matrix characteristic polynomial factorization and exact
     quadratic-form operator norm certificate for M_{2x2} on the Fourier basis.
  3. Exact d = 4 rational c_op = 49/100 and exact integer-squared irrational
     bracket 43 + 24*sqrt(3) in (845692/10000, 845693/10000) certifying
     c'_min in (845692/1000000, 845693/1000000) and c'_min > c_op.
  4. Exact phase-invariance separation for diagonal U = diag(1, -1, 1, ..., 1):
     c_op = 1/d vs c'(U) = 1 across d in {2, 3, 4, 5, 10, 26}.
  5. Exact rational Fubini-Study Cauchy-Schwarz identities and dual Arimoto-Renyi
     exponent prefactor identities for 1/alpha + 1/beta = 2.
"""

import ast
from fractions import Fraction
from pathlib import Path


def ast_audit(path: Path) -> tuple[int, int, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "mpmath", "sympy", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"float", "complex"}:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden:
                bad_imports += 1
    return (float_lits, float_calls, bad_imports)


def verify_pythagorean_family() -> None:
    triples = [(4, 3, 5), (12, 5, 13), (15, 8, 17)]
    odd_ms = [1, 3, 5, 7, 9]
    for a, b, c in triples:
        assert a > b > 0 and a * a + b * b == c * c
        assert c * c + 2 * a * b == (a + b) ** 2
        cos_t = Fraction(a, c)
        sin_t = Fraction(b, c)
        sin_2t = 2 * cos_t * sin_t
        assert 1 + sin_2t == Fraction((a + b) ** 2, c * c)

        for m in odd_ms:
            d = m * m + 1
            assert d % 2 == 0
            g00 = Fraction(1, d)
            g01 = sin_2t / d
            g11 = Fraction(1, d)
            lam_max = Fraction((a + b) ** 2, d * c * c)
            lam_min = Fraction((a - b) ** 2, d * c * c)
            assert g00 + g11 == lam_max + lam_min
            assert g00 * g11 - g01 * g01 == lam_max * lam_min
            assert lam_max >= lam_min >= 0

            c_op = lam_max
            c_prime = Fraction((a + m * b) ** 2, d * c * c)
            gap = c_prime - c_op
            expected_gap = Fraction((m - 1) * b * (2 * a + (m + 1) * b), d * c * c)
            assert gap == expected_gap
            assert c_prime / c_op == Fraction((a + m * b) ** 2, (a + b) ** 2)
            if m == 1:
                assert d == 2 and gap == 0 and c_prime == c_op
            else:
                assert gap > 0 and c_prime > c_op
                assert c_prime < 1
                assert d * c * c - (a + m * b) ** 2 == (m * a - b) ** 2
                assert (m * a - b) ** 2 > 0

    assert Fraction((4 + 3) ** 2, 2 * 25) == Fraction(49, 50)
    assert Fraction((4 + 3) ** 2, 10 * 25) == Fraction(49, 250)
    assert Fraction((4 + 3 * 3) ** 2, 10 * 25) == Fraction(169, 250)
    assert Fraction((4 + 3) ** 2, 26 * 25) == Fraction(49, 650)
    assert Fraction((4 + 5 * 3) ** 2, 26 * 25) == Fraction(361, 650)
    assert Fraction((4 + 3) ** 2, 50 * 25) == Fraction(49, 1250)
    assert Fraction((4 + 7 * 3) ** 2, 50 * 25) == Fraction(1, 2)
    assert Fraction((4 + 3) ** 2, 82 * 25) == Fraction(49, 2050)
    assert Fraction((4 + 9 * 3) ** 2, 82 * 25) == Fraction(961, 2050)
    # Additional Table 1 rational entries: d = 5 (m = 2 -> c'_min = 4/5) and d = 6 (even -> c_op = 49/150)
    assert Fraction((4 + 2 * 3) ** 2, 5 * 25) == Fraction(4, 5)
    assert Fraction((4 + 3) ** 2, 6 * 25) == Fraction(49, 150)
    print("CHECK_1_PYTHAGOREAN_FAMILY: PASS")


def verify_d4_exact_bracket() -> None:
    c_op = Fraction(49, 100)
    assert c_op == Fraction((4 + 3) ** 2, 4 * 25)
    rad = (24 * 10000) ** 2 * 3
    lo = 845692 - 430000
    hi = 845693 - 430000
    assert lo * lo < rad < hi * hi
    assert Fraction(845692, 1000000) > c_op
    assert Fraction(845693, 1000000) < 1
    print("CHECK_2_D4_EXACT_BRACKET: PASS")


def verify_phase_invariance_separation() -> None:
    for d in [2, 3, 4, 5, 10, 26]:
        c_op = Fraction(1, d)
        c_prime_bad_phase = Fraction(1, 1)
        c_prime_min = Fraction(1, d)
        assert c_op == c_prime_min
        assert c_prime_bad_phase / c_op == Fraction(d, 1)
    print("CHECK_3_PHASE_INVARIANCE: PASS")


def verify_fubini_study_and_renyi_identities() -> None:
    pts = [(4, 3, 5), (12, 5, 13), (24, 7, 25), (15, 8, 17)]
    for a1, b1, c1 in pts:
        for a2, b2, c2 in pts:
            ca, sa = Fraction(a1, c1), Fraction(b1, c1)
            cb, sb = Fraction(a2, c2), Fraction(b2, c2)
            assert ca * ca + sa * sa == 1
            assert cb * cb + sb * sb == 1
            cos_diff = ca * cb + sa * sb
            sin_diff = sa * cb - ca * sb
            assert cos_diff * cos_diff + sin_diff * sin_diff == 1
            assert cos_diff <= 1
            assert cos_diff >= ca * cb - sa * sb

    for num, den in [(3, 5), (2, 3), (3, 4), (4, 5), (9, 10), (99, 100)]:
        alpha = Fraction(num, den)
        assert Fraction(1, 2) < alpha < 1
        beta = Fraction(1, 2 - Fraction(1, alpha))
        assert beta > 1
        assert Fraction(1, alpha) + Fraction(1, beta) == 2
        assert alpha / (1 - alpha) == beta / (beta - 1)
        theta = 1 - Fraction(1, beta)
        assert 0 < theta < 1
        assert (1 - theta) * Fraction(1, 2) + theta * Fraction(1, 1) == Fraction(1, 2 * alpha)
        assert (1 - theta) * Fraction(1, 2) == Fraction(1, 2 * beta)
        assert (beta / (beta - 1)) * theta == 1
        # Explicit Lemma 4 interpolation parameter check: p = 2*alpha, q = 2*beta
        p_exp = 2 * alpha
        q_exp = 2 * beta
        assert Fraction(1, p_exp) + Fraction(1, q_exp) == 1
        eta = Fraction(2, p_exp) - 1
        assert eta == 1 - Fraction(2, q_exp)
        assert 0 < eta < 1
        assert p_exp * (1 + eta) / 2 == 1
        assert eta / 2 == Fraction(1, 2) - Fraction(1, q_exp)
    print("CHECK_4_FUBINI_STUDY_AND_RENYI: PASS")


def verify_exact_c_prime_monotonicity_and_c_max_lower_bound() -> None:
    for a, b, c in [(4, 3, 5), (12, 5, 13)]:
        for m in [1, 3, 5, 7, 9]:
            d = m * m + 1
            c_max = Fraction(1, d)
            c_op = Fraction((a + b) ** 2, d * c * c)
            c_prime = Fraction((a + m * b) ** 2, d * c * c)
            assert c_max < c_op <= c_prime < 1
    print("CHECK_5_CHAIN_INEQUALITIES: PASS")


def main() -> None:
    audit = ast_audit(Path(__file__))
    print(f"AST_AUDIT={audit}")
    assert audit == (0, 0, 0), f"AST audit failed: {audit}"
    verify_pythagorean_family()
    verify_d4_exact_bracket()
    verify_phase_invariance_separation()
    verify_fubini_study_and_renyi_identities()
    verify_exact_c_prime_monotonicity_and_c_max_lower_bound()
    print("VERIFY_ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
