"""Pytest verification suite (including adversarial negative controls) for the
resolution of the Grudka-Horodecki-Horodecki-Horodecki-Klobus-Pankowski (2013)
two-vs-two mutual uncertainty conjecture.
"""

from itertools import product
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def mutual_info(P: np.ndarray) -> float:
    P = np.maximum(P, 0.0)
    P = P / np.sum(P)
    pA = np.sum(P, axis=1, keepdims=True)
    pB = np.sum(P, axis=0, keepdims=True)
    mask = P > 1e-15
    return float(np.sum(P[mask] * np.log(P[mask] / (pA @ pB)[mask])))


def arimoto_cond_ent(P: np.ndarray, alpha: float) -> float:
    P = np.maximum(P, 0.0)
    P = P / np.sum(P)
    if np.isinf(alpha):
        return float(-np.log(np.sum(np.max(P, axis=1))))
    if abs(alpha - 1.0) < 1e-12:
        pA = np.sum(P, axis=1, keepdims=True)
        mask = P > 1e-15
        return float(-np.sum(P[mask] * np.log(P[mask] / np.broadcast_to(pA, P.shape)[mask])))
    s = np.sum(np.sum(np.where(P > 0, P ** alpha, 0.0), axis=1) ** (1.0 / alpha))
    return float((alpha / (1.0 - alpha)) * np.log(s))


def exact_c_prime(U: np.ndarray, B1: np.ndarray, B2: np.ndarray) -> float:
    ev = np.linalg.eigvals(U)
    angs = np.sort(np.mod(np.angle(ev), 2 * np.pi))
    gaps = np.diff(angs)
    wrap_gap = (angs[0] + 2 * np.pi) - angs[-1]
    max_gap = max(float(np.max(gaps)) if len(gaps) else 2 * np.pi, float(wrap_gap))
    arc_len = 2 * np.pi - max_gap
    theta = min(np.pi / 2.0, arc_len / 2.0)
    ov_max = float(np.max(np.abs(B1.conj().T @ B2)))
    alpha_min = float(np.arccos(min(1.0, ov_max)))
    if alpha_min <= theta:
        return 1.0
    return float(np.cos(alpha_min - theta) ** 2)


def exact_c_op(U: np.ndarray, W: np.ndarray) -> float:
    dA, dB = U.shape[0], W.shape[0]
    Udag = U.conj().T
    best = 0.0
    for ivec in product(range(dB), repeat=dA):
        for jvec in product(range(dB), repeat=dA):
            M = Udag * W[np.ix_(ivec, jvec)].T
            s = float(np.linalg.norm(M, 2) ** 2)
            if s > best:
                best = s
    return best


def rand_unitary(rng: np.random.Generator, d: int) -> np.ndarray:
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    return Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))


def test_zero_float_script_passes():
    res = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST_AUDIT=(0, 0, 0)" in res.stdout
    assert "VERIFY_ZERO_FLOAT_ALL_PASS" in res.stdout


def test_hp_check_script_passes():
    res = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in res.stdout


def test_c_prime_matches_unitary_orbit_maximization():
    rng = np.random.default_rng(1001)
    for d in [2, 3, 4]:
        B1 = np.eye(d, dtype=complex)
        B2 = rand_unitary(rng, d)
        V0 = rand_unitary(rng, d)
        U = V0 @ np.diag(np.exp(1j * np.linspace(-0.25, 0.25, d))) @ V0.conj().T
        cp_exact = exact_c_prime(U, B1, B2)
        mc_max = 0.0
        for _ in range(1500):
            V = rand_unitary(rng, d)
            val = float(np.max(np.abs(B1.conj().T @ V @ U.T @ V.conj().T @ B2) ** 2))
            if val > mc_max:
                mc_max = val
        assert mc_max <= cp_exact + 1e-12


def test_c_op_chain_and_phase_permutation_invariance():
    rng = np.random.default_rng(2002)
    for d in [2, 3]:
        B1 = np.eye(d, dtype=complex)
        B2 = rand_unitary(rng, d)
        W = B2.conj()
        c_max = float(np.max(np.abs(W) ** 2))
        V0 = rand_unitary(rng, d)
        U = V0 @ np.diag(np.exp(1j * np.linspace(-0.3, 0.3, d))) @ V0.conj().T
        cop = exact_c_op(U, W)
        cp = exact_c_prime(U, B1, B2)
        assert c_max - 1e-12 <= cop <= cp + 1e-12

        D = np.diag(np.exp(1j * rng.uniform(0, 2 * np.pi, d)))
        perm = np.eye(d)[rng.permutation(d)]
        cop_shifted = exact_c_op(U @ D @ perm, W)
        assert abs(cop_shifted - cop) < 1e-12


def test_universal_arimoto_and_mutual_info_bounds_mixed_and_asymmetric():
    rng = np.random.default_rng(3003)
    for dA, dB in [(2, 2), (2, 3), (3, 2), (3, 3)]:
        F_B = np.array([[np.exp(2j * np.pi * j * k / dB) / np.sqrt(dB) for k in range(dB)] for j in range(dB)])
        W = F_B.conj()
        V0 = rand_unitary(rng, dA)
        U = V0 @ np.diag(np.exp(1j * np.linspace(-0.2, 0.2, dA))) @ V0.conj().T
        cop = exact_c_op(U, W)
        cp = exact_c_prime(U, np.eye(dB), F_B)
        assert cop <= cp + 1e-12

        for rank in [1, 3]:
            Ps = rng.normal(size=(dA, dB, rank)) + 1j * rng.normal(size=(dA, dB, rank))
            Ps /= np.linalg.norm(Ps)
            P1 = np.sum(np.abs(Ps) ** 2, axis=2)
            Ps2 = np.einsum("kr,rie,ij->kje", U.conj().T, Ps, W)
            P2 = np.sum(np.abs(Ps2) ** 2, axis=2)
            for alpha, beta in [(0.5, np.inf), (0.6, 3.0), (0.75, 1.5), (1.0, 1.0)]:
                assert arimoto_cond_ent(P1, alpha) + arimoto_cond_ent(P2, beta) >= -np.log(cop) - 1e-11
                assert arimoto_cond_ent(P1, beta) + arimoto_cond_ent(P2, alpha) >= -np.log(cop) - 1e-11
            mi_sum = mutual_info(P1) + mutual_info(P2)
            assert mi_sum <= 2 * np.log(dB) + np.log(cop) + 1e-11
            assert mi_sum <= 2 * np.log(dB) + np.log(cp) + 1e-11


def test_negative_control_strict_violation_of_naive_one_vs_two_bound():
    d = 2
    t = np.arctan(3.0 / 4.0)
    U = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=complex)
    F2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    psi = np.eye(2, dtype=complex) / np.sqrt(2)
    P1 = np.abs(psi) ** 2
    P2 = np.abs(U.conj().T @ psi @ F2.conj()) ** 2
    mi_sum = mutual_info(P1) + mutual_info(P2)
    naive_hall_bound = 2 * np.log(d) + np.log(0.5)
    assert mi_sum > naive_hall_bound + 0.1
    assert mi_sum <= 2 * np.log(d) + np.log(49.0 / 50.0) + 1e-12


def test_negative_control_non_dual_renyi_fails():
    theta = np.pi / 8
    v = np.array([np.cos(theta), np.sin(theta)])
    F2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    P1 = np.array([v ** 2, [0.0, 0.0]])
    P2 = np.array([(F2 @ v) ** 2, [0.0, 0.0]])
    h_inf_sum = arimoto_cond_ent(P1, np.inf) + arimoto_cond_ent(P2, np.inf)
    assert h_inf_sum < np.log(2) - 0.35
