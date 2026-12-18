"""50-digit mpmath high-precision verification for the resolution of the
Grudka-Horodecki-Horodecki-Horodecki-Klobus-Pankowski (PRA 2013)
two-vs-two mutual uncertainty conjecture.
"""

import mpmath as mp

mp.mp.dps = 55


def mp_log2(x):
    return mp.log(x) / mp.log(2)


def exact_c_op_rot_fourier(d: int, cos_t, sin_t):
    sin_2t = 2 * cos_t * sin_t
    if d % 2 == 0:
        return (1 + sin_2t) / d
    return (1 + sin_2t * mp.cos(mp.pi / (2 * d))) / d


def exact_c_prime_rot_fourier(d: int, cos_t, sin_t):
    amin = mp.acos(1 / mp.sqrt(d))
    t = mp.atan2(sin_t, cos_t)
    if t >= amin:
        return mp.mpf(1)
    return mp.cos(amin - t) ** 2


def check_table_1():
    print("=== TABLE 1 (50-digit mpmath, t = arctan(3/4): cos t = 4/5, sin t = 3/5) ===")
    cos_t = mp.mpf(4) / 5
    sin_t = mp.mpf(3) / 5
    t = mp.atan2(sin_t, cos_t)
    asymp_const = mp.log((sin_t ** 2) / (1 + 2 * cos_t * sin_t))
    print(f"t = {mp.nstr(t, 16)}, asymp_const_nats = {mp.nstr(asymp_const, 12)}, asymp_const_bits = {mp.nstr(asymp_const / mp.log(2), 12)}")
    for d in [2, 3, 4, 5, 6, 7, 10, 26, 50, 82]:
        cop = exact_c_op_rot_fourier(d, cos_t, sin_t)
        cp = exact_c_prime_rot_fourier(d, cos_t, sin_t)
        ratio = cp / cop
        gain_nats = mp.log(ratio)
        gain_bits = mp_log2(ratio)
        assert cop <= cp + mp.mpf("1e-50")
        if d == 2:
            assert abs(cp - cop) < mp.mpf("1e-50")
        else:
            assert cp - cop > mp.mpf("1e-10")
        print(
            f"d={d:2d} | c_op={mp.nstr(cop, 12):>14s} | c'_min={mp.nstr(cp, 12):>14s} "
            f"| c'/c_op={mp.nstr(ratio, 10):>12s} | gain_nats={mp.nstr(gain_nats, 10):>11s} "
            f"| gain_bits={mp.nstr(gain_bits, 10):>11s}"
        )


def check_bruteforce_2x2_block_50dps():
    cos_t = mp.mpf(4) / 5
    sin_t = mp.mpf(3) / 5
    for d in [2, 3, 4, 5, 6]:
        omega = mp.exp(2j * mp.pi / d)
        best = mp.mpf(0)
        for i0 in range(d):
            for i1 in range(d):
                for j0 in range(d):
                    for j1 in range(d):
                        w00 = omega ** (-(i0 * j0)) / mp.sqrt(d)
                        w10 = omega ** (-(i1 * j0)) / mp.sqrt(d)
                        w01 = omega ** (-(i0 * j1)) / mp.sqrt(d)
                        w11 = omega ** (-(i1 * j1)) / mp.sqrt(d)
                        m00 = cos_t * w00
                        m01 = sin_t * w10
                        m10 = -sin_t * w01
                        m11 = cos_t * w11
                        a = abs(m00) ** 2 + abs(m10) ** 2
                        c = abs(m01) ** 2 + abs(m11) ** 2
                        b = mp.conj(m00) * m01 + mp.conj(m10) * m11
                        tr = a + c
                        det = a * c - abs(b) ** 2
                        disc = mp.sqrt(max(mp.mpf(0), tr * tr - 4 * det))
                        lam_max = (tr + disc) / 2
                        if lam_max > best:
                            best = lam_max
        ana = exact_c_op_rot_fourier(d, cos_t, sin_t)
        err = abs(best - ana)
        assert err < mp.mpf("1e-48"), f"d={d} err={err}"
    print("CHECK_BRUTEFORCE_50DPS: PASS")


def check_c_prime_attainment_three_regimes():
    amin = mp.acos(mp.mpf("0.5"))
    t = mp.atan(mp.mpf(3) / 4)
    assert t < amin
    ov1 = (mp.cos(t) * mp.cos(amin) + mp.sin(t) * mp.sin(amin)) ** 2
    assert abs(ov1 - mp.cos(amin - t) ** 2) < mp.mpf("1e-50")

    amin2 = mp.pi / 4
    th2 = mp.pi / 3
    val = (mp.cos(amin2) ** 2 - mp.cos(th2) ** 2) / (mp.sin(th2) ** 2)
    s = (1 - mp.sqrt(val)) / 2
    z = s * mp.exp(1j * th2) + (1 - s) * mp.exp(-1j * th2)
    assert abs(abs(z) - mp.cos(amin2)) < mp.mpf("1e-50")

    amin3 = mp.acos(1 / mp.sqrt(3))
    s3 = (1 + 2 * mp.cos(amin3)) / 3
    assert 0 < s3 < 1
    w = mp.exp(2j * mp.pi / 3)
    z3 = s3 * 1 + ((1 - s3) / 2) * (w + w ** 2)
    assert abs(abs(z3) - mp.cos(amin3)) < mp.mpf("1e-50")
    print("CHECK_C_PRIME_THREE_REGIMES_50DPS: PASS")


def arimoto_cond_ent_mp(P, alpha):
    dA = len(P)
    dB = len(P[0])
    if alpha == mp.inf:
        s = mp.fsum(max(row) for row in P)
        return -mp.log(s)
    if alpha == 1:
        tot = mp.mpf(0)
        for k in range(dA):
            pk = mp.fsum(P[k])
            if pk > 0:
                for i in range(dB):
                    if P[k][i] > 0:
                        tot -= P[k][i] * mp.log(P[k][i] / pk)
        return tot
    s = mp.mpf(0)
    for k in range(dA):
        inner = mp.fsum(p ** alpha for p in P[k] if p > 0)
        if inner > 0:
            s += inner ** (1 / alpha)
    return (alpha / (1 - alpha)) * mp.log(s)


def mutual_info_mp(P):
    dA = len(P)
    dB = len(P[0])
    pA = [mp.fsum(P[k]) for k in range(dA)]
    pB = [mp.fsum(P[k][i] for k in range(dA)) for i in range(dB)]
    tot = mp.mpf(0)
    for k in range(dA):
        for i in range(dB):
            if P[k][i] > 0:
                tot += P[k][i] * mp.log(P[k][i] / (pA[k] * pB[i]))
    return tot


def check_mixed_state_arimoto_50dps():
    cos_t = mp.mpf(4) / 5
    sin_t = mp.mpf(3) / 5
    for d in [2, 3, 4]:
        cop = exact_c_op_rot_fourier(d, cos_t, sin_t)
        cp = exact_c_prime_rot_fourier(d, cos_t, sin_t)
        Udag = [[mp.mpc(0)] * d for _ in range(d)]
        for k in range(d):
            Udag[k][k] = mp.mpc(1)
        Udag[0][0] = mp.mpc(cos_t)
        Udag[0][1] = mp.mpc(sin_t)
        Udag[1][0] = mp.mpc(-sin_t)
        Udag[1][1] = mp.mpc(cos_t)
        omega = mp.exp(2j * mp.pi / d)
        W = [[(omega ** (-(i * j))) / mp.sqrt(d) for j in range(d)] for i in range(d)]

        psi1 = [[mp.mpc(0)] * d for _ in range(d)]
        for k in range(d):
            psi1[k][k] = mp.mpc(2 if k == 0 else 1)
        n1 = mp.sqrt(mp.fsum(abs(psi1[k][i]) ** 2 for k in range(d) for i in range(d)))
        psi1 = [[psi1[k][i] / n1 for i in range(d)] for k in range(d)]

        psi2 = [[mp.mpc(1 if k == i else (mp.mpf("0.2") if (k + i) % 2 == 1 else 0)) for i in range(d)] for k in range(d)]
        n2 = mp.sqrt(mp.fsum(abs(psi2[k][i]) ** 2 for k in range(d) for i in range(d)))
        psi2 = [[psi2[k][i] / n2 for i in range(d)] for k in range(d)]

        def transform(Psi):
            tmp = [[mp.fsum(Udag[k][r] * Psi[r][i] for r in range(d)) for i in range(d)] for k in range(d)]
            return [[mp.fsum(tmp[k][i] * W[i][j] for i in range(d)) for j in range(d)] for k in range(d)]

        T1 = transform(psi1)
        T2 = transform(psi2)
        lam = mp.mpf(3) / 5
        P1 = [[lam * abs(psi1[k][i]) ** 2 + (1 - lam) * abs(psi2[k][i]) ** 2 for i in range(d)] for k in range(d)]
        P2 = [[lam * abs(T1[k][j]) ** 2 + (1 - lam) * abs(T2[k][j]) ** 2 for j in range(d)] for k in range(d)]

        for alpha, beta in [
            (mp.mpf(1) / 2, mp.inf),
            (mp.mpf(3) / 5, mp.mpf(3)),
            (mp.mpf(3) / 4, mp.mpf(3) / 2),
            (mp.mpf(9) / 10, mp.mpf(9) / 8),
            (mp.mpf(1), mp.mpf(1)),
        ]:
            h1 = arimoto_cond_ent_mp(P1, alpha)
            h2 = arimoto_cond_ent_mp(P2, beta)
            assert h1 + h2 >= -mp.log(cop) - mp.mpf("1e-48")
            assert -mp.log(cop) >= -mp.log(cp) - mp.mpf("1e-48")

        mi_sum = mutual_info_mp(P1) + mutual_info_mp(P2)
        assert mi_sum <= 2 * mp.log(d) + mp.log(cop) + mp.mpf("1e-48")
        assert 2 * mp.log(d) + mp.log(cop) <= 2 * mp.log(d) + mp.log(cp) + mp.mpf("1e-48")
    print("CHECK_MIXED_ARIMOTO_AND_MI_50DPS: PASS")


def main():
    check_table_1()
    check_bruteforce_2x2_block_50dps()
    check_c_prime_attainment_three_regimes()
    check_mixed_state_arimoto_50dps()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
