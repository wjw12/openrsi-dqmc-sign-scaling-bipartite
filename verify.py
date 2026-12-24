"""Checks of the lattice, the determinants, the sampler and the decision rule. Needs numpy, scipy, mpmath."""
import json
from itertools import islice
from pathlib import Path

import mpmath
import numpy as np

from baseline import expm_sym, hopping, hs_coupling, seam_sign, slogdet_weight, sweeps, translations
from decide import COUPLINGS, PERTURBATIONS, SIZES, check, compare, sign_interval


def plaquette_signs(h):
    """Product of the four hopping signs around every elementary square of the L x L torus."""
    L = round(len(h) ** 0.5)
    site = lambda x, y: x % L + L * (y % L)
    loops = [[site(x, y), site(x + 1, y), site(x + 1, y + 1), site(x, y + 1)] for x in range(L) for y in range(L)]
    return np.array([np.prod([np.sign(h[c[k], c[k - 1]]) for k in range(4)]) for c in loops])


def staggered(L):
    return np.array([(-1.0) ** (x + y) for y in range(L) for x in range(L)])


def lattice_accepted(h):
    p = staggered(round(len(h) ** 0.5))
    return bool((plaquette_signs(h) == -1).all() and np.abs(p[:, None] * h * p + h).max() == 0
                and ((h != 0).sum(0) == 4).all())


def weights(sigma, h_up, h_dn, U, dtau):
    """Direct product and determinant, for few time slices."""
    d = []
    for spin, h in ((1, h_up), (-1, h_dn)):
        ek, b = expm_sym(h, -dtau), np.eye(len(h))
        for l in range(sigma.shape[1]):
            b = ek @ (np.exp(spin * hs_coupling(U, dtau) * sigma[:, l])[..., None] * b)
        d.append(np.linalg.det(np.eye(len(h)) + b))
    return d[0] * d[1]


def all_fields(M, N):
    for c in np.array_split(np.arange(2 ** (M * N)), max(1, 2 ** (M * N) // 2**15)):
        yield (((c[:, None] >> np.arange(M * N)) & 1) * 2.0 - 1.0).reshape(-1, M, N)


def enumerate_sign(h_up, h_dn, U, dtau, M):
    """Sum of W, sum of |W|, number of negative W over all fields."""
    w = np.concatenate([weights(s, h_up, h_dn, U, dtau) for s in all_fields(M, len(h_up))])
    return w.sum(), np.abs(w).sum(), int((w < 0).sum())


def exact_slogdet(sigma, h, U, dtau, spin):
    """The same determinant with 120 digits; sigma has shape (M, N)."""
    with mpmath.workdps(120):
        N = len(h)
        ek = mpmath.expm(mpmath.matrix(h.tolist()) * (-mpmath.mpf(round(1000 * dtau)) / 1000))
        a = spin * mpmath.acosh(mpmath.exp(mpmath.mpf(U) * round(1000 * dtau) / 2000))
        b = mpmath.eye(N)
        for s in sigma:
            b = ek * mpmath.diag([mpmath.exp(a * int(v)) for v in s]) * b
        d = mpmath.det(mpmath.eye(N) + b)
        return int(mpmath.sign(d)), float(mpmath.log(abs(d)))


def check_lattice():
    for L in SIZES:
        h0, h = hopping(L, L, 0, 0, seam_sign(L)), hopping(L, L, 0.3, 0, seam_sign(L))
        v, p = (h0 - h) / 0.3, staggered(L)
        assert lattice_accepted(h0)
        assert np.abs(p[:, None] * v * p - v).max() < 1e-14 and ((np.abs(v) > 0.5).sum(0) == 4).all()
        g = np.array([seam_sign(L) if y == 0 else 1.0 for y in range(L) for x in range(L)])
        q = np.array([x + L * (-y % L) for y in range(L) for x in range(L)])
        reflected = (g * p)[:, None] * h[np.ix_(q, q)] * (g * p)
        assert np.abs(reflected + h).max() < 1e-14
        print(f"L={L}: flux pi in all {L*L} plaquettes, bipartite, t' has a particle-hole symmetry,",
              "zero modes per spin:", int((np.abs(np.linalg.eigvalsh(h)) < 1e-10).sum()))
    Tx, Ty = translations(2, 2, seam_sign(2))
    print("L=2: |t' matrix| =", np.abs((Tx + Tx.T) @ (Ty - Ty.T)).max())
    for L in (3, 5):
        h = hopping(L, L, 0, 0, 1.0)
        assert not lattice_accepted(h)
        print(f"L={L} rejected: plaquettes without flux pi:", int((plaquette_signs(h) != -1).sum()))


def check_enumeration():
    for Lx, Ly, seam, U, dtau, M in [(4, 4, 1, 2, 0.1, 1), (2, 2, 0, 2, 0.1, 4), (2, 3, 0, 8, 0.5, 3)]:
        h = hopping(Lx, Ly, 0, 0, seam)
        w, a, negative = enumerate_sign(h, h, U, dtau, M)
        assert negative == 0 and abs(w / a - 1) < 1e-13
        print(f"lambda=0, {Lx}x{Ly}, seam={seam}, U={U}, dtau={dtau}, M={M}: all {2**(M*Lx*Ly)} weights positive")
    for tp, mu in ((0.3, 0.0), (0.0, 0.6)):
        h = hopping(4, 4, tp, mu, 1)
        w, a, negative = enumerate_sign(h, h, 4, 0.1, 1)
        print(f"4x4, t'={tp}, mu={mu}, U=4, dtau=0.1, M=1: sum W = {w:.10e}, negative weights: {negative}")
    for tp, mu in ((0.5, 0.0), (0.5, 0.5)):
        h, h_minus = hopping(2, 3, tp, mu, 0), hopping(2, 3, -tp, -mu, 0)
        w, a, negative = enumerate_sign(h, h, 8, 0.5, 3)
        ws, as_, _ = enumerate_sign(h, h_minus, 8, 0.5, 3)
        bound = np.exp(-0.5 * 3 * mu * 6) * w / ws
        assert abs(ws / as_ - 1) < 1e-13 and bound < w / a
        s = np.concatenate([x.prod(0)[None] for _, x, _, _ in
                            islice(sweeps(h, h, 8, 0.5, 3, 500, np.random.default_rng(1), block=2), 20, 420)])
        error = s.mean(0).std(ddof=1) / 500**0.5
        assert abs(s.mean() - w / a) < 4 * error
        print(f"2x3 open, t'={tp}, mu={mu}, U=8, dtau=0.5, M=3: S = {w/a:.8f} ({negative} negative weights),",
              f"lower bound {bound:.8f}, Monte Carlo {s.mean():.5f} +- {error:.5f}")


def check_determinants():
    for L, U, tp, mu in ((4, 4, 0.3, 0.0), (4, 4, 0.0, 0.6), (4, 2, 0.3, 0.0)):
        h = hopping(L, L, tp, mu, seam_sign(L))
        found = {}
        for sigma, sign, _, _ in islice(sweeps(h, h, U, 0.1, 10 * L, 32, np.random.default_rng(5)), 20, 320):
            for k, s in enumerate(sign.T):
                found.setdefault(tuple(int(a) for a in s), sigma[k].copy())
        for signs, sigma in found.items():
            for j, spin in enumerate((1, -1)):
                s, logabs = slogdet_weight(sigma, h, U, 0.1, spin)
                s_exact, log_exact = exact_slogdet(sigma, h, U, 0.1, spin)
                assert s == s_exact == signs[j] and abs(logabs - log_exact) < 1e-8
        print(f"L={L}, U={U}, t'={tp}, mu={mu}: signs {sorted(found)} agree with 120-digit determinants")
    L, rng = 12, np.random.default_rng(6)
    h = hopping(L, L, 0.0, 0.6, seam_sign(L))
    sigma = rng.choice([-1.0, 1.0], size=(8, 10 * L, L * L))
    (s1, l1), (s2, l2) = (slogdet_weight(sigma, h, 4, 0.1, 1, block=b) for b in (5, 2))
    assert (s1 == s2).all()
    print(f"L=12, M=120: stabilization every 5 or 2 slices, same signs, log|det| differs by {np.abs(l1-l2).max():.1e}")


def check_negative_fields():
    fields = json.loads(Path(__file__).with_name("negative_fields.json").read_text())
    for tp, mu in PERTURBATIONS:
        sigma = np.array([[1 if c == "+" else -1 for c in row] for row in fields[f"{tp},{mu}"]])
        h = hopping(4, 4, tp, mu, seam_sign(4))
        up, dn = (exact_slogdet(sigma, h, 2, 0.1, spin) for spin in (1, -1))
        assert up[0] * dn[0] == -1
        print(f"L=4, M=40, U=2, t'={tp}, mu={mu}: field with W < 0, signs {up[0]}, {dn[0]}, ln|W| = {up[1]+dn[1]:.3f}")


def check_rule():
    x = np.array(SIZES, float) ** 3
    table = lambda S, n: [{"beta_N": a, "n": n, "negative": round(n * (1 - s) / 2), "tau": 0.5} for a, s in zip(x, S)]
    for name, S, expected in [("exp(-0.001 x)", np.exp(-0.001 * x), "extensive"),
                              ("(x/64)^-0.3", (x / 64) ** -0.3, "power law"),
                              ("constant 0.99", 0 * x + 0.99, "undecided"),
                              ("no negative sign", 0 * x + 1, "undecided"),
                              ("unresolved sign", 0 * x, "undecided"),
                              ("1 - 6.4/x", 1 - 6.4 / x, "neither")]:
        result = compare(table(S, 20000))["result"]
        assert result == expected
        print(f"rule, S = {name}: {result}")
    print("0 negative of 1000, tau = 1/2, 95%: S >=", round(sign_interval(1000, 0, 0.5, 0.05)[0], 5))
    good = [{"U": U, "tp": tp, "mu": mu, "L": L, "n": 3000, "negative": 0, "tau": 1.0}
            for U in COUPLINGS for tp, mu in PERTURBATIONS for L in SIZES]
    assert len(check(good)) == 8
    bad = {"missing size": good[1:], "point twice": good + good[:1], "L=3": [{**good[0], "L": 3}] + good[1:],
           "negative > n": [{**good[0], "negative": 3001}] + good[1:], "tau < 1/2": [{**good[0], "tau": 0.1}] + good[1:],
           "too few measurements": [{**good[0], "n": 1500}] + good[1:],
           "too few measurements, small S": [{**good[0], "n": 5000, "negative": 2000}] + good[1:]}
    for name, entries in bad.items():
        try:
            check(entries)
        except ValueError as e:
            print(f"rejected ({name}): {e}")
        else:
            raise AssertionError(name)


if __name__ == "__main__":
    check_lattice()
    check_enumeration()
    check_determinants()
    check_negative_fields()
    check_rule()
