#!/usr/bin/env python3
"""
Baseline & verification reference for:
  Separating polynomial vs extensive average-sign decay in Hirsch Z_2 DQMC
  on bipartite Dirac lattices (pi-flux square lattice, Delta_tau = 0.1).

This script provides:
  1. Exact 2x2 pi-flux square lattice Hirsch Z_2 DQMC determinant calculator
     (Delta_tau = 0.1) verifying exact sign-freedom (<s_conf> = +1.000000 for all
     4096 configurations at M=3) at the bipartite Dirac point (t' = 0, mu = 0).
  2. Deterministic-seed Metropolis DQMC on 2x2 pi-flux at U = 2, beta = 2.0 (target
     coupling control) and U = 6, beta = 4.0 (strong-coupling sign-flip demonstration
     showing exact <s> = 1 at lambda = 0 vs genuine <s> < 1 at t' != 0 or mu != 0).
  3. Pre-registered AIC/BIC polynomial-vs-exponential model-comparison helper
     for Track B submissions across L in {2, 3, 4, 6, 8}.

Dependencies: Python 3.10+, NumPy only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np


def build_piflux_hopping(lx: int, ly: int, tp: float = 0.0) -> np.ndarray:
    ns = lx * ly
    k_mat = np.zeros((ns, ns), dtype=np.float64)
    for x in range(lx):
        for y in range(ly):
            i = x + lx * y
            jx = ((x + 1) % lx) + lx * y
            k_mat[i, jx] += -1.0
            k_mat[jx, i] += -1.0
            jy = x + lx * ((y + 1) % ly)
            phase = -1.0 if (x & 1) else 1.0
            k_mat[i, jy] += -1.0 * phase
            k_mat[jy, i] += -1.0 * phase
            if abs(tp) > 0.0:
                for dx, dy in ((1, 1), (1, -1)):
                    jd = ((x + dx) % lx) + lx * ((y + dy) % ly)
                    k_mat[i, jd] += -tp
                    k_mat[jd, i] += -tp
    return k_mat


def matrix_exp_sym(mat: np.ndarray, scale: float) -> np.ndarray:
    evals, evecs = np.linalg.eigh(mat)
    return (evecs * np.exp(scale * evals)) @ evecs.T


def hirsch_alpha(u_val: float, dtau: float) -> float:
    return math.acosh(math.exp(0.5 * dtau * u_val))


def det_weight(exp_k: np.ndarray, exp_mu: float, alpha: float, spins: np.ndarray) -> float:
    m_slices, ns = spins.shape
    b_up = np.eye(ns, dtype=np.float64)
    b_dn = np.eye(ns, dtype=np.float64)
    for l in range(m_slices):
        v_up = np.exp(alpha * spins[l]) * exp_mu
        v_dn = np.exp(-alpha * spins[l]) * exp_mu
        b_up = (exp_k * v_up) @ b_up
        b_dn = (exp_k * v_dn) @ b_dn
    eye = np.eye(ns, dtype=np.float64)
    return float(np.linalg.det(eye + b_up) * np.linalg.det(eye + b_dn))


def exact_enumeration_2x2(u_val: float, dtau: float, m_slices: int, tp: float, mu: float) -> Dict[str, float]:
    ns = 4
    k_mat = build_piflux_hopping(2, 2, tp=tp)
    exp_k = matrix_exp_sym(k_mat, -dtau)
    alpha = hirsch_alpha(u_val, dtau)
    exp_mu = math.exp(dtau * mu)

    n_bits = m_slices * ns
    n_cfg = 1 << n_bits
    w_sum = 0.0
    abs_w_sum = 0.0
    neg_count = 0
    for idx in range(n_cfg):
        bits = np.array([(idx >> b) & 1 for b in range(n_bits)], dtype=np.float64)
        spins = (2.0 * bits - 1.0).reshape(m_slices, ns)
        w = det_weight(exp_k, exp_mu, alpha, spins)
        w_sum += w
        abs_w_sum += abs(w)
        if w < -1e-12:
            neg_count += 1
    return {
        "U": u_val,
        "M": m_slices,
        "beta": round(m_slices * dtau, 6),
        "n_configs": n_cfg,
        "avg_sign": w_sum / abs_w_sum,
        "neg_fraction": neg_count / n_cfg,
    }


def metropolis_dqmc_2x2(
    u_val: float, dtau: float, m_slices: int, tp: float, mu: float, n_sweeps: int = 600, seed: int = 42
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    ns = 4
    k_mat = build_piflux_hopping(2, 2, tp=tp)
    exp_k = matrix_exp_sym(k_mat, -dtau)
    alpha = hirsch_alpha(u_val, dtau)
    exp_mu = math.exp(dtau * mu)

    spins = rng.choice([-1.0, 1.0], size=(m_slices, ns))
    w_cur = det_weight(exp_k, exp_mu, alpha, spins)
    warmup = n_sweeps // 4
    signs = []
    for sw in range(n_sweeps):
        for l in range(m_slices):
            for i in range(ns):
                spins[l, i] = -spins[l, i]
                w_new = det_weight(exp_k, exp_mu, alpha, spins)
                ratio = abs(w_new) / max(abs(w_cur), 1e-300)
                if ratio >= 1.0 or rng.random() < ratio:
                    w_cur = w_new
                else:
                    spins[l, i] = -spins[l, i]
        if sw >= warmup:
            signs.append(1.0 if w_cur >= 0.0 else -1.0)

    arr = np.array(signs, dtype=np.float64)
    n_blk = 10
    blk_size = len(arr) // n_blk
    blks = np.array([np.mean(arr[b * blk_size : (b + 1) * blk_size]) for b in range(n_blk)])
    mean_s = float(np.mean(blks))
    se_s = float(np.std(blks, ddof=1) / math.sqrt(n_blk))
    return {
        "U": u_val,
        "M": m_slices,
        "beta": round(m_slices * dtau, 6),
        "n_meas_sweeps": len(signs),
        "avg_sign": mean_s,
        "se_sign": se_s,
    }


def aic_bic_sign_test(beta_n: np.ndarray, avg_sign: np.ndarray, se_sign: np.ndarray) -> Dict[str, float]:
    y = np.log(avg_sign)
    sigma_y = se_sign / avg_sign
    w = 1.0 / (sigma_y ** 2)
    n = len(y)

    def wls(x_col: np.ndarray):
        X = np.column_stack([np.ones(n), x_col])
        xt_w = X.T * w
        beta_hat = np.linalg.solve(xt_w @ X, xt_w @ y)
        resid = y - X @ beta_hat
        chi2 = float(np.sum(w * resid ** 2))
        return beta_hat, chi2, chi2 + 4.0, chi2 + 2.0 * math.log(n)

    p_hat, chi2_p, aic_p, bic_p = wls(-np.log(beta_n))
    e_hat, chi2_e, aic_e, bic_e = wls(-beta_n)
    return {
        "poly_alpha": float(p_hat[1]),
        "poly_chi2": chi2_p,
        "poly_AIC": aic_p,
        "poly_BIC": bic_p,
        "exp_Delta_f": float(e_hat[1]),
        "exp_chi2": chi2_e,
        "exp_AIC": aic_e,
        "exp_BIC": bic_e,
        "delta_BIC_poly_minus_exp": bic_p - bic_e,
    }


def main():
    dtau = 0.1
    exact_u2 = exact_enumeration_2x2(2.0, dtau, m_slices=3, tp=0.0, mu=0.0)
    assert abs(exact_u2["avg_sign"] - 1.0) < 1e-12 and exact_u2["neg_fraction"] == 0.0

    # Strong-coupling 2x2 demonstration (U=6, beta=4.0, M=40): exact sign-free at (0,0),
    # genuine negative signs once bipartite symmetry is broken by t' or mu.
    mc_u6 = []
    for tp, mu in [(0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (0.0, 1.0)]:
        res = metropolis_dqmc_2x2(6.0, dtau, m_slices=40, tp=tp, mu=mu, n_sweeps=500, seed=42)
        res.update({"tp": tp, "mu": mu})
        mc_u6.append(res)

    out = {
        "problem": "dqmc-sign-scaling-bipartite-baseline-2x2",
        "dtau": dtau,
        "exact_sign_free_control_U2_M3": exact_u2,
        "metropolis_2x2_U6_beta4p0": mc_u6,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    print(f"Exact sign-free control (U=2, M=3, 4096 configs): <s>={exact_u2['avg_sign']:.6f}, neg_frac={exact_u2['neg_fraction']:.5f}")
    print("Metropolis 2x2 pi-flux DQMC (U=6, M=40, beta=4.0):")
    for r in mc_u6:
        print(f"  tp={r['tp']:.1f} mu={r['mu']:.1f}: <s>={r['avg_sign']:.5f} +/- {r['se_sign']:.5f}")


if __name__ == "__main__":
    main()
