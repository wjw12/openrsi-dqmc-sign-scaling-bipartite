"""Monte Carlo table: python table.py sign|bound L [L ...]. Writes sign.json or bound.json."""
import json
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

from baseline import hopping, seam_sign, slogdet_weight, sweeps
from decide import COUPLINGS, DTAU, PERTURBATIONS, autocorrelation_time

CHAINS, WARM = 32, 20
MEASURE = {4: 400, 6: 120, 8: 60}


def sign_run(U, tp, mu, L):
    h = hopping(L, L, tp, mu, seam_sign(L))
    rng = np.random.default_rng([L, int(U), round(100 * tp), round(100 * mu)])
    run = list(islice(((s.copy(), w.copy(), e) for _, s, w, e in sweeps(h, h, U, DTAU, 10 * L, CHAINS, rng)),
                      WARM, WARM + MEASURE[L]))
    s, w = np.array([r[0] for r in run]), np.array([r[1] for r in run])
    total = s.prod(1)
    tau = max(autocorrelation_time(q) for q in (s[:, 0], s[:, 1], total, w))
    return {"n": total.size, "negative": int((total < 0).sum()), "negative_up": int((s[:, 0] < 0).sum()),
            "tau": tau, "green_error": max(r[2] for r in run)}


def bound_run(U, tp, mu, L):
    """Mean of W(lambda)/W_s in the sign-free ensemble W_s; it is a lower bound of the average sign."""
    seam, M = seam_sign(L), 10 * L
    h, h_minus = hopping(L, L, tp, mu, seam), hopping(L, L, -tp, -mu, seam)
    rng = np.random.default_rng([1, L, int(U), round(100 * tp), round(100 * mu)])
    ratio = []
    for sigma, s, _, _ in islice(sweeps(h, h_minus, U, DTAU, M, CHAINS, rng), WARM, WARM + MEASURE[L] // 2):
        assert (s.prod(0) > 0).all()
        s1, l1 = slogdet_weight(sigma, h, U, DTAU, -1)
        s2, l2 = slogdet_weight(sigma, h_minus, U, DTAU, -1)
        ratio.append(s1 * s2 * np.exp(l1 - l2 - DTAU * M * mu * L * L))
    chain_means = np.mean(ratio, axis=0)
    return {"bound": chain_means.mean(), "bound_error": chain_means.std(ddof=1) / CHAINS**0.5}


if __name__ == "__main__":
    kind, sizes = sys.argv[1], [int(a) for a in sys.argv[2:]]
    file = Path(__file__).with_name(kind + ".json")
    table = json.loads(file.read_text()) if file.exists() else []
    for L in sizes:
        for U in COUPLINGS:
            for tp, mu in PERTURBATIONS:
                start = time.time()
                row = {"U": U, "tp": tp, "mu": mu, "L": L, **{"sign": sign_run, "bound": bound_run}[kind](U, tp, mu, L)}
                row["seconds"] = round(time.time() - start, 1)
                print(kind, row, flush=True)
                table = [r for r in table if [r[k] for k in ("U", "tp", "mu", "L")] != [U, tp, mu, L]] + [row]
                file.write_text(json.dumps(table, indent=1) + "\n")
