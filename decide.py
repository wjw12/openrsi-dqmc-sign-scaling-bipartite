"""Confidence intervals for the average sign and comparison of two decay laws on the finite parameter list.
Usage: python decide.py FILE, where FILE is a JSON list with one entry
{"U", "tp", "mu", "L", "n", "negative", "tau"} for every point of the list."""
import json
import sys
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta as beta_distribution

DTAU = 0.1
SIZES = (4, 6, 8, 10, 12)
COUPLINGS = (2, 4)
PERTURBATIONS = ((0.15, 0.0), (0.3, 0.0), (0.0, 0.3), (0.0, 0.6))
ERROR = 0.05


def autocorrelation_time(series):
    """Integrated autocorrelation time (1/2 for independent data); series has shape (measurements, chains)."""
    d = series - series.mean()
    var = (d * d).mean()
    if var == 0.0:
        return 0.5
    tau = 0.5
    for t in range(1, len(d) // 2):
        tau += (d[t:] * d[:-t]).mean() / var
        if t >= 5.0 * tau:
            break
    return max(tau, 0.5)


def sign_interval(n, negative, tau, error):
    """Clopper-Pearson interval for S = 1 - 2 p with n / (2 tau) effective measurements."""
    m, k = n / (2.0 * tau), negative / (2.0 * tau)
    p_low = beta_distribution.ppf(error / 2, k, m - k + 1) if negative > 0 else 0.0
    p_high = beta_distribution.ppf(1 - error / 2, k + 1, m - k) if negative < n else 1.0
    return 1.0 - 2.0 * p_high, 1.0 - 2.0 * p_low


def slope_range(x, low, high):
    """Range of b >= 0 for which some a gives low <= exp(a - b x) <= high at every size; None if there is none."""
    x, low, high = map(np.asarray, (x, low, high))
    pos = low > 0.0
    A = np.vstack([np.column_stack([np.ones(len(x)), -x]), np.column_stack([-np.ones(pos.sum()), x[pos]])])
    c = np.concatenate([np.log(high), -np.log(low[pos])])
    ends = []
    for direction in (1.0, -1.0):
        r = linprog([0.0, direction], A_ub=A, b_ub=c, bounds=[(None, None), (0.0, None)])
        if r.status == 2:
            return None
        ends.append(np.inf if r.status == 3 else float(r.x[1]))
    return tuple(ends)


def compare(points):
    """points: list of dicts with beta_N, n, negative, tau for one (U, t', mu) and all sizes of the list."""
    x = np.array([p["beta_N"] for p in points], float)
    low, high = np.array([sign_interval(p["n"], p["negative"], p["tau"], ERROR / len(points)) for p in points]).T
    extensive = slope_range(x / x.max(), low, high)
    power = slope_range(np.log(x), low, high)
    if extensive is not None:
        extensive = tuple(float(e / x.max()) for e in extensive)
    result = {(True, False): "extensive", (False, True): "power law",
              (True, True): "undecided", (False, False): "neither"}[extensive is not None, power is not None]
    return {"result": result, "rate": extensive, "exponent": power,
            "S_low": low.tolist(), "S_high": high.tolist()}


def width_limit(point):
    return 0.01 if 1.0 - 2.0 * point["negative"] / point["n"] > 0.95 else 0.04


def check(entries):
    """Reject an incomplete or too inaccurate table, otherwise return the eight comparisons."""
    table = {(e["U"], e["tp"], e["mu"], e["L"]): e for e in entries}
    grid = [(U, tp, mu, L) for U, (tp, mu), L in product(COUPLINGS, PERTURBATIONS, SIZES)]
    if len(entries) != len(grid) or set(table) != set(grid):
        raise ValueError("the table must contain every point of the list exactly once")
    if any(not 0 <= e["negative"] <= e["n"] or e["tau"] < 0.5 for e in entries):
        raise ValueError("need 0 <= negative <= n and tau >= 1/2")
    results = []
    for U, (tp, mu) in product(COUPLINGS, PERTURBATIONS):
        points = [{**table[U, tp, mu, L], "beta_N": L**3} for L in SIZES]
        r = compare(points)
        if any(high - low > width_limit(p) for p, low, high in zip(points, r["S_low"], r["S_high"])):
            raise ValueError(f"interval too wide at U={U}, t'={tp}, mu={mu}")
        results.append({"U": U, "tp": tp, "mu": mu, **r})
    return results


if __name__ == "__main__":
    for r in check(json.load(open(sys.argv[1]))):
        print(r)
