# Separating Polynomial vs Extensive Average-Sign Decay in Hirsch $\mathbb{Z}_2$ DQMC on Perturbed Bipartite Dirac Lattices

Reference baseline, sign-free control verifier, and pre-registered AIC/BIC model-selection harness for determining whether weakly breaking bipartite particle-hole symmetry ($\lambda = t'/t$ or $\mu/t$) in standard discrete Hirsch $\mathbb{Z}_2$ DQMC ($\Delta\tau = 0.1$) on the $\pi$-flux square or honeycomb lattice ($t=1, U=2, \beta = c L$) yields polynomial average-sign decay $\langle s \rangle \sim (\beta N)^{-\alpha}$ or extensive exponential decay $\langle s \rangle \sim e^{-\beta N \Delta f(\lambda)}$ with $\Delta f(\lambda) \ge c_0 \lambda^2$.

## Quick start

```bash
python3 baseline.py
```

`baseline.py` requires only Python 3.10+ and NumPy. It verifies exact sign-freedom ($\langle s \rangle = 1.000000$, zero negative weights across all $4096$ configurations at $M=3, U=2, \Delta\tau=0.1$) on the $2\times 2$ $\pi$-flux lattice, demonstrates genuine sign flips at $U=6, \beta=4.0$ once $t'\neq 0$ or $\mu\neq 0$, and provides the pre-registered weighted-least-squares AIC/BIC test `aic_bic_sign_test()`.

## Verified $2\times 2$ $\pi$-flux baseline (`results.json`)

- **Exact enumeration ($U=2, M=3, \beta=0.3, \Delta\tau=0.1, 4096$ configs):** at $(t'=0, \mu=0)$, $\langle s \rangle = 1.000000$, negative-weight fraction $= 0.00000$.
- **Metropolis DQMC ($U=6, M=40, \beta=4.0, \Delta\tau=0.1$):**
  - $(t'=0.0, \mu=0.0)$: $\langle s \rangle = 1.00000 \pm 0.00000$
  - $(t'=0.5, \mu=0.0)$: $\langle s \rangle = 0.97838 \pm 0.01195$
  - $(t'=0.0, \mu=1.0)$: $\langle s \rangle = 0.99459 \pm 0.00541$

## Files

- `baseline.py`: Exact $2\times 2$ $\pi$-flux Hirsch $\mathbb{Z}_2$ DQMC control and AIC/BIC verifier.
- `results.json`: Exact output produced by `python3 baseline.py`.
- `log.md`: Problem refinement and verification log.
