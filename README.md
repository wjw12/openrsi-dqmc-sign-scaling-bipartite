# Average sign on the perturbed π-flux square lattice

Programs for the question how the average sign of determinant quantum Monte Carlo decays with size for the Hubbard model on the π-flux square lattice, when a diagonal hopping t' or a chemical potential μ is added to the half-filled bipartite model.

## Model

- Sites (x, y) of an L × L torus, L even, L ≥ 4, N = L². T_x moves (x, y) → (x+1, y) with amplitude 1, T_y moves (x, y) → (x, y+1) with amplitude (−1)^x. A step across the boundary has the extra factor ε = (−1)^(L/2).
- One-particle matrix, t = 1: h(t', μ) = −(T_x + T_xᵀ + T_y + T_yᵀ) − t' (T_x + T_xᵀ)(T_y − T_yᵀ) − μ. Half filling is μ = 0 for every t'.
- Interaction U (n↑ − 1/2)(n↓ − 1/2), Hirsch field σ = ±1 with cosh α = exp(Δτ U/2), Δτ = 0.1, β = L, M = 10 L.
- W(σ) = D↑ D↓, D_s = det(1 + B_M ⋯ B_1), B_l = exp(−Δτ h) diag(exp(s α σ_l)). S = Σ W / Σ |W|.

## Files

- `baseline.py`: lattice, determinants with QR stabilization, Metropolis sampling of |W|.
- `decide.py`: autocorrelation time, Clopper-Pearson interval for S, comparison of the extensive and the power law. `python decide.py FILE` checks a complete table of the 40 points and prints the eight results.
- `verify.py`: all checks listed below, about two minutes.
- `table.py`: `python table.py sign 4 6 8` and `python table.py bound 4 6 8` write `sign.json` and `bound.json`.

```bash
uv run --no-project --with numpy --with scipy --with mpmath python verify.py
```

With some builds of NumPy for macOS, `slogdet` prints floating-point warnings although all results are finite and correct; `verify.py` compares them with 120-digit arithmetic.

## Checks in `verify.py`

- L = 4, 6, 8, 10, 12: flux π through every plaquette including the boundary, bipartite hopping with four neighbours, t' only inside a sublattice, particle-hole symmetry at every t', four zero modes per spin. L = 3 and L = 5 are rejected (3 and 5 plaquettes without flux π). At L = 2 the t' matrix is zero.
- t' = μ = 0, full enumeration: all weights positive for 4 × 4 with M = 1 (65,536 fields), an open 2 × 2 cluster with M = 4 (65,536 fields) and an open 2 × 3 cluster with M = 3 (262,144 fields).
- Open 2 × 3 cluster, U = 8, Δτ = 0.5, M = 3, full enumeration:

| t' | μ | S | negative weights | lower bound of S | Monte Carlo |
|---|---|---|---|---|---|
| 0.5 | 0 | 0.99103877 | 10,344 | 0.80475465 | 0.99072 ± 0.00034 |
| 0.5 | 0.5 | 0.99132959 | 10,272 | 0.46099295 | 0.99118 ± 0.00033 |

- One field with a negative weight for each perturbation at U = 2 (`negative_fields.json`).
- Signs and logarithms of the determinants for L = 4, M = 40 agree with 120-digit arithmetic for all four sign combinations of the two determinants.
- The rule gives the expected result for six synthetic tables, and `decide.py` rejects seven defective ones.

For M ≤ 2 all weights are positive for every t' and μ, because B_1 and B_2 B_1 are similar to positive definite matrices. The enumeration of the 4 × 4 lattice with M = 1 therefore tests the program, not the sign problem.

## Lower bound

With −h(−t', −μ) the staggered transform of h(t', μ), W(σ; t', μ) = exp(βμN − α Σσ) D↑(σ; t', μ) D↑(σ; −t', −μ). The Cauchy-Schwarz inequality gives S ≥ exp(−βμN) Z / Z^s, where Z^s has h(t', μ) for spin up and h(−t', −μ) for spin down and only nonnegative weights.

## Monte Carlo results so far

L = 4, 6, 8; 32 independent chains, 20 sweeps discarded. k is the number of negative signs among n sampled signs, τ the largest integrated autocorrelation time in sweeps, and the interval is the Clopper-Pearson interval with n/2τ trials. The lower bound is measured in the sign-free ensemble Z^s; its error is one standard deviation.

| U | t' | μ | L | k / n | τ | 99% interval for S | computed lower bound of S |
|---|---|---|---|---|---|---|---|
| 2 | 0.15 | 0 | 4 | 0 / 12800 | 1.1 | 0.9982 to 1.0000 | 0.997 ± 0.001 |
| 2 | 0.15 | 0 | 6 | 0 / 3840 | 1.6 | 0.9912 to 1.0000 | 0.978 ± 0.003 |
| 2 | 0.15 | 0 | 8 | 0 / 1920 | 1.8 | 0.9798 to 1.0000 | 0.960 ± 0.007 |
| 2 | 0.3 | 0 | 4 | 0 / 12800 | 1.1 | 0.9982 to 1.0000 | 0.987 ± 0.002 |
| 2 | 0.3 | 0 | 6 | 0 / 3840 | 1.7 | 0.9904 to 1.0000 | 0.942 ± 0.006 |
| 2 | 0.3 | 0 | 8 | 0 / 1920 | 2.0 | 0.9780 to 1.0000 | 0.850 ± 0.013 |
| 2 | 0 | 0.3 | 4 | 0 / 12800 | 1.3 | 0.9979 to 1.0000 | 0.349 ± 0.008 |
| 2 | 0 | 0.3 | 6 | 0 / 3840 | 1.7 | 0.9906 to 1.0000 | 0.253 ± 0.020 |
| 2 | 0 | 0.3 | 8 | 0 / 1920 | 1.9 | 0.9788 to 1.0000 | 0.215 ± 0.023 |
| 2 | 0 | 0.6 | 4 | 0 / 12800 | 1.5 | 0.9975 to 1.0000 | 0.068 ± 0.007 |
| 2 | 0 | 0.6 | 6 | 0 / 3840 | 1.9 | 0.9896 to 1.0000 | 0.076 ± 0.019 |
| 2 | 0 | 0.6 | 8 | 0 / 1920 | 1.8 | 0.9805 to 1.0000 | 0.101 ± 0.013 |
| 4 | 0.15 | 0 | 4 | 16 / 12800 | 1.9 | 0.9923 to 0.9996 | 0.929 ± 0.005 |
| 4 | 0.15 | 0 | 6 | 8 / 3840 | 1.9 | 0.9815 to 0.9998 | 0.778 ± 0.015 |
| 4 | 0.15 | 0 | 8 | 5 / 1920 | 1.6 | 0.9714 to 0.9999 | 0.572 ± 0.025 |
| 4 | 0.3 | 0 | 4 | 49 / 12800 | 2.2 | 0.9843 to 0.9969 | 0.842 ± 0.007 |
| 4 | 0.3 | 0 | 6 | 13 / 3840 | 1.1 | 0.9823 to 0.9983 | 0.521 ± 0.019 |
| 4 | 0.3 | 0 | 8 | 14 / 1920 | 1.2 | 0.9616 to 0.9964 | 0.243 ± 0.027 |
| 4 | 0 | 0.3 | 4 | 15 / 12800 | 1.2 | 0.9940 to 0.9994 | 0.222 ± 0.013 |
| 4 | 0 | 0.3 | 6 | 18 / 3840 | 1.0 | 0.9790 to 0.9968 | 0.104 ± 0.015 |
| 4 | 0 | 0.3 | 8 | 14 / 1920 | 0.8 | 0.9676 to 0.9950 | 0.041 ± 0.007 |
| 4 | 0 | 0.6 | 4 | 96 / 12800 | 0.8 | 0.9793 to 0.9895 | 0.011 ± 0.003 |
| 4 | 0 | 0.6 | 6 | 36 / 3840 | 0.9 | 0.9677 to 0.9902 | 0.006 ± 0.002 |
| 4 | 0 | 0.6 | 8 | 3 / 1920 | 1.0 | 0.9826 to 0.9999 | 0.004 ± 0.001 |

At U = 2 no negative sign was found. At U = 4 negative signs are resolved at every perturbation. With these three sizes and this accuracy the rule gives "undecided" for all eight comparisons: an exponential and a power law both agree with the data. The result of such a comparison depends on the number of samples and on the sizes. The table is supporting evidence and does not answer the two open questions (is the rate at least c₀t'² for t' ≤ 0.3, and is it positive for every μ ≤ 0.6, as L → ∞), which need a proof. L = 12 (M = 120) takes about 0.9 s of processor time per sweep and chain.

At U = 2 the sign problem is weak but present: `negative_fields.json` contains, for each of the four perturbations, one field at L = 4, M = 40 with W < 0. `verify.py` confirms the signs with 120-digit arithmetic.
