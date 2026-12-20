# Verification Log

- Implemented the $\pi$-flux square lattice hopping matrix (Landau gauge), discrete Hirsch $\mathbb{Z}_2$ coupling $\cosh\alpha = e^{\Delta\tau U/2}$, exact determinant weight $W(s) = \det(I+B_\uparrow)\det(I+B_\downarrow)$, and 10-block jackknife SE in `baseline.py`.
- Verified exact sign-freedom across all $2^{12}=4096$ configurations at $(U=2, M=3, t'=0, \mu=0)$ and verified genuine negative weights at $(U=6, M=40, t'=0.5)$ and $(U=6, M=40, \mu=1.0)$.
- Implemented the pre-registered WLS AIC/BIC comparison between polynomial $\log\langle s\rangle = a_0 - \alpha \log(\beta N)$ and extensive $\log\langle s\rangle = b_0 - \Delta f (\beta N)$.
