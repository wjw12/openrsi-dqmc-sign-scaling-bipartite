"""Average sign of determinant quantum Monte Carlo for the Hubbard model on the pi-flux square lattice
with a diagonal hopping t' or a chemical potential mu. Hopping t = 1. Definitions: README.md."""
import numpy as np


def seam_sign(L):
    """Sign of the hops across the boundary; it keeps the Dirac points on the momentum grid for every even L."""
    return (-1.0) ** (L // 2)


def translations(Lx, Ly, seam):
    N = Lx * Ly
    Tx, Ty = np.zeros((N, N)), np.zeros((N, N))
    for x in range(Lx):
        for y in range(Ly):
            r = x + Lx * y
            Tx[(x + 1) % Lx + Lx * y, r] = seam if x == Lx - 1 else 1.0
            Ty[x + Lx * ((y + 1) % Ly), r] = (-1.0) ** x * (seam if y == Ly - 1 else 1.0)
    return Tx, Ty


def hopping(Lx, Ly, tp, mu, seam):
    """One-particle matrix h(t', mu). seam = 0 gives open boundaries (used only in tests)."""
    Tx, Ty = translations(Lx, Ly, seam)
    return -(Tx + Tx.T + Ty + Ty.T) - tp * (Tx + Tx.T) @ (Ty - Ty.T) - mu * np.eye(Lx * Ly)


def expm_sym(h, s):
    e, u = np.linalg.eigh(h)
    return (u * np.exp(s * e)) @ u.T


def hs_coupling(U, dtau):
    return np.arccosh(np.exp(0.5 * dtau * U))


def transpose(a):
    return np.swapaxes(a, -1, -2)


def identity_udt(shape):
    e = np.broadcast_to(np.eye(shape[-1]), shape + shape[-1:])
    return e, np.ones(shape), e


def udt(a, t):
    """Factors u, d, t' with a @ t = u diag(d) t'; QR with columns presorted by norm."""
    p = np.argsort(-np.linalg.norm(a, axis=-2), axis=-1)
    u, r = np.linalg.qr(np.take_along_axis(a, p[..., None, :], -1))
    d = np.abs(np.diagonal(r, axis1=-2, axis2=-1))
    return u, d, (r / d[..., None]) @ np.take_along_axis(t, p[..., None], -2)


def green(left, right):
    """Inverse, sign and log|det| of 1 + (ul dl tl)(ur dr tr)^T, large and small scales kept apart."""
    (ul, dl, tl), (ur, dr, tr) = left, right
    lb, ls = np.maximum(dl, 1.0), np.minimum(dl, 1.0)
    rb, rs = np.maximum(dr, 1.0), np.minimum(dr, 1.0)
    o = transpose(ul) @ ur
    m = o / lb[..., None] / rb[..., None, :] + ls[..., None] * (tl @ transpose(tr)) * rs[..., None, :]
    g = (ur / rb[..., None, :]) @ np.linalg.solve(m, transpose(ul) / lb[..., None])
    sign_o, _ = np.linalg.slogdet(o)
    sign_m, log_m = np.linalg.slogdet(m)
    return g, sign_o * sign_m, log_m + np.log(lb).sum(-1) + np.log(rb).sum(-1)


def slogdet_weight(sigma, h, U, dtau, spin, block=5):
    """Sign and log|det| of 1 + B_M ... B_1, B_l = exp(-dtau h) diag(exp(spin alpha sigma_l)).
    sigma has shape (..., M, N)."""
    M, N = sigma.shape[-2:]
    ek, alpha = expm_sym(h, -dtau), spin * hs_coupling(U, dtau)
    one = identity_udt(sigma.shape[:-2] + (N,))
    u, d, t = one
    for start in range(0, M, block):
        a = u * d[..., None, :]
        for l in range(start, min(start + block, M)):
            a = ek @ (np.exp(alpha * sigma[..., l, :])[..., None] * a)
        u, d, t = udt(a, t)
    return green((u, d, t), one)[1:]


def sweeps(h_up, h_dn, U, dtau, M, chains, rng, block=5):
    """Metropolis sampling of |det_up det_dn| with independent chains. After each sweep yields
    sigma (chains, M, N), signs (2, chains), log|W| (chains) and the largest error of the
    propagated Green function found at a stabilization."""
    N = len(h_up)
    alpha = hs_coupling(U, dtau) * np.array([1.0, -1.0])[:, None, None]
    ek = np.stack([expm_sym(h, -dtau) for h in (h_up, h_dn)])[:, None]
    ek_inv = np.stack([expm_sym(h, dtau) for h in (h_up, h_dn)])[:, None]
    sigma = rng.choice([-1.0, 1.0], size=(chains, M, N))
    blocks = [range(s, min(s + block, M)) for s in range(0, M, block)]
    one = identity_udt((2, chains, N))

    def from_right(factors, b):
        u, d, t = factors
        a = u * d[..., None, :]
        for l in reversed(blocks[b]):
            a = np.exp(alpha * sigma[:, l])[..., None] * (ek @ a)
        return udt(a, t)

    def from_left(factors, b):
        u, d, t = factors
        a = u * d[..., None, :]
        for l in blocks[b]:
            a = ek @ (np.exp(alpha * sigma[:, l])[..., None] * a)
        return udt(a, t)

    while True:
        right = [one]
        for b in reversed(range(len(blocks))):
            right.append(from_right(right[-1], b))
        left, g, error = one, None, 0.0
        for b, slices in enumerate(blocks):
            g_new, sign, logabs = green(left, right[len(blocks) - b])
            if b > 0:
                error = max(error, np.abs(g - g_new).max())
            g, logw = g_new, logabs.sum(0)
            for l in slices:
                v = np.exp(alpha * sigma[:, l])
                g = v[..., None] * g / v[..., None, :]
                for i in range(N):
                    delta = np.exp(-2.0 * alpha[..., 0] * sigma[:, l, i]) - 1.0
                    ratio = 1.0 + delta * (1.0 - g[..., i, i])
                    r = np.abs(ratio[0] * ratio[1])
                    accept = rng.random(chains) < r
                    sign = np.where(accept, sign * np.sign(ratio), sign)
                    logw[accept] += np.log(r[accept])
                    row = -g[..., i, :]
                    row[..., i] += 1.0
                    col = np.where(accept, delta / ratio, 0.0)[..., None] * g[..., :, i]
                    g -= np.einsum("sci,scj->scij", col, row)
                    sigma[accept, l, i] *= -1.0
                g = ek @ g @ ek_inv
            left = from_left(left, b)
        yield sigma, sign, logw, error
