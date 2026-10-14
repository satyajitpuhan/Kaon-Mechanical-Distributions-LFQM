# LFQM with unequal quark masses, frame Delta+ = 0
import os

import numpy as np
from numpy.polynomial.legendre import leggauss

# GPU (torch, float64) if available; KGO_CPU=1 forces CPU
try:
    import torch
    GPU = torch.cuda.is_available() and not os.environ.get('KGO_CPU')
except ImportError:
    torch, GPU = None, False


def _is_t(a):
    return torch is not None and torch.is_tensor(a)


def to_device(a):
    if GPU:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device='cuda')
    return a


def sqrt(a):
    return torch.sqrt(a) if _is_t(a) else np.sqrt(a)


def exp(a):
    return torch.exp(a) if _is_t(a) else np.exp(a)


def full_like(a, v):
    return torch.full_like(a, v) if _is_t(a) else np.full_like(a, v)


def total(a):
    return float(torch.sum(a)) if _is_t(a) else float(np.sum(a))


HBARC = 0.1973269804                  # GeV fm
GEV2_TO_FM2 = 1.0 / HBARC ** 2
GUP = {('+', '-'): 2.0, ('-', '+'): 2.0, (1, 1): -1.0, (2, 2): -1.0}
MK, MPI = 0.493677, 0.139570
D_CHPT, D_CHPT_ERR = -0.76, 0.09     # NLO ChPT kaon D-term, arXiv:2507.05375

# Linear, HO: Choi-Ji; K_opt: fit.py; pi_opt: arXiv:2504.14997
def _k(mq, ms, beta, pset):
    return dict(mq=mq, mqb=ms, beta=beta, M=MK, eq=2 / 3, eqb=1 / 3, name='Kaon',
                hadron='K^{+}', pset=pset, q='u', qb=r'\bar{s}')


def _pi(m, beta, pset):
    return dict(mq=m, mqb=m, beta=beta, M=MPI, eq=2 / 3, eqb=1 / 3, name='Pion',
                hadron=r'\pi^{+}', pset=pset, q='u', qb=r'\bar{d}')


SYSTEMS = {
    'K_linear': _k(0.22, 0.45, 0.3886, 'Linear'),
    'K_HO': _k(0.25, 0.48, 0.3419, 'HO'),
    'K_opt': _k(0.3760, 0.4716, 0.3167, 'Optimised'),
    'pi_linear': _pi(0.22, 0.3659, 'Linear'),
    'pi_HO': _pi(0.25, 0.3194, 'HO'),
    'pi_opt': _pi(0.30, 0.2800, 'Optimised'),
}
KAONS = ['K_linear', 'K_HO', 'K_opt']
PIONS = ['pi_linear', 'pi_HO', 'pi_opt']
PION_OF = {'K_linear': 'pi_linear', 'K_HO': 'pi_HO', 'K_opt': 'pi_opt'}


class Grid:

    def __init__(self, nx=160, nk=200, nphi=56, beta=1.0, kmax_over_beta=16.0):
        gx, wx = leggauss(nx)
        self.x, self.wx = 0.5 * (gx + 1.0), 0.5 * wx
        kmax = kmax_over_beta * beta
        gk, wk = leggauss(nk)
        self.k, self.wk = 0.5 * kmax * (gk + 1.0), 0.5 * kmax * wk
        gp, wp = leggauss(nphi)
        self.phi, self.wphi = np.pi * (gp + 1.0), np.pi * wp
        X, K, P = np.broadcast_arrays(self.x[:, None, None], self.k[None, :, None],
                                      self.phi[None, None, :])
        # measure dx d^2k / (2 (2pi)^3)
        W = (self.wx[:, None, None] * (self.wk * self.k)[None, :, None]
             * self.wphi[None, None, :]) / (2 * (2 * np.pi) ** 3)
        self.X, self.K, self.P, self.W = map(to_device, (X, K, P, W))
        self.k1, self.k2 = map(to_device, (K * np.cos(P), K * np.sin(P)))


def grid_for(key, **kw):
    return Grid(beta=SYSTEMS[key]['beta'], **kw)


def coarse_grid(beta):
    # reproduces the full grid to four digits; used for scans and fits
    return Grid(nx=80, nk=100, nphi=32, beta=beta)


def kinematics(x, k2, mq, mqb):
    M0sq = (k2 + mq * mq) / x + (k2 + mqb * mqb) / (1.0 - x)
    M0 = sqrt(M0sq)
    kz = (x - 0.5) * M0 + (mqb * mqb - mq * mq) / (2.0 * M0)
    jac = M0 / (4.0 * x * (1.0 - x)) * (1.0 - ((mq * mq - mqb * mqb) / M0sq) ** 2)
    return M0, M0sq, kz, k2 + kz * kz, jac


def wavefunction(kind, x, k2, mq, mqb, beta):
    M0, _, _, kv2, jac = kinematics(x, k2, mq, mqb)
    g = exp(-kv2 / (2.0 * beta * beta))
    if kind == 'CJ':
        return 4.0 * np.pi ** 0.75 / beta ** 1.5 * sqrt(jac) * g
    if kind == 'TK':
        return sqrt(jac / (M0 / 2.0)) * g
    raise ValueError(kind)


def normalisation(kind, grid, mq, mqb, beta):
    f = wavefunction(kind, grid.X, grid.K ** 2, mq, mqb, beta)
    return total(grid.W * f * f)


def spin_traces(x, k1, k2, d1, d2, mq, mqb):
    mt = (1.0 - x) * mq + x * mqb
    k2s = k1 * k1 + k2 * k2
    k1p, k2p = k1 + (1.0 - x) * d1, k2 + (1.0 - x) * d2
    kp2 = k1p * k1p + k2p * k2p
    R, Rp = sqrt(k2s + mt * mt), sqrt(kp2 + mt * mt)
    dsq = d1 * d1 + d2 * d2
    kd = k1 * d1 + k2 * d2
    L = mt * mt + k1 * k1p + k2 * k2p
    X = d1 * k2 - d2 * k1
    Acal = k2s + kd + dsq / 2.0 + mq * mq
    Sc = L * (k2s + kd + mq * mq) + (1.0 - x) * X * X + (1.0 - x) * mq * mt * dsq
    Kv, Ev = [2 * k1 + d1, 2 * k2 + d2], [d2, -d1]

    S = {('+', '+'): 2 * x * L / (R * Rp),
         ('+', '-'): (Acal * L + Sc) / (x * R * Rp)}
    for i in (0, 1):
        S[('+', i + 1)] = (Kv[i] * L - 0.5 * (1.0 - x) * X * Ev[i]) / (R * Rp)
        S[('-', i + 1)] = (Kv[i] * (Acal * L + Sc)
                           - (1.0 - x) * X * Ev[i] * Acal) / (2 * x * x * R * Rp)
    for i in (0, 1):
        for j in (0, 1):
            S[(i + 1, j + 1)] = (Kv[i] * Kv[j] * L - 0.5 * (1.0 - x) * X
                                 * (Kv[i] * Ev[j] + Kv[j] * Ev[i])) / (2 * x * R * Rp)
    G = ((k2s + mq * mq) * (k2s + mt * mt)
         + (1.0 - x) * (k2s + mq * mt) * dsq
         + kd * ((2.0 - x) * k2s + mt * mt + (1.0 - x) * mq * mq))
    S[('-', '-')] = 2 * Acal * G / (x ** 3 * R * Rp)
    for a, b in list(S):
        S[(b, a)] = S[(a, b)]
    return S, kp2, L, R, Rp


def lorentz(x, k1, k2, d1, d2, mq, mqb, bt=True, Mphys=None):
    k2s = k1 * k1 + k2 * k2
    k1p, k2p = k1 + (1.0 - x) * d1, k2 + (1.0 - x) * d2
    dsq = d1 * d1 + d2 * d2
    M0s = (k2s + mq * mq) / x + (k2s + mqb * mqb) / (1.0 - x)
    M0ps = ((k1p * k1p + k2p * k2p + mq * mq) / x
            + (k1p * k1p + k2p * k2p + mqb * mqb) / (1.0 - x))
    if not bt:
        M0s, M0ps = full_like(M0s, Mphys * Mphys), full_like(M0ps, Mphys * Mphys)
    Pbar = {'+': 1.0, '-': (M0s + M0ps + dsq) / 2.0, 1: d1 / 2.0, 2: d2 / 2.0}
    Dl = {'+': 0.0, '-': M0ps + dsq - M0s, 1: d1, 2: d2}
    Dsq, PdD = -dsq, (M0ps - M0s) / 2.0
    GA, GD = {}, {}
    for mu in ('+', '-', 1, 2):
        for nu in ('+', '-', 1, 2):
            g = GUP.get((mu, nu), 0.0)
            GA[(mu, nu)] = 2 * (Pbar[mu] * Pbar[nu] - PdD / Dsq
                                * (Dl[mu] * Pbar[nu] + Dl[nu] * Pbar[mu] - PdD * g))
            GD[(mu, nu)] = (Dl[mu] * Dl[nu] - g * Dsq) / 2.0
    return GA, GD, M0s, M0ps


def decay_constant(mq, mqb, beta, grid):
    phi = wavefunction('CJ', grid.X, grid.K ** 2, mq, mqb, beta)
    mt = (1.0 - grid.X) * mq + grid.X * mqb
    f = total(grid.W * phi * 2.0 * np.sqrt(6.0) * mt / sqrt(mt * mt + grid.K ** 2))
    return f / np.sqrt(normalisation('CJ', grid, mq, mqb, beta))
