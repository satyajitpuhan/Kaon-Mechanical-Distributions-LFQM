# Choi-Ji variational masses (1S Gaussian)
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize_scalar

SPIN = {'P': -0.75, 'V': +0.25}            # <S_q.S_qbar>
M_K, M_KSTAR = 0.493677, 0.89167
M_PI, M_RHO = 0.139570, 0.77526

# Choi-Ji light-sector potentials; b_HO = 0.010329 reproduces their beta to 1e-4
POTENTIAL = {'Linear': dict(kind='Linear', a=-0.724, b=0.180, kappa=0.313),
             'HO': dict(kind='HO', a=-0.144, b=0.010329, kappa=0.607)}

_g, _w = leggauss(160)


def _kinetic(beta, mq, mqb):
    k = 0.5 * 18.0 * beta * (_g + 1.0)
    w = 0.5 * 18.0 * beta * _w
    phi2 = np.exp(-k * k / beta ** 2) / (np.pi ** 1.5 * beta ** 3)
    return float(np.sum(w * 4 * np.pi * k * k * phi2
                        * (np.sqrt(mq * mq + k * k) + np.sqrt(mqb * mqb + k * k))))


def central(beta, mq, mqb, kind, a, b, kappa):
    conf = b * 1.5 / beta ** 2 if kind == 'HO' else b * 2.0 / (np.sqrt(np.pi) * beta)
    coul = -4.0 * kappa / 3.0 * 2.0 * beta / np.sqrt(np.pi)
    return _kinetic(beta, mq, mqb) + a + conf + coul


def hyperfine(beta, mq, mqb, kappa, jp):
    psi0sq = (beta * beta / np.pi) ** 1.5
    return 32.0 * np.pi * kappa / (9.0 * mq * mqb) * SPIN[jp] * psi0sq


def variational_beta(mq, mqb, kind, a, b, kappa):
    r = minimize_scalar(lambda be: central(be, mq, mqb, kind, a, b, kappa),
                        bounds=(0.10, 2.5), method='bounded', options=dict(xatol=1e-10))
    return float(r.x)


def mass(beta, mq, mqb, kind, a, b, kappa, jp):
    return central(beta, mq, mqb, kind, a, b, kappa) + hyperfine(beta, mq, mqb, kappa, jp)


def published(form, mq, ms, beta_set=None):
    p = POTENTIAL[form]
    args = (p['kind'], p['a'], p['b'], p['kappa'])
    bv = variational_beta(mq, ms, *args)
    out = dict(beta_var=bv, MP=mass(bv, mq, ms, *args, 'P'), MV=mass(bv, mq, ms, *args, 'V'))
    if beta_set is not None:
        out.update(MP_set=mass(beta_set, mq, ms, *args, 'P'),
                   MV_set=mass(beta_set, mq, ms, *args, 'V'))
    return out


def refit(form, mq, ms, beta, M=M_K, h=1e-5):
    p = POTENTIAL[form]
    kind, kap = p['kind'], p['kappa']
    slope = lambda b: (central(beta + h, mq, ms, kind, 0.0, b, kap)
                       - central(beta - h, mq, ms, kind, 0.0, b, kap)) / (2 * h)
    b = brentq(slope, 1e-6, 1.0, xtol=1e-14)
    a = M - mass(beta, mq, ms, kind, 0.0, b, kap, 'P')
    bv = variational_beta(mq, ms, kind, a, b, kap)
    return dict(a=a, b=b, kappa=kap, beta_var=bv, MP=mass(bv, mq, ms, kind, a, b, kap, 'P'),
                MV=mass(bv, mq, ms, kind, a, b, kap, 'V'))
