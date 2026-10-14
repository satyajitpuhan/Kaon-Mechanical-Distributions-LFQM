# fit of K_opt: D_K(0) = ChPT, f_K = 155.7 MeV, r_K = 0.560 fm
import numpy as np
from scipy.optimize import least_squares

from model import HBARC, MK, D_CHPT, Grid, coarse_grid, normalisation, decay_constant
from gff import species

TARGET = dict(D0=D_CHPT, fK=0.1557, rF=0.560)


def static(mq, mqb, beta, grid=None, M=MK, eq=2 / 3, eqb=1 / 3, npts=6, wmax=0.10):
    g = grid or Grid(beta=beta)
    nq = normalisation('CJ', g, mq, mqb, beta)
    nb = normalisation('CJ', g, mqb, mq, beta)
    ds = np.linspace(1e-3, wmax, npts) * beta ** 2
    A, D, F = [], [], []
    for d in ds:
        Aq, Dq, _, Fq = species('CJ', mq, mqb, beta, g, d, M * M, nrm=nq)
        Ab, Db, _, Fb = species('CJ', mqb, mq, beta, g, d, M * M, nrm=nb)
        A.append(Aq['(++)'] + Ab['(++)'])
        D.append(Dq['(-i)'] + Db['(-i)'])
        F.append(eq * Fq + eqb * Fb)

    def fit(v):
        c = np.polyfit(ds, v, 3)
        return np.polyval(c, 0.0), np.polyval(np.polyder(c), 0.0)
    (A0, dA), (D0, dD), (F0, dF) = fit(A), fit(D), fit(F)
    r = lambda f0, df: float(np.sqrt(-6 * df / f0) * HBARC)
    return dict(D0=float(D0), fK=decay_constant(mq, mqb, beta, g),
                rF=r(F0, dF), rA=r(A0, dA), rD=r(D0, dD))


def _residual(p):
    mq, ms, b = p
    s = static(mq, ms, b, coarse_grid(b))
    return np.array([s[k] / TARGET[k] - 1.0 for k in ('D0', 'fK', 'rF')])


def solve_free(x0=(0.30, 0.50, 0.30)):
    sol = least_squares(_residual, x0, x_scale=[0.05] * 3, diff_step=1e-3,
                        xtol=1e-10, ftol=1e-12, bounds=([0.1] * 3, [0.8, 0.9, 0.8]))
    print(f'    start {x0} -> m_u={sol.x[0]:.5f} m_s={sol.x[1]:.5f} beta={sol.x[2]:.5f}'
          f'   max|res|={np.max(np.abs(sol.fun)):.1e}', flush=True)
    return sol.x
