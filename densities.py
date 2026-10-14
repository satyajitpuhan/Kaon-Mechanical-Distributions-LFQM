# 2D light-front densities; p, s, F, E in GeV^2/fm^2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn

from model import SYSTEMS, HBARC, GEV2_TO_FM2
from gff import meson, momentum_fractions, slopes


def _j0_j2(x):
    # J2 = 2 J1/x - J0, series near 0
    J0 = j0(x)
    small = x < 1e-3
    xs = np.where(small, 1.0, x)
    J2 = np.where(small, x * x / 8.0, 2.0 * j1(xs) / xs - J0)
    return J0, J2


def densities(q, A, D, M, z_fm, nfine=40000, display_units=True):
    qs = np.linspace(0.0, q[-1], nfine)
    As, Ds = CubicSpline(q, A)(qs), CubicSpline(q, D)(qs)
    z = np.atleast_1d(np.asarray(z_fm, dtype=float)) / HBARC
    P, pr, sh, en = (np.empty_like(z) for _ in range(4))
    for i, zz in enumerate(z):
        J0, J2 = _j0_j2(qs * zz)
        P[i] = np.trapz(qs * As * J0, qs) / (2 * np.pi)
        pr[i] = -np.trapz(qs ** 3 * Ds * J0, qs) / (16 * np.pi)
        sh[i] = -np.trapz(qs ** 3 * Ds * J2, qs) / (8 * np.pi)
        en[i] = np.trapz(qs * ((M * M + qs ** 2 / 4) * As + qs ** 2 / 2 * Ds) * J0, qs) / (4 * np.pi)
    out = [P, pr, sh, pr + sh / 2.0, en]
    return [v * GEV2_TO_FM2 for v in out] if display_units else out


def pressure_node(z, p):
    idx = np.where(np.diff(np.sign(p)) != 0)[0]
    if not len(idx):
        return float('nan')
    i = idx[0]
    return float(z[i] - p[i] * (z[i + 1] - z[i]) / (p[i + 1] - p[i]))


def _moment(q, A, D, M, which, zmax=5.0, nz=1000):
    # zeroth and second moments of P (mom) or P + S/2 (mech)
    z = np.linspace(1e-4, zmax, nz)
    P, pr, sh, Fn, _ = densities(q, A, D, M, z, nfine=160000, display_units=False)
    zg = z / HBARC
    rho = P if which == 'mom' else Fn
    return (2 * np.pi * np.trapz(zg * rho, zg), 2 * np.pi * np.trapz(zg ** 3 * rho, zg))


def lf_radii(key, grid, w):
    M = SYSTEMS[key]['M']
    s = slopes(key, grid)
    q = w['q']
    fm = lambda v: float(np.sqrt(v) * HBARC)
    zero = np.zeros_like(q)
    out = {}
    for tag, (f, a, d) in (('total', ('F', 'A', 'D')), ('q', ('Fq', 'Aq', 'Dq')),
                           ('qb', ('Fqb', 'Aqb', 'Dqb'))):
        (F0, dF), (A0, dA), (D0, dD) = s[f], s[a], s[d]
        intD = float(CubicSpline(q, 2 * q * w[d]).integrate(0.0, q[-1]))   # int D d(q^2)
        nA, mA = _moment(q, w[a], zero, M, 'mom')
        nD, mD = _moment(q, zero, w[d], M, 'mech')
        out[tag] = dict(
            b_charge=fm(-4 * dF / F0), b_mom=fm(-4 * dA / A0), b_mom_dens=fm(mA / nA),
            b_D=fm(-4 * dD / D0), b_mech=fm(4 * D0 / intD), b_mech_dens=fm(mD / nD),
            r_charge=fm(-6 * dF / F0), r_mass=fm(-6 * dA / A0), r_D=fm(-6 * dD / D0),
            r_mech=fm(6 * D0 / intD))
    return out


def conservation(key, grid, w, tvals=(0.05, 0.2, 0.5, 1.0, 2.0)):
    M = SYSTEMS[key]['M']
    out = dict(cbar_q=0.0, cbar_qb=0.0, spread_A=0.0, spread_D=0.0)
    for dsq in tvals:
        r = meson(key, 'CJ', grid, dsq)
        out['cbar_q'] = max(out['cbar_q'], max(abs(v) for v in r['C_q'].values()))
        out['cbar_qb'] = max(out['cbar_qb'], max(abs(v) for v in r['C_qb'].values()))
        A = [r['A_q'][c] + r['A_qb'][c] for c in r['A_q']]
        D = [r['D_q'][c] + r['D_qb'][c] for c in r['D_q']]
        out['spread_A'] = max(out['spread_A'], max(A) - min(A))
        out['spread_D'] = max(out['spread_D'], max(D) - min(D))
    mf = momentum_fractions(key, 'CJ', grid)
    out.update(xq=mf['q'], xqb=mf['qb'], A0=mf['sum'])

    q = w['q']
    z = np.linspace(1e-4, 5.0, 1000)   # beyond 5 fm the b^2-weighted quadrature noise dominates
    P, pr, sh, Fn, _ = densities(q, w['A'], w['D'], M, z, nfine=160000, display_units=False)
    zg = z / HBARC
    I2 = lambda f: float(2 * np.pi * np.trapz(zg * f, zg))
    out['norm_mom'] = I2(P)                                    # Eq. 35, = A(0)
    out['vonlaue_1'] = I2(pr) / I2(np.abs(pr))                 # Eq. 38a
    out['vonlaue_2'] = (float(np.trapz(pr - sh / 2, zg))       # Eq. 38b
                        / float(np.trapz(np.abs(pr) + np.abs(sh) / 2, zg)))
    out['D0'] = float(CubicSpline(q, w['D'])(0.0))
    out['D0_from_p'] = 2 * I2(zg ** 2 * pr)                    # Eq. 39
    out['D0_from_s'] = -0.5 * I2(zg ** 2 * sh)
    m = (z > 0.02) & (z < 2.5)                                 # Eq. 37, spline derivatives
    dP, dS = CubicSpline(zg, pr)(zg, 1), CubicSpline(zg, sh)(zg, 1)
    res = dP + sh / zg + dS / 2
    scale = np.abs(dP) + np.abs(sh / zg) + np.abs(dS / 2)
    out['eq37'] = float(np.max(np.abs(res[m])) / np.max(scale[m]))
    out['min_force'] = float(Fn.min() * GEV2_TO_FM2)          # GeV^2/fm^2
    return out
