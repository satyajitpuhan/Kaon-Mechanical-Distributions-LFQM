# A, D, cbar and F of the meson from the EMT matrix element
import numpy as np

from model import (SYSTEMS, HBARC, normalisation, wavefunction, spin_traces, lorentz,
                   total)

A_CHANNELS = ('(++)', '(+i)', '(ij)')
D_CHANNELS = ('(-i)', '(12)', '(+-)', '(11)', '(22)', '(ii)')


def species(kind, mq, mqb, beta, grid, dsq, Msq, theta=0.7, nrm=None, bt=True):
    if nrm is None:
        nrm = normalisation(kind, grid, mq, mqb, beta)
    x, k1, k2 = grid.X, grid.k1, grid.k2
    d1, d2 = np.sqrt(dsq) * np.cos(theta), np.sqrt(dsq) * np.sin(theta)

    S, kp2, L, R, Rp = spin_traces(x, k1, k2, d1, d2, mq, mqb)
    GA, GD, _, _ = lorentz(x, k1, k2, d1, d2, mq, mqb, bt=bt, Mphys=np.sqrt(Msq))
    overlap = (wavefunction(kind, x, kp2, mq, mqb, beta)
               * wavefunction(kind, x, grid.K ** 2, mq, mqb, beta) / nrm)
    measure = grid.W * overlap
    avg = lambda f: total(measure * f)

    dd = ((1, d1), (2, d2))
    a_int = S[('+', '+')] / GA[('+', '+')]
    A = {'(++)': avg(a_int),
         '(+i)': avg(sum(d * S[('+', i)] for i, d in dd)
                     / sum(d * GA[('+', i)] for i, d in dd)),
         '(ij)': avg(sum(di * dj * S[(i, j)] for i, di in dd for j, dj in dd)
                     / sum(di * dj * GA[(i, j)] for i, di in dd for j, dj in dd))}

    d_int = (sum(d * (S[('-', i)] - GA[('-', i)] * a_int) for i, d in dd)
             / sum(d * GD[('-', i)] for i, d in dd))
    D = {'(-i)': avg(d_int),
         '(12)': avg((S[(1, 2)] - GA[(1, 2)] * a_int) / GD[(1, 2)])}
    C = {}
    for lbl, key, g in (('(+-)', ('+', '-'), 2.0), ('(11)', (1, 1), -1.0),
                        ('(22)', (2, 2), -1.0)):
        D[lbl] = avg((S[key] - GA[key] * a_int) / GD[key])
        C[lbl] = avg((S[key] - GA[key] * a_int - GD[key] * d_int) / (2 * Msq * g))
    Sii = S[(1, 1)] + S[(2, 2)]
    GAii, GDii = GA[(1, 1)] + GA[(2, 2)], GD[(1, 1)] + GD[(2, 2)]
    D['(ii)'] = avg((Sii - GAii * a_int) / GDii)
    C['(ii)'] = avg((Sii - GAii * a_int - GDii * d_int) / (2 * Msq * -2.0))

    F = avg(L / (R * Rp))
    return A, D, C, F


def momentum_fractions(key, kind, grid):
    p = SYSTEMS[key]
    out = {}
    for tag, (ma, mb) in (('q', (p['mq'], p['mqb'])), ('qb', (p['mqb'], p['mq']))):
        nrm = normalisation(kind, grid, ma, mb, p['beta'])
        phi = wavefunction(kind, grid.X, grid.K ** 2, ma, mb, p['beta'])
        out[tag] = total(grid.W * phi * phi * grid.X) / nrm
    out['sum'] = out['q'] + out['qb']
    return out


def meson(key, kind, grid, dsq, theta=0.7, bt=True, cache={}):
    p = SYSTEMS[key]
    Msq = p['M'] ** 2
    ck = (key, kind, id(grid))
    if ck not in cache:
        cache[ck] = (normalisation(kind, grid, p['mq'], p['mqb'], p['beta']),
                     normalisation(kind, grid, p['mqb'], p['mq'], p['beta']))
    nq, nqb = cache[ck]
    Aq, Dq, Cq, Fq = species(kind, p['mq'], p['mqb'], p['beta'], grid, dsq, Msq, theta, nq, bt)
    Ab, Db, Cb, Fb = species(kind, p['mqb'], p['mq'], p['beta'], grid, dsq, Msq, theta, nqb, bt)
    return dict(
        A_q=Aq, A_qb=Ab, D_q=Dq, D_qb=Db, C_q=Cq, C_qb=Cb,
        A=Aq['(++)'] + Ab['(++)'], D=Dq['(-i)'] + Db['(-i)'], C=Cq['(+-)'] + Cb['(+-)'],
        Aq=Aq['(++)'], Aqb=Ab['(++)'], Dq=Dq['(-i)'], Dqb=Db['(-i)'],
        F=p['eq'] * Fq + p['eqb'] * Fb, Fq=Fq, Fqb=Fb,
        spread_A=max(Aq.values()) - min(Aq.values()),
        spread_D=max(Dq.values()) - min(Dq.values()),
        cbar_max=max(list(Cq.values()) + list(Cb.values()), key=abs))


def form_factor_table(key, kind, grid, tvals):
    rec = {k: [] for k in ('A', 'D', 'C', 'F', 'Aq', 'Aqb', 'Dq', 'Dqb',
                           'Fq', 'Fqb', 'spread_A', 'spread_D', 'cbar_max')}
    for dsq in tvals:
        r = meson(key, kind, grid, max(dsq, 1e-8))
        for k in rec:
            rec[k].append(r[k])
    rec['t'] = -np.asarray(tvals, dtype=float)
    return {k: np.asarray(v) for k, v in rec.items()}


def decay_length(key, kind, grid, q1=14.0, q2=22.0):
    # A(q) falls like exp(-q/L) at large q; two points give L
    tab = form_factor_table(key, kind, grid, np.array([q1, q2]) ** 2)
    a1, a2 = abs(float(tab['A'][0])), abs(float(tab['A'][1]))
    if not (a1 > 0.0 and a2 > 0.0 and a1 > a2):
        return 4.0 * SYSTEMS[key]['beta']
    return float((q2 - q1) / np.log(a1 / a2))


def q_grid(qmax, L, n_small=70, per_L=5.0):
    qsw = min(qmax, 4.0 * L)
    q = qsw * np.linspace(0.0, 1.0, n_small) ** 2
    if qmax > qsw:
        n2 = int(np.ceil((qmax - qsw) / (L / per_L))) + 2
        q = np.concatenate([q, np.linspace(qsw, qmax, n2)])
    return np.unique(q)


def wide_table(key, kind, grid, reach=28.0, tol=1e-7, verbose=False):
    L = decay_length(key, kind, grid)
    qmax = max(24.0, reach * L)
    for _ in range(4):
        q = q_grid(qmax, L)
        tab = form_factor_table(key, kind, grid, q ** 2)
        cols = {k: np.asarray(tab[k], dtype=float) for k in ('A', 'D', 'Aq', 'Aqb', 'Dq', 'Dqb')}
        k3d = np.abs(q ** 3 * cols['D'])
        ratio = k3d[-1] / max(k3d.max(), 1e-300)
        if verbose:
            print(f'    {key}: L={L:.3f} qmax={qmax:.1f} n={len(q)} tail/peak={ratio:.2e}',
                  flush=True)
        if ratio <= tol:
            break
        qmax *= 1.4
    else:
        raise RuntimeError(f'{key}: Fourier reach did not converge')
    return {'q': q, **cols}


def slopes(key, grid, wmax=0.12, npts=8, order=3):
    p = SYSTEMS[key]
    ds = np.linspace(1e-3, wmax, npts) * p['beta'] ** 2
    names = ('F', 'Fq', 'Fqb', 'A', 'Aq', 'Aqb', 'D', 'Dq', 'Dqb')
    cols = {k: [] for k in names}
    for dsq in ds:
        r = meson(key, 'CJ', grid, dsq)
        for k in names:
            cols[k].append(r[k])
    out = {}
    for k in names:
        c = np.polyfit(ds, np.asarray(cols[k]), order)
        out[k] = (float(np.polyval(c, 0.0)), float(np.polyval(np.polyder(c), 0.0)))
    return out


def radii(key, grid):
    s = slopes(key, grid)
    r = lambda k: float(np.sqrt(-6 * s[k][1] / s[k][0]) * HBARC)
    return dict(D0=s['D'][0], Dq0=s['Dq'][0], Dqb0=s['Dqb'][0], A0=s['A'][0],
                rF=r('F'), rA=r('A'), rD=r('D'))
