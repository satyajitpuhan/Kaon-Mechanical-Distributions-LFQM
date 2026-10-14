#!/usr/bin/env python3
import argparse
import json
import os
import time

import numpy as np

from model import SYSTEMS, KAONS, PIONS, D_CHPT, grid_for, coarse_grid, decay_constant
from gff import form_factor_table, wide_table, momentum_fractions, radii
from densities import densities, pressure_node, lf_radii, conservation
import fit
import mass
import plots
import checks

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIGS = os.path.join(HERE, 'data'), os.path.join(HERE, 'figures')
TVALS = np.concatenate([[1e-4], np.linspace(0.02, 2.0, 40)])
NAME = {'K_linear': 'Linear', 'K_HO': 'HO', 'K_opt': 'Optimised'}
OWN = {'K_linear': 'Linear', 'K_HO': 'HO', 'pi_linear': 'Linear', 'pi_HO': 'HO'}   # potential each set belongs to


def _save(name, d):
    np.savez(os.path.join(DATA, name), **{f'{k}|{f}': v for k, dd in d.items() for f, v in dd.items()})


def _load(name):
    out = {}
    raw = np.load(os.path.join(DATA, name))
    for k in raw.files:
        s, f = k.split('|')
        out.setdefault(s, {})[f] = raw[k]
    return out


def _json(name, obj):
    with open(os.path.join(DATA, name), 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)


def do_fit():
    os.makedirs(DATA, exist_ok=True)
    print(f'\nOptimised: D_K(0) = {D_CHPT}, f_K = 155.7 MeV, r_K = 0.560 fm')
    for x0 in ((0.30, 0.50, 0.30), (0.25, 0.60, 0.28), (0.45, 0.40, 0.33)):
        fit.solve_free(x0)
    p = SYSTEMS['K_opt']
    print(f"  model.py uses the rounded set ({p['mq']}, {p['mqb']}, {p['beta']})")


def compute():
    os.makedirs(DATA, exist_ok=True)
    ff, wide, scan, summ = {}, {}, {}, {}
    z = np.linspace(0.003, 4.0, 2200)
    for key in KAONS + PIONS:
        t0, p, g = time.time(), SYSTEMS[key], grid_for(key)
        ff[key] = form_factor_table(key, 'CJ', g, TVALS)
        wide[key] = wide_table(key, 'CJ', g, verbose=True)
        r, mf = radii(key, g), momentum_fractions(key, 'CJ', g)
        w = wide[key]
        P, pr, sh, F, E = densities(w['q'], w['A'], w['D'], p['M'], z)
        rec = dict(mq=p['mq'], mqb=p['mqb'], beta=p['beta'],
                   f_MeV=1e3 * decay_constant(p['mq'], p['mqb'], p['beta'], g),
                   A0=mf['sum'], xq=mf['q'], xqb=mf['qb'],
                   D0=r['D0'], Dq0=r['Dq0'], Dqb0=r['Dqb0'], rF=r['rF'], rA=r['rA'], rD=r['rD'],
                   cbar_max=float(np.max(np.abs(ff[key]['C']))),
                   P0=float(P[0]), p0=float(pr[0]), node=pressure_node(z, pr),
                   s_max=float(sh.max()), z_smax=float(z[sh.argmax()]), E0=float(E[0]))
        # published potentials at the set's beta and the variational one; refit for the optimised
        rec['mass'] = {f: mass.published(f, p['mq'], p['mqb'], p['beta']) for f in ('Linear', 'HO')}
        if key == 'K_opt':
            for f in ('Linear', 'HO'):
                rec['mass'][f + ' refit'] = mass.refit(f, p['mq'], p['mqb'], p['beta'])
        summ[key] = rec
        if key in KAONS:
            bs = np.linspace(0.22, 0.46, 13)
            scan[key] = dict(beta=bs, D0_set=np.array(r['D0']),
                             D0=np.array([fit.static(p['mq'], p['mqb'], b, coarse_grid(b))['D0']
                                          for b in bs]))
        print(f"  {key:10s} {time.time() - t0:6.1f}s  D(0)={r['D0']:+.4f}  "
              f"f={rec['f_MeV']:.2f} MeV  r_F={r['rF']:.4f} fm", flush=True)
    _save('formfactors.npz', ff)
    _save('wide.npz', wide)
    _save('scan.npz', scan)
    _json('summary.json', summ)


def tables():
    s = json.load(open(os.path.join(DATA, 'summary.json')))
    cols = [('m_u [GeV]', 'mq', '.4f'), ('m_s [GeV]', 'mqb', '.4f'), ('beta [GeV]', 'beta', '.4f'),
            ('f_K [MeV]', 'f_MeV', '.2f'), ('r_F [fm]', 'rF', '.4f'), ('D(0)', 'D0', '.4f'),
            ('D_u(0)', 'Dq0', '.4f'), ('D_sbar(0)', 'Dqb0', '.4f'), ('A(0)', 'A0', '.10f'),
            ('<x>_u', 'xq', '.4f'), ('<x>_sbar', 'xqb', '.4f'),
            ('r_A [fm]', 'rA', '.4f'), ('r_D [fm]', 'rD', '.4f'),
            ('|cbar| max', 'cbar_max', '.1e'), ('P(0) [fm^-2]', 'P0', '.3f'),
            ('p(0) [GeV^2/fm^2]', 'p0', '.3f'), ('pressure node [fm]', 'node', '.4f'),
            ('s_max [GeV^2/fm^2]', 's_max', '.3f'), ('z(s_max) [fm]', 'z_smax', '.4f'),
            ('E(0) [GeV^2/fm^2]', 'E0', '.3f')]
    print(f"\n{'':22s}" + ''.join(f'{NAME[k]:>15s}' for k in KAONS) + f"{'target':>10s}")
    tgt = {'f_MeV': '155.7', 'rF': '0.560', 'D0': f'{D_CHPT}'}
    for lab, k, fmt in cols:
        print(f'{lab:22s}' + ''.join(f'{s[key][k]:>15{fmt}}' for key in KAONS) + f"{tgt.get(k, ''):>10s}")

    print(f"\nPions{'':17s}" + ''.join(f'{k:>15s}' for k in PIONS) + f"{'paper':>10s}")
    for lab, k, fmt, ref in (('m [GeV]', 'mq', '.4f', ''), ('beta [GeV]', 'beta', '.4f', ''),
                             ('f_pi [MeV]', 'f_MeV', '.2f', '130'), ('r_F [fm]', 'rF', '.4f', '0.669'),
                             ('D(0)', 'D0', '.4f', '-1.00'), ('r_A [fm]', 'rA', '.4f', '0.546'),
                             ('r_D [fm]', 'rD', '.4f', '0.760')):
        print(f'{lab:22s}' + ''.join(f'{s[key][k]:>15{fmt}}' for key in PIONS) + f'{ref:>10s}')
    print('  (paper column: the (0.30, 0.28) pion of arXiv:2504.14997)')

    print('\nMasses in MeV (expt: M_K 493.68, M_K* 891.67, M_pi 139.57, M_rho 775.26)')
    for key in KAONS + PIONS:
        P, V = ('M_K', 'M_K*') if key in KAONS else ('M_pi', 'M_rho')
        for form, m in s[key]['mass'].items():
            if key in OWN and form != OWN[key]:
                continue
            if 'refit' in form:
                print(f"  {key:10s} {form:12s} a={m['a']:+.4f} b={m['b']:.6f} kappa={m['kappa']:.3f}"
                      f"  beta_var={m['beta_var']:.4f}  {P}={1e3 * m['MP']:7.1f}  {V}={1e3 * m['MV']:7.1f}")
            else:
                print(f"  {key:10s} {form:12s} set: {P}={1e3 * m['MP_set']:7.1f} {V}={1e3 * m['MV_set']:7.1f}"
                      f"   var (beta={m['beta_var']:.4f}): {P}={1e3 * m['MP']:7.1f} {V}={1e3 * m['MV']:7.1f}")


def lf():
    wide = _load('wide.npz')
    R, C = {}, {}
    for key in KAONS:
        g = grid_for(key)
        R[key], C[key] = lf_radii(key, g, wide[key]), conservation(key, g, wide[key])
    _json('lf_radii.json', dict(radii=R, conservation=C))
    head = f"{'':34s}" + ''.join(f'{NAME[k]:>15s}' for k in KAONS)

    print('\nLight-front (transverse) radii [fm]')
    rows = [('charge                (slope)', 'b_charge'),
            ('momentum, Eq. 36      (slope)', 'b_mom'),
            ('momentum, Eq. 36    (density)', 'b_mom_dens'),
            ('D-term                (slope)', 'b_D'),
            ('mechanical          (formula)', 'b_mech'),
            ('mechanical          (density)', 'b_mech_dens')]
    for tag, name in (('total', 'K+ total'), ('q', 'u quark'), ('qb', 'sbar antiquark')):
        print(f'\n  {name}\n{head}')
        for lab, k in rows:
            print(f'  {lab:32s}' + ''.join(f'{R[s][tag][k]:15.4f}' for s in KAONS))
    print(f'\n  3D radii for comparison [fm], r = sqrt(3/2) b\n{head}')
    for lab, k in (('charge', 'r_charge'), ('mass (A)', 'r_mass'), ('D-term', 'r_D'),
                   ('mechanical, 6D(0)/int D dt', 'r_mech')):
        print(f'  {lab:32s}' + ''.join(f"{R[s]['total'][k]:15.4f}" for s in KAONS))
    print(f"  {'r_A / b_mom  (sqrt(3/2) = 1.2247)':32s}"
          + ''.join(f"{R[s]['total']['r_mass'] / R[s]['total']['b_mom']:15.4f}" for s in KAONS))

    print('\nEMT conservation')
    print(head)
    for lab, k, fmt in (('max|cbar_u|   (+-),(11),(22),(ii)', 'cbar_q', '.1e'),
                        ('max|cbar_sbar|', 'cbar_qb', '.1e'),
                        ('A spread over 3 channels', 'spread_A', '.1e'),
                        ('D spread over 6 channels', 'spread_D', '.1e'),
                        ('<x>_u', 'xq', '.6f'), ('<x>_sbar', 'xqb', '.6f'),
                        ('A(0) = <x>_u + <x>_sbar   (1)', 'A0', '.12f'),
                        ('Eq.35  int d2b E / P+     (1)', 'norm_mom', '.8f'),
                        ('Eq.38  int d2b P/int|P|   (0)', 'vonlaue_1', '.1e'),
                        ('Eq.38  int db (P - S/2)   (0)', 'vonlaue_2', '.1e'),
                        ('D(0)', 'D0', '.6f'),
                        ('Eq.39  2P+ int d2b b^2 P', 'D0_from_p', '.6f'),
                        ('       -P+/2 int d2b b^2 S', 'D0_from_s', '.6f'),
                        ("Eq.37  max|P'+S/b+S'/2| rel", 'eq37', '.1e'),
                        ('min(P+S/2)P+ [GeV^2/fm^2]', 'min_force', '.1e')):
        print(f'  {lab:32s}' + ''.join(f'{C[s][k]:15{fmt}}' for s in KAONS))
    print('  (cbar and spreads at -t = 0.05, 0.2, 0.5, 1, 2 GeV^2)')


def figures():
    plots.make_all(_load('formfactors.npz'), _load('wide.npz'), _load('scan.npz'), FIGS)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['fit', 'compute', 'tables', 'lf', 'figures', 'check', 'all'])
    c = ap.parse_args().command
    t0 = time.time()
    if c in ('fit', 'all'):
        do_fit()
    if c in ('compute', 'all'):
        compute()
    if c in ('tables', 'all'):
        tables()
    if c in ('lf', 'all'):
        lf()
    if c in ('figures', 'all'):
        figures()
    if c in ('check', 'all'):
        if checks.run():
            raise SystemExit(1)
    print(f'\n  done in {(time.time() - t0) / 60:.1f} min')
