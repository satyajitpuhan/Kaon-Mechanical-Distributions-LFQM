#!/usr/bin/env python3
# kaon EMFF of the three sets vs experiment, lattice and the JLab 12 GeV projection
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from model import SYSTEMS, KAONS, HBARC, Grid
from gff import meson
import plots
from plots import COLOR, LABEL, INK, dress, save

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, 'data', 'emff')
OUT = os.path.join(HERE, 'data', 'emff_model.npz')
FIGS = os.path.join(HERE, 'figures')
# log-spaced at low Q2 so the log-axis panel reaches F(0) = 1 smoothly
Q2 = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40), np.linspace(0.02, 0.5, 25),
                               np.linspace(0.5, 6.0, 23), np.geomspace(6.0, 32.0, 12)]))
XQ = r'$\boldsymbol{Q}^{\boldsymbol{2}}$  $\mathbf{[GeV^{2}]}$'
R_PDG = 0.560   # fm, monopole carrying the arbitrary-normalisation projection


def load(name):
    return np.genfromtxt(os.path.join(EXP, name), delimiter=',', comments='#', dtype=None,
                         encoding=None)


def grid(key, fine=False):
    b = SYSTEMS[key]['beta']
    return Grid(beta=b, kmax_over_beta=24.0, nx=220, nk=280) if fine else Grid(beta=b)


def compute():
    out = {'Q2': Q2}
    for key in KAONS:
        t0, g = time.time(), grid(key)
        out[key] = np.array([meson(key, 'CJ', g, q)['F'] for q in Q2])
        # grid check at the largest Q2
        gf = grid(key, fine=True)
        hi = meson(key, 'CJ', gf, Q2[-1])['F']
        print(f'  {key:9s} {time.time() - t0:5.1f}s  F(0)={out[key][0]:.6f}'
              f'  F(32)={out[key][-1]:.6f}  finer grid {hi:.6f}', flush=True)
    np.savez(OUT, **out)


def monopole(q2, r=R_PDG):
    return 1.0 / (1.0 + q2 * (r / HBARC) ** 2 / 6.0)


def data():
    d = {}
    for tag, f in (('dally', 'dally1980.csv'), ('na7', 'amendolia1986.csv')):
        a = load(f)
        F = np.sqrt(a[:, 1])
        d[tag] = (a[:, 0], F, a[:, 2] / (2 * F))          # |F|^2 -> F
    j = load('jlab6_carmignotto2018.csv')
    q, y, e = (np.array([r[i] for r in j], float) for i in range(3))
    s = np.array([r[3] for r in j])
    for tag, lab in (('jlab_fpi2', 'E93-018/FPI-2'), ('jlab_e98', 'E98-108')):
        m = s == lab
        d[tag] = (q[m], y[m] / q[m], e[m] / q[m])
    lat = load('lattice_ding2024.csv')
    d['lat'] = (lat[:, 0], lat[:, 1], lat[:, 2])
    pr = load('jlab12_e1209011_projection.csv')
    d['proj'] = (pr[:, 0], monopole(pr[:, 0]), pr[:, 1], pr[:, 2])
    return d


# data colours: distinct from each other and from the model curves; shape is the second cue
STY = {'dally': dict(marker='v', ms=7, c='#9b4dca', fill=True, label='Dally (1980)'),
       'na7': dict(marker='D', ms=5.5, c='#e0459b', fill=False, label='Amendolia (1986)'),
       'jlab_fpi2': dict(marker='s', ms=7, c='#a8281e', fill=True, label='JLab (FPI-2, E93-018)'),
       'jlab_e98': dict(marker='o', ms=7, c='#75780a', fill=True, label='JLab (E98-108)'),
       'lat': dict(marker='o', ms=6, c=INK, fill=False, label='Lattice (2024)'),
       'proj': dict(marker='D', ms=7, c='#4b3aa8', fill=True, label='JLab 12 GeV (Proj.)')}


def _mk(tag, small=1.0):
    s = STY[tag]
    return dict(marker=s['marker'], ms=s['ms'] * small, mec=s['c'],
                mfc=(s['c'] if s['fill'] else 'white'))


def _pts(ax, x, y, e, tag, scale=None, small=1.0, **kw):
    yy, ee = (y, e) if scale is None else (y * x, e * x)
    ax.errorbar(x, yy, yerr=ee, ls='none', color=STY[tag]['c'], mew=1.2 * small,
                elinewidth=1.2 * small, capsize=3 * small, zorder=5, **_mk(tag, small), **kw)


def _proj(ax, d, scale):
    q, F, lo, hi = d['proj']
    y = F * q if scale else F
    c = STY['proj']['c']
    ax.errorbar(q, y, yerr=hi * y, ls='none', color='#a49ad8', elinewidth=1.4, capsize=0, zorder=4)
    ax.errorbar(q, y, yerr=lo * y, ls='none', color=c, mew=1.2, elinewidth=2.2, capsize=4,
                zorder=5, **_mk('proj'))


def handles(tags):
    out = []
    for t in tags:
        mk = _mk(t)
        out.append(Line2D([], [], ls='none', mew=1.2, label=STY[t]['label'], **mk))
    return out


def inset(ax, draw, xlim, ylim, bounds):
    # linear zoom of the low-Q2 region; no connector lines on a log parent
    ins = ax.inset_axes(bounds)
    draw(ins)
    ins.set_xlim(*xlim)
    ins.set_ylim(*ylim)
    ins.grid(True, color=plots.GRID, lw=0.5, alpha=0.85)
    ins.set_axisbelow(True)
    ins.tick_params(labelsize=9.0, direction='in', top=True, right=True, width=1.1, length=4.0)
    for lab in ins.get_xticklabels() + ins.get_yticklabels():
        lab.set_fontweight('bold')
    for sp in ins.spines.values():
        sp.set_linewidth(1.2)
    ins.set_xlabel(XQ, fontsize=10, labelpad=1)
    ins.set_ylabel(r'$\boldsymbol{F_{K}}$', fontsize=10, labelpad=1)
    return ins


def legend(ax, col1, col2, **kw):
    n = max(len(col1), len(col2))
    h = list(col1) + [plots.BLANK] * (n - len(col1)) + list(col2) + [plots.BLANK] * (n - len(col2))
    return plots.smart_legend(ax, handles=h, ncol=2, **kw)


def figure():
    plots.setup()
    m, d = np.load(OUT), data()
    q = m['Q2']
    sets = [Line2D([], [], color=COLOR[k], lw=2.4, label=LABEL[k]) for k in KAONS]

    # (a) F_K over the whole lattice range, low-Q2 data in an inset
    fig, ax = plt.subplots(figsize=plots.FIGSIZE)

    def draw(a, small=1.0, tags=('dally', 'na7', 'lat')):
        for k in KAONS:
            a.plot(q, m[k], color=COLOR[k], lw=2.4 * small ** 0.5)
        for t in tags:
            _pts(a, *d[t], t, small=small)
    draw(ax)
    ax.set_xscale('log')
    dress(ax, XQ, r'$\boldsymbol{F_{K}(Q^{2})}$')
    ax.set_xlim(1e-3, 30)
    ax.set_ylim(-0.02, 1.05)
    inset(ax, lambda a: draw(a, small=0.6), (0.0, 0.42), (0.58, 1.03), bounds=(0.115, 0.15, 0.36, 0.38))
    h = sets + handles(['dally', 'na7', 'lat'])
    plots._bold(ax.legend(handles=h, loc='upper right', ncol=1, fontsize=10.5,
                          handletextpad=0.35, labelspacing=0.22, handlelength=2.0))
    save(fig, FIGS, '10_EMFF_data_lowQ2')

    # (b) Q2 F_K up to 30 GeV^2 on a log Q2 axis
    fig, ax = plt.subplots(figsize=plots.FIGSIZE)
    for k in KAONS:
        ax.plot(q, q * m[k], color=COLOR[k], lw=2.4)
    _proj(ax, d, True)
    _pts(ax, *d['jlab_fpi2'], 'jlab_fpi2', scale=True)
    _pts(ax, *d['jlab_e98'], 'jlab_e98', scale=True)
    _pts(ax, *d['lat'], 'lat', scale=True)
    dress(ax, XQ, r'$\boldsymbol{Q^{2}F_{K}(Q^{2})}$  $\mathbf{[GeV^{2}]}$')
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.0)
    legend(ax, sets, handles(['jlab_fpi2', 'jlab_e98', 'lat', 'proj']), fontsize=12.0,
           columnspacing=0.9, handletextpad=0.4)
    save(fig, FIGS, '11_EMFF_data_Q2F')


def table():
    m, d = np.load(OUT), data()
    q = m['Q2']
    F = {k: lambda x, k=k: np.interp(x, q, m[k]) for k in KAONS}
    print(f"\n{'':26s}" + ''.join(f'{LABEL[k]:>12s}' for k in KAONS) + f"{'N':>5s}")
    for tag, lab in (('dally', 'Dally 1980'), ('na7', 'Amendolia 1986'),
                     ('jlab_fpi2', 'JLab FPI-2/E93-018'), ('jlab_e98', 'JLab E98-108')):
        x, y, e = d[tag]
        row = [np.mean(np.abs(y - F[k](x)) / e) for k in KAONS]
        print(f'  mean |dev|/err {lab:18s}' + ''.join(f'{v:12.2f}' for v in row) + f'{len(x):5d}')
    x, y, e = d['lat']
    for lo, hi in ((0, 0.5), (0.5, 6), (6, 30)):
        s = (x > lo) & (x <= hi)
        dev = [np.mean(F[k](x[s]) / y[s] - 1) * 100 for k in KAONS]
        print(f'  lattice mean dev % {lo:>4}-{hi:<4}' + ''.join(f'{v:12.1f}' for v in dev) + f'{s.sum():5d}')
    for k in KAONS:
        print(f'  {LABEL[k]:10s} Q2F_K at 5.5 GeV2 = {5.5 * F[k](5.5):.3f}   at 28 GeV2 = {28 * F[k](28.0):.3f}')
    print(f'  lattice Q2F_K at 5.21 = {5.21 * 0.105:.3f}, at 28.12 = {28.12 * 0.019:.3f}')


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if c in ('compute', 'all'):
        compute()
    if c in ('figure', 'all'):
        figure()
    if c in ('table', 'all'):
        table()
