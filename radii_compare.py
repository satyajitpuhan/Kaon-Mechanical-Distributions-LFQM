#!/usr/bin/env python3
# K+ charge radius and its u, sbar flavour radii: three sets vs literature
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from model import KAONS
import plots
from plots import COLOR, LABEL, INK, save

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'figures')
CAT = {'expt': dict(c='#a8281e', marker='s', mfc='#a8281e', name='Experiment'),
       'lattice': dict(c=INK, marker='o', mfc='white', name='Lattice QCD'),
       'chpt': dict(c='#4b3aa8', marker='D', mfc='#4b3aa8', name='ChPT / dispersive'),
       'model': dict(c='#9b4dca', marker='^', mfc='white', name='Models')}
PANELS = [('r', 'err', 'total', r'$\boldsymbol{K^{+}}$'),
          ('r_u', 'err_u', 'q', r'$\boldsymbol{u}$ in $\boldsymbol{K^{+}}$'),
          ('r_s', 'err_s', 'qb', r'$\boldsymbol{\bar{s}}$ in $\boldsymbol{K^{+}}$')]
XLIM = [(0.45, 0.70), (0.50, 0.75), (0.35, 0.60)]


def literature():
    rows = []
    with open(os.path.join(HERE, 'data', 'radii_literature.csv')) as fh:
        lines = [l for l in fh if not l.startswith('#')]
    for r in csv.DictReader(lines, fieldnames=['label', 'category', 'r', 'err', 'r_u', 'err_u',
                                               'r_s', 'err_s', 'bibkey', 'source']):
        for k in ('r', 'err', 'r_u', 'err_u', 'r_s', 'err_s'):
            r[k] = float(r[k]) if r[k] else None
        rows.append(r)
    return rows


def ours():
    R = json.load(open(os.path.join(HERE, 'data', 'lf_radii.json')))['radii']
    return {k: {t: R[k][t]['r_charge'] for t in ('total', 'q', 'qb')} for k in KAONS}


def figure():
    plots.setup()
    lit, me = literature(), ours()
    labels = [LABEL[k] for k in KAONS] + [r['label'] for r in lit]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 6.4), sharey=True,
                             gridspec_kw=dict(wspace=0.10))
    pdg = next(r for r in lit if r['label'] == 'PDG')
    for ax, (key, ekey, tag, title), xl in zip(axes, PANELS, XLIM):
        if tag == 'total':
            ax.axvspan(pdg['r'] - pdg['err'], pdg['r'] + pdg['err'], color='#a8281e', alpha=0.10, lw=0)
        for i, k in enumerate(KAONS):
            ax.plot(me[k][tag], y[i], ls='none', marker='o', ms=10, color=COLOR[k], mec=INK,
                    mew=1.0, zorder=5)
        for j, r in enumerate(lit):
            if r[key] is None:
                continue
            c = CAT[r['category']]
            ax.errorbar(r[key], y[3 + j], xerr=r[ekey], ls='none', marker=c['marker'], ms=8,
                        color=c['c'], mec=c['c'], mfc=c['mfc'], mew=1.4, elinewidth=1.4,
                        capsize=3, zorder=5)
        ax.axhline(y[2] - 0.5, color=INK, lw=0.8, ls=':')
        ax.set_xlim(*xl)
        ax.set_ylim(-0.7, len(labels) + 0.55)
        ax.set_xticks(np.round(np.arange(xl[0] + 0.05, xl[1] - 0.01, 0.05), 2))
        ax.grid(True, axis='x', color=plots.GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction='in', top=True, right=True, width=1.3, length=5, labelsize=12)
        ax.tick_params(axis='y', length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(1.5)
        for lab in ax.get_xticklabels():
            lab.set_fontweight('bold')
        ax.set_xlabel(r'$\boldsymbol{\sqrt{\langle r^{2}\rangle}}$  $\mathbf{[fm]}$', fontsize=14)
        ax.text(0.5, 0.985, title, transform=ax.transAxes, ha='center', va='top', fontsize=15,
                bbox=dict(fc='white', ec='none', pad=1.5), zorder=6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=12, fontweight='bold')
    h = ([Line2D([], [], ls='none', marker='o', ms=10, color=COLOR[k], mec=INK, label=LABEL[k])
          for k in KAONS]
         + [Line2D([], [], ls='none', marker=c['marker'], ms=8, color=c['c'], mfc=c['mfc'],
                   mec=c['c'], mew=1.4, label=c['name']) for c in CAT.values()])
    plots._bold(axes[2].legend(handles=h, loc='lower right', fontsize=11, handletextpad=0.3,
                               labelspacing=0.25, borderaxespad=0.4, framealpha=1.0,
                               frameon=True, edgecolor='none'))
    save(fig, FIGS, '12_charge_radii')


def table():
    lit, me = literature(), ours()
    f = lambda v, e: '--' if v is None else (f'{v:.3f}' if e is None else f'{v:.3f}({e:.3f})')
    print(f"{'':28s}{'K+':>16s}{'u':>16s}{'sbar':>16s}")
    for k in KAONS:
        print(f"  {'This work ' + LABEL[k]:26s}" + ''.join(f'{me[k][t]:16.3f}' for t in ('total', 'q', 'qb')))
    for r in lit:
        print(f"  {r['label']:26s}{f(r['r'], r['err']):>16s}{f(r['r_u'], r['err_u']):>16s}{f(r['r_s'], r['err_s']):>16s}")


GFF_COLS = ['label', 'category', 'rA', 'eA', 'rA_u', 'eA_u', 'rA_s', 'eA_s', 'rD', 'eD', 'rD_u',
            'eD_u', 'rD_s', 'eD_s', 'rmech', 'emech', 'bibkey', 'source']
GFF_PANELS = [('rA', 'eA', 'total', 'r_mass', r'$\boldsymbol{r_{A}}$: $\boldsymbol{K^{+}}$', (0.25, 0.55)),
              ('rA_u', 'eA_u', 'q', 'r_mass', r'$\boldsymbol{r_{A}}$: $\boldsymbol{u}$', (0.30, 0.60)),
              ('rA_s', 'eA_s', 'qb', 'r_mass', r'$\boldsymbol{r_{A}}$: $\boldsymbol{\bar{s}}$', (0.25, 0.55)),
              ('rD', 'eD', 'total', 'r_D', r'$\boldsymbol{r_{D}}$: $\boldsymbol{K^{+}}$', (0.50, 0.85)),
              ('rD_u', 'eD_u', 'q', 'r_D', r'$\boldsymbol{r_{D}}$: $\boldsymbol{u}$', (0.55, 1.00)),
              ('rD_s', 'eD_s', 'qb', 'r_D', r'$\boldsymbol{r_{D}}$: $\boldsymbol{\bar{s}}$', (0.30, 0.65))]


def gff_literature():
    with open(os.path.join(HERE, 'data', 'gff_radii_literature.csv')) as fh:
        lines = [l for l in fh if not l.startswith('#')]
    rows = list(csv.DictReader(lines, fieldnames=GFF_COLS))
    for r in rows:
        for k in GFF_COLS[2:16]:
            r[k] = float(r[k]) if r[k] else None
    return rows


def gff_figure():
    plots.setup()
    lit = gff_literature()
    R = json.load(open(os.path.join(HERE, 'data', 'lf_radii.json')))['radii']
    labels = [LABEL[k] for k in KAONS] + [r['label'] for r in lit]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 6, figsize=(15.0, 4.6), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, (key, ekey, tag, mine, title, xl) in zip(axes, GFF_PANELS):
        for i, k in enumerate(KAONS):
            ax.plot(R[k][tag][mine], y[i], ls='none', marker='o', ms=9, color=COLOR[k], mec=INK,
                    mew=1.0, zorder=5)
        for j, r in enumerate(lit):
            if r[key] is None:
                continue
            c = CAT[r['category']]
            ax.errorbar(r[key], y[3 + j], xerr=r[ekey], ls='none', marker=c['marker'], ms=8,
                        color=c['c'], mec=c['c'], mfc=c['mfc'], mew=1.4, elinewidth=1.4,
                        capsize=3, zorder=5)
        ax.axhline(y[2] - 0.5, color=INK, lw=0.8, ls=':')
        ax.set_xlim(*xl)
        ax.set_ylim(-0.7, len(labels) + 0.45)
        ax.set_xticks(np.round(np.arange(xl[0] + 0.05, xl[1] - 0.01, 0.1), 2))
        ax.grid(True, axis='x', color=plots.GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction='in', top=True, right=True, width=1.3, length=5, labelsize=11)
        ax.tick_params(axis='y', length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(1.5)
        for lab in ax.get_xticklabels():
            lab.set_fontweight('bold')
        ax.set_xlabel(r'$\mathbf{[fm]}$', fontsize=13)
        ax.text(0.5, 0.985, title, transform=ax.transAxes, ha='center', va='top', fontsize=13,
                bbox=dict(fc='white', ec='none', pad=1.5), zorder=6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=12, fontweight='bold')
    save(fig, FIGS, '13_gff_radii')


def gff_table():
    lit = gff_literature()
    R = json.load(open(os.path.join(HERE, 'data', 'lf_radii.json')))['radii']
    f = lambda v, e: '--' if v is None else (f'{v:.3f}' if e is None else f'{v:.2f}({round(e * 100):d})')
    print(f"\n{'':14s}{'rA K':>10s}{'rA u':>10s}{'rA s':>10s}{'rD K':>10s}{'rD u':>10s}{'rD s':>10s}{'rmech':>10s}")
    for k in KAONS:
        v = [R[k][t]['r_mass'] for t in ('total', 'q', 'qb')] + [R[k][t]['r_D'] for t in ('total', 'q', 'qb')] + [R[k]['total']['r_mech']]
        print(f'  {LABEL[k]:12s}' + ''.join(f'{x:10.3f}' for x in v))
    for r in lit:
        print(f"  {r['label']:12s}" + ''.join(f'{f(r[a], r[b]):>10s}' for a, b in
              (('rA', 'eA'), ('rA_u', 'eA_u'), ('rA_s', 'eA_s'), ('rD', 'eD'), ('rD_u', 'eD_u'), ('rD_s', 'eD_s'), ('rmech', 'emech'))))


if __name__ == '__main__':
    figure()
    table()
    gff_figure()
    gff_table()
