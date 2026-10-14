# colour = parameter set, line style = parton
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from model import SYSTEMS, KAONS, PION_OF, D_CHPT, D_CHPT_ERR
from densities import densities

BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
INK, GRID = '#000000', '#cfcecb'
SOLID, DASH, DASHDOT, DOT = '-', (0, (5.5, 2.2)), (0, (6, 1.8, 1.2, 1.8)), (0, (1.4, 1.6))
COLOR = {'K_linear': BLUE, 'K_HO': ORANGE, 'K_opt': GREEN}
LABEL = {'K_linear': 'Linear', 'K_HO': 'HO', 'K_opt': 'Optimised'}
FOLDER = {'K_linear': 'Linear', 'K_HO': 'HO', 'K_opt': 'Optimised'}
PARTON_LS = {'tot': SOLID, 'q': DASH, 'qb': DASHDOT}
PARTONS = ['tot', 'q', 'qb']
BLANK = Line2D([], [], color='none', label=' ')
FIGSIZE = (6.6, 5.2)

XT = r'$\boldsymbol{-t}=\boldsymbol{\Delta}_{\perp}^{\boldsymbol{2}}$  $\mathbf{[GeV^{2}]}$'
XZ = r'$\boldsymbol{z}_{\perp}$  $\mathbf{[fm]}$'


def ff_label(sym):
    return r'$\boldsymbol{%s(-\Delta}_{\perp}^{\boldsymbol{2}}\boldsymbol{)}$' % sym


def dens_label(sym, tail, cal=False, units=None):
    head = r'$\boldsymbol{\mathcal{%s}}' % sym if cal else r'$\boldsymbol{%s}' % sym
    lab = head + r'\boldsymbol{(z}_{\perp}\boldsymbol{)' + tail + r'}$'
    return lab + (r'  $\mathbf{[%s]}$' % units if units else '')


QTY = [(dens_label('P', '/P^{+}', cal=True, units='fm^{-2}'), 'momentum'),
       (dens_label('p', 'P^{+}', units='GeV^{2}/fm^{2}'), 'pressure'),
       (dens_label('s', 'P^{+}', units='GeV^{2}/fm^{2}'), 'shear'),
       (dens_label('F', 'P^{+}', cal=True, units='GeV^{2}/fm^{2}'), 'force'),
       (dens_label('E', 'P^{+}', cal=True, units='GeV^{2}/fm^{2}'), 'energy')]
INSET = {'pressure': (0.2, 0.5), 'energy': (0.1, 0.4)}
FF = [('F', 'Fq', 'Fqb', ff_label('F'), 'EMFF', (2 / 3, 1 / 3)),
      ('A', 'Aq', 'Aqb', ff_label('A'), 'A', (1.0, 1.0)),
      ('D', 'Dq', 'Dqb', ff_label('D'), 'D', (1.0, 1.0))]
Z = np.linspace(0.004, 1.8, 480)


def setup():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'mathtext.default': 'it',
        'font.size': 12, 'axes.labelsize': 15, 'legend.fontsize': 13.5,
        'legend.frameon': False, 'legend.handlelength': 2.6,
        'legend.labelspacing': 0.34, 'legend.columnspacing': 1.3,
        'legend.borderaxespad': 0.6,
        'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
        'axes.edgecolor': INK, 'axes.linewidth': 1.5,
        'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 7.0, 'ytick.major.size': 7.0,
        'xtick.major.width': 1.5, 'ytick.major.width': 1.5,
        'xtick.minor.size': 3.6, 'ytick.minor.size': 3.6,
        'xtick.minor.width': 1.1, 'ytick.minor.width': 1.1,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'lines.linewidth': 2.4, 'figure.dpi': 170,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})


def dress(ax, xlabel, ylabel):
    ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')


def _bold(leg):
    # plain-text entries get bold here; maths entries are already \boldsymbol
    for txt in leg.get_texts():
        if '$' not in txt.get_text():
            txt.set_fontweight('bold')
    return leg


def _overlap(ax, leg, pad=6.0):
    # data points under the legend
    ax.figure.canvas.draw()
    bb = leg.get_window_extent().padded(pad)
    n = sum(1000 for c in ax.child_axes if bb.overlaps(c.get_window_extent()))
    for ln in ax.get_lines():
        x, y = ln.get_xdata(), ln.get_ydata()
        if len(x) == 0:
            continue
        pts = ax.transData.transform(np.column_stack([x, y]))
        n += int(((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1)
                  & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum())
    return n


def _legend(ax, handles, loc, ncol, **kw):
    return ax.legend(handles=handles, loc=loc, ncol=ncol, **kw) if handles \
        else ax.legend(loc=loc, ncol=ncol, **kw)


def smart_legend(ax, handles=None, ncol=1, headroom=0.16, **kw):
    locs = ['upper right', 'upper left', 'center right', 'center left', 'lower right',
            'lower left', 'upper center', 'center', 'lower center']
    best, best_n = None, None
    for loc in locs:
        n = _overlap(ax, _legend(ax, handles, loc, ncol, **kw))
        if best_n is None or n < best_n:
            best, best_n = loc, n
        if n == 0:
            break
    if best_n:
        lo, hi = ax.get_ylim()
        if 'lower' in best:
            ax.set_ylim(lo - headroom * (hi - lo), hi)
        else:
            ax.set_ylim(lo, hi + headroom * (hi - lo))
        for loc in locs:
            if _overlap(ax, _legend(ax, handles, loc, ncol, **kw)) == 0:
                best = loc
                break
    return _bold(_legend(ax, handles, best, ncol, **kw))


def forced_legend(ax, handles=None, loc='upper center', ncol=2, grow=0.10, tries=8, **kw):
    for _ in range(tries):
        leg = _legend(ax, handles, loc, ncol, **kw)
        if _overlap(ax, leg) == 0:
            break
        lo, hi = ax.get_ylim()
        if 'lower' in loc:
            ax.set_ylim(lo - grow * (hi - lo), hi)
        else:
            ax.set_ylim(lo, hi + grow * (hi - lo))
    return _bold(leg)


def two_column_legend(ax, col1, col2):
    n = max(len(col1), len(col2))
    h = list(col1) + [BLANK] * (n - len(col1)) + list(col2) + [BLANK] * (n - len(col2))
    return smart_legend(ax, handles=h, ncol=2)


def autoxmax(curves, z, frac=0.012, pad=1.12, lo=0.25):
    # cut the x axis once every curve is below frac of the overall peak
    peak = max(float(np.max(np.abs(c))) for c in curves)
    if peak <= 0:
        return float(z[-1])
    idx = 0
    for c in curves:
        w = np.where(np.abs(c) > frac * peak)[0]
        if len(w):
            idx = max(idx, int(w[-1]))
    return float(min(z[-1], max(lo, z[idx] * pad)))


def zoom_inset(ax, draw, xlim, bounds=(0.46, 0.44, 0.50, 0.40)):
    ins = ax.inset_axes(bounds)
    draw(ins)
    ins.set_xlim(*xlim)
    lo, hi = np.inf, -np.inf
    for ln in ins.get_lines():
        x, y = ln.get_xdata(), ln.get_ydata()
        m = (x >= xlim[0]) & (x <= xlim[1])
        if m.any():
            lo, hi = min(lo, float(np.min(y[m]))), max(hi, float(np.max(y[m])))
    if np.isfinite(lo) and hi > lo:
        ins.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    ins.axhline(0.0, color=INK, lw=0.7, ls=':', zorder=0)
    ins.grid(True, color=GRID, lw=0.5, alpha=0.85)
    ins.set_axisbelow(True)
    ins.tick_params(labelsize=9.0, direction='in', top=True, right=True, width=1.1, length=4.0)
    ins.tick_params(which='minor', direction='in', top=True, right=True, width=0.8, length=2.2)
    for lab in ins.get_xticklabels() + ins.get_yticklabels():
        lab.set_fontweight('bold')
    for sp in ins.spines.values():
        sp.set_linewidth(1.2)
    ax.indicate_inset_zoom(ins, edgecolor=INK, alpha=0.55, lw=1.0)


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f'{outdir}/{name}.pdf')
    fig.savefig(f'{outdir}/{name}.png', dpi=200)
    plt.close(fig)
    print(f'    {outdir}/{name}.pdf')


def _dens(wide, key, which, cache={}):
    if (key, which) not in cache:
        w = wide[key]
        A = w['A'] if which == 'tot' else w['A' + which]
        D = w['D'] if which == 'tot' else w['D' + which]
        cache[(key, which)] = densities(w['q'], A, D, SYSTEMS[key]['M'], Z)
    return cache[(key, which)]


def _set_handles():
    return [Line2D([], [], color=COLOR[k], ls=SOLID, lw=2.4, label=LABEL[k]) for k in KAONS]


def _parton_handles(fld=None, color=None):
    if fld == 'F':
        labs = [r'$\boldsymbol{K^{+}}\,\mathbf{(Total)}$',
                r'$\boldsymbol{e_{u}F_{u}}$', r'$\boldsymbol{e_{\bar{s}}F_{\bar{s}}}$']
    else:
        labs = [r'$\boldsymbol{K^{+}}\,\mathbf{(Total)}$',
                r'$\boldsymbol{u(K^{+})}$', r'$\boldsymbol{\bar{s}(K^{+})}$']
    return [Line2D([], [], color=color or INK, ls=PARTON_LS[p], lw=2.0, label=l)
            for p, l in zip(PARTONS, labs)]


def make_all(ff, wide, scan, outdir):
    setup()
    sub = os.path.join(outdir, 'flavour')
    for flav, od in ((False, outdir), (True, sub)):
        _form_factors(ff, od, flav)
        _distributions(wide, od, flav)
    _d0_vs_beta(scan, outdir)
    for key in KAONS:
        _per_set(ff, wide, key, os.path.join(sub, FOLDER[key]))


def _form_factors(ff, outdir, flav):
    for i, (fld, fq, fqb, yl, name, w) in enumerate(FF, start=1):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for key in KAONS:
            t, c = -ff[key]['t'], COLOR[key]
            ax.plot(t, ff[key][fld], color=c, ls=SOLID)
            if flav:
                ax.plot(t, w[0] * ff[key][fq], color=c, ls=DASH)
                ax.plot(t, w[1] * ff[key][fqb], color=c, ls=DASHDOT)
        dress(ax, XT, yl)
        ax.set_xlim(0, t.max())
        sets = _set_handles()
        if fld == 'D':
            # ChPT D(0) is a t = 0 value: point with error bar
            ax.errorbar([0.0], [D_CHPT], yerr=[D_CHPT_ERR], fmt='o', ms=7, color=INK,
                        mfc='white', mew=1.4, elinewidth=1.4, capsize=4, zorder=5)
            sets.append(Line2D([], [], color=INK, ls='none', marker='o', ms=7, mfc='white',
                               mew=1.4, label='ChPT'))
            ax.set_xlim(-0.04 * t.max(), t.max())
        if flav:
            two_column_legend(ax, sets, _parton_handles(fld))
        elif fld == 'D':
            forced_legend(ax, handles=sets, loc='lower right', ncol=1)
        else:
            smart_legend(ax, handles=sets)
        save(fig, outdir, f'{i:02d}_{name}')


def _distributions(wide, outdir, flav):
    parts = PARTONS if flav else ['tot']
    for i, (yl, name) in enumerate(QTY, start=4):
        fig, ax = plt.subplots(figsize=FIGSIZE)

        def draw(axis, _i=i):
            for key in KAONS:
                for p in parts:
                    axis.plot(Z, _dens(wide, key, p)[_i - 4], color=COLOR[key], ls=PARTON_LS[p])
        draw(ax)
        allc = [ln.get_ydata() for ln in ax.get_lines()]
        ax.axhline(0.0, color=INK, lw=0.9, ls=':', zorder=0)
        dress(ax, XZ, yl)
        ax.set_xlim(0, autoxmax(allc, Z))
        if flav:
            two_column_legend(ax, _set_handles(), _parton_handles())
        elif name in INSET:
            zoom_inset(ax, draw, INSET[name])
            forced_legend(ax, handles=_set_handles(), loc='upper right', ncol=3,
                          columnspacing=1.1, handletextpad=0.45, fontsize=12.0)
        else:
            smart_legend(ax, handles=_set_handles())
        save(fig, outdir, f'{i:02d}_{name}')


def _d0_vs_beta(scan, outdir):
    # kaon version of Fig. 3 of arXiv:2504.14997
    fig, ax = plt.subplots(figsize=FIGSIZE)
    hands = []
    for key in KAONS:
        c = COLOR[key]
        ax.plot(scan[key]['beta'], scan[key]['D0'], color=c, ls=SOLID)
        ax.plot([SYSTEMS[key]['beta']], [scan[key]['D0_set']], ls='none', marker='s',
                ms=9, color=c, mec=INK, mew=1.0, zorder=3)
        hands.append(Line2D([], [], color=c, ls=SOLID, lw=2.4, marker='s', ms=8, mec=INK,
                            label=LABEL[key]))
    ax.axhspan(D_CHPT - D_CHPT_ERR, D_CHPT + D_CHPT_ERR, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.axhline(D_CHPT, color=INK, lw=1.2, ls=DASH, zorder=0)
    hands.append(Line2D([], [], color=INK, ls=DASH, lw=1.4,
                        label=r'$\mathbf{ChPT}$  $\boldsymbol{%.2f\pm%.2f}$' % (D_CHPT, D_CHPT_ERR)))
    dress(ax, r'$\boldsymbol{\beta}$  $\mathbf{[GeV]}$', r'$\boldsymbol{D}_{\boldsymbol{K}}\mathbf{(0)}$')
    smart_legend(ax, handles=hands, fontsize=12.0)
    save(fig, outdir, '09_D0_vs_beta')


def _per_set(ff, wide, key, outdir):
    # one set: K+ total, u, sbar and the matching pion
    pkey = PION_OF[key]
    rows = [('tot', INK, SOLID), ('q', BLUE, DASH), ('qb', ORANGE, DASHDOT)]
    pion = (GREEN, DOT, 'Pion')

    for i, (fld, fq, fqb, yl, name, w) in enumerate(FF, start=1):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        t = -ff[key]['t']
        vals = {'tot': ff[key][fld], 'q': w[0] * ff[key][fq], 'qb': w[1] * ff[key][fqb]}
        for (tag, col, ls), h in zip(rows, _parton_handles(fld)):
            ax.plot(t, vals[tag], color=col, ls=ls, label=h.get_label())
        ax.plot(-ff[pkey]['t'], ff[pkey][fld], color=pion[0], ls=pion[1], label=pion[2])
        dress(ax, XT, yl)
        ax.set_xlim(0, t.max())
        smart_legend(ax)
        save(fig, outdir, f'{i}_{name}')

    for i, (yl, name) in enumerate(QTY, start=4):
        fig, ax = plt.subplots(figsize=FIGSIZE)

        def draw(axis, _i=i):
            for (tag, col, ls), h in zip(rows, _parton_handles()):
                axis.plot(Z, _dens(wide, key, tag)[_i - 4], color=col, ls=ls,
                          label=h.get_label() if axis is ax else None)
            axis.plot(Z, _dens(wide, pkey, 'tot')[_i - 4], color=pion[0], ls=pion[1],
                      label=pion[2] if axis is ax else None)
        draw(ax)
        allc = [ln.get_ydata() for ln in ax.get_lines()]
        ax.axhline(0.0, color=INK, lw=0.9, ls=':', zorder=0)
        dress(ax, XZ, yl)
        ax.set_xlim(0, autoxmax(allc, Z))
        if name in INSET:
            zoom_inset(ax, draw, INSET[name])
            forced_legend(ax, loc='upper right', ncol=4, columnspacing=1.1,
                          handletextpad=0.45, fontsize=11.0)
        else:
            smart_legend(ax)
        save(fig, outdir, f'{i}_{name}')
