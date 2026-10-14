import numpy as np

from model import SYSTEMS, KAONS, Grid, grid_for, kinematics, normalisation, decay_constant
from gff import meson, momentum_fractions, radii, A_CHANNELS, D_CHANNELS
import mass

PION_D0 = {'pi_linear': -1.96, 'pi_HO': -1.48, 'pi_opt': -1.00}   # arXiv:2504.14997
PION_RADII = dict(rF=0.669, rA=0.546, rD=0.760)                   # its Table III, (0.30, 0.28)


def run():
    fails = []

    def check(name, good, text):
        print(f'    {text}   {"ok" if good else "FAIL"}')
        if not good:
            fails.append(name)

    print('\n[1] unequal-mass kinematics: x M0 = E_q + k_z, M0 = E_q + E_qbar')
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        x, k2 = rng.uniform(0.1, 0.9), rng.uniform(0, 4)
        mq, mqb = rng.uniform(0.2, 5.2), rng.uniform(0.2, 5.2)
        M0, _, kz, kv2, _ = kinematics(x, k2, mq, mqb)
        Eq, Eqb = np.sqrt(mq ** 2 + kv2), np.sqrt(mqb ** 2 + kv2)
        worst = max(worst, abs(x * M0 - (Eq + kz)), abs(M0 - (Eq + Eqb)))
    check('kinematics', worst < 1e-12, f'worst residual {worst:.2e}')

    print('\n[2] wave-function normalisation')
    for key, p in SYSTEMS.items():
        n = normalisation('CJ', grid_for(key), p['mq'], p['mqb'], p['beta'])
        check(f'norm {key}', abs(n - 1) < 1e-9, f'{key:10s} {n:.10f}')

    print('\n[3] momentum sum rule A(0) = <x>_q + <x>_qbar = 1')
    for key in SYSTEMS:
        mf = momentum_fractions(key, 'CJ', grid_for(key))
        check(f'sum rule {key}', abs(mf['sum'] - 1) < 1e-10,
              f"{key:10s} <x>_q={mf['q']:.6f} <x>_qbar={mf['qb']:.6f} sum={mf['sum']:.12f}")

    print('\n[4] current-component independence of A and D')
    for key in KAONS:
        g = grid_for(key)
        sa = sd = 0.0
        for dsq in (0.2, 1.0, 2.0):
            r = meson(key, 'CJ', g, dsq)
            A = [r['A_q'][c] + r['A_qb'][c] for c in A_CHANNELS]
            D = [r['D_q'][c] + r['D_qb'][c] for c in D_CHANNELS]
            sa, sd = max(sa, max(A) - min(A)), max(sd, max(D) - min(D))
        check(f'channels {key}', sa < 1e-8 and sd < 1e-6,
              f'{key:10s} spread A {sa:.1e}  D {sd:.1e}')

    print('\n[5] cbar = 0 for each parton')
    for key in KAONS + ['pi_opt']:
        g = grid_for(key)
        pm = max(max(abs(r['C_q']['(+-)']), abs(r['C_qb']['(+-)']))
                 for r in (meson(key, 'CJ', g, d) for d in (0.2, 1.0, 2.0)))
        check(f'cbar {key}', pm < 1e-12, f'{key:10s} (+-) max|cbar_a| = {pm:.1e}')
    print('    (11), (22), (ii) vanish only after integration -> refine the grid (K_linear, t=-1):')
    seq = []
    for nx, nk, nph in ((120, 150, 44), (160, 200, 56), (220, 270, 72), (300, 360, 96)):
        r = meson('K_linear', 'CJ', Grid(nx=nx, nk=nk, nphi=nph,
                                         beta=SYSTEMS['K_linear']['beta']), 1.0)
        seq.append(max(abs(r['C_q'][c] + r['C_qb'][c]) for c in ('(11)', '(22)', '(ii)')))
        print(f'      {nx:3d}x{nk:3d}x{nph:2d}   max|cbar| = {seq[-1]:.1e}')
    check('cbar convergence', seq[-1] < 1e-9 and seq[-1] < seq[0] / 100,
          f'falls by {seq[0] / seq[-1]:.0f}x')
    print('    control without the BT substitution (cbar_a != 0, D contaminated):')
    for key in ('K_linear', 'K_opt', 'pi_opt'):
        rb = meson(key, 'CJ', grid_for(key), 0.2, bt=True)
        rn = meson(key, 'CJ', grid_for(key), 0.2, bt=False)
        print(f"      {key:10s} non-BT cbar_q={rn['C_q']['(+-)']:+.4f} "
              f"cbar_qbar={rn['C_qb']['(+-)']:+.4f} D={rn['D']:+8.4f}  | BT D={rb['D']:+.4f}")

    print('\n[6] pion of arXiv:2504.14997 reproduced')
    for key, ref in PION_D0.items():
        r = radii(key, grid_for(key))
        check(f'D0 {key}', abs(r['D0'] - ref) < 0.011, f"{key:10s} D(0)={r['D0']:+.5f}  paper {ref:+.2f}")
    r = radii('pi_opt', grid_for('pi_opt'))
    for k, ref in PION_RADII.items():
        check(f'{k} pi_opt', abs(r[k] - ref) < (0.012 if k == 'rD' else 0.002),
              f'pi_opt {k} = {r[k]:.4f} fm  paper {ref:.3f}')
    for key in ('pi_opt', 'pi_linear'):
        p = SYSTEMS[key]
        f = 1e3 * decay_constant(p['mq'], p['mqb'], p['beta'], grid_for(key))
        check(f'f {key}', abs(f - 130.0) < 0.5, f'{key:10s} f_pi = {f:.2f} MeV  paper 130')

    print('\n[7] Choi-Ji variational beta reproduced by mass.py')
    for key, form in (('K_linear', 'Linear'), ('K_HO', 'HO'),
                      ('pi_linear', 'Linear'), ('pi_HO', 'HO')):
        p = SYSTEMS[key]
        b = mass.published(form, p['mq'], p['mqb'])['beta_var']
        check(f'beta {key}', abs(b - p['beta']) < 2e-3, f'{key:10s} beta_var={b:.4f}  set {p["beta"]}')

    print('\n' + ('ALL CHECKS PASSED' if not fails else 'FAILURES: ' + ', '.join(fails)))
    return fails
