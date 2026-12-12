# NUMERICAL: pair lower-bound exponent of Section 3 at fixed support fraction alpha,
# maximised over overlap x, level t and the symmetric tilt (kappa, omega, theta), versus 4G(alpha) = 2*(2G).
# Reproduces the paper's 0.5715780083 at alpha = 0.32751149.
import numpy as np, sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import optimize
from lb_common import *

def best_at(a, x=None, start=None):
    G, u = Gmax(a)
    def neg(p):
        if x is None:
            xx = a*a*np.exp(p[4]) if True else None
            if not (0 < xx < a): return 1e3
        else:
            xx = x
        v, rho = pair_lb(a, xx, p[0], p[1], p[2], p[3])
        return -v if np.isfinite(v) else 1e3
    p0 = start if start is not None else [u, 0.0, 0.0, 0.0] + ([0.0] if x is None else [])
    best = None
    for jitter in [0.0, 0.02, -0.02]:
        q = np.array(p0, float); q[1:4] += jitter
        res = optimize.minimize(neg, q, method='Nelder-Mead', options={'xatol': 1e-11, 'fatol': 1e-15, 'maxiter': 20000, 'maxfev': 20000})
        res = optimize.minimize(neg, res.x, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-16, 'maxiter': 20000, 'maxfev': 20000})
        if best is None or res.fun < best.fun: best = res
    p = best.x; xx = x if x is not None else a*a*np.exp(p[4])
    v, rho = pair_lb(a, xx, p[0], p[1], p[2], p[3])
    return v, xx, rho, p

if __name__ == '__main__':
    alphas = [float(s) for s in sys.argv[1:]] or [0.32751149]
    out = {}
    for a in alphas:
        G, u = Gmax(a)
        v0, rho0 = pair_lb(a, a*a, u, 0, 0, 0)          # x=alpha^2, no tilt, t at one-support saddle
        v1, _, rho1, p1 = best_at(a, x=a*a)              # x=alpha^2, tilts and t optimised
        v2, x2, rho2, p2 = best_at(a)                    # x free
        out[a] = dict(fourG=4*G, notilt_xa2=v0, rho_notilt=rho0, opt_xa2=v1, rho_xa2=rho1, opt=v2, x_opt=x2, rho_opt=rho2)
        print('alpha=%.4f 4G=%.10f | x=a^2 no tilt: excess %.3e (rho=%.4f) | x=a^2 opt: excess %.3e (rho=%.4f) | '
              'x free: excess %.3e at x/a=%.4f (a=%.4f, rho=%.4f), excess/(4G)=%.2e'
              % (a, 4*G, v0-4*G, rho0, v1-4*G, rho1, v2-4*G, x2/a, a, rho2, (v2-4*G)/(4*G)), flush=True)
    json.dump(out, open('pair_small_alpha.json', 'w'), indent=1)
