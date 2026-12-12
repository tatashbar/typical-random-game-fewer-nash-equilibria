# RS replicated free energy L(m) = (1/n) ln E[N^m]  (heuristic Berg-type formulation, kappa=0, symmetric players)
#  L(m) = 2[ -m q1 (mu-lam)/2 - mu m(m-1) q0/2 - m E - m ph p + ln <K^m>_{z,t} ] + m p (ln p - 1)
# Saddle equations = those of rs_quenched.py with <.> replaced by the tilted average <K^m .>/<K^m>.
# L(1) = beta (annealed, q0 and mu individually undetermined there); L(m)/m -> s_RS as m->0;
# L(2) = RS exponent of E[N^2] (for integer m the replica algebra is an ordinary moment computation).
import numpy as np
from scipy.optimize import fsolve
from scipy.special import logsumexp
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rs_quenched as R

def tilt(v, m, Q):
    z, wz, t, wt = Q
    d = R.pieces(v, z, t)
    W = np.log(wz)[:, None] + np.log(wt)[None, :] + m*d['lnK']
    lnavg = logsumexp(W)
    wts = np.exp(W - lnavg)
    return d, wts, lnavg

def eqs(v, m, Q):
    q1, q0, lam, mu, E, ph, nu, p = v
    d, w, _ = tilt(v, m, Q)
    A = lambda f: np.sum(w*f)
    P = d['P']; Pm1 = P*d['m1']
    return np.array([A(P) - p, A(Pm1) - 1, A(P*d['m2']) - q1, A(Pm1**2) - q0,
                     A(d['Kc']), A(d['Kc']**2) - mu, -A(d['Kcc']) - (lam - mu), 2*ph - np.log(p)])

def L(v, m, Q):
    q1, q0, lam, mu, E, ph, nu, p = v
    _, _, lnavg = tilt(v, m, Q)
    return 2*(-m*q1*(mu-lam)/2 - mu*m*(m-1)*q0/2 - m*E - m*ph*p + lnavg) + m*p*(np.log(p)-1)

def solve_m(m, v0, N=120):
    x, w = R.quad(N); Q = (x, w, x, w)
    sol, info, ier, msg = fsolve(eqs, v0, args=(m, Q), full_output=True, xtol=1e-14)
    return sol, ier, L(sol, m, Q), np.max(np.abs(eqs(sol, m, Q)))

if __name__ == '__main__':
    names = 'q1 q0 lam mu E ph nu p'.split()
    v0 = np.array([5.2049209083, 1.3905273741, 0.0661031328, 0.0106322155, 0.0, -0.5961767457, 1.8950303507, 0.3035061238])
    v = v0
    for m in [1e-6, 0.25, 0.5, 0.75, 0.9, 0.99, 1.01, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
        v, ier, Lm, res = solve_m(m, v)
        print('m=%.6f ier=%d L=%.12f L/m=%.12f res=%.1e  ' % (m, ier, Lm, Lm/m, res) + ' '.join('%s=%.6f' % (k, x) for k, x in zip(names, v)), flush=True)
