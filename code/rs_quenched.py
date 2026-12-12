# Replica-symmetric (RS) quenched entropy for Nash equilibria of random n x n bimatrix games,
# iid N(0,1/n) payoffs (kappa = 0), symmetric saddle between players.  HEURISTIC (replica method).
#   s_RS = 2[ lam q1/2 - mu (q1-q0)/2 - E - ph p + <ln K(z,t)> ] + p (ln p - 1)
#   K = e^{ph} g(a) J(lam, h) + Phi(a),  a = (nu - sqrt(q0) z)/sqrt(D), D = q1-q0,
#   g = phi(a)/sqrt(D),  h = E + sqrt(mu) t,  J = int_0^inf exp(-lam x^2/2 + h x) dx,  z,t ~ N(0,1) iid.
# Saddle-point equations (Section 5 of the paper and Berg 1999):
#   p = <P>, 1 = <P m1>, q1 = <P m2>, q0 = <(P m1)^2>, 0 = <Kc/K>, mu = <(Kc/K)^2>, lam - mu = -<Kcc/K>, 2 ph = ln p
import numpy as np
from scipy.special import log_ndtr, ndtr
from scipy.optimize import fsolve
import sys

def quad(N):
    x, w = np.polynomial.hermite_e.hermegauss(N)
    return x, w/np.sqrt(2*np.pi)

def pieces(v, z, t):
    q1, q0, lam, mu, E, ph, nu, p = v
    D = q1 - q0
    a = (nu - np.sqrt(q0)*z[:, None])/np.sqrt(D)          # shape (Nz,1)
    h = E + np.sqrt(mu)*t[None, :]                          # shape (1,Nt)
    c = h/np.sqrt(lam)
    lnPhic = log_ndtr(c)
    lnJ = 0.5*np.log(2*np.pi/lam) + c**2/2 + lnPhic
    mills_c = np.exp(-c**2/2 - lnPhic)/np.sqrt(2*np.pi)  # phi(c)/Phi(c)
    m1 = (c + mills_c)/np.sqrt(lam)
    m2 = (1 + c**2 + c*mills_c)/lam
    lng = -a**2/2 - 0.5*np.log(2*np.pi) - 0.5*np.log(D)
    lnw = ph + lng + lnJ
    lnb = log_ndtr(a)
    lnK = np.logaddexp(lnw, lnb)
    P = np.exp(lnw - lnK)
    mills_a = np.exp(-a**2/2 - lnb)/np.sqrt(2*np.pi)
    Kc = (-P*a + (1-P)*mills_a)/np.sqrt(D)
    Kcc = (P*(a**2-1) - (1-P)*a*mills_a)/D
    return dict(lnK=lnK, P=P, m1=m1, m2=m2, Kc=Kc, Kcc=Kcc)

def avg(f, wz, wt):
    return wz @ f @ wt

def eqs(v, Q):
    z, wz, t, wt = Q
    q1, q0, lam, mu, E, ph, nu, p = v
    d = pieces(v, z, t)
    A = lambda f: avg(np.broadcast_to(f, (len(z), len(t))), wz, wt)
    P = d['P']; Pm1 = P*d['m1']
    return np.array([
        A(P) - p,
        A(Pm1) - 1,
        A(P*d['m2']) - q1,
        A(Pm1**2) - q0,
        A(d['Kc']),
        A(d['Kc']**2) - mu,
        -A(d['Kcc']) - (lam - mu),
        2*ph - np.log(p)])

def s_RS(v, Q):
    z, wz, t, wt = Q
    q1, q0, lam, mu, E, ph, nu, p = v
    d = pieces(v, z, t)
    G = avg(d['lnK'], wz, wt)
    return 2*(lam*q1/2 - mu*(q1-q0)/2 - E - ph*p + G) + p*(np.log(p)-1)

def solve(N=120, v0=None):
    z, wz = quad(N); t, wt = quad(N); Q = (z, wz, t, wt)
    if v0 is None:
        v0 = np.array([4.97, 2.0, 1.0, 0.3, 0.5, 0.5*np.log(0.3), 1.78, 0.3])
    sol, info, ier, msg = fsolve(eqs, v0, args=(Q,), full_output=True, xtol=1e-14)
    return sol, ier, msg, s_RS(sol, Q), np.max(np.abs(eqs(sol, Q)))

if __name__ == '__main__':
    names = 'q1 q0 lam mu E ph nu p'.split()
    v = None
    for N in [40, 80, 120, 160, 200]:
        v, ier, msg, s, res = solve(N, v)
        print(N, ier, 's_RS = %.15f' % s, 'res=%.1e' % res, ' '.join('%s=%.10f' % (k, x) for k, x in zip(names, v)))
