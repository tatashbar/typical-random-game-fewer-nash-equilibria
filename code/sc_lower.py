"""sc_lower.py: certified LOWER bound on s_c = sup_alpha 2 s_1(alpha; N(0,1)) (Section 4 of the paper; Theorem 3 shows
that s_c is the exponential rate of the conditional mean E[N_n | R, C]).

Usage: python3 -I -B sc_lower.py            (log: sc_lower.log next to this script)

What is certified. For every alpha in (0,1), r > alpha and tau, by the definition of s_1 (Section 4.2),
    s_c >= 2 [ B(alpha, r, tau) - alpha I(r) ],
    B(alpha, r, tau) = alpha c(sigma) + inf_lambda h(lambda),  h(lambda) = Psi(sigma, tau, lambda) - lambda alpha,
with sigma = sqrt(alpha/(r - alpha)), c(sigma) = log(2 pi)/2 - log 2 + log(1 + sigma^2)/2 and
Psi(sigma, tau, lambda) = E log(Phi(tau - sigma Z) + e^lambda phi(tau - sigma Z)), Z ~ N(0,1).
Two ingredients make this a rigorous lower bound:
 (1) The rate. For (theta, eta) with eta < 1/2, let (m1, m2) = grad Lambda(theta, eta) (Lambda as in Lemma 27 of the paper)
     and r = m2/m1^2. Since Lambda is convex and differentiable, Lambda^*(m1, m2) = theta m1 + eta m2 - Lambda(theta, eta)
     exactly (equality case of Fenchel-Young), so I(r) <= Lambda^*(m1, r m1^2) = theta m1 + eta m2 - Lambda(theta, eta).
     At theta = eta = 0: r = pi/2 and I(pi/2) <= 0 (indeed = 0).
 (2) The infimum over lambda. h is convex (h'' = E p(1-p) >= 0, p = e^lambda phi / (Phi + e^lambda phi)), with
     h'(lambda) = E p - alpha. If h'(la) < 0 < h'(lb) for la < lb, then for lambda < la, h >= h(la); for lambda > lb,
     h >= h(lb); for lambda in [la, lb], h(lambda) >= h(la) + h'(la)(lambda - la) >= h(la) + h'(la)(lb - la).
     Hence inf h >= min(h(la), h(lb), h(la) + h'(la)(lb - la)).
Integrals over Z: Arb's rigorous quadrature (acb.integral) on [-L, L], L = 10, plus explicit tail bounds:
  log D >= lambda - log(2 pi)/2 - z^2/2 >= lambda - log(2 pi)/2 - tau^2 - sigma^2 Z^2, so the tail of E log D is
  >= c0 eps0 - sigma^2 eps2 with c0 = lambda - log(2pi)/2 - tau^2 (eps0 = 2 Phi(-L), eps2 = E[Z^2; |Z| > L]);
  0 < p < 1, so the tail of E p lies in [0, eps0].
All parameters (alpha, tau, theta, eta, la, lb) are exact decimals chosen by a float optimiser; every inequality is an
Arb comparison that is certainly true. sigma and r enter as balls containing the exact values.
"""
import os, sys, time
from flint import arb, acb, ctx
ctx.prec = 128
HERE = os.path.dirname(os.path.abspath(__file__))
LOGF = open(os.path.join(HERE, 'sc_lower.log'), 'w')
def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
t0 = time.time()
PI = arb.pi(); LOG2 = arb(2).log(); SQ2 = arb(2).sqrt(); L2P = (2*PI).log()/2
SQ2c = acb(2).sqrt(); SQ2PIc = (2*acb.pi()).sqrt()
def Phi(x): return (-x/SQ2).erfc()/2
def phi(x): return (-x*x/2).exp()/(2*PI).sqrt()
L = 10
EPS0 = 2*Phi(arb(-L)); EPS2 = 2*(L*phi(arb(L)) + Phi(arb(-L)))   # P(|Z|>L), E[Z^2; |Z|>L]

def Lam(th, eta):
    s = 1 - 2*eta; a = th/s.sqrt(); return -s.log()/2 + LOG2 + Phi(a).log() + a*a/2
def rate_point(th, eta):
    """(r, I_upper) with I(r) <= I_upper; exact Legendre identity at the gradient point."""
    s = 1 - 2*eta; a = th/s.sqrt(); hz = phi(a)/Phi(a)
    m1 = (hz + a)/s.sqrt(); m2 = 1/s + (hz + a)*th/(s*s.sqrt())
    return m2/(m1*m1), th*m1 + eta*m2 - Lam(th, eta), m1, m2

def hvals(sig, tau, lam, al):
    """enclosures of h(lam) from below (lower endpoint valid) and of h'(lam) (ball containing the true value)."""
    el = acb(lam.exp()); sa = acb(sig); ta = acb(tau)
    def base(x):
        z = ta - sa*x
        P_ = (-z/SQ2c).erfc()/2; ph = (-z*z/2).exp()/SQ2PIc; w = (-x*x/2).exp()/SQ2PIc
        return w, ph, P_ + el*ph
    def fv(x, an):
        w, ph, D = base(x)
        if an and not (D.real > 0): return acb('nan')
        return w*D.log()
    def fp(x, an):
        w, ph, D = base(x)
        if an and not (D.real > 0): return acb('nan')
        return w*el*ph/D
    tol = arb(2)**-100
    V = acb.integral(fv, -L, L, rel_tol=tol).real
    Pp = acb.integral(fp, -L, L, rel_tol=tol).real
    c0 = lam - L2P - tau*tau
    tailV_lo = c0*EPS0 - sig*sig*EPS2          # lower bound for the tail of E log D (c0 may have either sign)
    h_lo = V + tailV_lo - lam*al               # valid lower bound: its lower endpoint
    dh = Pp + arb(0).union(EPS0) - al          # ball containing h'(lam)
    return h_lo, dh

def certify(name, al, tau, th, eta, lamc, dl):
    al, tau, th, eta = arb(al), arb(tau), arb(th), arb(eta)
    r, Iup, m1, m2 = rate_point(th, eta)
    sig = (al/(r - al)).sqrt()
    csig = L2P - LOG2 + (1 + sig*sig).log()/2
    la = arb(lamc) - arb(dl); lb = arb(lamc) + arb(dl)
    ha, dha = hvals(sig, tau, la, al); hb, dhb = hvals(sig, tau, lb, al)
    assert dha < 0, ('h\'(la) not certainly negative', dha)
    assert dhb > 0, ('h\'(lb) not certainly positive', dhb)
    third = ha + dha*(lb - la)
    infh = arb(ha.lower()); 
    for v in (hb, third):
        if v.lower() < infh.lower(): infh = arb(v.lower())
    assert (infh <= ha) and (infh <= hb) and (infh <= third)
    bound = 2*(al*csig + infh - al*Iup)
    out('%s: alpha=%s tau=%s (theta,eta)=(%s,%s)' % (name, al.str(12), tau.str(12), th.str(12), eta.str(12)))
    out('    r = %s, I(r) <= %s, sigma = %s' % (r.str(15), Iup.str(10), sig.str(15)))
    out('    lambda bracket [%s, %s]: h\'(la) = %s < 0 < h\'(lb) = %s' % (la.str(15), lb.str(15), dha.str(5), dhb.str(5)))
    out('    inf_lambda h >= %s;  2[B - alpha I] >= %s' % (infh.str(15), bound.str(15)))
    return bound

import numpy as np
from scipy import optimize
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss
xs, ws = hermegauss(160); ws = ws/ws.sum()
def lam_opt(a, r, tau):   # float: minimiser of h, used only to place the bracket
    sig = np.sqrt(a/(r - a))
    f = lambda lam: np.sum(ws*np.logaddexp(norm.logcdf(tau - sig*xs), lam - (tau - sig*xs)**2/2 - 0.5*np.log(2*np.pi))) - lam*a
    return optimize.minimize_scalar(f, bounds=(-10, 10), method='bounded', options={'xatol': 1e-13}).x
def r_float(th, eta):
    s = 1 - 2*eta; a = th/np.sqrt(s); h = np.exp(norm.logpdf(a) - norm.logcdf(a))
    m1 = (h + a)/np.sqrt(s); m2 = 1/s + (h + a)*th*s**-1.5
    return m2/m1**2

out('sc_lower.py: certified lower bounds for s_c (prec %d bits, quadrature on |Z| <= %d, eps0 = %s)' % (ctx.prec, L, EPS0.str(3)))
# (a) r = pi/2, I(pi/2) = 0: the point of the float optimiser, rounded
A1, T1 = '0.30903314', '0.91091721'
lc = '%.12f' % lam_opt(float(A1), np.pi/2, float(T1))
b1 = certify('(a) r = pi/2', A1, T1, '0', '0', lc, '1e-8')
# (b) r near the optimum, through an exact Chernoff tilt (theta, eta)
A2, T2, TH, ET = '0.309068', '0.91053434', '-0.02289979', '0.00912383'
lc = '%.12f' % lam_opt(float(A2), r_float(float(TH), float(ET)), float(T2))
b2 = certify('(b) optimised r', A2, T2, TH, ET, lc, '1e-8')
L1, L2v = arb('0.2790787'), arb('0.27908613')
assert b1 > L1, b1
assert b2 > L2v, b2
out('CERTIFIED  s_c >= %s  (point (a), r = pi/2)   and   s_c >= %s  (point (b))' % (L1.str(8), L2v.str(9)))
out('With Lemma 29 (certcond_sharp.py):  0.27908613 <= s_c <= 0.279088.   time %.1f s' % (time.time() - t0))
