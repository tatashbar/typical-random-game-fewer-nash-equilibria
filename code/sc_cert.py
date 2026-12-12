"""sc_cert.py: certified LOWER bound on s_c (conditional annealed rate), ball arithmetic (Arb via python-flint).

s_c = sup_alpha 2 s_1(alpha), s_1(alpha) = sup_{r>=1, tau} [B(alpha,r,tau) - alpha I(r)]  (Section 4 of the paper).
Take r = pi/2, where I(pi/2) = 0 exactly (paper), so s_c >= 2 B(alpha0, pi/2, tau0) for ANY fixed alpha0, tau0.
B = -a log2 + (a/2) log(2pi) + (a/2) log(1+sigma^2) + Psi,  Psi = inf_lambda h(lambda),
h(lambda) = E_t[ log(Phi(z) + e^lambda phi(z)) ] - lambda a,  z = tau - sigma t, t ~ N(0,1), sigma^2 = a/(r-a).
Lower bound on inf h (h is convex in lambda):
  h'(l) = E[p] - a, h''(l) = E[p(1-p)], p = u/(1+u), u = e^l phi(z)/Phi(z).
  For |e| <= delta, g(u) = u/(1+u)^2 satisfies g(e^{e} u) >= e^{-|e|} g(u), so h'' >= m := e^{-delta} h''(l0) on the window.
  If |h'(l0)| <= m delta/2, then h(l0 +- delta) >= h(l0), so by convexity the minimum lies in the window, and there
  h >= h(l0) + h'(l0) e + m e^2/2 >= h(l0) - h'(l0)^2/(2m).
Integrals: acb.integral on [-L, L] (rigorous; nan returned where log's argument leaves the right half plane), plus
proved tail enclosures for |t| > L:
  log(Phi + e^l phi) in [ l - log sqrt(2pi) - z^2/2 , log(1 + e^l/sqrt(2pi)) ];  p, p(1-p) in [0,1].
Floats only choose alpha0, tau0, l0, delta; each enters as an exact decimal.
"""
from flint import arb, acb, ctx
from fractions import Fraction as Fr
import sys
ctx.prec = 128
A = lambda s: arb(Fr(s).numerator)/Fr(s).denominator
a = A(sys.argv[1] if len(sys.argv) > 1 else '0.3090331')
tau = A(sys.argv[2] if len(sys.argv) > 2 else '0.9109172')
l0 = A(sys.argv[3] if len(sys.argv) > 3 else '0.3261482')
delta = A('0.01')
PI = arb.pi(); R = PI/2; s = (a/(R - a)).sqrt()
SQ2c = acb(2).sqrt(); SQ2PIc = (2*acb.pi()).sqrt()
L = 12; Lr = arb(L); TOL = arb(2)**-80
def integrals(lam):
    el = acb(lam.exp()); sa = acb(s); ta = acb(tau)
    def base(x):
        z = ta - sa*x
        P_ = (-z/SQ2c).erfc()/2; ph = (-z*z/2).exp()/SQ2PIc; w = (-x*x/2).exp()/SQ2PIc
        return w, P_, el*ph
    def fv(x, an):
        w, P_, q = base(x); D = P_ + q
        if an and not (D.real > 0): return acb('nan')
        return w*D.log()
    def fp(x, an):
        w, P_, q = base(x); return w*q/(P_ + q)
    def fpp(x, an):
        w, P_, q = base(x); D = P_ + q; return w*q*P_/(D*D)
    return [acb.integral(f, -L, L, rel_tol=TOL).real for f in (fv, fp, fpp)]
# tails for |t| > L
phiL = (-Lr*Lr/2).exp()/(2*PI).sqrt(); mass = (Lr/arb(2).sqrt()).erfc()   # P(|t| > L)
m2 = 2*(Lr*phiL) + mass                                                    # E[t^2; |t| > L]
def tail_v(lam):
    up = (1 + lam.exp()/(2*PI).sqrt()).log()*mass
    # E[(tau - s t)^2; |t|>L] = tau^2 mass + s^2 m2 (odd term vanishes by symmetry)
    low = (lam - (2*PI).log()/2)*mass - (tau*tau*mass + s*s*m2)/2
    return low.union(up)
unit_tail = arb(0).union(mass)
def h_parts(lam):
    V, P1, P2 = integrals(lam)
    return V + tail_v(lam) - lam*a, P1 + unit_tail - a, P2 + unit_tail
h0, h1, h2 = h_parts(l0)
m = (-delta).exp()*(h2 - unit_tail)          # drop the (nonnegative) tail of E[p(1-p)] for a lower bound
m = arb(m.lower())
assert abs(h1).upper() <= (m*delta/2).lower(), "window condition fails"
Psi_lo = h0 - h1*h1/(2*m)
B_lo = -a*arb(2).log() + a/2*(2*PI).log() + a/2*(1 + s*s).log() + Psi_lo
val = 2*B_lo
print("alpha0 =", a.str(10), " tau0 =", tau.str(10), " lambda0 =", l0.str(10), " sigma =", s.str(12))
print("h(l0) =", h0.str(15), " h'(l0) =", h1.str(6), " h''(l0) =", h2.str(10))
print("2 B(alpha0, pi/2, tau0) in", val.str(15), "  lower end", arb(val.lower()).str(12))
target = A(sys.argv[4] if len(sys.argv) > 4 else '0.27907877')
assert val.lower() > target.upper(), "target not certified"
print("CERTIFIED s_c >=", sys.argv[4] if len(sys.argv) > 4 else '0.27907877')
