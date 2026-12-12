"""certlib.py: rigorous functions (quadrature with proved tail bounds, derivative constants), shared by
certcond_v2.py, certcond_tight.py and certcond_sharp.py; it is the rigorous version of certcond.py.
The module default TARGET = 0.2805 is the target of certcond_v2.py; certcond_tight.py (0.2797) and certcond_sharp.py
(0.279088, Lemma 29 of the paper) set their own targets and, where stated, their own precision. Rigour:
  * ball arithmetic (110 bits unless a caller raises it); every comparison is an arb comparison (certain-or-False); no float(ub).
  * box endpoints, centres, half-widths, T_LO, T_HI, lam'(s) and lam''-bounds are exact arbs;
  * gradient tails beyond |rho| > L use the tail inequality of Appendix A of the paper (proved), in arb;
  * second-derivative constants (Appendix A of the paper, proved) and E|rho|^m = 2^{m/2} Gamma((m+1)/2)/sqrt(pi) in arb;
  * the Chernoff tilts are any exact decimals (each tilt gives a valid bound); found by a float optimiser.
Output: one line per part, then CERTIFIED or an assertion error."""
from flint import arb, acb, ctx
import heapq, time, math, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
ctx.prec = 110
TARGET = arb('0.2805')
RA = arb('1.50'); RB = arb('1.65'); AL1 = arb('0.293'); AL2 = arb('0.339')
PI = arb.pi(); LOG2 = arb(2).log(); SQ2 = arb(2).sqrt(); C0 = (2*PI).log()/2 - LOG2
def Phi(x): return (-x/SQ2).erfc()/2
def lo(x): return arb(x.lower())
def hi(x): return arb(x.upper())
def ball(a, b): return arb((a + b)/2, (b - a)/2) if False else (a + b)/2 + arb(0, 1)*((b - a)/2)
def logPhi(x):  # Phi increasing: enclose by the endpoint values
    return Phi(lo(x)).log().union(Phi(hi(x)).log())
def PhiI(x): return Phi(lo(x)).union(Phi(hi(x)))
def Lam(th, eta): s = 1 - 2*eta; return -s.log()/2 + LOG2 + logPhi(th/s.sqrt()) + th*th/(2*s)
def certainly_le(u, t): return bool(u <= t)   # arb: True only if every point of u is <= t (False if u is not finite)

L = 10; SQ2c = acb(2).sqrt(); SQ2PIc = (2*acb.pi()).sqrt()
def integrals(s, tau):
    lam = C0 + (1 + s*s).log()/2; el = acb(lam.exp()); sa = acb(s); ta = acb(tau)
    def base(x):
        z = ta - sa*x
        P_ = (-z/SQ2c).erfc()/2; ph = (-z*z/2).exp()/SQ2PIc; w = (-x*x/2).exp()/SQ2PIc
        return z, ph, w, P_ + el*ph
    def fv(x, an):
        z, ph, w, D = base(x)
        if an and not (D.real > 0): return acb('nan')
        return w*D.log()
    def fz(x, an): z, ph, w, D = base(x); return w*ph*(1 - el*z)/D
    def frz(x, an): z, ph, w, D = base(x); return x*w*ph*(1 - el*z)/D
    def fl(x, an): z, ph, w, D = base(x); return w*el*ph/D
    tol = arb(2)**-60
    V = acb.integral(fv, -L, L, rel_tol=tol).real; Gz = acb.integral(fz, -L, L, rel_tol=tol).real
    Grz = acb.integral(frz, -L, L, rel_tol=tol).real; Gl = acb.integral(fl, -L, L, rel_tol=tol).real
    return lam, V, Gz, Grz, Gl
