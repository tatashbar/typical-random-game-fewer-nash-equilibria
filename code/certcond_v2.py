"""certcond_v2.py: fully rigorous version of certcond.py.
Same structure and target as the original (s_cond <= 0.2805). Changes, all for rigour:
  * 110-bit ball arithmetic throughout; every comparison is an arb comparison (certain-or-False); no float(ub).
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
TARGET = arb(sys.argv[1]) if len(sys.argv) > 1 else arb('0.2805')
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
t_start = time.time()
# ---------------- (I) Chernoff rate of r = m2/m1^2 outside [1.50, 1.65]
def Lf(t, e): s = 1 - 2*e; return -0.5*np.log(s) + np.log(2) + log_ndtr(t/np.sqrt(s)) + t*t/(2*s)
def cell_tilt(a, b, ra=1.5):
    f = lambda p: -(min(p[0]*a + p[1]*ra*a*a, p[0]*b + p[1]*ra*b*b) - Lf(p[0], p[1])) if p[1] <= 0 else 1e3
    best = None
    for st in [[1, -1], [3, -2], [-1, -0.5], [0.5, -0.2], [0.4, -1e-3], [-0.6, -1e-3]]:
        r = minimize(f, st, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 5000})
        if best is None or r.fun < best.fun: best = r
    return best.x
th, eta = arb('-0.3976191'), arb('0.1547730')
I_hi = -th*th/(4*eta*RB) - Lam(th, eta)          # P(r >= RB) <= exp(-k I_hi)  (eta > 0, completing the square)
rates = [I_hi]
edges = [arb(60 + i)/100 for i in range(41)]       # exact cells for m1 in [0.60, 1.00]
for i in range(40):
    a, b = edges[i], edges[i+1]
    tt, ee = [arb(repr(float(v))) for v in cell_tilt(float(a.mid()), float(b.mid()))]
    ee = -abs(ee); assert ee <= 0                   # concave in m1: the minimum over the cell is at an endpoint
    v1 = tt*a + ee*RA*a*a; v2 = tt*b + ee*RA*b*b
    m = lo(v1) if v1.lower() < v2.lower() else lo(v2)
    rates.append(m - Lam(tt, ee))
tu = arb('0.481'); tl = arb('-0.66')
rates += [tu - Lam(tu, arb(0)), tl*arb('0.6') - Lam(tl, arb(0))]
Ic = min((lo(r) for r in rates), key=lambda x: float(x.mid()))
assert all(certainly_le(Ic, r) for r in rates)
Icert = arb('0.0039'); assert certainly_le(Icert, Ic)
print('(I) 43 pieces, min rate >=', Ic.str(12), '>= 0.0039:', True, flush=True)
# ---------------- (II) annealed 2-D branch and bound on g(al,t) = H - al log2 - al t^2/2 + (1-al) log Phi(t)
def H(a): return -a*a.log() - (1-a)*(1-a).log()
def gbox(alo, ahi, tlo, thi, pen):
    A = ball(alo, ahi); T = ball(tlo, thi)
    T2 = arb(0).union(T*T) if (tlo < 0 < thi) else T*T   # square of an interval that contains 0
    return 2*(H(A) - A*LOG2 - A*T2/2 + (1-A)*logPhi(T) - A*pen)
def bnb(f, box0, thr, maxb=400000, ratio=8):
    work = [(0.0, box0)]; nb = 0
    while work:
        _, b = heapq.heappop(work)
        u = f(*b)
        if certainly_le(u, thr): continue
        nb += 1
        if nb > maxb: return False, nb
        alo, ahi, tlo, thi = b
        if (ahi - alo)*ratio > (thi - tlo): m = (alo + ahi)/2; kids = [(alo, m, tlo, thi), (m, ahi, tlo, thi)]
        else: m = (tlo + thi)/2; kids = [(alo, ahi, tlo, m), (alo, ahi, m, thi)]
        for k in kids: heapq.heappush(work, (-float(f(*k).upper()) if f(*k).is_finite() else -1e9, k))
    return True, nb
A = lambda s: arb(s)
fC = lambda a, b, c, d: gbox(a, b, c, d, arb(0))
fB = lambda a, b, c, d: gbox(a, b, c, d, Icert)
okC1 = bnb(fC, (A('1e-4'), AL1, A(-4), A(12)), TARGET); okC2 = bnb(fC, (AL2, A('0.999'), A(-4), A(12)), TARGET)
okB = bnb(fB, (AL1, AL2, A(-4), A(12)), TARGET)
print('(II) (C) al<0.293:', okC1, ' (C) al>0.339:', okC2, ' (B):', okB, flush=True)
assert okC1[0] and okC2[0] and okB[0]
# ---------------- (III) J(u) = 2 log(Phi(u) + e^{-u^2/2}/2) <= TARGET outside [U1, U2]
U1, U2 = arb('0.738'), arb('0.860')
def fJ(a, b, c, d):
    Uu = ball(c, d); U2_ = arb(0).union(Uu*Uu) if (c < 0 < d) else Uu*Uu
    return 2*(PhiI(Uu) + (-U2_/2).exp()/2).log()
okJ1 = bnb(fJ, (A(0), A(1), A(-6), U1), TARGET, ratio=0); okJ2 = bnb(fJ, (A(0), A(1), U2, A(10)), TARGET, ratio=0)
print('(III) J<=target on [-6,U1], [U2,10]:', okJ1, okJ2, flush=True)
assert okJ1[0] and okJ2[0]
# ---------------- (IV) window part: f(s,tau) = E log(Phi(z) + e^{lam(s)} phi(z)), z = tau - s rho, lam(s) = C0 + log(1+s^2)/2
S_LO = lo((AL1/(RB - AL1)).sqrt()); S_HI = hi((AL2/(RA - AL2)).sqrt())
T_LO = lo(U1*(1 + S_LO*S_LO).sqrt()); T_HI = hi(U2*(1 + S_HI*S_HI).sqrt())
print('window domain s in', S_LO.str(10), S_HI.str(10), ' tau in', T_LO.str(10), T_HI.str(10), flush=True)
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
Lr = arb(L); phiL = (-Lr*Lr/2).exp()/(2*PI).sqrt(); PhL = Phi(-Lr)
Tm = hi(T_HI); Sm = hi(S_HI)
# e^lam on the domain and its reciprocal
elam_lo = lo((C0 + (1 + S_LO*S_LO).log()/2).exp()); elam_hi = hi((C0 + (1 + S_HI*S_HI).log()/2).exp())
emin = 1/elam_lo                                       # upper bound of e^{-lam}
# tails beyond |rho| > L.  F <= log(1 + e^lam/sqrt(2 pi)); |F_z| <= e^{-lam} + |z| <= emin + Tm + Sm|rho|; F_lam in (0,1)
E1 = 2*phiL; E2 = 2*(Lr*phiL + PhL)                    # E[|rho|; |rho|>L], E[rho^2; |rho|>L]
tailV = 2*PhL*(1 + elam_hi/(2*PI).sqrt()).log()
tail_t = (emin + Tm)*2*PhL + Sm*E1                     # tail of E|F_z|
tail_s = (emin + Tm)*E1 + Sm*E2 + hi(S_HI)*2*PhL       # tail of E|rho F_z| + lam' E F_lam, lam' <= s
# Hessian bounds (F1, proved): |F_zz| <= 2z^2 + 3 emin |z| + 1 + emin^2,  |F_zl| <= 2|z| + emin,  F_ll <= 1/4,  |lam''| <= 1
def Eabs(m): return arb(2)**(arb(m)/2)*arb((m + 1)/2).gamma()/PI.sqrt()
from math import comb
def Epoly(j, coef):   # E |rho|^j sum_p coef[p] (Tm + Sm|rho|)^p
    tot = arb(0)
    for p, c in enumerate(coef):
        for q in range(p + 1): tot += c*comb(p, q)*Tm**(p - q)*Sm**q*Eabs(j + q)
    return tot
P = [1 + emin*emin, 3*emin, arb(2)]; Fzl = [emin, arb(2)]
cp = Sm; cpp = arb(1)
Mtt = Epoly(0, P); Mst = Epoly(1, P) + cp*Epoly(0, Fzl); Mss = Epoly(2, P) + 2*cp*Epoly(1, Fzl) + cp*cp/4 + cpp
print('Hessian bounds', Mtt.str(6), Mst.str(6), Mss.str(6), flush=True)
thrA = TARGET/2
def boxUB(s0, s1, t0, t1):
    sc = (s0 + s1)/2; tc = (t0 + t1)/2; hs = (s1 - s0)/2; ht = (t1 - t0)/2
    lam, V, Gz, Grz, Gl = integrals(sc, tc)
    cps = sc/(1 + sc*sc)
    gs = abs(-Grz + cps*Gl) + tail_s; gt = abs(Gz) + tail_t
    return V + tailV + gs*hs + gt*ht + (Mss*hs*hs + 2*Mst*hs*ht + Mtt*ht*ht)/2
t0 = time.time(); stack = [(S_LO, S_HI, T_LO, T_HI)]; nb = 0; leaves = 0; maxub = None; okA = True
while stack:
    b = stack.pop(); u = boxUB(*b); nb += 1
    if certainly_le(u, thrA):
        leaves += 1; maxub = u if maxub is None or u.upper() > maxub.upper() else maxub; continue
    s0, s1, ta, tb = b
    if (s1 - s0) < arb('1e-7') and (tb - ta) < arb('1e-7'): okA = False; print('FAIL box', b, u); break
    if (s1 - s0)*2 > (tb - ta): m = (s0 + s1)/2; stack += [(s0, m, ta, tb), (m, s1, ta, tb)]
    else: m = (ta + tb)/2; stack += [(s0, s1, ta, m), (s0, s1, m, tb)]
print('(IV) window part certified:', okA, 'boxes', nb, 'leaves', leaves, 'time', round(time.time() - t0, 1),
      'max leaf bound', maxub.str(10), 'vs', thrA.str(10), flush=True)
assert okA
print('CERTIFIED s_cond <=', TARGET.str(6), ' total time', round(time.time() - t_start, 1), 's')
