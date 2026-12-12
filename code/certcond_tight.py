"""Usage: python3 -I -B certcond_tight.py [TARGET NS DELTA NA NR AL1 AL2 U1 U2]; defaults 0.2797 44 0.00002 29 15 0.287 0.345 0.7205 0.8785.
certcond_tight.py: certified s_cond <= TARGET = 0.2797 (argument: 0.2797 default).
Rigour as in certcond_v2.py (110-bit arb, arb comparisons only, proved derivative and tail bounds).
Structure (the lambda = c(sigma) version of Lemma 29 and Appendix A of the paper):
 (A) alpha outside U = [0.287, 0.345]: 2 g(alpha,t) <= TARGET on [1e-4,0.287]x[-4,12] and [0.345,0.999]x[-4,12]
     (outside these boxes: the analytic bounds of Appendix A, all far below TARGET).
 (B) alpha in U, r outside W = [1.50,1.65]: 2(g - alpha*0.0039) <= TARGET on U x [-4,12]  (I_c >= 0.0039, Lemma 27).
 (J) J(u) <= TARGET for u in [-6, U1] and [U2, 10], U1 = 0.7205, U2 = 0.8785 (J increasing below 0.7979, decreasing after).
 (S) sigma-strips covering [sigma(0.287,1.65), sigma(0.345,1.50)]: certified M_i >= sup 2 Psi(s, tau, c(s)) over
     s in strip i, tau in [U1 sqrt(1+s_i^2), U2 sqrt(1+s_{i+1}^2)].
 (R) r-cells of W with certified one-sided Chernoff rates I_j (P(r >= a) for a >= pi/2, P(r <= b) for b <= pi/2, 0 for the
     cell holding pi/2), and alpha-cells of U: for every cell pair, max_{strips meeting the cell's sigma-range} M_i
     - 2 alpha_lo I_j <= TARGET.  Cells are bisected until this holds."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from certlib import *
TARGET = arb(sys.argv[1]) if len(sys.argv) > 1 else arb('0.2797')
AL1, AL2, U1, U2 = [arb(v) for v in (sys.argv[6:10] if len(sys.argv) > 9 else ['0.287', '0.345', '0.7205', '0.8785'])]
RA, RB = arb('1.50'), arb('1.65')
t_start = time.time()
def H(a): return -a*a.log() - (1-a)*(1-a).log()
def sq(T, a, b): return arb(0).union(T*T) if (a < 0 < b) else T*T
def gbox(alo, ahi, tlo, thi, pen):
    A_ = ball(alo, ahi); T = ball(tlo, thi)
    return 2*(H(A_) - A_*LOG2 - A_*sq(T, tlo, thi)/2 + (1-A_)*logPhi(T) - A_*pen)
def bnb(f, box0, thr, maxb=600000, ratio=8):
    work = [(0.0, box0)]; nb = 0
    while work:
        _, b = heapq.heappop(work)
        if certainly_le(f(*b), thr): continue
        nb += 1
        if nb > maxb: return False, nb
        alo, ahi, tlo, thi = b
        if (ahi - alo)*ratio > (thi - tlo): m = (alo + ahi)/2; kids = [(alo, m, tlo, thi), (m, ahi, tlo, thi)]
        else: m = (tlo + thi)/2; kids = [(alo, ahi, tlo, m), (alo, ahi, m, thi)]
        for k in kids:
            u = f(*k); heapq.heappush(work, (-float(u.upper()) if u.is_finite() else -1e9, k))
    return True, nb
A = lambda s: arb(s)
okC1 = bnb(lambda a, b, c, d: gbox(a, b, c, d, arb(0)), (A('1e-4'), AL1, A(-4), A(12)), TARGET)
okC2 = bnb(lambda a, b, c, d: gbox(a, b, c, d, arb(0)), (AL2, A('0.999'), A(-4), A(12)), TARGET)
print('(A) alpha outside U:', okC1, okC2, flush=True); assert okC1[0] and okC2[0]
# --- Lemma 27 rate for r outside W (same 43 pieces as certcond_v2)
th, eta = arb('-0.3976191'), arb('0.1547730')
def high_rate(ra, th, eta):          # P(r >= ra) <= exp(-k * rate); Lemma 27 needs 0 < eta < 1/2
    assert certainly_le(arb(0), eta) and eta > 0 and certainly_le(eta, arb('0.5')) and eta < arb('0.5'), 'tilt eta out of (0,1/2)'
    return -th*th/(4*eta*ra) - Lam(th, eta)
def Lf(t, e): s = 1 - 2*e; return -0.5*np.log(s) + np.log(2) + log_ndtr(t/np.sqrt(s)) + t*t/(2*s)
def cell_tilt(a, b, ra):
    f = lambda p: -(min(p[0]*a + p[1]*ra*a*a, p[0]*b + p[1]*ra*b*b) - Lf(p[0], p[1])) if p[1] <= 0 else 1e3
    best = None
    for st in [[1, -1], [3, -2], [-1, -0.5], [0.5, -0.2], [0.4, -1e-3], [-0.6, -1e-3]]:
        r = minimize(f, st, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 5000})
        if best is None or r.fun < best.fun: best = r
    return best.x
edges = [arb(60 + i)/100 for i in range(41)]
tu = arb('0.481'); tl = arb('-0.66'); m1tails = [tu - Lam(tu, arb(0)), tl*arb('0.6') - Lam(tl, arb(0))]
def low_rate(rb):   # P(r <= rb) <= 42 exp(-k * rate)
    rs = list(m1tails)
    for i in range(40):
        a, b = edges[i], edges[i+1]
        tt, ee = [arb(repr(float(v))) for v in cell_tilt(float(a.mid()), float(b.mid()), float(rb.mid()))]
        ee = -abs(ee); v1 = tt*a + ee*rb*a*a; v2 = tt*b + ee*rb*b*b
        rs.append((lo(v1) if v1.lower() < v2.lower() else lo(v2)) - Lam(tt, ee))
    m = min((lo(r) for r in rs), key=lambda x: float(x.mid())); assert all(certainly_le(m, r) for r in rs); return m
def high_tilt(ra):
    f = lambda p: -(-p[0]**2/(4*p[1]*ra) - Lf(p[0], p[1])) if 0 < p[1] < 0.5 else 1e3
    return minimize(f, [-0.4, 0.15], method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 5000}).x
Ic = min(lo(high_rate(RB, th, eta)), low_rate(RA), key=lambda x: float(x.mid()))
Icert = arb('0.0039'); assert certainly_le(Icert, Ic)
okB = bnb(lambda a, b, c, d: gbox(a, b, c, d, Icert), (AL1, AL2, A(-4), A(12)), TARGET)
print('(B) I_c >=', Ic.str(10), '; r outside W:', okB, flush=True); assert okB[0]
def fJ(a, b, c, d):
    Uu = ball(c, d); return 2*(PhiI(Uu) + (-sq(Uu, c, d)/2).exp()/2).log()
okJ1 = bnb(fJ, (A(0), A(1), A(-6), U1), TARGET, ratio=0); okJ2 = bnb(fJ, (A(0), A(1), U2, A(10)), TARGET, ratio=0)
print('(J) J<=target outside [U1,U2]:', okJ1, okJ2, flush=True); assert okJ1[0] and okJ2[0]
# --- (S) sigma strips
sig = lambda a, r: (a/(r - a)).sqrt()
S_LO = lo(sig(AL1, RB)); S_HI = hi(sig(AL2, RA))
T_LO = lo(U1*(1 + S_LO*S_LO).sqrt()); T_HI = hi(U2*(1 + S_HI*S_HI).sqrt())
print('strip domain s in', S_LO.str(8), S_HI.str(8), ' tau in', T_LO.str(8), T_HI.str(8), flush=True)
Tm = hi(T_HI); Sm = hi(S_HI)
elam_lo = lo((C0 + (1 + S_LO*S_LO).log()/2).exp()); elam_hi = hi((C0 + (1 + S_HI*S_HI).log()/2).exp()); emin = 1/elam_lo
Lr = arb(L); phiL = (-Lr*Lr/2).exp()/(2*PI).sqrt(); PhL = Phi(-Lr); E1 = 2*phiL; E2 = 2*(Lr*phiL + PhL)
tailV = 2*PhL*(1 + elam_hi/(2*PI).sqrt()).log(); tail_t = (emin + Tm)*2*PhL + Sm*E1; tail_s = (emin + Tm)*E1 + Sm*E2 + Sm*2*PhL
from math import comb
def Eabs(m): return arb(2)**(arb(m)/2)*arb((m + 1)/2).gamma()/PI.sqrt()
def Epoly(j, coef):
    tot = arb(0)
    for p, c in enumerate(coef):
        for q in range(p + 1): tot += c*comb(p, q)*Tm**(p - q)*Sm**q*Eabs(j + q)
    return tot
Pz = [1 + emin*emin, 3*emin, arb(2)]; Fzl = [emin, arb(2)]
Mtt = Epoly(0, Pz); Mst = Epoly(1, Pz) + Sm*Epoly(0, Fzl); Mss = Epoly(2, Pz) + 2*Sm*Epoly(1, Fzl) + Sm*Sm/4 + 1
def boxUB(s0, s1, t0, t1):   # upper bound of 2 Psi(s, tau, c(s)) on the box
    sc = (s0 + s1)/2; tc = (t0 + t1)/2; hs = (s1 - s0)/2; ht = (t1 - t0)/2
    lam, V, Gz, Grz, Gl = integrals(sc, tc); cps = sc/(1 + sc*sc)
    gs = abs(-Grz + cps*Gl) + tail_s; gt = abs(Gz) + tail_t
    return 2*(V + tailV + gs*hs + gt*ht + (Mss*hs*hs + 2*Mst*hs*ht + Mtt*ht*ht)/2)
# float guide for strip thresholds
from scipy.stats import norm
from scipy.optimize import minimize_scalar
xs, ws = np.polynomial.hermite_e.hermegauss(160); ws = ws/ws.sum(); C0f = float(C0.mid())
def hfloat(s, ta, tb):
    f = lambda t: -2*(ws @ np.logaddexp(log_ndtr(t - s*xs), C0f + 0.5*np.log(1 + s*s) + norm.logpdf(t - s*xs)))
    return -minimize_scalar(f, bounds=(ta, tb), method='bounded', options=dict(xatol=1e-10)).fun
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 44
DELTA = arb(sys.argv[3]) if len(sys.argv) > 3 else arb('0.00002')
sedges = [S_LO + (S_HI - S_LO)*arb(i)/NS for i in range(NS + 1)]
sedges = [lo(e) for e in sedges[:-1]] + [S_HI]
strips = []; nbox = 0; t0 = time.time()
for i in range(NS):
    s0, s1 = sedges[i], sedges[i+1]
    ta = lo(U1*(1 + s0*s0).sqrt()); tb = hi(U2*(1 + s1*s1).sqrt())
    guide = max(hfloat(float(s0.mid()), float(ta.mid()), float(tb.mid())), hfloat(float(s1.mid()), float(ta.mid()), float(tb.mid())))
    thr = arb(repr(float(guide))) + DELTA
    stack = [(s0, s1, ta, tb)]
    while stack:
        b = stack.pop(); u = boxUB(*b); nbox += 1
        if certainly_le(u, thr): continue
        bs0, bs1, bta, btb = b
        assert not ((bs1 - bs0) < arb('1e-7') and (btb - bta) < arb('1e-7')), ('strip fails', i, u)
        if (bs1 - bs0)*2 > (btb - bta): m = (bs0 + bs1)/2; stack += [(bs0, m, bta, btb), (m, bs1, bta, btb)]
        else: m = (bta + btb)/2; stack += [(bs0, bs1, bta, m), (bs0, bs1, m, btb)]
    strips.append((s0, s1, thr))
print('(S) %d strips certified, %d boxes, %.0f s; M from %s to %s' % (NS, nbox, time.time() - t0, strips[0][2].str(8), strips[-1][2].str(8)), flush=True)
# --- (R) assembly over alpha-cells x r-cells
PI2 = PI/2
rate_cache = {}
def cell_rate(r0, r1):
    key = (float(r0.mid()), float(r1.mid()))
    if key in rate_cache: return rate_cache[key]
    if certainly_le(PI2, r0):
        t_, e_ = [arb(repr(float(v))) for v in high_tilt(float(r0.mid()))]
        v = lo(high_rate(r0, t_, e_)); v = v if v > 0 else arb(0)
    elif certainly_le(r1, PI2):
        v = low_rate(r1); v = v if v > 0 else arb(0)
    else: v = arb(0)
    rate_cache[key] = v; return v
def Mrange(sa, sb):
    ms = [thr for (s0, s1, thr) in strips if not (s1 < sa or sb < s0)]
    assert ms and certainly_le(sedges[0], sa) and certainly_le(sb, sedges[-1])
    out = ms[0]
    for m in ms[1:]: out = out if certainly_le(m, out) else (m if certainly_le(out, m) else out.union(m))
    return out
NA = int(sys.argv[4]) if len(sys.argv) > 4 else 29; NR = int(sys.argv[5]) if len(sys.argv) > 5 else 15
aed = [AL1 + (AL2 - AL1)*arb(i)/NA for i in range(NA + 1)]; red = [RA + (RB - RA)*arb(i)/NR for i in range(NR + 1)]
work = [(aed[i], aed[i+1], red[j], red[j+1]) for i in range(NA) for j in range(NR)]
ncell = 0; worst = None
while work:
    a0, a1, r0, r1 = work.pop(); ncell += 1
    sa = lo(sig(a0, r1)); sb = hi(sig(a1, r0))
    val = Mrange(sa, sb) - 2*a0*cell_rate(r0, r1)
    if certainly_le(val, TARGET):
        worst = val if worst is None or val.upper() > worst.upper() else worst; continue
    assert ncell < 20000, ('assembly fails at', a0, a1, r0, r1, val)
    if (a1 - a0)*10 > (r1 - r0): m = (a0 + a1)/2; work += [(a0, m, r0, r1), (m, a1, r0, r1)]
    else: m = (r0 + r1)/2; work += [(a0, a1, r0, m), (a0, a1, m, r1)]
print('(R) %d cells; worst cell bound %s <= %s' % (ncell, worst.str(8), TARGET.str(6)), flush=True)
print('CERTIFIED s_cond <=', TARGET.str(6), ' total time', round(time.time() - t_start, 1), 's')
