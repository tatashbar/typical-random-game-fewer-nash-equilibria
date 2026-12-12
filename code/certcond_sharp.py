"""certcond_sharp.py: certified s_cond <= TARGET with a Lagrange multiplier chosen per cell (sharpening of
certcond_tight.py, which takes lambda = c(sigma) everywhere).

Usage: python3 -I -B certcond_sharp.py [TARGET] [key=value ...]
  defaults: TARGET=0.279088 AL1=0.282 AL2=0.350 RA=1.48 RB=1.67 U1=0.709 U2=0.891 P=12 DELTA=0.0000003 MUDEN=1024
            NA0=34 NR0=19 NPROC=4 PREC=64 EPSF=0.0000001 IPEN=0.006 LOG=certcond_sharp.log
  (TARGET=0.27909 DELTA=0.000001 MUDEN=512 EPSF=0.0000002 also certifies, in about 340 s.)
  The log is written next to this script. With NPROC worker processes the run uses the 'fork' start method, which
  exists on Linux and macOS. Where 'fork' is not available (Windows), or with the option SERIAL=1 (as an argument or
  as an environment variable), the same tasks are evaluated one after the other in a single process: the same cells,
  strips, multipliers and ball arithmetic, so the certified result is the same; only the run time changes.

Rigour as in certcond_tight.py: ball arithmetic (Arb via python-flint, PREC bits), every decision that discards a box or
accepts a bound is an arb comparison that is certainly true (certainly_le); a non-finite enclosure is never accepted
(the box is split, or the run fails); floats only choose tilts, multipliers, slopes, thresholds and splits, and every
float that enters a bound is converted exactly (arb(float) and dyadic numbers are exact) or enters as a ball that
encloses an exact rational (window endpoints, cell endpoints).

Mathematical structure (Lemma 29 and the proof of Theorem 2 of the paper; only constants and cells change):
 (A) alpha outside U=[AL1,AL2]: 2 g(alpha,u) <= TARGET on [1e-4,AL1]x[-4,12] and [AL2,0.999]x[-4,12] (part (i));
     outside these boxes the analytic bounds of Appendix A.
 (B) r outside W=[RA,RB]: certified Chernoff rates I(r>=RB), I(r<=RA) (the 40 m1-cells) are >= IPEN, and
     2(g - IPEN*alpha) <= TARGET on U x [-4,12] (part (ii)).
 (J) J(u) <= TARGET for u in [-6,U1] and [U2,10] (part (iii)).
 (S) sigma-strips S_i = [s_i, s_{i+1}], s_i = i/2^P, multipliers mu = m/MUDEN and slopes kap <= 0 (dyadic): certified
        2 Psi(sigma, tau, c(sigma)+mu) - kap (sigma - s_i) <= thr_i(mu)
     for sigma in S_i and tau in [U1 sqrt(1+s_i^2), U2 sqrt(1+s_{i+1}^2)], by a second-order Taylor bound on boxes
     (derivative and tail bounds of Appendix A with lambda = c(sigma)+mu, so e^{-lambda} <= e^{-c(s_i)-mu} on S_i).
 (R) U x W is covered by rectangles [a0,a1]x[r0,r1] (a kd-tree: NA0 x NR0 grid, then bisections). Each rectangle has
     a certified rate I_j for its r-interval (P(r>=g0), g0=floor(2^14 r0)/2^14 >= pi/2; or P(r<=g1) <= 42 e^{-k I},
     g1=ceil(2^14 r1)/2^14 <= pi/2, by the 40 m1-cells; or 0) and its own mu. Weak duality: for every lambda,
        B(alpha,r,tau) = alpha c(sigma) + inf_l [Psi(sigma,tau,l) - l alpha] <= Psi(sigma,tau,c(sigma)+mu) - alpha mu.
     For a strip S_i meeting sigma(rectangle), only alpha in [alo, ahi] = [max(a0, r0 w_i), min(a1, r1 w_{i+1})],
     w = s^2/(1+s^2), occur, and there (sigma >= max(s_i, sigma(alpha, r1)), kap <= 0)
        2[B - alpha I_j] <= b(alpha) = thr_i + kap (max(s_i, sigma(alpha,r1)) - s_i) - 2 alpha (mu + I_j);
     b is affine for alpha <= r1 w_i and convex for alpha >= r1 w_i (sigma(., r1) is concave when 4 alpha < r1, which
     holds on U x W), so sup b is attained at alo, clip(r1 w_i) or ahi; all three values must be <= TARGET.
"""
import sys, os, time, math, heapq
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certlib
from certlib import arb, acb, ctx, Phi, lo, hi, ball, logPhi, PhiI, certainly_le
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr
from scipy.stats import norm
from math import comb

# ---------------------------------------------------------------- parameters
ARGS = dict(TARGET='0.279088', AL1='0.282', AL2='0.350', RA='1.48', RB='1.67', U1='0.709', U2='0.891', P='12',
            DELTA='0.0000003', MUDEN='1024', NA0='34', NR0='19', NPROC='4', PREC='64', LOG='certcond_sharp.log',
            EPSF='0.0000001', IPEN='0.006')
for a in sys.argv[1:]:
    if '=' in a: k, v = a.split('=', 1); ARGS[k] = v
    else: ARGS['TARGET'] = a
ctx.prec = int(ARGS['PREC'])
PI = arb.pi(); LOG2 = arb(2).log(); SQ2 = arb(2).sqrt(); C0 = (2*PI).log()/2 - LOG2
SQ2c = acb(2).sqrt(); SQ2PIc = (2*acb.pi()).sqrt()
def Lam(th, eta): s = 1 - 2*eta; return -s.log()/2 + LOG2 + logPhi(th/s.sqrt()) + th*th/(2*s)
def A_(fr): return arb(fr.numerator)/fr.denominator if isinstance(fr, Fr) else arb(fr)   # ball enclosing the rational
TS = ARGS['TARGET']; TARGET = A_(Fr(TS))
FAL1, FAL2, FRA, FRB = [Fr(ARGS[k]) for k in ('AL1', 'AL2', 'RA', 'RB')]
AL1, AL2, RA, RB, U1, U2 = A_(FAL1), A_(FAL2), A_(FRA), A_(FRB), A_(Fr(ARGS['U1'])), A_(Fr(ARGS['U2']))
P = int(ARGS['P']); DELTA = float(ARGS['DELTA']); MUDEN = int(ARGS['MUDEN']); NPROC = int(ARGS['NPROC'])
EPSF = float(ARGS['EPSF'])
LOGF = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ARGS['LOG']), 'w')
def out(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
t_start = time.time()
out('certcond_sharp.py  args:', ' '.join('%s=%s' % kv for kv in ARGS.items()))

# ---------------------------------------------------------------- (A), (B), (J): branch and bound on g and J
def H(a): return -a*a.log() - (1-a)*(1-a).log()
def sq(T, a, b): return arb(0).union(T*T) if (a < 0 < b) else T*T
def gbox(alo, ahi, tlo, thi, pen):
    Aa = ball(alo, ahi); T = ball(tlo, thi)
    return 2*(H(Aa) - Aa*LOG2 - Aa*sq(T, tlo, thi)/2 + (1-Aa)*logPhi(T) - Aa*pen)
def fJ(a, b, c, d):
    Uu = ball(c, d); return 2*(PhiI(Uu) + (-sq(Uu, c, d)/2).exp()/2).log()
def bnb(f, box0, thr, maxb=3000000, ratio=8):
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

# ---------------------------------------------------------------- Chernoff rates for r (Lemma 27 of the paper)
PI2 = PI/2
def Lf(t, e): s = 1 - 2*e; return -0.5*np.log(s) + np.log(2) + log_ndtr(t/np.sqrt(s)) + t*t/(2*s)
def high_rate(ra, th, eta):     # P(r >= ra) <= exp(-k*rate), needs 0 < eta < 1/2
    assert eta > 0 and eta < arb('0.5'), 'tilt eta out of (0,1/2)'
    return -th*th/(4*eta*ra) - Lam(th, eta)
MBAR = math.sqrt(2/math.pi)
def high_tilt(ra):
    # float search for the tilt (theta, eta), eta = exp(p[1]) in (0, 1/2); starts on theta = -2 ra eta E|g|
    def f(p):
        e = math.exp(p[1]); th = p[0]
        if not (0 < e < 0.5): return 1e3
        return -(-th*th/(4*e*ra) - Lf(th, e))
    best = None
    for e0 in [0.15, 0.05, 0.01, 0.002, 3e-4]:
        st = [-2*ra*e0*MBAR, math.log(e0)]
        r = minimize(f, st, method='Nelder-Mead', options={'xatol': 1e-13, 'fatol': 1e-17, 'maxiter': 8000})
        if best is None or r.fun < best.fun: best = r
    return best.x[0], math.exp(best.x[1])
def cell_tilt(a, b, ra):
    f = lambda p: -(min(p[0]*a + p[1]*ra*a*a, p[0]*b + p[1]*ra*b*b) - Lf(p[0], p[1])) if p[1] <= 0 else 1e3
    best = None
    for st in [[1, -1], [3, -2], [-1, -0.5], [0.5, -0.2], [0.4, -1e-3], [-0.6, -1e-3]]:
        r = minimize(f, st, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 5000})
        if best is None or r.fun < best.fun: best = r
    return best.x
edges = [arb(60 + i)/100 for i in range(41)]
tu = arb('0.481'); tl = arb('-0.66'); m1tails = [tu - Lam(tu, arb(0)), tl*arb('0.6') - Lam(tl, arb(0))]
def low_rate(rb):   # P(r <= rb) <= 42 exp(-k*rate): 40 m1-cells [0.60+i/100, 0.61+i/100] and the two m1-tails
    rs = list(m1tails)
    for i in range(40):
        a, b = edges[i], edges[i+1]
        tt, ee = cell_tilt(float(a.mid()), float(b.mid()), float(rb.mid()))
        tt = arb(float(tt)); ee = arb(-abs(float(ee)))
        v1 = tt*a + ee*rb*a*a; v2 = tt*b + ee*rb*b*b
        rs.append((lo(v1) if v1.lower() < v2.lower() else lo(v2)) - Lam(tt, ee))
    m = min((lo(r) for r in rs), key=lambda x: float(x.mid())); assert all(certainly_le(m, r) for r in rs); return m
RATE = {}
def rate_hi(r0f):
    key = ('h', r0f)
    if key not in RATE:
        r0 = A_(r0f); th, e = high_tilt(float(r0f))
        v = lo(high_rate(r0, arb(th), arb(e)))
        RATE[key] = v if v > 0 else arb(0)
    return RATE[key]
def rate_lo(r1f):
    key = ('l', r1f)
    if key not in RATE:
        v = low_rate(A_(r1f)); RATE[key] = v if v > 0 else arb(0)
    return RATE[key]
RG = 2**14
def cell_rate(r0f, r1f):
    """certified lower bound I for the r-interval [r0, r1]: P(r in [r0,r1]) <= 42 e^{-k I}.
    Uses P(r >= r0) <= P(r >= g0), g0 = floor(RG r0)/RG >= pi/2, or P(r <= r1) <= P(r <= g1), g1 = ceil(RG r1)/RG <= pi/2."""
    g0 = Fr(math.floor(r0f*RG), RG); g1 = Fr(math.ceil(r1f*RG), RG)
    if certainly_le(PI2, A_(g0)): return rate_hi(g0)
    if certainly_le(A_(g1), PI2): return rate_lo(g1)
    return arb(0)

# ---------------------------------------------------------------- strips: rigorous box bound with lambda = c(sigma)+mu
L = 10; TOL = arb(2)**-34
def integrals_mu(s, tau, mu):
    lam = C0 + (1 + s*s).log()/2 + mu; el = acb(lam.exp()); sa = acb(s); ta = acb(tau)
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
    V = acb.integral(fv, -L, L, rel_tol=TOL).real; Gz = acb.integral(fz, -L, L, rel_tol=TOL).real
    Grz = acb.integral(frz, -L, L, rel_tol=TOL).real; Gl = acb.integral(fl, -L, L, rel_tol=TOL).real
    return V, Gz, Grz, Gl
def Eabs(m): return arb(2)**(arb(m)/2)*(arb(m + 1)/2).gamma()/PI.sqrt()   # E|Z|^m, exact formula
Lr = arb(L); phiL = (-Lr*Lr/2).exp()/(2*PI).sqrt(); PhL = Phi(-Lr); E1 = 2*phiL; E2 = 2*(Lr*phiL + PhL)
def strip_consts(s0, s1, ta, tb, mu):
    Tm = hi(tb); Sm = hi(s1)
    emin = hi((-(C0 + (1 + s0*s0).log()/2 + mu)).exp())          # e^{-lambda} on the strip
    elam_hi = hi((C0 + (1 + s1*s1).log()/2 + mu).exp())
    tailV = 2*PhL*(1 + elam_hi/(2*PI).sqrt()).log()
    tail_t = (emin + Tm)*2*PhL + Sm*E1; tail_s = (emin + Tm)*E1 + Sm*E2 + Sm*2*PhL
    def Epoly(j, coef):
        tot = arb(0)
        for p, c in enumerate(coef):
            for q in range(p + 1): tot += c*comb(p, q)*Tm**(p - q)*Sm**q*Eabs(j + q)
        return tot
    Pz = [1 + emin*emin, 3*emin, arb(2)]; Fzl = [emin, arb(2)]
    Mtt = Epoly(0, Pz); Mst = Epoly(1, Pz) + Sm*Epoly(0, Fzl); Mss = Epoly(2, Pz) + 2*Sm*Epoly(1, Fzl) + Sm*Sm/4 + 1
    return tailV, tail_t, tail_s, Mtt, Mst, Mss
def boxUB(b, mu, K, s0, kap):
    """upper bound of 2 Psi(s, tau, c(s)+mu) - kap (s - s0) on the box b (second-order Taylor, Appendix A)."""
    bs0, bs1, t0, t1 = b; tailV, tail_t, tail_s, Mtt, Mst, Mss = K
    sc = (bs0 + bs1)/2; tc = (t0 + t1)/2; hs = (bs1 - bs0)/2; ht = (t1 - t0)/2
    V, Gz, Grz, Gl = integrals_mu(sc, tc, mu); cps = sc/(1 + sc*sc)
    gs = abs(-Grz + cps*Gl - kap/2) + tail_s; gt = abs(Gz) + tail_t
    return 2*(V + tailV + gs*hs + gt*ht + (Mss*hs*hs + 2*Mst*hs*ht + Mtt*ht*ht)/2) - kap*(sc - s0)
XS, WS = np.polynomial.hermite_e.hermegauss(160); WS = WS/WS.sum(); C0f = float(C0.mid())
def hfloat(s, ta, tb, mu):
    f = lambda t: -2*(WS @ np.logaddexp(log_ndtr(t - s*XS), C0f + mu + 0.5*np.log(1 + s*s) + norm.logpdf(t - s*XS)))
    return -minimize_scalar(f, bounds=(ta, tb), method='bounded', options=dict(xatol=1e-10)).fun
TWO40 = 2**40
def strip_geom(i):
    s0 = arb(i)/2**P; s1 = arb(i + 1)/2**P                        # exact dyadics
    ta = lo(U1*(1 + s0*s0).sqrt()); tb = hi(U2*(1 + s1*s1).sqrt())
    return s0, s1, ta, tb
GUIDE = {}
KDEN = 2**24
def guide(i, m, delta=None):
    """float guide for strip (i, mu=m/MUDEN): slope kap = kn/2^24 <= 0 and threshold tn/2^40 (both exact dyadics)."""
    delta = DELTA if delta is None else delta
    key = (i, m)
    if key not in GUIDE:
        s0, s1, ta, tb = strip_geom(i); mu = m/MUDEN
        fs0, fs1, fta, ftb = float(s0.mid()), float(s1.mid()), float(ta.mid()), float(tb.mid())
        ss = (fs0, (fs0 + fs1)/2, fs1); G = [hfloat(x, fta, ftb, mu) for x in ss]
        kn = min(math.floor((G[2] - G[0])/(fs1 - fs0)*KDEN), 0); kap = kn/KDEN
        GUIDE[key] = (kn, max(g - kap*(x - fs0) for g, x in zip(G, ss)))
    kn, gv = GUIDE[key]
    return kn, math.ceil((gv + delta)*TWO40)
def cert_strip(task):
    """certify sup 2 Psi(s,tau,c(s)+mu) - kap (s - s0) <= thr on strip i x [ta, tb];
    returns (i, m, kap numerator over 2^24, thr numerator over 2^40, boxes, delta)."""
    i, m = task
    s0, s1, ta, tb = strip_geom(i); mu = arb(m)/MUDEN
    K = strip_consts(s0, s1, ta, tb, mu)
    delta = DELTA; nb = 0
    while True:
        kn, tn = guide(i, m, delta); thr = arb(tn)/TWO40; kap = arb(kn)/KDEN
        assert kap <= 0
        stack = [(s0, s1, ta, tb)]; ok = True
        while stack:
            b = stack.pop(); u = boxUB(b, mu, K, s0, kap); nb += 1
            if certainly_le(u, thr): continue
            bs0, bs1, bta, btb = b
            if (bs1 - bs0) < arb('1e-6') and (btb - bta) < arb('1e-6'): ok = False; break
            if (bs1 - bs0)*2 > (btb - bta): mm = (bs0 + bs1)/2; stack += [(bs0, mm, bta, btb), (mm, bs1, bta, btb)]
            else: mm = (bta + btb)/2; stack += [(bs0, bs1, bta, mm), (bs0, bs1, mm, btb)]
        if ok: return (i, m, kn, tn, nb, delta)
        delta *= 2; assert delta < 1e-3, ('strip fails', i, m)
ABJ = []          # (tag, kind, args); filled in the parent before the worker pool is forked

class _SerialResult:
    """Result object with the get() method of multiprocessing's AsyncResult."""
    def __init__(self, r): self.r = r
    def get(self): return self.r
class _SerialPool:
    """Single-process stand-in for multiprocessing.Pool: evaluates the same tasks one after the other."""
    def map_async(self, f, it, chunksize=1): return _SerialResult([f(x) for x in it])
    def imap_unordered(self, f, it, chunksize=1): return map(f, it)
    def close(self): pass
def run_bnb(idx):
    tag, kind, args = ABJ[idx]
    if kind == 'g':
        a0, a1, t0, t1, pen, thr = args
        return bnb(lambda a, b, c, d: gbox(a, b, c, d, pen), (a0, a1, t0, t1), thr)
    a0, a1, t0, t1, thr = args
    return bnb(fJ, (a0, a1, t0, t1), thr, ratio=0)

# ---------------------------------------------------------------- main
if __name__ == '__main__':
    import multiprocessing as mp
    SERIAL = (ARGS.get('SERIAL', os.environ.get('SERIAL', '0')) == '1') or ('fork' not in mp.get_all_start_methods())
    if not SERIAL:
        mp.set_start_method('fork')
    sig = lambda a, r: (a/(r - a)).sqrt()
    # -- rate outside W
    th, eta = high_tilt(float(FRB))
    Ihigh = lo(high_rate(RB, arb(th), arb(eta))); Ilow = rate_lo(FRA)
    Icert = A_(Fr(ARGS['IPEN']))
    # stated penalty <= both certified rates (a non-finite rate fails both comparisons)
    assert Icert > 0 and certainly_le(hi(Icert), Ihigh) and certainly_le(hi(Icert), Ilow)
    out('(B) rates: I(r>=%s) >= %s, I(r<=%s) >= %s (42 pieces); penalty used %s' % (ARGS['RB'], Ihigh.str(8), ARGS['RA'],
        Ilow.str(8), ARGS['IPEN']))
    # -- (A), (B), (J) in parallel with everything else, split in alpha for load balance
    def asplit(a, b, n): return [(a + (b - a)*arb(k)/n, a + (b - a)*arb(k + 1)/n) for k in range(n)]
    for (x0, x1) in asplit(arb('1e-4'), AL1, 3) + asplit(AL2, arb('0.999'), 3):
        ABJ.append(('A', 'g', (lo(x0), hi(x1), arb(-4), arb(12), arb(0), TARGET)))
    for (x0, x1) in asplit(AL1, AL2, 8):
        ABJ.append(('B', 'g', (lo(x0), hi(x1), arb(-4), arb(12), Icert, TARGET)))
    ABJ.append(('J', 'J', (arb(0), arb(1), arb(-6), hi(U1), TARGET))); ABJ.append(('J', 'J', (arb(0), arb(1), lo(U2), arb(10), TARGET)))
    pool = _SerialPool() if SERIAL else mp.Pool(NPROC)
    abj_async = pool.map_async(run_bnb, range(len(ABJ)), chunksize=1)
    # -- tau-tail check (proof of Theorem 2, L = 8): e(alpha) < 0 on U; e is decreasing in alpha, so check at AL1
    a = AL1; Ltau = arb(8)
    e_al = LOG2 + a/(1 - a) + a*C0 + a/2*(1/(1 - a)).log() - a*Ltau*Ltau/4
    out('tau-tail: e(AL1) =', e_al.str(6), '(< 0 needed; de/dalpha < 0 on U)'); assert certainly_le(e_al, arb(-1))
    S_LO = lo(sig(AL1, RB)); S_HI = hi(sig(AL2, RA))
    out('sigma domain [%s, %s]; strips of width 2^-%d, mu step 1/%d' % (S_LO.str(8), S_HI.str(8), P, MUDEN))

    # ---------------- cells: the bound on one cell (used with float guides for planning, with certificates at the end)
    assert certainly_le(4*hi(AL2), lo(RA))      # 4 alpha < r on U x W: sigma(., r) is concave in alpha there
    aed = [FAL1 + (FAL2 - FAL1)*Fr(k, int(ARGS['NA0'])) for k in range(int(ARGS['NA0']) + 1)]
    red = [FRA + (FRB - FRA)*Fr(k, int(ARGS['NR0'])) for k in range(int(ARGS['NR0']) + 1)]
    def srange(a0, a1, r0, r1):
        sa = lo(sig(A_(a0), A_(r1))); sb = hi(sig(A_(a1), A_(r0)))
        i0 = int((sa*2**P).floor().unique_fmpz()); i1 = int((sb*2**P).ceil().unique_fmpz()) - 1
        assert certainly_le(arb(i0)/2**P, sa) and certainly_le(sb, arb(i1 + 1)/2**P)
        return i0, i1
    def amax(x, y): return y if certainly_le(x, y) else (x if certainly_le(y, x) else x.union(y))
    def amin(x, y): return x if certainly_le(x, y) else (y if certainly_le(y, x) else x.union(y))
    def mkcell(a0, a1, r0, r1):
        i0, i1 = srange(a0, a1, r0, r1)
        return (a0, a1, r0, r1, i0, i1, cell_rate(r0, r1), A_(a0), A_(a1), A_(r0), A_(r1))
    def cell_vals(c, m, SD):
        """arb upper bounds whose maximum bounds 2[B - alpha I_j] on the cell, with lambda = c(sigma) + m/MUDEN.
        For strip i (sigma in [s0,s1]) only alpha in [r0 w0, r1 w1], w = s^2/(1+s^2), occur; there
        2[B - alpha I] <= b(alpha) = thr + kap (max(s0, sigma(alpha, r1)) - s0) - 2 alpha (mu + I), kap <= 0,
        which is affine for alpha <= r1 w0 and convex after it (sigma(., r1) concave), so its sup is at
        alpha in {alo, clip(r1 w0), ahi}."""
        a0, a1, r0, r1, i0, i1, I, A0, A1, R0, R1 = c
        q = arb(m)/MUDEN + I; vals = []
        for i in range(i0, i1 + 1):
            s0 = arb(i)/2**P; s1 = arb(i + 1)/2**P; w0 = s0*s0/(1 + s0*s0); w1 = s1*s1/(1 + s1*s1)
            alo = lo(amax(A0, R0*w0)); ahi = hi(amin(A1, R1*w1))
            if ahi < alo: continue                                  # certainly no point of the cell in strip i
            thr, kap = SD(i, m)
            ast = amin(amax(R1*w0, alo), ahi)
            for al in (alo, ast, ahi):
                vals.append(thr + kap*(amax(s0, sig(al, R1)) - s0) - 2*al*q)
        return vals
    GSD = lambda i, m: (lambda kn, tn: (arb(tn)/TWO40, arb(kn)/KDEN))(*guide(i, m))
    def est(c, m):
        return max(float(v.upper()) for v in cell_vals(c, m, GSD))
    def best_m(c, m0):
        v0 = est(c, m0)
        for d in (1, -1):
            m = m0
            while abs(m + d) <= MUDEN//4:
                v = est(c, m + d)
                if v < v0: v0 = v; m = m + d
                else: break
            if m != m0: return m, v0
        return m0, v0

    # ---------------- float planning of the cells (guides only; no bound is accepted here)
    t0 = time.time(); tlast = t0
    Tf = float(Fr(TS)) - EPSF
    leaves = []; work = []
    for i in range(len(aed) - 1):
        for j in range(len(red) - 1):
            work.append((mkcell(aed[i], aed[i+1], red[j], red[j+1]), 0))
    nsplit = 0; REG = {}; MINW = Fr(1, 2**21)
    while work:
        c, m0 = work.pop()
        m, v = best_m(c, m0)
        if v <= Tf:
            cand = None                                   # prefer a mu already registered on all strips of the cell
            for i in range(c[4], c[5] + 1): cand = set(REG.get(i, ())) if cand is None else cand & REG.get(i, set())
            if cand:
                vv, mm = min((est(c, x), x) for x in cand)
                if vv <= Tf: m = mm
            for i in range(c[4], c[5] + 1): REG.setdefault(i, set()).add(m)
            leaves.append((c, m)); continue
        a0, a1, r0, r1 = c[:4]
        assert nsplit < 100000 and ((a1 - a0) > MINW or (r1 - r0) > MINW), (
            'planning fails', [float(x) for x in c[:4]], v)
        am = (a0 + a1)/2; rm = (r0 + r1)/2
        opts = []
        if a1 - a0 > MINW: opts.append([mkcell(a0, am, r0, r1), mkcell(am, a1, r0, r1)])
        if r1 - r0 > MINW: opts.append([mkcell(a0, a1, r0, rm), mkcell(a0, a1, rm, r1)])
        kids = min(opts, key=lambda ks: max(best_m(k, m)[1] for k in ks))
        nsplit += 1
        for k in kids: work.append((k, m))
        if time.time() - tlast > 30:
            tlast = time.time(); out('  planning: %d leaves, %d splits, %d pending, %.0f s' % (len(leaves), nsplit, len(work), tlast - t0))
    needed = sorted(set((i, m) for (c, m) in leaves for i in range(c[4], c[5] + 1)))
    mus = sorted(set(m for (c, m) in leaves))
    out('planning: %d cells (%d splits), %d r-rates, %d (strip, mu) pairs, mu*%d in [%d, %d], %.0f s' % (
        len(leaves), nsplit, len(RATE), len(needed), MUDEN, mus[0], mus[-1], time.time() - t0))

    # ---------------- (S) certify the strips in parallel
    t0 = time.time()
    CERT = {}; nbox = 0
    for (i, m, kn, tn, nb, d) in pool.imap_unordered(cert_strip, needed, chunksize=4):
        CERT[(i, m)] = (arb(tn)/TWO40, arb(kn)/KDEN); nbox += nb
        if d != DELTA: out('  strip', i, 'mu', m, 'needed delta', d)
    out('(S) %d (strip, mu) pairs certified, %d boxes, %.0f s' % (len(CERT), nbox, time.time() - t0))
    emax = arb(0); tmax = arb(0); kmin = arb(0)            # constants quoted in Appendix A
    for (i, m) in CERT:
        s0, s1, ta, tb = strip_geom(i); mu = arb(m)/MUDEN
        emax = emax.union(hi((-(C0 + (1 + s0*s0).log()/2 + mu)).exp()))
        tV, tt, ts = strip_consts(s0, s1, ta, tb, mu)[:3]; tmax = tmax.union(tV).union(tt).union(ts)
        kmin = kmin.union(CERT[(i, m)][1])
    out('    on all strips used: e^{-lambda} <= %s, quadrature tails <= %s, slopes kap in [%s, 0]' % (
        hi(emax).str(5), hi(tmax).str(3), lo(kmin).str(5)))
    abj = abj_async.get()
    for (tag, kind, args), res in zip(ABJ, abj):
        assert res[0], ('B&B failed', tag, res)
    out('(A) alpha outside U: %d boxes;  (B) r outside W: %d boxes;  (J): %d boxes' % tuple(
        sum(r[1] for (t, _, _), r in zip(ABJ, abj) if t == T_) for T_ in 'ABJ'))

    # ---------------- (R) rigorous assembly over the cells
    t0 = time.time()
    def CSD(i, m):
        if (i, m) not in CERT:
            (_, _, kn, tn, nb, d) = cert_strip((i, m)); CERT[(i, m)] = (arb(tn)/TWO40, arb(kn)/KDEN)
        return CERT[(i, m)]
    work = list(leaves); ncell = 0; worst = None; nfix = 0; final = []
    while work:
        c, m = work.pop()
        vals = cell_vals(c, m, CSD)
        if vals and all(certainly_le(v, TARGET) for v in vals):
            w = max(vals, key=lambda v: float(v.upper())); ncell += 1; final.append((c, m))
            worst = (w, c, m) if worst is None or w.upper() > worst[0].upper() else worst; continue
        nfix += 1; assert nfix < 5000, ('assembly fails', [float(x) for x in c[:4]], m)
        a0, a1, r0, r1 = c[:4]; am = (a0 + a1)/2; rm = (r0 + r1)/2
        kids = [mkcell(a0, am, r0, r1), mkcell(am, a1, r0, r1)] if (a1 - a0)*10 > (r1 - r0) else \
               [mkcell(a0, a1, r0, rm), mkcell(a0, a1, rm, r1)]
        for k in kids: work.append((k, best_m(k, m)[0]))
    w, c, m = worst
    acells = len(set((c[0], c[1]) for c, _ in final)); rcells = len(set((c[2], c[3]) for c, _ in final))
    out('(R) %d cells (%d re-split), %d distinct alpha-intervals, %d distinct r-intervals, %d (strip,mu) pairs, %.0f s' % (
        ncell, nfix, acells, rcells, len(CERT), time.time() - t0))
    out('    worst cell bound %s <= %s at alpha [%.7f, %.7f], r [%.7f, %.7f], mu = %d/%d, I_j = %s' % (
        w.str(8), TARGET.str(8), float(c[0]), float(c[1]), float(c[2]), float(c[3]), m, MUDEN, c[6].str(5)))
    musused = sorted(set(m for _, m in final))
    wa = min(c[1] - c[0] for c, _ in final); wr = min(c[3] - c[2] for c, _ in final)
    out('    mu values used: %d, from %d/%d to %d/%d; strips used: %d; smallest cell widths: alpha %.2e, r %.2e' % (
        len(musused), musused[0], MUDEN, musused[-1], MUDEN, len(set(i for (i, _) in CERT)), float(wa), float(wr)))
    out('CERTIFIED s_cond <=', TARGET.str(8), ' total time', round(time.time() - t_start, 1), 's')
    pool.close()
