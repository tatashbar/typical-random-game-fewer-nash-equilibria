"""beta2_upper.py: certified UPPER bound on beta_2 = lim (1/n) log E N_n^2 (Theorem 14 of the paper).

Usage: python3 -B beta2_upper.py [TARGET] [key=value ...]        (log: beta2_upper.log next to this script)

Mathematical reduction (each step an inequality in the safe direction; proofs in lead/CERT_NEW.md):
 (0) As in the proof of Theorem 14, with 0.03 replaced by 1/32:
        limsup (1/n) log E N_n^2 <= max(2H(1/32) + beta, 4H(1/100) + beta, sup_K F),
     K = {alpha in [1/32, 31/32], (x,y) in S_alpha, 2 alpha - x - y >= 1/100}, and beta <= 0.2817.
 (1) t: for fixed (alpha, x, rho), t -> G^{alpha,x}(rho,t) - alpha|t|^2/2 is strictly concave and symmetric on R^2, so the
     sup over t is attained on the diagonal t1 = t2 = t; there f(t) = G(rho,t,t) has f'' <= -2 kappa,
     kappa = alpha - x rho/(1+rho) >= alpha/2, hence  sup_t f <= f(t0) + f'(t0)^2/(4 kappa)  for every t0.
 (2) varpi: I_{alpha,y}(varpi) >= j(alpha,y,rho,s) = alpha log(1+s rho) - y log((2/pi) ac(s/(1+s rho))) for every
     admissible s (1 + s rho > 0, s(1-rho) < 1), rho = rho_bar(varpi).  Hence, for ANY function s(rho),
        Q_alpha(xG, xJ) <= -2 alpha log 2 + sup_{rho in [0,1), t} [G^{alpha,xG}(rho,t,t) - j(alpha, xJ, rho, s(rho))].
 (3) Tail, with s(rho) = 1/(2(1-rho)), u = -log(1-rho):  for u >= uc and all t,
        G - j <= -(alpha - (xG + xJ)/2) uc + (alpha + xJ) log 2.
 (4) Convexity.  For a FIXED function s(.), the bracket in (2) is affine in (alpha, xG, xJ), so
     Qs(alpha, xG, xJ) := sup_{rho,t}[...] is convex.  Phi_0(alpha,x,y) = c(alpha,x) + c(alpha,y) - 4 alpha log 2 is concave
     (c is a sum of -z log z of affine functions), so Phi_0 <= its tangent plane T_c at any interior point c.  Hence on a
     box P of (alpha, xi, eta)  [x = X(alpha,xi), y = X(alpha,eta), X(a,xi) = a xi (a <= 1/2), 2a - 1 + xi(1-a) (a >= 1/2)]
        F <= T_c + Qs1(alpha, x, y) + Qs2(alpha, y, x),
     a convex function of (alpha, x, y); the image of P lies in the convex hull of the images of its 8 corners (X is affine
     in alpha for fixed xi and in xi for fixed alpha), so  sup_P F <= max over the 8 corners of T_c + Qhat1 + Qhat2,
     where Qhat >= Qs at the corner is a rigorous 1-D branch and bound over u (with (1) for t and (3) for the tail).
     s(.) is a fixed step function of u on [0,4) (steps 1/256, values chosen by floats for a region R that contains P)
     and s = 1/(2(1-rho)) = e^u/2 on [4, oo); so all corners of P use the same s(.).
Rigour: Arb ball arithmetic (python-flint); a bound is accepted only if the Arb comparison is certainly true; floats only
choose t0, s, splits and the order of work.  Grid values (alpha, xi, eta, s, t0) are exact dyadic numbers.
"""
import sys, os, time, math, heapq
from fractions import Fraction
from multiprocessing import Pool
import numpy as np
from scipy.special import owens_t, log_ndtr, ndtr
from scipy.optimize import minimize_scalar
from flint import arb, acb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = dict(TARGET='0.5715781', PREC='80', NPROC='4', TOL='1e-8', TOL0='1e-6', SW0='256', LOG='beta2_upper.log', SW='4096', RE='8192', RA='32',
            MINW='5e-7', MAXROUNDS='200', TIMELIM='7000', ONLY='')
# TOL (TOL0): inner stopping tolerance for fine (coarse) boxes; SW (SW0): steps of s per unit of u for fine (coarse) boxes; RE, RA: the s-region is an aligned cell of width 1/RE in
# the xi (or eta) coordinate and 1/RA in alpha; MINW: smallest width of an inner cell (relative) or of a box.
for a_ in sys.argv[1:]:
    if '=' in a_: k, v = a_.split('=', 1); ARGS[k] = v
    else: ARGS['TARGET'] = a_
PREC = int(ARGS['PREC']); TOL = float(ARGS['TOL']); SW = int(ARGS['SW']); RE = int(ARGS['RE']); RA = int(ARGS['RA'])
TOL0 = float(ARGS['TOL0']); SW0 = int(ARGS['SW0'])
MINW = float(ARGS['MINW'])

# ================================================================ Arb routines
PI = LOG2 = TWOPI = SQ2 = SQ2PI = LOG2OPI = None
def init(prec=None):
    global PI, LOG2, TWOPI, SQ2, SQ2PI, LOG2OPI
    ctx.prec = prec or PREC
    PI = arb.pi(); LOG2 = arb(2).log(); TWOPI = 2*PI; SQ2 = arb(2).sqrt(); SQ2PI = TWOPI.sqrt(); LOG2OPI = (2/PI).log()
def iv(lo, hi): return arb(lo).union(arb(hi))
def up(x): return arb(x.upper())
def lw(x): return arb(x.lower())
def mag(x): return arb(abs(x).upper())
def fup(x):
    """an exact float >= every point of the ball x (x finite)."""
    u = x.upper(); f = float(u)
    while arb(f) < u: f = math.nextafter(f, math.inf)
    return f
def sq(x):
    if x.rad() == 0: return x*x
    L = arb(x.lower()); H = arb(x.upper())
    if L >= 0: return iv(L*L, H*H)
    if H <= 0: return iv(H*H, L*L)
    m = H if H > -L else -L
    return iv(arb(0), m*m)
def _Phi(x): return (-x/SQ2).erfc()/2
def Phi(x):
    if x.rad() == 0: return _Phi(x)
    return iv(lw(_Phi(arb(x.lower()))), up(_Phi(arb(x.upper()))))
def phi(x): return (-sq(x)/2).exp()/SQ2PI
def owenT_point(h, a):
    """Owen's T(h, a) = (1/2pi) int_0^a exp(-h^2(1+z^2)/2)/(1+z^2) dz, by Arb's rigorous quadrature."""
    h2 = acb(h)*acb(h)
    f = lambda z, an: (-h2*(1 + z*z)/2).exp()/(1 + z*z)
    return acb.integral(f, 0, acb(a), rel_tol=arb(2)**(-ctx.prec + 12)).real/TWOPI
def pos_parts(L, H):
    """for a quantity in [L, H], L > 0: enclosures of its log and of its inverse, from the endpoints."""
    L = lw(L); H = up(H)
    if not (L > 0): return None, None
    return iv(lw(L.log()), up(H.log())), iv(lw(1/H), up(1/L))

# ================================================================ the inner function (one pair factor)
#  psi(u, t) = -al t^2 + xG A + 2 (al - xG) B + w C - al Ls + xJ K,   w = 1 - 2 al + xG,  rho = 1 - e^{-u} = 1 - eps,
#  A = -1/2 log(1-rho^2) + rho t^2/(1+rho), B = log Phi(t a), a = sqrt(eps/(1+rho)), C = log Phi_2(t,t;rho),
#  Ls = log(1 + s rho), K = log((2/pi) ac(r)), r = s/(1 + s rho).
#  Phi_2(t,t;rho) = Phi(t) - 2 T(t, a);  d/du Phi_2 = a exp(-t^2/(1+rho))/(2 pi);  Phi(t)^2 <= Phi_2 <= Phi(t) (rho >= 0).
def geom_pt(u):
    u = arb(u); eps = (-u).exp(); rho = -((-u).expm1()); return eps, rho, 2 - eps, u
def geom_iv(u0, u1):
    eps = iv((-arb(u1)).exp(), (-arb(u0)).exp()); rho = iv(-((-arb(u0)).expm1()), -((-arb(u1)).expm1()))
    return eps, rho, 2 - eps, iv(u0, u1)
def terms(eps, rho, opr, lu, t, P2):
    """A, B, C and their u- and t-derivatives at (rho interval or point, t point); P2 = (L, H) encloses Phi_2;
    lu = u = -log eps (used for logs and square roots of eps, which may be far below the working precision)."""
    a = ((-lu - opr.log())/2).exp(); ta = t*a
    if ta.rad() == 0:
        Pta = _Phi(ta); B = Pta.log(); invP = 1/Pta
    else:
        PL = _Phi(arb(ta.lower())); PH = _Phi(arb(ta.upper())); Pta = iv(lw(PL), up(PH))
        B, invP = pos_parts(PL, PH)
        if B is None: return None
    m = phi(ta)*invP
    if P2[0] is P2[1]: C = P2[0].log(); invC = 1/P2[0]
    else:
        C, invC = pos_parts(P2[0], P2[1])
        if C is None: return None
    t2 = t*t
    A = (lu - opr.log())/2 + rho*t2/opr
    A_u = rho/opr + eps*t2/(opr*opr); A_t = 2*rho*t/opr
    B_u = -t*a*m/opr; B_t = a*m
    C_u = a*(-t2/opr).exp()*invC/TWOPI; C_t = 2*phi(t)*Pta*invC
    return A, B, C, A_u, A_t, B_u, B_t, C_u, C_t
def sterms(eps, rho, lu, S):
    """Ls, Ls_u, K, K_u for s in the ball S (S is None: s = 1/(2 eps), so 1 + s rho = (1+eps)/(2 eps), r = 1/(1+eps),
    1 - r = eps/(1+eps); then everything is written through u = -log eps)."""
    if S is None:
        ope = 1 + eps; lope = ope.log()
        Ls = lope - LOG2 + lu; Ls_u = 1/ope
        r = 1/ope; opr_ = 1 + r
        sqo = ((-lu - lope)/2).exp()                        # sqrt(1 - r)
        acm = PI - 2*(sqo/SQ2).asin()                       # arccos(-r)
        K = LOG2OPI + acm.log() + (lu + lope - opr_.log())/2
        K_u = (sqo*opr_.sqrt()/acm + r)/(opr_*ope)          # (ac'/ac) dr/du = (1/ac + r)/((1+r)(1+eps))
        return Ls, Ls_u, K, K_u
    else:
        q = 1 + S*rho
        Ls = q.log(); Ls_u = eps*S/q
        r = S/q; omr = (1 - S*eps)/q; opr_ = 1 + r; dr = -eps*S*S/(q*q)
    den = omr*opr_
    if r < 0.5: acr = (-r).acos()/den.sqrt()
    else: acr = (PI - 2*(omr/2).sqrt().asin())/den.sqrt()   # arccos(-r) = pi - 2 asin(sqrt((1-r)/2)), from 1 - r
    K = LOG2OPI + acr.log()
    K_u = ((1 + r*acr)/den/acr)*dr
    return Ls, Ls_u, K, K_u

def cell_bound(al, xG, xJ, u0, u1, S, t0):
    """rigorous upper bound of sup_{u in [u0,u1], t in R} psi(u,t); al, xG, xJ, u0, u1, t0 exact; S ball or None."""
    w = 1 - 2*al + xG
    uc = (u0 + u1)/2; hu = arb((u1 - u0)/2); t = arb(t0)
    eps, rho, opr, lu = geom_pt(uc)
    a = ((-lu - opr.log())/2).exp()
    P2 = Phi(t) - 2*owenT_point(t, a)
    tp = terms(eps, rho, opr, lu, t, (P2, P2))
    if tp is None: return None, None
    A, B, Cc = tp[:3]
    Ls, _, K, _ = sterms(eps, rho, lu, S)
    v = -al*t*t + xG*A + 2*(al - xG)*B + w*Cc - al*Ls + xJ*K
    # the whole cell (u interval, t = t0)
    eb, rb, ob, lub = geom_iv(u0, u1)
    ab = ((-lub - ob.log())/2).exp()
    dP = ab*(-(t*t)/ob).exp()/TWOPI
    enc = P2 + dP*iv(-hu, hu)
    lo = Phi(t); lo = lo*lo; hi = Phi(t)
    L = lw(enc); H = up(enc)
    if L < lw(lo): L = lw(lo)
    if H > up(hi): H = up(hi)
    tb = terms(eb, rb, ob, lub, t, (L, H))
    if tb is None: return None, None
    Ab, Bb, Cb, A_u, A_t, B_u, B_t, C_u, C_t = tb
    Lsb, Ls_u, Kb, K_u = sterms(eb, rb, lub, S)
    fu = xG*A_u + 2*(al - xG)*B_u + w*C_u - al*Ls_u + xJ*K_u
    ft = -2*al*t + xG*A_t + 2*(al - xG)*B_t + w*C_t
    vnat = -al*t*t + xG*Ab + 2*(al - xG)*Bb + w*Cb - al*Lsb + xJ*Kb
    rH = arb(rb.upper())
    kap = lw(al - xG*rH/(1 + rH))
    if not (kap > 0): return None, None
    cand = []
    for z in (v + mag(fu)*hu, vnat):
        if z.is_finite(): cand.append(up(z))
    if not cand or not ft.is_finite() or not v.is_finite(): return None, None
    best = cand[0]
    for z in cand[1:]:
        if z < best: best = z
    U = up(best + up(sq(ft))/(4*kap))
    return U, float(v.mid())

def tail_bound(al, xG, xJ, uc):
    return -(al - (xG + xJ)/2)*arb(uc) + (al + xJ)*LOG2

# ---------------------------------------------------------------- floats: t0 and the step function s(.)
def _acf(r): return math.acos(-r)/math.sqrt((1 - r)*(1 + r))
def dyadic(s, bits=24): return math.floor(s*2**bits)/2**bits
def s_table(alR, yR, SW):
    """s on the strips [k/SW, (k+1)/SW), k < 4 SW: exact dyadic floats, each admissible on its own strip
    (the float maximiser of j(alR, yR, rho_mid, .) by vectorised bisection on its derivative, clamped)."""
    k = np.arange(4*SW, dtype=float); u0 = k/SW; u1 = (k + 1)/SW
    rho_hi = -np.expm1(-u1); eps_hi = np.exp(-u0); rho = -np.expm1(-(u0 + u1)/2)
    smin = -0.9/(1 + 0.9*rho_hi); smax = 0.999/eps_hi
    def jp(s):
        q = 1 + s*rho; r = s/q; A = np.arccos(-r)/np.sqrt((1 - r)*(1 + r)); Ap = (1 + r*A)/((1 - r)*(1 + r))
        return alR*rho/q - yR*(Ap/A)/(q*q)
    lo = smin.copy(); hi = smax.copy()
    for _ in range(60):
        mid = (lo + hi)/2; pos = jp(mid) > 0
        lo = np.where(pos, mid, lo); hi = np.where(pos, hi, mid)
    s = (lo + hi)/2
    s = np.where(jp(smin) <= 0, smin, s); s = np.where(jp(smax) >= 0, smax, s)
    s = np.floor(s*2.0**24)/2.0**24
    s = np.where(s < smin, np.ceil(smin*2.0**24)/2.0**24, s)
    return s
def psi_float(al, xG, xJ, u, t, s):
    eps = math.exp(-u); rho = -math.expm1(-u); opr = 2 - eps; a = math.sqrt(eps/opr)
    A = -0.5*(math.log(opr) - u) + rho*t*t/opr
    B = float(log_ndtr(t*a)); P2 = float(ndtr(t) - 2*owens_t(t, a))
    C = math.log(P2) if P2 > 0 else -1e300
    if s is None:
        Ls = math.log1p(eps) - math.log(2) + u; r = 1/(1 + eps)
        K = math.log(2/math.pi) + math.log(math.acos(-r)) - 0.5*(-u - 2*math.log1p(eps) + math.log(2 + eps))
    else:
        Ls = math.log1p(s*rho); r = s/(1 + s*rho)
        K = math.log(2/math.pi*_acf(r))
    return -al*t*t + xG*A + 2*(al - xG)*B + (1 - 2*al + xG)*C - al*Ls + xJ*K
def t_choice(al, xG, xJ, u, s):
    res = minimize_scalar(lambda t: -psi_float(al, xG, xJ, u, t, s), bounds=(-6.0, 6.0), method='bounded',
                          options={'xatol': 1e-9})
    return dyadic(res.x, 30)

# ---------------------------------------------------------------- the 1-D branch and bound over u
def S_for(tab, u0, u1):
    if u0 >= 4: return None
    SW = len(tab)//4
    k0 = int(math.floor(u0*SW)); k1 = int(math.ceil(u1*SW)) - 1
    vals = tab[k0:k1 + 1]
    lo = float(vals.min()); hi = float(vals.max())
    return arb(lo) if lo == hi else iv(lo, hi)

def Qhat(al, xG, xJ, tab, tol=None, stats=None):
    """rigorous upper bound (exact float) of Qs(al, xG, xJ) + 2 al log 2 = sup_{u >= 0, t} psi for the step function s
    given by tab (and e^u/2 on u >= 4).  al, xG, xJ exact floats."""
    tol = TOL if tol is None else tol
    A_, G_, J_ = arb(al), arb(xG), arb(xJ); SW = len(tab)//4
    def mk(u0, u1):
        S = S_for(tab, u0, u1); um = (u0 + u1)/2
        sf = None if u0 >= 4 else float(tab[min(int(math.floor(um*SW)), 4*SW - 1)])
        t0 = t_choice(al, xG, xJ, um, sf)
        U, _ = cell_bound(A_, G_, J_, u0, u1, S, t0)
        return U, psi_float(al, xG, xJ, um, t0, sf)       # float value of the bracket with the true step s
    cells = []; Lbest = -1e300; ncell = 0
    edges = [k/8 for k in range(33)]          # [0, 4] in steps 1/8
    edges += [5.0, 6.0, 8.0]
    uend = 8.0
    rate = al - (xG + xJ)/2
    def add(u0, u1):
        nonlocal Lbest, ncell
        U, vc = mk(u0, u1); ncell += 1
        if vc is not None and vc > Lbest: Lbest = vc
        key = 1e300 if U is None else float(U.mid())
        heapq.heappush(cells, (-key, u0, u1, U))
    for i in range(len(edges) - 1): add(edges[i], edges[i + 1])
    while rate > 0 and -rate*uend + (al + xJ)*math.log(2) > Lbest - 1e-3 and uend < 2.0**40:
        add(uend, 2*uend); uend *= 2
    if rate <= 0: return None
    tail = up(tail_bound(A_, G_, J_, uend))
    while True:
        negk, u0, u1, U = cells[0]
        if U is not None and float(U.mid()) <= Lbest + tol: break
        if u1 - u0 < MINW*max(1.0, u0):
            if U is None: return None
            break
        heapq.heappop(cells)
        um = (u0 + u1)/2
        if u0 < 4 and u1 > 4: um = 4.0
        add(u0, um); add(um, u1)
        if ncell > 20000: return None
    top = None
    for c in cells:
        if c[3] is None: return None
        if top is None or c[3] > top: top = c[3]
    if tail > top: top = tail
    if stats is not None: stats['cells'] = stats.get('cells', 0) + ncell
    return fup(top), Lbest

# ================================================================ outer geometry, Phi_0 and its tangent plane
def Xf(a, z):
    """x = X(a, z) as an exact Fraction."""
    a = Fraction(a); z = Fraction(z)
    return a*z if a <= Fraction(1, 2) else 2*a - 1 + z*(1 - a)
def nlogn(z):
    if z == 0: return arb(0)
    return -z*z.log()
def phi0_tangent(ac, xc, yc):
    """value and gradient of Phi_0 at the interior point (ac, xc, yc) (exact)."""
    a = arb(ac); v = -4*a*LOG2; ga = -4*LOG2; g = []
    for z in (xc, yc):
        x = arb(z); amx = a - x; w = 1 - 2*a + x
        v = v + nlogn(x) + 2*nlogn(amx) + nlogn(w)
        ga = ga + 2*(w/amx).log(); g.append((amx*amx/(x*w)).log())
    return v, ga, g[0], g[1]

DELTA = Fraction(1, 100)
def excluded(P):
    """True if 2 alpha - x - y < 1/100 on the whole box (P = Fractions (alo, ahi, xlo, xhi, elo, ehi))."""
    alo, ahi, xlo, xhi, elo, ehi = P
    if ahi <= Fraction(1, 2): m = ahi*(2 - xlo - elo)
    else: m = (1 - alo)*(2 - xlo - elo)
    return m < DELTA

def region(lo, hi, width):
    """the region interval used to choose s: the box interval if it is wider than width, else the aligned cell."""
    if hi - lo > width: return (lo, hi)
    k = math.floor(lo/width)
    r = (k*width, (k + 1)*width)
    assert r[0] <= lo and hi <= r[1]
    return r

def fine(P):
    """boxes near the end of the refinement use the fine step function (SW) and the fine tolerance (TOL)."""
    return P[1] - P[0] <= Fraction(1, 128) and P[3] - P[2] <= Fraction(1, 64) and P[5] - P[4] <= Fraction(1, 64)
def corner_keys(P):
    alo, ahi, xlo, xhi, elo, ehi = P
    sw = SW if fine(P) else SW0
    Ra = region(alo, ahi, Fraction(1, RA))
    R1 = (Ra, region(elo, ehi, Fraction(1, RE)), sw)   # comp 1: xG = x(xi), xJ = y(eta); s from (alpha, eta)
    R2 = (Ra, region(xlo, xhi, Fraction(1, RE)), sw)   # comp 2: xG = y(eta), xJ = x(xi); s from (alpha, xi)
    ks = []
    for a in (alo, ahi):
        for xi in (xlo, xhi):
            for et in (elo, ehi):
                ks.append(((a, xi, et, R1), (a, et, xi, R2)))
    return ks

def box_bound(P, cache):
    alo, ahi, xlo, xhi, elo, ehi = P
    ac = (alo + ahi)/2; xc = Xf(ac, (xlo + xhi)/2); yc = Xf(ac, (elo + ehi)/2)
    v0, ga, gx, gy = phi0_tangent(float(ac), float(xc), float(yc))
    best = None
    for (k1, k2) in corner_keys(P):
        a, xi, et = k1[0], k1[1], k1[2]
        q1 = cache[k1]; q2 = cache[k2]
        if q1 is None or q2 is None: return None
        x = Xf(a, xi); y = Xf(a, et)
        val = v0 + ga*arb(float(a - ac)) + gx*arb(float(x - xc)) + gy*arb(float(y - yc)) \
              + arb(q1[0]) + arb(q2[0])
        if best is None or val.upper() > best.upper(): best = val
    return up(best)

# ---------------------------------------------------------------- worker
_TABS = {}
def w_init():
    init(PREC)
def w_eval(item):
    key, tol = item
    a, g, j, R = key
    (alo, ahi), (rlo, rhi), sw = R
    aR = (alo + ahi)/2; yR = Xf(aR, (rlo + rhi)/2)
    tk = (R,)
    if tk not in _TABS:
        if len(_TABS) > 200: _TABS.clear()
        _TABS[tk] = s_table(float(aR), float(yR), sw)
    al = float(a); xG = float(Xf(a, g)); xJ = float(Xf(a, j))
    assert Fraction(al) == Fraction(a) and Fraction(xG) == Xf(a, g) and Fraction(xJ) == Xf(a, j)
    st = {}
    r = Qhat(al, xG, xJ, _TABS[tk], tol=tol, stats=st)
    if r is not None: r = (r[0], r[1], tol)
    return key, r, st.get('cells', 0)

# ---------------------------------------------------------------- the cut constants of step (0)
def H(p): p = arb(p); return -p*p.log() - (1 - p)*(1 - p).log()

def split(P):
    alo, ahi, xlo, xhi, elo, ehi = P
    ac = float(alo + ahi)/2; xc = float((xlo + xhi)/2); ec = float((elo + ehi)/2)
    def f0(a, z1, z2):
        s = -4*a*math.log(2)
        for z in (z1, z2):
            x = float(Xf(Fraction(a), Fraction(z))) if False else (a*z if a <= 0.5 else 2*a - 1 + z*(1 - a))
            for q, m in ((x, 1), (a - x, 2), (1 - 2*a + x, 1)):
                if q > 0: s -= m*q*math.log(q)
        return s
    hs = [float(ahi - alo)/4, float(xhi - xlo)/4, float(ehi - elo)/4]
    c = [ac, xc, ec]; f = f0(*c); sc = []
    for d in range(3):
        cp = list(c); cm = list(c); cp[d] += hs[d]; cm[d] -= hs[d]
        sc.append(abs(f0(*cp) + f0(*cm) - 2*f))
    d = max(range(3), key=lambda i: sc[i])
    diag = (xlo, xhi) == (elo, ehi)
    out = []
    if d == 0:
        am = (alo + ahi)/2
        out = [(alo, am, xlo, xhi, elo, ehi), (am, ahi, xlo, xhi, elo, ehi)]
    elif diag:
        xm = (xlo + xhi)/2
        out = [(alo, ahi, xlo, xm, xlo, xm), (alo, ahi, xlo, xm, xm, xhi), (alo, ahi, xm, xhi, xm, xhi)]
    elif d == 1:
        xm = (xlo + xhi)/2
        out = [(alo, ahi, xlo, xm, elo, ehi), (alo, ahi, xm, xhi, elo, ehi)]
    else:
        em = (elo + ehi)/2
        out = [(alo, ahi, xlo, xhi, elo, em), (alo, ahi, xlo, xhi, em, ehi)]
    return out

def initial_boxes():
    A = [Fraction(k, 32) for k in range(1, 32)]
    Z = [Fraction(k, 8) for k in range(8)] + [Fraction(15, 16), Fraction(31, 32), Fraction(63, 64), Fraction(127, 128),
                                            Fraction(1)]
    out = []
    for i in range(len(A) - 1):
        for p in range(len(Z) - 1):
            for q in range(p, len(Z) - 1):
                out.append((A[i], A[i + 1], Z[p], Z[p + 1], Z[q], Z[q + 1]))
    return out

def main():
    init(PREC)
    t0 = time.time()
    fr = Fraction(ARGS['TARGET']); TARGET = arb(fr.numerator)/fr.denominator
    logf = open(os.path.join(HERE, ARGS['LOG']), 'w')
    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    import flint, scipy, platform
    log('beta2_upper.py  TARGET =', ARGS['TARGET'], ' args =', ARGS)
    log('python %s, python-flint %s, numpy %s, scipy %s' % (platform.python_version(), flint.__version__, np.__version__,
                                                            scipy.__version__))
    beta_up = arb('0.2817')
    c1 = 2*H(arb(1)/32) + beta_up; c2 = 4*H(arb(1)/100) + beta_up
    log('step (0): 2H(1/32) + 0.2817 in', c1.str(12), '; 4H(1/100) + 0.2817 in', c2.str(12),
        '; both < TARGET:', bool(c1 < TARGET and c2 < TARGET))
    boxes = initial_boxes()
    if ARGS['ONLY']:
        lo, hi = [Fraction(v) for v in ARGS['ONLY'].split(':')]
        boxes = [P for P in boxes if P[0] >= lo and P[1] <= hi]
    cache = {}
    pool = Pool(int(ARGS['NPROC']), initializer=w_init)
    nround = 0; ndone = 0; nexcl = 0; maxb = None; ncells = 0; vol = Fraction(0); worst = None
    while boxes:
        nround += 1
        live = []
        for P in boxes:
            if excluded(P): nexcl += 1
            else: live.append(P)
        need = {}
        for P in live:
            tol = TOL if fine(P) else TOL0
            for kk in corner_keys(P):
                for k in kk:
                    c = cache.get(k, 0)
                    if c == 0 or (c is not None and c[2] > tol):
                        need[k] = min(tol, need.get(k, 1.0))
        need = sorted(need.items(), key=lambda kt: (kt[0][3], kt[0][0], kt[0][1], kt[0][2]))
        tr = time.time()
        for key, r, nc in pool.imap_unordered(w_eval, need, chunksize=8):
            cache[key] = r; ncells += nc
        tq = time.time() - tr
        nxt = []; fails = 0
        for P in live:
            b = box_bound(P, cache)
            if b is not None and b < TARGET:
                ndone += 1
                if maxb is None or b > maxb: maxb = b
            else:
                if P[1] - P[0] < MINW or P[3] - P[2] < MINW:
                    fails += 1; worst = (P, b); continue
                nxt.extend(split(P))
        log('round %d: boxes %d (excluded so far %d), certified %d, to split %d, new corner bounds %d (%.1f s), '
            'cache %d, inner cells %d, elapsed %.0f s, max certified box bound %s' %
            (nround, len(boxes), nexcl, ndone, len(nxt), len(need), tq, len(cache), ncells, time.time() - t0,
             maxb.str(10) if maxb is not None else '-'))
        if fails:
            log('FAILED: %d boxes reached the minimal width; e.g. %s bound %s' % (fails, worst[0], worst[1])); break
        if nround >= int(ARGS['MAXROUNDS']) or time.time() - t0 > float(ARGS['TIMELIM']):
            log('STOPPED (round/time limit) with %d boxes open' % len(nxt)); boxes = nxt; break
        boxes = nxt
    pool.close()
    ok = not boxes and not fails and bool(c1 < TARGET and c2 < TARGET)
    if ok and ARGS['ONLY']:
        log('PARTIAL: F < %s on the part of K with alpha in [%s] (max box bound %s); not a certificate for all of K' %
            (ARGS['TARGET'], ARGS['ONLY'], maxb.str(10)))
    elif ok:
        log('CERTIFIED: sup_K F < %s (every box bound < TARGET; max box bound %s), hence beta_2 <= %s' %
            (ARGS['TARGET'], maxb.str(10), ARGS['TARGET']))
    else:
        log('NOT certified on the whole of K')
    log('total time %.0f s' % (time.time() - t0))

if __name__ == '__main__':
    main()
