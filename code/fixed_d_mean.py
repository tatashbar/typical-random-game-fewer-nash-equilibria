"""fixed_d_mean.py: the exact mean E Z_d of the number of equilibria with d x d supports, against the asymptotic value
(pi log n)^(d-1)/d of Theorem 41(a) of the paper (NUMERICAL, not certified; it illustrates how slowly the limit is approached).

E Z_d = binom(n,d)^2 p_d^2 with p_d = 2^(1-d) E[Phi(T)^(n-d)], T ~ N(0,1/d)   (Lemma 6, the one-support formula).
The expectation is computed by mpmath quadrature with breakpoints around the mode m of -d t^2/2 + (n-d) log Phi(t),
the solution of d m Phi(m) = (n-d) phi(m). For d = 1 the program prints E Z_1, which equals 1 for every n.

Usage: python3 -I -B fixed_d_mean.py        (about 10 seconds)
"""
import mpmath as mp
mp.mp.dps = 30


def p_d(n, d):
    k = mp.mpf(d)
    ell = n - d
    f = lambda t: mp.sqrt(k/(2*mp.pi))*mp.exp(-k*t*t/2)*mp.ncdf(t)**ell
    y = mp.sqrt(2*mp.log(ell)) if ell > 1 else mp.mpf(1)
    g = lambda t: mp.log(k*t*mp.ncdf(t)) - mp.log(ell*mp.npdf(t))
    m = mp.findroot(g, (mp.mpf('0.01'), y + 2), solver='anderson')
    pts = [-mp.inf, -2, 0, m/2, m - 2] + [m + mp.mpf(j)/(2*m) for j in range(-6, 13)] + [m + 4, mp.inf]
    pts = sorted(set(pts), key=lambda x: float(x))
    return 2**(1 - d)*mp.quad(f, pts)


def EZ(n, d):
    return mp.binomial(n, d)**2*p_d(n, d)**2


print('d = 1: E Z_1 at n = 5, 50, 500:', ', '.join(mp.nstr(EZ(n, 1), 12) for n in (5, 50, 500)))
for d in (2, 3):
    print('d = %d' % d)
    print('  n          E Z_d            (pi log n)^(d-1)/d   ratio')
    for n in (10, 100, 1000, 10**4, 10**6, 10**8):
        e = EZ(n, d)
        c = (mp.pi*mp.log(n))**(d - 1)/d
        print('  %-10d %-16s %-20s %s' % (n, mp.nstr(e, 10), mp.nstr(c, 10), mp.nstr(e/c, 6)))
