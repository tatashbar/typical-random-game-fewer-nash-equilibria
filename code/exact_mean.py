"""Exact E[N_n] for n x n bimatrix games with iid N(0,1) payoffs.

Derivation (see README): for a support pair (I,J) with |I|=|J|=k,
P(player-2 half holds) = q_{k,n} = 2^{1-k} E[Phi(Z/sqrt k)^{n-k}], Z~N(0,1),
and the two halves are independent (A and B independent), so
E[N_n] = sum_k C(n,k)^2 q_{k,n}^2.
Also E[#nonzero vertices of the best-response polytope] = sum_k C(n,k)^2 q_{k,n}.
"""
import mpmath as mp, sys
mp.mp.dps = 40
def q(k, n):
    m = n - k
    if m == 0:
        return mp.mpf(2) ** (1 - k)
    f = lambda z: mp.npdf(z) * mp.ncdf(z / mp.sqrt(k)) ** m
    return mp.mpf(2) ** (1 - k) * mp.quad(f, [-mp.inf, -5, 0, 5, mp.inf])
def EN(n):
    return mp.fsum(mp.binomial(n, k) ** 2 * q(k, n) ** 2 for k in range(1, n + 1))
def EV(n):
    return mp.fsum(mp.binomial(n, k) ** 2 * q(k, n) for k in range(1, n + 1))
if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    print("n E[N_n] (1/n)logE[N] log(E[N_n]/E[N_{n-1}]) E[V_n] (1/n)logE[V]")
    prev = None
    for n in range(1, N + 1):
        e = EN(n); v = EV(n)
        r = mp.log(e / prev) if prev else mp.nan
        print(n, mp.nstr(e, 15), mp.nstr(mp.log(e) / n, 6), mp.nstr(r, 6), mp.nstr(v, 8), mp.nstr(mp.log(v) / n, 5))
        prev = e
