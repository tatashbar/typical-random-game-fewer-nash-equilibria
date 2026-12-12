# Shared numerics for the lower-bound feasibility study (NUMERICAL, floating point; not certified).
import numpy as np
from scipy.special import log_ndtr, ndtr
from scipy import optimize

LOG2 = np.log(2.0)
def H(a): return -a*np.log(a) - (1-a)*np.log(1-a)
def phi(z): return np.exp(-z*z/2)/np.sqrt(2*np.pi)

# ---- one-support exponent g(alpha,u) and G(alpha)=max_u g (paper eq. (beta) / Lemma 26)
def g(a, u): return H(a) - a*LOG2 + (1-a)*log_ndtr(u) - a*u*u/2
def Gmax(a):
    r = optimize.minimize_scalar(lambda u: -g(a, u), bounds=(-2, 12), method='bounded', options={'xatol': 1e-12})
    return -r.fun, r.x

# ---- bivariate normal Phi2(t,t;rho) via Plackett: Phi(t)^2 + int_0^rho phi2(t,t;r) dr
_gl_x, _gl_w = np.polynomial.legendre.leggauss(60)
def logPhi2tt(t, rho):
    r = 0.5*rho*(_gl_x+1); w = 0.5*rho*_gl_w
    integ = np.sum(w*np.exp(-t*t/(1+r))/(2*np.pi*np.sqrt(1-r*r)))
    return np.log(ndtr(t)**2 + integ)

# ---- pair lower bound of Section 3 (proof of Theorem 1), general symmetric tilt (kappa, omega, theta)
def comb(a, x): return H(a) + a*H(x/a) + (1-a)*H((a-x)/(1-a))
def kfun(om): return (1-om)/(2*om) + 0.5*np.log(om)
def tilt_moments(A, th):
    D = A*A - th*th; r0 = th/A; q0 = 1 + (2/np.pi)*np.arcsin(r0)
    Lam = -0.5*np.log(D) + np.log(q0)
    M = th/D + (2/np.pi)/(q0*np.sqrt(1-r0*r0)*A)
    Q = A/D + (2/np.pi)*r0/(q0*np.sqrt(1-r0*r0)*A)
    return D, Lam, M, Q
def Gpair(rho, t, a, x):
    return (-a*t*t + x*(-0.5*np.log(1-rho*rho) + rho*t*t/(1+rho))
            + 2*(a-x)*log_ndtr(t*np.sqrt((1-rho)/(1+rho))) + (1-2*a+x)*logPhi2tt(t, rho))
def pair_lb(a, x, t, lA, th_w, lom):
    """lower bound on lim (1/n) log E N_{n,an}^2 restricted to overlaps a=b=xn.
    A=1+kappa=exp(lA), omega=exp(lom), theta=tanh(th_w)*A (keeps D>0)."""
    A = np.exp(lA); om = np.exp(lom); th = np.tanh(th_w)*A
    D, Lam, M, Q = tilt_moments(A, th)
    kap = A - 1
    rate = x*(th*M - kap*Q - Lam) + 2*(a-x)*kfun(om)   # kappa1=kappa2: -k1 Q1/2 - k2 Q2/2 = -kap Q
    N = x*Q + (a-x)/om
    rho = x*M/N
    if not (0 <= rho < 0.999): return -np.inf, rho
    return 2*comb(a, x) + 2*(-2*a*LOG2 + Gpair(rho, t, a, x) - rate), rho

# ---- rate function I(r) of r = m2/m1^2 (Cramer + contraction), Lambda of Lemma 27
def Lam_r(th, eta):
    s = 1 - 2*eta
    return -0.5*np.log(s) + LOG2 + log_ndtr(th/np.sqrt(s)) + th*th/(2*s)
def I_of_r(r):
    if abs(r - np.pi/2) < 1e-12: return 0.0
    def inner(m1):  # Legendre transform at (m1, r m1^2)
        f = lambda p: -(p[0]*m1 + p[1]*r*m1*m1 - Lam_r(p[0], p[1])) if p[1] < 0.5 else 1e9
        res = optimize.minimize(f, [0.0, 0.0], method='Nelder-Mead', options={'xatol': 1e-11, 'fatol': 1e-14, 'maxiter': 5000})
        return -res.fun
    res = optimize.minimize_scalar(inner, bounds=(0.05, 3.0), method='bounded', options={'xatol': 1e-10})
    return res.fun

# ---- conditional one-support rate s_1(alpha; N(0,1)) (Section 4), Gauss-Hermite in t
_hx, _hw = np.polynomial.hermite_e.hermegauss(120); _hw = _hw/_hw.sum()
def logF(v, lam):  # log(Phi(v) + e^lam phi(v))
    return np.logaddexp(log_ndtr(v), lam - v*v/2 - 0.5*np.log(2*np.pi))
def inner_lam(a, tau, sig):
    f = lambda lam: np.sum(_hw*logF(tau - sig*_hx, lam)) - lam*a
    r = optimize.minimize_scalar(f, bounds=(-40, 40), method='bounded', options={'xatol': 1e-12})
    return r.fun, r.x
def s1_obj(a, r, tau, Ir=None):
    sig = np.sqrt(a/(r - a))
    if Ir is None: Ir = I_of_r(r)
    val, lam = inner_lam(a, tau, sig)
    return -a*LOG2 + 0.5*a*np.log(2*np.pi) - a*Ir + 0.5*a*np.log(1+sig*sig) + val, lam, sig
