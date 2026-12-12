# Replicon (de Almeida-Thouless type) stability of the RS saddle, m -> 0 (and for general m, tilted).
# Site observables: X = positive part of x~ (couples to Qhat^x), U = i*uhat (couples to Q^y).
# Thermal connected correlators at fixed (z,t):  C_XX = P m2 - (P m1)^2,  C_UU = Kcc/K - (Kc/K)^2,
#   C_XU = d<X>/dc = m1 * P * ( -a/sqrt(D) - Kc/K ).
# Replicon coefficients a=<C_XX^2>, b=<C_XU^2>, c=<C_UU^2>; linearised replica-symmetry-breaking map has
# eigenvalues  +-b +- sqrt(a c)  (x<->y symmetric / antisymmetric sectors).  RS stable iff lambda_AT = b + sqrt(ac) < 1.
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rs_quenched as R, rs_general_m as G

def replicon(v, m, Q):
    q1, q0, lam, mu, E, ph, nu, p = v
    d, w, _ = G.tilt(v, m, Q)
    z, wz, t, wt = Q
    D = q1 - q0
    a = (nu - np.sqrt(q0)*z[:, None])/np.sqrt(D)
    P = d['P']; m1 = d['m1']; m2 = d['m2']
    Cxx = P*m2 - (P*m1)**2
    Cuu = d['Kcc'] - d['Kc']**2
    Cxu = m1*P*(-a/np.sqrt(D) - d['Kc'])
    A = lambda f: np.sum(w*f)
    aa, bb, cc = A(Cxx**2), A(Cxu**2), A(Cuu**2)
    return aa, bb, cc, bb + np.sqrt(aa*cc)

if __name__ == '__main__':
    v = np.array([5.2049209083, 1.3905273741, 0.0661031328, 0.0106322155, 0.0, -0.5961767457, 1.8950303507, 0.3035061238])
    for N in [120, 200]:
        for m in [1e-9, 0.5, 2.0]:
            vv, ier, Lm, res = G.solve_m(m, v, N)
            x, w = R.quad(N); Q = (x, w, x, w)
            aa, bb, cc, lat = replicon(vv, m, Q)
            print('N=%d m=%g  a=%.8f b=%.8f c=%.8f  lambda_AT=%.8f' % (N, m, aa, bb, cc, lat))
