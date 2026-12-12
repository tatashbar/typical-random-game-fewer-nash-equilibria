# Q2 (HEURISTIC, but a first-moment statement): the tilt of the row-sum law that carries E N.
# E N = E_R E[N|R,C];  ln E[N|R,C] ~ sum_i ln K(R_i) + sum_j ln K(C_j) + n*const at the saddle, so the
# empirical law of R that dominates E N is  dnu*/dgamma (z) = K(z)/E_gamma K(z), K at the ANNEALED saddle with q0 = 1:
#   K(z) = e^{ph} phi(a)/sqrt(q1-1) J(lam,0) + Phi(a),  a = (nu - z)/sqrt(q1-1).
# Here R_i = sum_j a_ij ~ N(0,1) (entries N(0,1/n)); in standard units (entries N(0,1)) this is R_i/sqrt(n).
import numpy as np
from scipy.special import log_ndtr, ndtr
q1, nu, p = 4.97219783799091290820, 1.77915695085856747272, 0.315915894334083690570
lam, E = 0.0635364691083438446838, 0.0
ph = 0.5*np.log(p); D = q1 - 1
lnJ = 0.5*np.log(2*np.pi/lam) + log_ndtr(0.0)
z = np.linspace(-12, 12, 200001); dz = z[1]-z[0]
gam = np.exp(-z**2/2)/np.sqrt(2*np.pi)
a = (nu - z)/np.sqrt(D)
w = np.exp(ph + lnJ - a**2/2)/np.sqrt(2*np.pi*D); b = ndtr(a); K = w + b
Z = np.sum(gam*K)*dz
rho = gam*K/Z                       # density of nu*
H = np.sum(rho*np.log(K/Z))*dz      # KL(nu*|gamma)
P = w/K
mean = np.sum(rho*z)*dz; var = np.sum(rho*z**2)*dz - mean**2
skew = np.sum(rho*(z-mean)**3)*dz/var**1.5
print('check: E_gamma K =', Z, ' 2[lam q1/2 - ph p + ln Z] + p(ln p - 1) =', 2*(lam*q1/2 - ph*p + np.log(Z)) + p*(np.log(p)-1), '(beta 0.2816443825)')
print('nu*: mean %.6f  var %.6f  sd %.6f  skew %.4f' % (mean, var, np.sqrt(var), skew))
print('KL(nu*|N(0,1)) per strategy H = %.8f ; total cost for both players 2H = %.8f' % (H, 2*H))
print('support prob under nu*: %.6f (p=%.6f); under gamma: %.6f' % (np.sum(rho*P)*dz, p, np.sum(gam*P)*dz))
for zz in [-2, -1, 0, 1, 2, 3]:
    i = np.argmin(abs(z-zz)); print('  R=%+.0f: density ratio nu*/gamma = %.4f, P(in support | R) = %.4f' % (zz, K[i]/Z, P[i]))
# mean quality of support strategies vs all strategies under nu*
ms = np.sum(rho*P*z)/np.sum(rho*P); mo = np.sum(rho*(1-P)*z)/np.sum(rho*(1-P))
print('under nu*: mean R of support strategies %.4f, of unused strategies %.4f' % (ms, mo))
