# Conditional first moment given the row means of A (and column means of B).
# Heuristic exponents (Kac-Rice, subexponential determinant factors dropped).
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm
lphit=lambda x:-x*x/2            # log of e^{-x^2/2}; (2pi)^{-1/2} absorbed in normalisation
H=lambda a:-a*np.log(a)-(1-a)*np.log(1-a)

def logZ(l1,l2,a):
    f=lambda g:np.exp(l1*g+l2*g*g-g*g/2)/np.sqrt(2*np.pi)
    v,_=integrate.quad(f,a,np.inf,limit=200); return np.log(v)
def D_of(gam,cp):
    # sup_{x2} inf_{l1,l2} [logZ - l1 x1 - l2 x2], x1 = gam*sqrt(x2), threshold a=-cp*x1
    def inner(x2):
        x1=gam*np.sqrt(x2); a=-cp*x1
        obj=lambda l: logZ(l[0],l[1],a)-l[0]*x1-l[1]*x2
        r=optimize.minimize(obj,[0.0,0.0],method='Nelder-Mead',options={'xatol':1e-9,'fatol':1e-12,'maxiter':4000})
        return r.fun
    r=optimize.minimize_scalar(lambda x2:-inner(x2),bounds=(0.05,5),method='bounded',options={'xatol':1e-7})
    return -r.fun
if __name__=='__main__':
    a=0.31591592294402454
    c=1-np.sqrt(1-a); cp=1/np.sqrt(1-a)-1
    print('c',c,'cp',cp)
    for gam in [0.7,0.75,0.7979,0.85,0.9]:
        kap=gam*np.sqrt(a)/(1-c)
        d=D_of(gam,cp); print('gam %.4f D %.6f  D-0.5log(1+k^2) %.6f  (target -log2=%.6f)'%(gam,d,d-0.5*np.log(1+kap*kap),-np.log(2)))
