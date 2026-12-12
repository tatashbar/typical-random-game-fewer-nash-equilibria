import sys, warnings; warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rowmean import *
from numpy.polynomial.hermite_e import hermegauss
xs,ws=hermegauss(100); ws=ws/ws.sum()
def inner(S,kap,a,quenched):
    if quenched:
        f=lambda lam: np.sum(ws*np.logaddexp(norm.logcdf(S-kap*xs),lam-(S-kap*xs)**2/2))-lam*a
    else:
        St=S/np.sqrt(1+kap*kap)
        f=lambda lam: np.logaddexp(norm.logcdf(St),lam-St*St/2-0.5*np.log(1+kap*kap))-lam*a
    return optimize.minimize_scalar(f,bounds=(-30,30),method='bounded',options={'xatol':1e-11}).fun
def F(a,quenched):
    c=1-np.sqrt(1-a); cp=1/np.sqrt(1-a)-1
    def G(g):
        kap=g*np.sqrt(a)/(1-c); d=D_of(g,cp)
        r=optimize.minimize_scalar(lambda S:-inner(S,kap,a,quenched),bounds=(0,3),method='bounded',options={'xatol':1e-9})
        return a*d-r.fun
    r=optimize.minimize_scalar(lambda g:-G(g),bounds=(0.65,0.85),method='bounded',options={'xatol':1e-6})
    return -r.fun
for q in [False,True]:
    r=optimize.minimize_scalar(lambda a:-2*F(a,q),bounds=(0.25,0.40),method='bounded',options={'xatol':1e-5})
    print('quenched-in-row-sums' if q else 'annealed (check: 0.281644)', 'alpha %.5f rate %.10f'%(r.x,-r.fun),flush=True)
