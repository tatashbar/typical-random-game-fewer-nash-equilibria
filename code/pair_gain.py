# Heuristic 2-replica exponent at random support overlap (A-side).
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.optimize import minimize
a=0.31591592294402454; s0=np.sqrt(2/np.pi)
def Phi2(s,t,c): return multivariate_normal(mean=[0,0],cov=[[1,c],[c,1]]).cdf([s,t])
def rows(s,t,c):
    # per-n log of pair row factor minus product of single row factors
    o=(1-a)**2*(np.log(Phi2(s,t,c))-norm.logcdf(s)-norm.logcdf(t))
    x=a*(1-a)*(norm.logcdf((t-c*s)/np.sqrt(1-c*c))-norm.logcdf(t)+norm.logcdf((s-c*t)/np.sqrt(1-c*c))-norm.logcdf(s))
    d=a*a*(-0.5*np.log(1-c*c)-(s*s+t*t-2*c*s*t)/(2*(1-c*c))+(s*s+t*t)/2)
    return o+x+d
c0=a*2/np.pi
for c in [0.0,0.05,0.1,c0,0.3]:
    print('c=%.4f gain/n at s=t=s*: %.3e'%(c,rows(s0,s0,c)))
