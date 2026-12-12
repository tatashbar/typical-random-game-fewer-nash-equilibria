# Check Proposition 25 of the paper (polar form; equality at t=0) against Monte Carlo of P(E_A(I,J) | R).
import numpy as np, math
from scipy import integrate
from scipy.stats import norm
rng=np.random.default_rng(1)
def Echi(d): return math.sqrt(2)*math.exp(math.lgamma((d+1)/2)-math.lgamma(d/2))
def K(k,n):
    c=np.prod([Echi(d) for d in range(1,k)]) if k>1 else 1.0
    S=2*math.pi**(k/2)/math.gamma(k/2)
    return math.sqrt(k)*c*math.sqrt(1-k/n)*S*2.0**(-k)
def bound(k,n,t,ng=200000):
    a=k/n; g=np.abs(rng.standard_normal((ng,k))); r=(g**2).mean(1)/g.mean(1)**2
    sig=np.sqrt(a/(r-a)); tI,tO=t[:k],t[k:]
    def inner(s):
        f=lambda tau: np.exp(norm.logpdf(tau-s*tI).sum()+norm.logcdf(tau-s*tO).sum())
        return integrate.quad(f,-12,12,limit=200)[0]
    # integrate over sigma via binning (inner smooth in sigma)
    qs=np.quantile(sig,np.linspace(0,1,41)); vals=[]
    for lo,hi in zip(qs[:-1],qs[1:]):
        m=(sig>=lo)&(sig<=hi); sm=sig[m]; w=(1+sm**2)**(k/2)
        vals.append(w.mean()*m.mean()*inner(np.median(sm)))
    return K(k,n)*sum(vals)
def mc(k,n,t,N=2000000):
    mu=t/np.sqrt(n); cnt=0
    for _ in range(N//20000):
        Z=rng.standard_normal((20000,n,n)); Z-=Z.mean(2,keepdims=True)  # rows of N(0, I-11^T/n)
        A=Z[:,:,:k]+mu[None,:,None]
        M=A[:,:k,:]; z=np.linalg.solve(M,np.ones((20000,k,1)))[...,0]
        s=z.sum(1); pos=(z>0).all(1); neg=(z<0).all(1)
        out=np.einsum('bij,bj->bi',A[:,k:,:],z)
        ok=np.where(pos,(out<1).all(1),False)|np.where(neg,(out>1).all(1),False)
        cnt+=ok.sum()
    p=cnt/N; return p, math.sqrt(p*(1-p)/N)
for (k,n,t) in [(2,5,np.zeros(5)),(3,6,np.zeros(6)),(2,5,np.array([1.0,-0.5,0.3,1.5,-1.0])),(3,6,np.array([0.8,0.2,-1.2,0.5,-0.4,1.1]))]:
    b=bound(k,n,t); p,se=mc(k,n,t)
    print(k,n,'t=0' if not t.any() else 't!=0','bound %.5f  MC %.5f +- %.5f  ratio %.3f'%(b,p,se,p/b),flush=True)
