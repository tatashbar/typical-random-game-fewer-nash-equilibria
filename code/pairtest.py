# Direct Monte Carlo of P(both A-halves hold) for two support pairs, next to the pair formula WITHOUT the
# determinant factor R (column "formula"). The two columns are not expected to agree: their ratio is E[R] for that
# configuration. The exact identity, with R included, is checked in kr_exact.py.
import numpy as np, sys
from scipy.stats import norm, multivariate_normal
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def event(A,I,J):
    M=np.zeros((len(I)+1,len(J)+1)); M[:len(I),:len(J)]=A[np.ix_(I,J)]; M[:len(I),-1]=-1; M[-1,:len(J)]=1
    rhs=np.zeros(len(I)+1); rhs[-1]=1
    sol=np.linalg.solve(M,rhs); y,v=sol[:-1],sol[-1]
    if np.any(y<=0): return False
    out=[i for i in range(A.shape[0]) if i not in I]
    if out and np.max(A[np.ix_(out,J)]@y)>=v: return False
    return True
def mc(n,I1,J1,I2,J2,N):
    c=0
    for _ in range(N):
        A=rng.standard_normal((n,n))
        if event(A,I1,J1) and event(A,I2,J2): c+=1
    return c/N, np.sqrt(c)/N
def Phi2(x,y,r):
    # bivariate normal cdf vectorized via owen? use scipy per sample (slow) -> numeric
    return np.array([multivariate_normal(mean=[0,0],cov=[[1,ri],[ri,1]]).cdf([xi,yi]) for xi,yi,ri in zip(x,y,r)])
def formula(n,I1,J1,I2,J2,N):
    k1,k2=len(I1),len(I2); m=sorted(set(J1)|set(J2))
    g=np.abs(rng.standard_normal((N,n))); h=np.abs(rng.standard_normal((N,n)))
    mask1=np.zeros(n);mask1[J1]=1; mask2=np.zeros(n);mask2[J2]=1
    u1=g*mask1; u1/=np.linalg.norm(u1,axis=1)[:,None]; u2=h*mask2; u2/=np.linalg.norm(u2,axis=1)[:,None]
    r=np.sum(u1*u2,axis=1); s=np.sqrt(1-r*r)
    T1=rng.standard_normal(N)/np.sqrt(k1); T2=rng.standard_normal(N)/np.sqrt(k2)
    a=len(set(I1)&set(I2)); e1=k1-a; e2=k2-a; o=n-k1-k2+a
    val=np.ones(N)
    if a: val*= ( np.exp(-(r*r*T1*T1-2*r*T1*T2+r*r*T2*T2)/(2*s*s))/s )**a
    if e1: val*=norm.cdf((T2-r*T1)/s)**e1
    if e2: val*=norm.cdf((T1-r*T2)/s)**e2
    if o: val*=Phi2(T1,T2,r)**o
    return 2.0**(2-k1-k2)*val.mean(), 2.0**(2-k1-k2)*val.std()/np.sqrt(N)
cases=[(3,[0,1],[0,1],[1,2],[1,2]),(3,[0,1],[0,1],[0,2],[1,2]),(4,[0,1],[0,1],[0,1],[1,2]),(4,[0,1],[0,1],[1,2],[1,2]),(4,[0,1,2],[0,1,2],[1,2],[2,3]),(3,[0],[0],[1,2],[0,1])]
for c in cases:
    print(c, "MC",mc(*c,200000),"formula",formula(*c,20000))
