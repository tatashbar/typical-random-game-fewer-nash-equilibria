"""Exact Kac-Rice representation of P(both A-halves hold) for two support pairs, estimated by MC.
q = 2^{2-k1-k2} E_{u1,u2,T1,T2}[ W * V1 V2 /(c_{k1-1} c_{k2-1}) ]
u_s uniform direction in positive orthant of R^{J_s}; T_s ~ N(0,1/k_s);
W = prod over rows of density ratio / inequality probs; V_s=|det A_{I_sJ_s}|/(|T_s| sqrt k_s) with rows sampled
conditionally on the constraints (equalities and, for rows in one I only, the other inequality)."""
import numpy as np
from scipy.stats import norm, truncnorm
from scipy.special import gammaln
def Echi(j): return np.sqrt(2)*np.exp(gammaln((j+1)/2)-gammaln(j/2))
def cprod(k): return np.prod([Echi(j) for j in range(1,k)]) if k>1 else 1.0
from scipy.stats import multivariate_normal
def Phi2(x,y,r): return multivariate_normal(mean=[0,0],cov=[[1,r],[r,1]]).cdf([x,y])
def q_exact(n,I1,J1,I2,J2,N,rng):
    k1,k2=len(I1),len(I2); S1,S2=set(I1),set(I2)
    c1,c2=cprod(k1),cprod(k2)
    both=[i for i in range(n) if i in S1 and i in S2]; only1=[i for i in I1 if i not in S2]; only2=[i for i in I2 if i not in S1]
    out=n-len(set(I1)|S2)
    acc=np.zeros(N)
    for it in range(N):
        g=np.zeros(n);g[J1]=np.abs(rng.standard_normal(k1)); u1=g/np.linalg.norm(g)
        h=np.zeros(n);h[J2]=np.abs(rng.standard_normal(k2)); u2=h/np.linalg.norm(h)
        r=u1@u2; T1=rng.standard_normal()/np.sqrt(k1); T2=rng.standard_normal()/np.sqrt(k2)
        rows=np.zeros((n,n)); W=1.0
        if r>1-1e-12:
            # same direction (J1=J2, u1=u2): only possible measure-zero unless... treat W=0 when constraints conflict
            acc[it]=0; continue
        s=np.sqrt(1-r*r); e=(u2-r*u1); e/=np.linalg.norm(e)
        for i in both:
            W*=np.exp(-(r*r*T1*T1-2*r*T1*T2+r*r*T2*T2)/(2*s*s))/s
            z=rng.standard_normal(n); z-= (z@u1)*u1+(z@e)*e
            # r.u1=T1, r.u2=T2 -> along e: (T2-r*T1)/s
            rows[i]=z+T1*u1+((T2-r*T1)/s)*e
        for i in only1:
            m=(T2-r*T1)/s; W*=norm.cdf(m)
            z=rng.standard_normal(n); z-=(z@u1)*u1+(z@e)*e
            zeta=truncnorm.rvs(-np.inf,m,random_state=rng)
            rows[i]=z+T1*u1+zeta*e
        e2=(u1-r*u2); e2/=np.linalg.norm(e2)
        for i in only2:
            m=(T1-r*T2)/s; W*=norm.cdf(m)
            z=rng.standard_normal(n); z-=(z@u2)*u2+(z@e2)*e2
            zeta=truncnorm.rvs(-np.inf,m,random_state=rng)
            rows[i]=z+T2*u2+zeta*e2
        if out: W*=Phi2(T1,T2,r)**out
        D1=abs(np.linalg.det(rows[np.ix_(I1,J1)])); D2=abs(np.linalg.det(rows[np.ix_(I2,J2)]))
        V1=D1/(abs(T1)*np.sqrt(k1)); V2=D2/(abs(T2)*np.sqrt(k2))
        acc[it]=W*V1*V2/(c1*c2)
    f=2.0**(2-k1-k2)
    return f*acc.mean(), f*acc.std()/np.sqrt(N)
def _event(A,I,J):
    M=np.zeros((len(I)+1,len(J)+1)); M[:len(I),:len(J)]=A[np.ix_(I,J)]; M[:len(I),-1]=-1; M[-1,:len(J)]=1
    rhs=np.zeros(len(I)+1); rhs[-1]=1
    sol=np.linalg.solve(M,rhs); y,v=sol[:-1],sol[-1]
    if np.any(y<=0): return False
    out=[i for i in range(A.shape[0]) if i not in I]
    return not (out and np.max(A[np.ix_(out,J)]@y)>=v)
def direct_mc(n,I1,J1,I2,J2,N,rng):
    c=0
    for _ in range(N):
        A=rng.standard_normal((n,n)); c+=_event(A,I1,J1) and _event(A,I2,J2)
    p=c/N; return p, np.sqrt(p*(1-p)/N)
if __name__=="__main__":
    rng=np.random.default_rng(1)
    cases=[(3,[0,1],[0,1],[1,2],[1,2]),(3,[0,1],[0,1],[0,2],[1,2]),(4,[0,1],[0,1],[0,1],[1,2]),(4,[0,1],[0,1],[1,2],[1,2]),(4,[0,1,2],[0,1,2],[1,2],[2,3]),(3,[0],[0],[1,2],[0,1])]
    for c in cases:
        print(c,"direct MC (mean, se)",direct_mc(*c,200000,rng),"KR identity (mean, se)",q_exact(*c,40000,rng),flush=True)
