"""(Superseded by certcond_v2.py / certcond_tight.py / certcond_sharp.py.) Upper bound s_cond <= TARGET = 0.2805 < beta (ball arithmetic, python-flint/arb).
s_cond = lim (1/n) log E[N | row sums of A, column sums of B]  (Section 4 of the paper).
Parts: (I) Chernoff lower bound I_c on the rate of r = m2/m1^2 outside the window [1.50,1.65];
(II) annealed 2-D bounds (B) and (C); (III) tau-range via Jensen; (IV) window part (A) by 2-D branch and bound."""
from flint import arb, acb, ctx
import heapq, time
ctx.prec=80
TARGET=arb('0.2805'); RA=arb('1.50'); RB=arb('1.65'); AL1=arb('0.293'); AL2=arb('0.339')
PI=arb.pi(); LOG2=arb(2).log(); SQ2=arb(2).sqrt(); C0=(2*PI).log()/2-LOG2
def Phi(x): return (-x/SQ2).erfc()/2
def logPhi(x):
    if x.rad()==0: return Phi(x).log()
    lo=arb(x.lower()); hi=arb(x.upper())   # Phi increasing: enclose by endpoints
    return Phi(lo).log().union(Phi(hi).log())
def PhiI(x):
    if x.rad()==0: return Phi(x)
    return Phi(arb(x.lower())).union(Phi(arb(x.upper())))
import math
def up(v):
    u=float(v.upper()); return u if math.isfinite(u) else float('inf')
def Lam(th,eta):
    s=1-2*eta; return -s.log()/2+LOG2+logPhi(th/s.sqrt())+th*th/(2*s)
out={}
# ---------- (I) rate bounds
th,eta=arb('-0.3976191'),arb('0.1547730')
I_hi=-th*th/(4*eta*RB)-Lam(th,eta)
from scipy.optimize import minimize
import numpy as np
from scipy.special import log_ndtr
def Lf(t,e): s=1-2*e; return -0.5*np.log(s)+np.log(2)+log_ndtr(t/np.sqrt(s))+t*t/(2*s)
def cell_tilt(a,b,ra=1.5):
    f=lambda p: -(min(p[0]*a+p[1]*ra*a*a, p[0]*b+p[1]*ra*b*b)-Lf(p[0],p[1])) if p[1]<=0 else 1e3
    best=None
    for st in [[1,-1],[3,-2],[-1,-0.5],[0.5,-0.2],[0.4,-1e-3],[-0.6,-1e-3]]:
        r=minimize(f,st,method='Nelder-Mead',options={'xatol':1e-12,'fatol':1e-15,'maxiter':5000})
        if best is None or r.fun<best.fun: best=r
    return best.x
edges=[arb(6)/10+arb(i)/100 for i in range(41)]   # m1 cells [0.60,1.00]
I_lo=None; cellrates=[]
for i in range(40):
    a,b=edges[i],edges[i+1]; tt,ee=[arb(repr(float(v))) for v in cell_tilt(float(a.mid()),float(b.mid()))]
    ee=-abs(ee); assert ee<=0   # concave in m1, so the minimum over the cell is at an endpoint
    v1=tt*a+ee*RA*a*a; v2=tt*b+ee*RA*b*b
    lo=(v1 if v1.upper()<v2.lower() else v2) if (v1.upper()<v2.lower() or v2.upper()<v1.lower()) else None
    m=v1.lower() if v1.lower()<v2.lower() else v2.lower()
    r=arb(m)-Lam(tt,ee)
    cellrates.append(float(r.lower()))
    I_lo=r.lower() if I_lo is None or r.lower()<I_lo else I_lo
# tails of m1: P(m1>=1) and P(m1<=0.6)
tu=arb('0.481'); I_t1=tu*1-Lam(tu,arb(0)); tl=arb('-0.66'); I_t2=tl*arb('0.6')-Lam(tl,arb(0))
Ic=min(float(I_hi.lower()),float(I_lo),float(I_t1.lower()),float(I_t2.lower()))
print("cell rates min/argmin",min(cellrates),cellrates.index(min(cellrates)));print("I_hi",I_hi,"I_lo cells",I_lo,"tails",I_t1,I_t2,"=> I_c >=",Ic,flush=True)
Icert=arb('0.0039')
assert Ic>=float(Icert.upper())
# ---------- (II) annealed 2-D: g(al,t) = H(al) - al log2 - al t^2/2 + (1-al) log Phi(t)
def H(a): return -a*a.log()-(1-a)*(1-a).log()
def gbox(alo,ahi,tlo,thi,pen):
    A=arb((alo+ahi)/2,(ahi-alo)/2); T=arb((tlo+thi)/2,(thi-tlo)/2)
    return 2*(H(A)-A*LOG2-A*T*T/2+(1-A)*logPhi(T)-A*pen)
def bnb(f,box0,thr,maxb=500000):
    work=[(-up(f(*box0)),box0)]; nb=0
    while work:
        nu,b=heapq.heappop(work)
        if -nu<=thr: continue
        nb+=1
        if nb>maxb: return False,nb,-nu
        alo,ahi,tlo,thi=b
        if (ahi-alo)*8>(thi-tlo): m=(alo+ahi)/2; kids=[(alo,m,tlo,thi),(m,ahi,tlo,thi)]
        else: m=(tlo+thi)/2; kids=[(alo,ahi,tlo,m),(alo,ahi,m,thi)]
        for k in kids:
            u=up(f(*k))
            if u>thr: heapq.heappush(work,(-u,k))
    return True,nb,None
thr=float(TARGET.lower())
fC=lambda a,b,c,d: gbox(arb(a),arb(b),arb(c),arb(d),arb(0))
fB=lambda a,b,c,d: gbox(arb(a),arb(b),arb(c),arb(d),Icert)
okC1=bnb(fC,(1e-4,0.293,-4.0,12.0),thr); okC2=bnb(fC,(0.339,0.999,-4.0,12.0),thr)
okB=bnb(fB,(0.293,0.339,-4.0,12.0),thr)
print("(C) al<0.293:",okC1," (C) al>0.339:",okC2," (B):",okB,flush=True)
# ---------- (III) tau range: J(u)=2 log(Phi(u)+exp(-u^2/2)/2) <= TARGET outside [U1,U2]
U1,U2=0.738,0.860
fJ=lambda a,b,c,d: 2*(PhiI(arb((c+d)/2,(d-c)/2))+(-(arb((c+d)/2,(d-c)/2))**2/2).exp()/2).log()
okJ1=bnb(fJ,(0,1e-15,-6.0,U1),thr); okJ2=bnb(fJ,(0,1e-15,U2,10.0),thr)
print("(III) J<=target on [-6,U1] and [U2,10]:",okJ1,okJ2,flush=True)
# ---------- (IV) window part: Psi~(s,tau) = E_rho log(Phi(z)+e^{lam(s)} phi(z)), z=tau-s rho, lam(s)=C0+log(1+s^2)/2
S_LO=float((AL1/(RB-AL1)).sqrt().lower()); S_HI=float((AL2/(RA-AL2)).sqrt().upper())
T_LO=U1*float((1+arb(S_LO)**2).sqrt().lower()); T_HI=U2*float((1+arb(S_HI)**2).sqrt().upper())
print("window domain s in",S_LO,S_HI," tau in",T_LO,T_HI,flush=True)
ctx.prec=64
L=10; SQ2c=acb(2).sqrt(); SQ2PIc=(2*acb.pi()).sqrt()
def integrals(s,tau):
    lam=arb(C0)+(1+arb(s)**2).log()/2; el=acb(lam.exp())
    def base(x):
        z=acb(tau)-acb(s)*x
        Phi_=(-z/SQ2c).erfc()/2; ph=(-z*z/2).exp()/SQ2PIc; w=(-x*x/2).exp()/SQ2PIc
        D=Phi_+el*ph; return z,ph,w,D
    def fv(x,an):
        z,ph,w,D=base(x)
        if an and not D.real>0: return acb('nan')
        return w*D.log()
    def fz(x,an):
        z,ph,w,D=base(x); return w*ph*(1-el*z)/D
    def frz(x,an):
        z,ph,w,D=base(x); return x*w*ph*(1-el*z)/D
    def fl(x,an):
        z,ph,w,D=base(x); return w*el*ph/D
    tol=arb(2)**-36
    V=acb.integral(fv,-L,L,rel_tol=tol).real; Gz=acb.integral(fz,-L,L,rel_tol=tol).real
    Grz=acb.integral(frz,-L,L,rel_tol=tol).real; Gl=acb.integral(fl,-L,L,rel_tol=tol).real
    return lam,V,Gz,Grz,Gl
# tail bounds beyond |rho|>L
tailP=2*Phi(arb(-L))
Fmax=(1+arb('1.5')/(2*PI).sqrt()).log()   # e^lam<=1.5 on the domain
Tm=max(abs(T_LO),abs(T_HI)); Sm=S_HI
# crude tail for gradients: E[(1+|rho|)(K0+Tm+Sm|rho|); |rho|>L] <= tailP*(..)*L^2 (very crude, tiny)
tailG=tailP*(1+L)*(arb('1.5')+Tm+Sm*L)*10
# global Hessian bounds: |F_zz|<=P(z)=2z^2+4|z|+4.75, |F_zl|<=1.5+2|z|, F_ll<=1/4, |z|<=Tm+Sm|rho|
from math import gamma, sqrt, pi
def Eabs(m): return 2**(m/2)*gamma((m+1)/2)/sqrt(pi)
def Epoly(j,coef): # E |rho|^j * sum_p coef[p] (Tm+Sm|rho|)^p  (float, then inflated)
    from math import comb
    tot=0
    for p,c in enumerate(coef):
        for q in range(p+1): tot+=c*comb(p,q)*Tm**(p-q)*Sm**q*Eabs(j+q)
    return tot
P=[4.75,4,2]; Fzl=[1.5,2]
cp=Sm/(1+0.0); cpp=1.0
Mtt=Epoly(0,P); Mst=Epoly(1,P)+cp*Epoly(0,Fzl); Mss=Epoly(2,P)+2*cp*Epoly(1,Fzl)+cp*cp/4+cpp
Mtt,Mst,Mss=[1.01*v for v in (Mtt,Mst,Mss)]
print("Hessian bounds",Mtt,Mst,Mss,flush=True)
thrA=float((TARGET/2).lower())
def boxUB(s0,s1,t0,t1):
    sc=(s0+s1)/2; tc=(t0+t1)/2; hs=(s1-s0)/2; ht=(t1-t0)/2
    lam,V,Gz,Grz,Gl=integrals(sc,tc)
    cps=sc/(1+sc*sc)
    gs=abs(-Grz+cps*Gl)+tailG; gt=abs(Gz)+tailG
    ub=V.upper()+(tailP*Fmax).upper()+gs.upper()*hs+gt.upper()*ht+0.5*(Mss*hs*hs+2*Mst*hs*ht+Mtt*ht*ht)
    ub=float(ub); return ub if math.isfinite(ub) else float('inf')
t0=time.time()
work=[]; nb=0; maxub=-1
init=(S_LO,S_HI,T_LO,T_HI)
stack=[init]; okA=True; leaves=0
while stack:
    b=stack.pop(); u=boxUB(*b); nb+=1
    if u<=thrA:
        leaves+=1; maxub=max(maxub,u); continue
    s0,s1,ta,tb=b
    if (s1-s0)<1e-6 and (tb-ta)<1e-6: okA=False; print("FAIL box",b,u); break
    if (s1-s0)*2>(tb-ta): m=(s0+s1)/2; stack+= [(s0,m,ta,tb),(m,s1,ta,tb)]
    else: m=(ta+tb)/2; stack+=[(s0,s1,ta,m),(s0,s1,m,tb)]
print("(IV) window part certified:",okA,"boxes evaluated",nb,"leaves",leaves,"time",round(time.time()-t0,1),"max leaf bound",maxub,"vs",thrA,flush=True)
