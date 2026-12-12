"""Certified (ball arithmetic, python-flint/arb) check that the pair exponent at one explicit point exceeds 2*beta.
Lower bound: gamma >= 2 comb + 2 [ -2 al log2 + G(rho,t,t) - rate ]  for any feasible tilt (Cramer lower bound)
The upper bound on beta comes from beta_cert.py.
Both rest on Proposition 10 (pair identity) and Lemma 11 (determinant factor, lower bound) of the paper.
All comparisons that discard a box are made between arb balls; floats are used only to order the work queue."""
from flint import arb, acb, ctx
ctx.prec=120
PI=arb.pi(); LOG2=arb(2).log(); SQ2=arb(2).sqrt()
def Phi(x): return (-x/SQ2).erfc()/2
def logPhi(x): return Phi(x).log()
def H(a): return -a*a.log()-(1-a)*(1-a).log()
def comb(a1,a2,x): return H(a1)+a1*H(x/a1)+(1-a1)*H((a2-x)/(1-a1))
def Phi2_lower(t1,t2,r,L=30):
    s=(1-r*r).sqrt()
    f=lambda z,_: (-(z*z)/2).exp()/(2*PI).sqrt()*(-((t2-r*z)/s)/acb(2).sqrt()).erfc()/2
    I=acb.integral(f,acb(-L),acb(t1),rel_tol=arb(2)**-60)
    return I.real   # integrand >0, tail over (-inf,-L) dropped => lower bound
# point (rationals near the float optimiser)
al=arb('0.32751149'); x=arb('0.13121408')
la=lc=lap=lcp=arb('0.0429258'); w=arb('0.1491469'); t=arb('0.7679491')
A=la.exp();C=lc.exp(); a=A-1;c=C-1; th=w.tanh()*(A*C).sqrt()
D=A*C-th*th; r0=th/(A*C).sqrt(); q=1+(2/PI)*r0.asin()
Lam=-D.log()/2+q.log()
dth=th/D+(2/PI)/(1-r0*r0).sqrt()/(A*C).sqrt()/q
da=-C/(2*D)+(2/PI)/(1-r0*r0).sqrt()*(-r0/(2*A))/q
dc=-A/(2*D)+(2/PI)/(1-r0*r0).sqrt()*(-r0/(2*C))/q
M=dth;Q1=-2*da;Q2=-2*dc
Ap=lap.exp();Cp=lcp.exp()
kl=lambda B:-(B-1)/(2*B)+B.log()/2
rate=x*(th*M-a*Q1/2-c*Q2/2-Lam)+(al-x)*kl(Ap)+(al-x)*kl(Cp)
rho=x*M/((x*Q1+(al-x)/Ap)*(x*Q2+(al-x)/Cp)).sqrt()
s2=1-rho*rho; s=s2.sqrt()
G=-al*t*t + x*(-s2.log()/2-(2*rho*rho*t*t-2*rho*t*t)/(2*s2)) + 2*(al-x)*logPhi((t-rho*t)/s) + (1-2*al+x)*Phi2_lower(t,t,rho).log()
psiA=-2*al*LOG2+G-rate
gam_lo=2*comb(al,al,x)+2*psiA
print("rho",rho,"rate",rate)
print("gamma lower bound (ball):",gam_lo, " lower endpoint:", gam_lo.lower())
# The upper bound beta <= 0.28164439 is certified in beta_cert.py (exact boxes, arb comparisons only).
beta_upper=arb('0.28164439')
print("margin gamma_lo - 2*beta_upper =",(gam_lo-2*beta_upper).lower(), " positive:", (gam_lo-2*beta_upper)>0)
