# Independent check of the pair-exponent certificate (cert.py).
# Part 1: recompute the pair exponent at the given point with mpmath, computing the tilt moments by direct
# 2-D quadrature (not the closed form). (The upper bound on beta is certified separately in beta_cert.py.)
import mpmath as mp
mp.mp.dps=30
al=mp.mpf('0.32751149'); x=mp.mpf('0.13121408'); la=mp.mpf('0.0429258'); w=mp.mpf('0.1491469'); t=mp.mpf('0.7679491')
A=mp.e**la; C=A; a=A-1; c=C-1; th=mp.tanh(w)*mp.sqrt(A*C)
phi=lambda z: mp.e**(-z*z/2)/mp.sqrt(2*mp.pi)
def Ef(f):  # E[f(g,h) exp(th|gh| - a g^2/2 - c h^2/2)], g,h iid N(0,1); integrate over quadrant x4
    return 4*mp.quad(lambda g,h: f(g,h)*mp.e**(th*g*h-a*g*g/2-c*h*h/2)*phi(g)*phi(h),[0,mp.inf],[0,mp.inf])
Z=Ef(lambda g,h:1); Lam=mp.log(Z)
M=Ef(lambda g,h:g*h)/Z; Q1=Ef(lambda g,h:g*g)/Z; Q2=Q1
Lam_cf=-mp.log(A*C-th*th)/2+mp.log(1+2/mp.pi*mp.asin(th/mp.sqrt(A*C)))
print('Lambda quad %s closed form %s'%(mp.nstr(Lam,20),mp.nstr(Lam_cf,20)))
kl=lambda B:(1/B-1+mp.log(B))/2
KLsh=th*M-a*Q1/2-c*Q2/2-Lam
rate=x*KLsh+2*(al-x)*kl(A)
rho=x*M/mp.sqrt((x*Q1+(al-x)/A)*(x*Q2+(al-x)/C))
s2=1-rho*rho; s=mp.sqrt(s2)
Phi=lambda z: mp.ncdf(z)
Phi2=mp.quad(lambda z: phi(z)*Phi((t-rho*z)/s),[-mp.inf,t])
logL=-mp.log(s2)/2-(2*t*t-2*rho*t*t)/(2*s2)+t*t
G=-al*t*t+x*logL+2*(al-x)*mp.log(Phi((t-rho*t)/s))+(1-2*al+x)*mp.log(Phi2)
H=lambda p:-p*mp.log(p)-(1-p)*mp.log(1-p)
comb=H(al)+al*H(x/al)+(1-al)*H((al-x)/(1-al))
psiA=-2*al*mp.log(2)+G-rate
gam=2*comb+2*psiA
print('rho',mp.nstr(rho,15),'rate',mp.nstr(rate,15))
print('gamma at point (mpmath, independent):',mp.nstr(gam,18))
