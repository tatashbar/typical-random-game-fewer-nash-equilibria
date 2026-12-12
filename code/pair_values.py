# mpmath re-evaluation of the certified point of Section 3 (tilt moments, rho, v, nu, tau, exponent).
from mpmath import mp, mpf, exp, tanh, sqrt, asin, log, pi, npdf, ncdf, quad, diff, inf
mp.dps=30
al=mpf('0.32751149'); x=mpf('0.13121408'); la=mpf('0.0429258'); w=mpf('0.1491469'); t=mpf('0.7679491')
A=C=exp(la); k1=A-1; th=tanh(w)*sqrt(A*C); om=exp(la)
D=A*C-th**2; r0=th/sqrt(A*C); q=1+(2/pi)*asin(r0); Lam=-log(D)/2+log(q)
M=th/D+(2/pi)/sqrt(1-r0**2)/sqrt(A*C)/q; Q1=C/D+(2/pi)*r0/(q*sqrt(1-r0**2)*A)
kl=lambda B:(1-B)/(2*B)+log(B)/2
KLs=th*M-k1*Q1-Lam; rate=x*KLs+2*(al-x)*kl(om)
N2=x*Q1+(al-x)/om; rho=x*M/N2; v=x*Q1/N2
print(dict(D=D,r0=r0,Lam=Lam,M=M,Q1=Q1,KLs=KLs,kl=kl(om),rate=rate,N=N2,rho=rho,v=v,nu=sqrt(v-rho**2),tau=sqrt(1-v)))
def Phi2(a,b,r): s=sqrt(1-r*r); return quad(lambda z: npdf(z)*ncdf((b-r*z)/s),[-inf,a])
def G(r,tt,a,xx): return -a*tt*tt+xx*(-log(1-r*r)/2+r*tt*tt/(1+r))+2*(a-xx)*log(ncdf(tt*sqrt((1-r)/(1+r))))+(1-2*a+xx)*log(Phi2(tt,tt,r))
H=lambda a:-a*log(a)-(1-a)*log(1-a); comb=lambda a,xx: H(a)+a*H(xx/a)+(1-a)*H((a-xx)/(1-a))
g=G(rho,t,al,x); print("G",g,"value",2*comb(al,x)+2*(-2*al*log(2)+g-rate))
