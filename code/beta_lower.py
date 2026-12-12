# beta in closed form (Lemma "Closed form of beta"): beta = 2 log(Phi(sqrt(2/pi)) + exp(-1/pi)/2),
# attained at s* = sqrt(2/pi), alpha* = e^{-1/pi}/(2 Phi(s*) + e^{-1/pi}). Evaluated in 120-bit ball arithmetic,
# together with the bracket g(a,u) = H(a) - a log2 + (1-a) log Phi(u) - a u^2/2 at the rounded optimum as a check.
from flint import arb, ctx
ctx.prec = 120
s = (2/arb.pi()).sqrt()
Phi = lambda x: (1 + (x/arb(2).sqrt()).erf())/2
beta = 2*(Phi(s) + (-1/arb.pi()).exp()/2).log()
alpha = (-1/arb.pi()).exp()/(2*Phi(s) + (-1/arb.pi()).exp())
print("beta  =", beta); print("alpha* =", alpha)
assert beta > arb('0.2816443') and beta < arb('0.28164439')
a = arb('0.31591589'); u = arb('0.79788457')
H = -a*a.log() - (1-a)*(1-a).log()
g = H - a*arb(2).log() + (1-a)*Phi(u).log() - a*u*u/2
print("2g at the rounded optimum =", 2*g)
assert 2*g <= beta
print("0.2816443 <= beta <= 0.28164439: certified")
