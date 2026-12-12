# Independent rigorous upper bound on beta (McLennan-Berg rate), python-flint ball arithmetic.
# beta = sup_{al,s} g(al,s), g = 2[H(al) - al log2 + (1-al) log Phi(s) - al s^2/2].
# Reduction (analytic): log Phi <= 0 gives g <= 2H(al) <= 2H(0.01) < 0.12 for al <= 0.01, and
# g <= 2[H(al) - al log 2] < 0 for al >= 0.99. For al in [0.01,0.99], s -> g is strictly concave, d/ds g at s=0 is
# 2(1-al)phi(0)/Phi(0) > 0 and at s=3 is 2[(1-al)phi(3)/Phi(3) - 3 al] <= 2[0.00444 - 0.03] < 0, so sup_s is in (0,3).
# On [0.01,0.99]x[0,3]: branch and bound with the centred (mean-value) form g(box) in g(c) + grad(box).(box-c).
# Box endpoints are floats (dyadic rationals); boxes are entered as exact balls and every discard is an arb comparison.
from flint import arb, ctx
import heapq
ctx.prec=100
LOG2=arb(2).log(); SQ2=arb(2).sqrt(); SQ2PI=(2*arb.pi()).sqrt()
Phi=lambda x:(-x/SQ2).erfc()/2
phi=lambda x:(-(x*x)/2).exp()/SQ2PI
H=lambda a:-a*a.log()-(1-a)*(1-a).log()
def g(a,s): return 2*(H(a)-a*LOG2+(1-a)*Phi(s).log()-a*s*s/2)
def ga(a,s): return 2*(((1-a)/a).log()-LOG2-Phi(s).log()-s*s/2)
def gs(a,s): return 2*((1-a)*phi(s)/Phi(s)-a*s)
def ball(lo,hi): return arb(lo).union(arb(hi))   # exact enclosure of [lo,hi] (lo, hi are floats, hence dyadic)
def ub(b):
    alo,ahi,slo,shi=b
    A=ball(alo,ahi); S=ball(slo,shi); ac=arb(alo)/2+arb(ahi)/2; sc=arb(slo)/2+arb(shi)/2   # any point of the box works in the centred form
    cf=g(ac,sc)+ga(A,S)*(A-ac)+gs(A,S)*(S-sc)
    direct=g(A,S)
    return min(cf.upper(),direct.upper())
target=arb('0.28164439')
work=[(0.0,(0.01,0.99,0.0,3.0))]; nb=0; maxleft=None
while work:
    _,b=heapq.heappop(work)
    u=ub(b)
    if u<=target.lower(): continue
    nb+=1
    if nb>200000: print('FAILED, ub',u); break
    alo,ahi,slo,shi=b
    if (ahi-alo)*3>(shi-slo): m=(alo+ahi)/2; kids=[(alo,m,slo,shi),(m,ahi,slo,shi)]
    else: m=(slo+shi)/2; kids=[(alo,ahi,slo,m),(alo,ahi,m,shi)]
    for k in kids: heapq.heappush(work,(-float(ub(k)),k))
else:
    print('CERTIFIED: beta <=',target,' boxes split:',nb)
print('2 x target =',2*target)
