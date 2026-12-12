"""Summarise the raw equilibrium counts into the tables of Appendix B.

Run from this folder: python3 -I -B analyze.py [ZIP]
Reads the raw counts from ZIP (default ../data/nash_count_data.zip, the files raw/nNN_*.txt inside it) and writes
summary.json, distribution_of_N.json and support_size_moments.json into outputs/ next to this script.
The optional last part (a control-variate estimate of E[ln N], not used in the paper) needs the compiled enumerator
nashcount (see nashcount.c) to regenerate the row and column sums from the seed; it runs only if the environment
variable NASHCOUNT points to that binary, and is skipped otherwise.
"""
import collections, math, json, os, sys, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_mean as em
ZIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'nash_count_data.zip')
OUT = os.path.join(HERE, 'outputs'); os.makedirs(OUT, exist_ok=True)
rows = collections.defaultdict(list)
zf = zipfile.ZipFile(ZIP)
for f in sorted(x for x in zf.namelist() if x.startswith('raw/n') and x.endswith('.txt')):
    for line in zf.read(f).decode('ascii').splitlines():
        p = line.split()
        if not p: continue
        n, gid, N, V, nt = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4])
        ks = list(map(int, p[6:6 + n]))
        rows[n].append((gid, N, V, nt, ks))
rng = np.random.default_rng(1)
out = []; dist = {}
hdr = ("n games meanN se exactEN z meanV exactEV  (1/n)lnEN  (1/n)E[lnN] se  gap=lnEN-E[lnN] se  "
       "median sd(lnN) ratio=E[N^2]/E[N]^2 (sample) se ratio_with_exactEN  P(N=1)  even  flagged")
print(hdr)
for n in sorted(rows):
    R = rows[n]; G = len(R)
    N = np.array([r[1] for r in R], float); V = np.array([r[2] for r in R], float)
    nt = sum(1 for r in R if r[3] > 0); even = int(sum(1 for r in R if r[1] % 2 == 0))
    EN = float(em.EN(n)); EV = float(em.EV(n))
    m, se = N.mean(), N.std(ddof=1) / math.sqrt(G)
    L = np.log(N); mL, seL = L.mean(), L.std(ddof=1) / math.sqrt(G)
    ratio = (N ** 2).mean() / m ** 2
    ratio_x = (N ** 2).mean() / EN ** 2
    bs = []
    for _ in range(300):
        s = N[rng.integers(0, G, G)]; bs.append((s ** 2).mean() / s.mean() ** 2)
    rse = float(np.std(bs))
    rec = dict(n=n, games=G, meanN=m, seN=se, exactEN=EN, z=(m - EN) / se, meanV=V.mean(), exactEV=EV,
               rate_mean=math.log(EN) / n, rate_typ=mL / n, rate_typ_se=seL / n, gap=math.log(EN) - mL, gap_se=seL,
               median=float(np.median(N)), sdlogN=float(L.std(ddof=1)), ratio=ratio, ratio_se=rse, ratio_exactEN=ratio_x,
               p1=float((N == 1).mean()), even=even, flagged=nt,
               kmean=[float(np.mean([r[4][k] for r in R])) for k in range(n)])
    out.append(rec)
    c = collections.Counter(int(x) for x in N); dist[n] = {str(k): c[k] for k in sorted(c)}
    print(f"{n:2d} {G:6d} {m:9.4f} {se:7.4f} {EN:9.4f} {rec['z']:+5.2f} {V.mean():11.1f} {EV:11.1f}  {rec['rate_mean']:.4f}  "
          f"{rec['rate_typ']:.4f} {rec['rate_typ_se']:.4f}  {rec['gap']:.4f} {seL:.4f}  {rec['median']:6.0f} {rec['sdlogN']:.3f} "
          f"{ratio:7.4f} {rse:.4f} {ratio_x:7.4f}  {rec['p1']:.4f} {even} {nt}")
json.dump(out, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
json.dump(dist, open(os.path.join(OUT, 'distribution_of_N.json'), 'w'), indent=0)

# summary lines quoted in Appendix B
print("\nmax |z| over n = 2..18: %.2f" % max(abs(r['z']) for r in out))
print("even counts in all samples:", sum(r['even'] for r in out))
v = {r['n']: r['sdlogN'] ** 2 for r in out}
print("Var log N for 4 <= n <= 16: %.3f to %.3f; n = 17, 18: %.3f, %.3f" %
      (min(v[n] for n in range(4, 17)), max(v[n] for n in range(4, 17)), v[17], v[18]))
print("ratio E[N^2]/E[N]^2 with the flagged games removed:")
for n in sorted(rows):
    keep = np.array([r[1] for r in rows[n] if r[3] == 0], float)
    if len(keep) < len(rows[n]):
        print("  n=%d: %d of %d games flagged; ratio %.4f -> %.4f" % (n, len(rows[n]) - len(keep), len(rows[n]),
              next(r['ratio'] for r in out if r['n'] == n), (keep ** 2).mean() / keep.mean() ** 2))

# per-support-size means, and pair moments E[n_k n_l] (for checking second-moment formulas)
import exact_mean as em2
pk = {}
for n in sorted(rows):
    if n > 12: continue
    K = np.array([r[4] for r in rows[n]], float)
    pk[n] = dict(mean_by_k=K.mean(0).tolist(),
                 exact_mean_by_k=[float(em2.mp.binomial(n, k) ** 2 * em2.q(k, n) ** 2) for k in range(1, n + 1)],
                 E_nk_nl=(K.T @ K / len(K)).tolist(), games=len(K))
json.dump(pk, open(os.path.join(OUT, 'support_size_moments.json'), 'w'), indent=0)

# Control-variate estimate of E[ln N]: controls with exactly known means,
#  X1 = V - E[V_n] (vertex count of Q), X2 = S_A + S_B - 2(n-1), where S_A = sum_i (R_i - Rbar)^2 / n
#  for the row sums R_i of A (chi^2 with n-1 d.f.), S_B the same for the column sums of B.
import subprocess
BIN = os.environ.get('NASHCOUNT')
if not BIN or not os.path.exists(BIN):
    print("\ncontrol-variate part skipped (set NASHCOUNT to the compiled nashcount binary to run it)")
    sys.exit(0)
cv = {}
print("\nn  E[lnN] raw (se)   E[lnN] control-variate (se)   gap raw   gap CV (se)   (1/n)E[lnN] CV")
for n in sorted(rows):
    if n < 3: continue
    R = sorted(rows[n]); G = len(R)
    if [r[0] for r in R] != list(range(G)): continue
    out = subprocess.run([BIN, 'sums', str(n), '0', str(G), '20261211'],
                         capture_output=True, text=True).stdout.split('\n')
    Xs = np.array([list(map(float, l.split()[2:])) for l in out if l], float)
    SA = ((Xs[:, :n] - Xs[:, :n].mean(1, keepdims=True)) ** 2).sum(1) / n
    SB = ((Xs[:, n:] - Xs[:, n:].mean(1, keepdims=True)) ** 2).sum(1) / n
    L = np.log(np.array([r[1] for r in R], float)); V = np.array([r[2] for r in R], float)
    X = np.column_stack([V - float(em.EV(n)), SA + SB - 2 * (n - 1)])
    Xc = X - X.mean(0); b = np.linalg.lstsq(Xc, L - L.mean(), rcond=None)[0]
    adj = L.mean() - X.mean(0) @ b; res = L - L.mean() - Xc @ b
    se_adj = res.std(ddof=3) / math.sqrt(G); lnEN = math.log(float(em.EN(n)))
    cv[n] = dict(ElnN_raw=L.mean(), se_raw=L.std(ddof=1) / math.sqrt(G), ElnN_cv=adj, se_cv=se_adj,
                 gap_raw=lnEN - L.mean(), gap_cv=lnEN - adj, rate_typ_cv=adj / n)
    print(f"{n:2d}  {L.mean():.4f} ({cv[n]['se_raw']:.4f})   {adj:.4f} ({se_adj:.4f})   {lnEN - L.mean():.4f}   "
          f"{lnEN - adj:.4f} ({se_adj:.4f})   {adj / n:.4f}")
json.dump(cv, open(os.path.join(OUT, 'control_variate.json'), 'w'), indent=1)
