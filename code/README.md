# Code

The programs behind the certified constants and the numerical checks of the paper "The Typical Random Game Has Fewer
Nash Equilibria Than the Average". Theorem, lemma and section numbers below are those of the paper.

Requirements: Python 3 with python-flint 0.9.0 (Arb ball arithmetic) for the certificates, and numpy, scipy and
mpmath for the other programs; a C compiler for `nashcount.c`. Run every command from this folder with
`python3 -I -B` (isolated mode, no bytecode files); every program that imports another one from this folder adds the
folder to its module path itself. The saved outputs of the runs made for this version are in `outputs/`, under the
name of the program (`outputs/NAME.txt` is the printed output of `NAME.py`). These runs used Python 3.11,
python-flint 0.9.0, mpmath 1.3.0, numpy 2.4.2 and scipy 1.17.1 on a Windows 11 machine, one process per program, with
several programs running at the same time; the run times below are from these runs. On Windows the printed lines end
with CRLF.

The statements of the paper are established by its proofs. The certificates (marked CERTIFICATE) prove numerical
inequalities used by the proofs: every inequality that discards a box or closes a case is decided between Arb balls,
and floating-point numbers only choose points, tilts, multipliers and splits (Appendix A). Everything else is
numerical and not certified.

## Certificates

### beta_lower.py (CERTIFICATE)
Command: `python3 -I -B beta_lower.py` (about 1 second).
Evaluates the closed form of Lemma 8, beta = 2 log(Phi(sqrt(2/pi)) + e^{-1/pi}/2), and alpha*, in 120-bit balls, and
certifies 0.2816443 <= beta <= 0.28164439. Output: `outputs/beta_lower.txt`.

### beta_cert.py (CERTIFICATE)
Command: `python3 -I -B beta_cert.py` (about 1 second).
Branch and bound on the variational formula (eq. (2)) for beta, with an analytic reduction to [0.01, 0.99] x [0, 3]:
certifies beta <= 0.28164439 (563 boxes split). An independent check of the upper bound of Lemma 8.

### cert.py (CERTIFICATE)
Command: `python3 -I -B cert.py` (about 1 second).
Theorem 1: evaluates the pair exponent 2c + 2[-2 alpha log 2 + G(rho*, t, t) - gamma] at the explicit point of
Section 3.3 in ball arithmetic, with Phi_2 enclosed from below by a rigorous integral, and the margin over twice the
upper bound on beta: exponent >= 0.571578008274653, margin 0.0082892282 > 0. It does not check that the point satisfies
the inequalities of Lemma 11 (they hold with wide margins; see `pair_values.py`).

### cert_check.py, pair_values.py (not certified)
Commands: `python3 -I -B cert_check.py` (about 3 minutes), `python3 -I -B pair_values.py` (about 1 second).
Re-evaluate the point of Theorem 1 in 30-digit mpmath arithmetic, `cert_check.py` with the tilt moments obtained by
two-dimensional quadrature instead of the closed forms: rho = 0.283805095392846, rate 0.000744380380211228,
exponent 0.571578008274653267. `pair_values.py` also prints D, v*, zeta* (`nu`) and varsigma* (`tau`).

### certcond_sharp.py with certlib.py (CERTIFICATE)
Command: `python3 -I -B certcond_sharp.py` (default arguments: TARGET=0.279088, 4 worker processes; the original run
took 547 seconds on 4 cores). Option `SERIAL=1` (as an argument or as an environment variable) runs the same tasks in a
single process.
Lemma 29, hence s_c <= 0.279088 and the constant 0.27909 of Theorem 2: parts (i)-(iii) by branch and bound, the rates
outside the r-window by exact Chernoff tilts, and part (iv) on 693 rectangles with sigma-strips of width 2^-12, a
multiplier per rectangle and dyadic slopes (Lemma 28(f)). The log is written next to this program
(`certcond_sharp.log`). With worker processes the program uses the 'fork' start method, which exists on Linux and
macOS; where it is not available (Windows), or with SERIAL=1, it evaluates the same tasks one after the other in one
process, with the same cells, strips, multipliers and ball arithmetic. The log of the author's original run is
`outputs/certcond_sharp_original.log`. `certcond_sharp.py` (s_c <= 0.279088): it was rerun in full on the second machine in a single process and certified the same bound with the same 693 cells, 2113 (strip, multiplier) pairs, 312471 boxes and worst cell as the original log (about 10155 seconds; output `outputs/certcond_sharp_serial.txt`).

`certlib.py` is a module, not a program: rigorous quadrature with proved tail bounds, Phi and log Phi enclosures,
and the comparison `certainly_le`, shared by `certcond_sharp.py` and `certcond_tight.py`.

### certcond_tight.py (CERTIFICATE)
Command: `python3 -I -B certcond_tight.py` (about 6 minutes).
The simpler fallback after Lemma 29: s_c <= 0.2797 with the multiplier fixed at lambda = c(sigma), 435 cells, 44
strips, 4290 strip boxes, worst cell [0.27955938 +/- 3.62e-9]. With it, Theorem 2 holds with 0.2797 in place of
0.27909, so N_n <= e^{-0.0019 n} E N_n with probability 1 - e^{-cn}.

### certcond.py, certcond_v2.py (CERTIFICATES)
Commands: `python3 -I -B certcond.py` (about 30 seconds), `python3 -I -B certcond_v2.py` (about 1 minute).
Earlier, coarser certificates of s_c <= 0.2805.

### sc_lower.py (CERTIFICATE)
Command: `python3 -I -B sc_lower.py` (a few seconds). It also writes its output to `sc_lower.log` next to itself.
Remark 40: certified lower bounds s_c >= 0.27907870 at r = pi/2 and s_c >= 0.27908613 at r = 1.5748856, through a
Chernoff tilt (Fenchel-Young equality) for I(r) and a sign change of h' for the infimum over lambda. The paper's bound
s_c >= 0.27908613 is this program's.

### sc_cert.py (CERTIFICATE)
Command: `python3 -I -B sc_cert.py` (about 1 second).
A separately written lower bound at r = pi/2 (Remark 40): bounds the infimum over lambda through a lower bound on h''
near a trial point. Prints the enclosure [0.279078774851028 +/- 4.21e-16] and certifies s_c >= 0.27907877. It
duplicates the first bound of `sc_lower.py` by a different method; the bound used in the paper is the second bound
of `sc_lower.py`.

### beta2_upper.py (CERTIFICATE, not rerun)
Command: `python3 -I -B beta2_upper.py` (4 worker processes; the original run took 676 seconds).
Discussion, "Results in progress" (i): beta_2 <= 0.57157802. This bound is not used by any result of the paper, and
the reduction of the supremum to a compact box has not been checked independently. The program was not rerun for this
version; the log of the original run is `outputs/beta2_upper_original.log`.

## Numerical checks (not certified)

### kr_exact.py
Command: `python3 -I -B kr_exact.py` (about 14 minutes).
Proposition 10 (pair identity): direct simulation of the probability that two overlapping support pairs both carry
an A-event, against a Monte Carlo evaluation of the right side, in six small configurations (n = 3, 4; one pairs
supports of different sizes, with the formula adapted as described after Proposition 10). All six agree within two
combined standard errors. Seeded; the output agrees with the log of the original run except in the last one or two
digits of some floating-point sums.

### pairtest.py
Command: `python3 -I -B pairtest.py` (about 4 minutes).
Direct simulation next to the pair formula with the determinant factor R set to 1: the two differ by 6 to 39 percent,
so R is needed at finite n.

### c3_check.py
Command: `python3 -I -B c3_check.py` (about 45 seconds).
Proposition 25 (polar form): Monte Carlo of P(E_A(I,J) | R) with 2 x 10^6 games against the right side, for
(k, n) = (2, 5) and (3, 6) at t = 0 (equality case) and for one quality vector t != 0 each (where the probability
exceeds the value with eps_n = 0). Seeded; the numbers quoted after Proposition 25 are this program's output.

### pair_small_alpha.py with lb_common.py
Command: `python3 -I -B pair_small_alpha.py 0.32751149 0.3 0.2 0.1 0.05 0.02` (about 30 seconds). Also writes
`pair_small_alpha.json` (saved in `outputs/`).
Remark 13 and the text after Corollary 32: the pair lower bound of Section 3 at fixed support fraction, maximised over
the overlap, the level and the symmetric tilt, against 4G(alpha). `lb_common.py` is a module.

### pair_gain.py
Command: `python3 -I -B pair_gain.py` (about 5 seconds). A profile of the pair exponent; not quoted in the paper.

### rowmean.py, typical_bound2.py
Commands: `python3 -I -B rowmean.py` (about 10 seconds), `python3 -I -B typical_bound2.py` (about 2 minutes).
The conditional rate in two parametrisations. `typical_bound2.py` evaluates the bound of Lemma 26 with the infimum over
lambda after the Gaussian average ("annealed", returns beta = 0.2816443825) and with the Gaussian law of the qualities
inside the logarithm ("quenched", returns s_c = 0.2790861353 at alpha = 0.30907). `rowmean.py` prints the
parametrisation check; it is not quoted in the paper.

### rs_quenched.py, rs_general_m.py, at_stability.py (heuristic)
Commands: `python3 -I -B rs_quenched.py`, `python3 -I -B rs_general_m.py`, `python3 -I -B at_stability.py` (a few
seconds each).
Section 5: the replica-symmetric computation in the formulation of Berg (2000), at independent payoffs. `rs_quenched.py`
gives the predicted typical rate 0.277249115829608 at support fraction 0.3035061238; `rs_general_m.py` gives L(m) and
L(m)/m for m from 10^-6 to 3 (L(1) = beta, L(2) = 0.571578008275), from which the slope v of Section 5 is read
(v about 0.0090 between m = 10^-6 and 0.25; secants to m = 1 and 2 give 0.0088 and 0.0085); `at_stability.py` gives the
replicon eigenvalue 0.57579468 at m -> 0. These are numerical evaluations of a heuristic functional.

### tilt_profile.py (heuristic)
Command: `python3 -I -B tilt_profile.py` (about 2 seconds).
Remark 33: the quality profile nu* that carries the mean: variance 0.936464, KL 0.00126537 per player, density ratios
and support probabilities.

### exact_mean.py
Command: `python3 -I -B exact_mean.py 18` (about 2 minutes; without the argument it runs to n = 40, which takes much
longer). E N_n from Lemma 6 for n = 1 to 18 by 40-digit quadrature; also used as a module by `analyze.py`.

### fixed_d_mean.py
Command: `python3 -I -B fixed_d_mean.py` (about 10 seconds).
Remark 43(3): E Z_d for d = 2, 3 against the asymptotic value (pi log n)^{d-1}/d of Theorem 41(a), for n up to 10^8,
and E Z_1 = 1. Added for this version.

## Enumeration

### nashcount.c, run_enum.sh, brute.py (not rerun)
Build: `gcc -O2 -o nashcount nashcount.c -lm`. `./run_enum.sh n first count` writes the counts of games
first..first+count-1 at size n (seed 20261211) to `raw/`. `nashcount.c` walks the 1-skeleton of player 2's
best-response polytope and tests the B-half at each vertex (Appendix B); `brute.py` is the brute-force support
enumeration it was checked against. The archive `../data/nash_count_data.zip` holds the counts for n = 2 to 18 that
these programs produced. They were not rerun for this version, because no C compiler was available; a separately
written enumerator, used only in the checks, confirmed the means and second moments for n = 2 to 6 with 50,000 games
each.

### analyze.py
Command: `python3 -I -B analyze.py` (about 3 minutes, mostly the exact means). Reads
`../data/nash_count_data.zip` (or a zip given as argument) and writes `summary.json`, `distribution_of_N.json` and
`support_size_moments.json` into `outputs/`. It prints, for each n, the sample mean against the exact E N_n and its
z-score, the ratio E N^2/(E N)^2 with a bootstrap standard error, the flagged games and the even counts, and then the
summary lines of Appendix B: max |z| = 1.70 (to two decimals; 1.7010 at n = 13), no even count, Var log N from 0.382 to 0.545 for 4 <= n <= 16, and the
ratio with the flagged games removed (at n = 16: 1.3387 -> 1.3397). Every enumeration number of Appendix B except the
quality regression comes from this output. An optional last part (a control-variate estimate of E log N, not used in
the paper) needs the compiled enumerator and runs only if the environment variable NASHCOUNT points to it.

### quality.py (not rerun)
Command: `python3 -I -B quality.py [RAW]` (needs the compiled `nashcount`, found through the environment variable
NASHCOUNT, to regenerate the row and column sums from the seed; RAW is a folder with the unzipped `raw/` files).
Appendix B: the regression of log N_n on symmetric functions of the centred qualities. Not rerun for this version; the
output of the original run is `outputs/quality_regression_original.json` (slopes -0.0393 to -0.0333, standard errors
at most 0.0016, the largest 0.00152 at n = 18).
