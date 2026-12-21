# The Typical Random Game Has Fewer Nash Equilibria Than the Average

Tohid Atashbar. Version v1.1, 12 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25111642 (all versions). Version 1.1: https://doi.org/10.5281/zenodo.25112191 . Version 1.0: https://doi.org/10.5281/zenodo.25111643 .

## What this is

A paper (`paper/typical_random_game.pdf`, with its LaTeX source `paper/typical_random_game.tex`), the programs
behind its certified constants and numerical checks, with their saved outputs, and the raw counts of an exact
enumeration of equilibria.

- `paper/`: the paper and its source.
- `code/`: the programs and `README.md`, which describes every program, what it checks, its command and its run
  time.
- `code/outputs/`: the saved output of each program run for this version, and the logs of two original runs.
- `data/nash_count_data.zip`: the raw equilibrium counts of the exact enumeration, n = 2 to 18 (one line per game:
  size n, game id, number of equilibria, number of nonzero vertices of the best-response polytope, number of
  near-ties flagged (relative tolerance 10^-9), largest support size, and the number of equilibria of each support size
  1 to n), produced by `code/nashcount.c` with seed 20261211.

## The question

Let N_n be the number of Nash equilibria, mixed ones included, of an n x n bimatrix game whose 2n^2 payoffs are
independent standard normal. McLennan and Berg (2005) showed that the mean is e^{beta n + O(log n)} with
beta = 0.2816443825... Does a typical game have about this many equilibria?

## What is in the paper

1. Theorem 2. For every eps > 0, P(N_n > e^{(0.27909+eps)n}) <= e^{-c(eps)n} for all large n, so
   N_n <= e^{-0.0025n} E N_n with probability 1 - e^{-cn}. This proves what the replica computations of Berg and
   Weigt (1999) and Berg (2000) indicate. The proof conditions on the "qualities" of the pure
   strategies: the row sums of the row player's payoff matrix and the column sums of the column player's, which all
   equilibria share.
2. Theorem 3. Through an exact conditional Kac-Rice formula, the conditional mean count given the qualities lies
   between e^{(s_c-eps)n} and e^{(s_c+eps)n} with probability 1 - e^{-c(eps)n}, where s_c is the value of an explicit
   variational problem; ball arithmetic certifies 0.27908613 <= s_c <= 0.279088.
3. Theorems 1 and 14. The exponent beta_2 = lim (1/n) log E N_n^2 exists and is given by an explicit variational
   formula; beta_2 >= 0.5715780 is certified, so E N_n^2 / (E N_n)^2 >= e^{0.00828n} for all large n. A floating-point
   search (not certified) finds no larger value; that beta_2 equals this bound is stated as a conjecture.
4. Theorems 41 and 48. For fixed d >= 2 the number of equilibria with d x d supports concentrates around its mean,
   which is asymptotic to (pi log n)^{d-1}/d; this case also follows from classical results on Gaussian polytopes
   (Renyi and Sulanke 1963, Raynaud 1970) and from estimates of Barany, Vempala and Vetta (2007), and the paper gives a
   self-contained proof. For supports of size d = floor(n^iota), iota < 1/2, the count also concentrates (its mean also follows from
   Boroczky, Lugosi and Reitzner 2024), which gives
   log N_n >= (1 - eps) n^iota log(pi (1 - iota) log n) with high probability.
5. Section 5 and Appendix B. Berg's replica-symmetric functional, evaluated at independent payoffs, predicts the
   typical rate 0.2772491 (heuristic); exact enumeration for n <= 18.

## What is known and is used as such

The rate beta and E N_n = e^{beta n + o(n)} are due to McLennan and Berg (2005) and are quoted. That a typical game has exponentially fewer equilibria
than the mean is indicated by the heuristic replica computation of Berg (2000) set against the annealed one of Berg and
Weigt (1999); the paper proves it. For fixed support size, the asymptotic mean follows from the
expected number of facets of a Gaussian polytope (Renyi and Sulanke 1963 for d = 2, Raynaud 1970 for d >= 3) and the
concentration from the second-moment estimates of Barany, Vempala and Vetta (2007). For supports of size
n^iota the mean follows from Boroczky, Lugosi and Reitzner (2024); the concentration is new. Standard results (Rice formula,
Cramer's theorem, Gaussian concentration, convex analysis) are named where they are used.

## Status of the claims

- Proved in the text: all theorems, corollaries, propositions and lemmas.
- Certified by ball arithmetic (Arb through python-flint): 0.2816443 <= beta <= 0.28164439 (`beta_lower.py`,
  `beta_cert.py`); beta_2 >= 0.5715780 (`cert.py`); s_c <= 0.279088, which gives the constant 0.27909 of Theorem 2
  (`certcond_sharp.py` with `certlib.py`); the fallback s_c <= 0.2797 (`certcond_tight.py`) and the coarser 0.2805
  (`certcond.py`, `certcond_v2.py`); s_c >= 0.27908613 and >= 0.27907870 (`sc_lower.py`) and >= 0.27907877
  (`sc_cert.py`). The certificates rely on the correctness of Arb's integrator.
- Rerun for this version on a second machine, with the same certified results: `beta_lower.py`, `beta_cert.py`,
  `cert.py`, `cert_check.py`, `pair_values.py`, `sc_lower.py`, `sc_cert.py`, `certcond.py`, `certcond_v2.py`,
  `certcond_tight.py`. `certcond_sharp.py` (s_c <= 0.279088): it was rerun in full on the second machine in a single process and certified the same bound with the same 693 cells, 2113 (strip, multiplier) pairs, 312471 boxes and worst cell as the original log (about 10155 seconds; output `outputs/certcond_sharp_serial.txt`).
- Numerical and not certified: the value of beta_2 beyond the certified lower bound and its equality with it (a
  conjecture); beta_2 <= 0.57157802 (`beta2_upper.py`, computed in the original run, not checked independently, not
  rerun); s_c = 0.2790861353 inside the certified interval; the replica prediction 0.2772491158 and the related
  replica values (heuristic); the quality profile, pair exponents and fixed-d means quoted in remarks.
- Monte Carlo and enumeration: checks of the pair identity (`kr_exact.py`, `pairtest.py`) and of the polar form
  (`c3_check.py`); exact enumeration for n <= 18 (`nashcount.c`, not rerun here for lack of a C compiler), whose saved
  counts were analysed again with `analyze.py`; a separately written enumerator, used only in the checks, confirmed
  the means and second moments for n = 2 to 6 with 50,000 games each.

## Limits

- Independent standard normal payoffs only.
- The convergence of (1/n) log N_n, the typical rate and an exponential lower bound on N_n are not proved; the
  replica prediction is heuristic.
- The proofs for fixed and growing support sizes are asymptotic, with slow convergence and no usable threshold for
  growing supports.
- The enumeration reaches only n <= 18 and cannot test the asymptotic statements.
- The checks share the limits of AI-assisted checking. The results have not yet been peer reviewed.

## How to check

The certificates need Python 3 with python-flint 0.9.0 (Arb); the other programs use numpy, scipy and mpmath. Run
every command from the folder `code/` with `python3 -I -B`, for instance `python3 -I -B cert.py`.
`code/README.md` gives the command, the run time and what each program checks; the saved outputs are in
`code/outputs/`. To build the paper, run `pdflatex typical_random_game.tex` three times in `paper/`; the reference
list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.2 (OpenAI)
and Claude Fable 5.2 (Anthropic), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The
research is the author's. The results, their proofs, the programs and certificates and the first version of the text
were produced mainly with Astra 6.2; Claude Fable 5.2 carried out independent checks of the proofs, reran the
certificates and the programs, searched for earlier work, and made corrections to wording, hypotheses, credits to
earlier work and numbers; no theorem changed. See the section of that name in the paper. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where needed. The author is responsible for
the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, data, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Typical Random Game Has Fewer Nash Equilibria Than the Average.* Version 1.1, 12 December 2026. https://doi.org/10.5281/zenodo.25111642 (all versions); https://github.com/tatashbar/typical-random-game-fewer-nash-equilibria.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
