"""Independent brute-force support enumeration (all equal-size support pairs).
Writes random games to a file and prints the equilibrium count of each, for
comparison with nashcount's 'file' mode."""
import numpy as np, itertools, sys
def count(A, B):
    n = A.shape[0]; N = 0
    for k in range(1, n + 1):
        for I in itertools.combinations(range(n), k):
            for J in itertools.combinations(range(n), k):
                M = A[np.ix_(I, J)]
                try: w = np.linalg.solve(M, np.ones(k))
                except np.linalg.LinAlgError: continue
                y = w / w.sum(); v = 1 / w.sum()
                if (y <= 0).any(): continue
                Ay = A[:, J] @ y
                if any(Ay[i] >= v for i in range(n) if i not in I): continue
                Mb = B[np.ix_(I, J)].T
                w = np.linalg.solve(Mb, np.ones(k)); x = w / w.sum(); u = 1 / w.sum()
                if (x <= 0).any(): continue
                xB = x @ B[I, :]
                if any(xB[j] >= u for j in range(n) if j not in J): continue
                N += 1
    return N
if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[3]))
    n = int(sys.argv[1]); G = int(sys.argv[2]); out = open(sys.argv[4], "w")
    for g in range(G):
        if g == 0 and len(sys.argv) > 5:   # perturbed identity coordination game: 2^n - 1 equilibria
            A = np.eye(n) + 1e-3 * rng.standard_normal((n, n)); B = np.eye(n) + 1e-3 * rng.standard_normal((n, n))
        else:
            A = rng.standard_normal((n, n)); B = rng.standard_normal((n, n))
        out.write(f"{n}\n" + " ".join("%.17g" % t for t in A.ravel()) + "\n" + " ".join("%.17g" % t for t in B.ravel()) + "\n")
        print(count(A, B))
