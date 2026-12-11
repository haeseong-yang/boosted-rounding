"""Runtime tradeoff: time to obtain a certified (1-eps)-rounding, boosted rounding vs the swapping algorithm of
Allen-Zhu, Li, Singh, Wang (Math. Program. 2021, Algorithm 1, l_{1/2} regularizer).

Both methods get the same RWS instance (rank-one a_i, weights w with sum w = k) and must return |J| <= k with
lambda_min(sum_{i in J} B_i) >= 1 - eps in whitened coordinates. Allen-Zhu et al. guarantee 1 - 3eps' for
k >= 5p/eps'^2, so we run them with eps' = eps/3 (alpha = sqrt(r)/eps', T = k/eps'), exactly as in their
Algorithm 1, and stop at the first iterate that is a (1-eps)-rounding. Boosted rounding (Algorithm 1 of our
paper, theoretical theta) is resampled until it returns a (1-eps)-rounding. Times include whitening.
"""

import time
import numpy as np
from boosted_rounding.swapping import _find_constant


def whiten(Amat, w):
    """Transform all candidate rows using the weighted sum on its numerical range."""
    sup = np.nonzero(w > 1e-12)[0]
    Aw = Amat[sup].T @ (w[sup, None] * Amat[sup])
    ev, U = np.linalg.eigh(Aw)
    keep = ev > 1e-10 * ev.max()
    return Amat @ (
        U[:, keep] / np.sqrt(ev[keep])
    )  # m x r (rows outside supp(w) are never selected)


def boosted_time(Amat, w, k, eps, rng, max_tries=50):
    """Benchmark independent boosted draws until one satisfies the spectral and cardinality targets."""
    t0 = time.time()
    X = whiten(Amat, w)
    r = X.shape[1]
    lam = (X**2).sum(1)
    th = 2 * np.log(4 * r) / eps
    p = np.minimum(1.0, (1 - eps / 2) * w * (1 + th * lam))
    for tries in range(1, max_tries + 1):
        J = np.flatnonzero(rng.random(len(w)) < p)
        if len(J) <= k and np.linalg.eigvalsh(X[J].T @ X[J])[0] >= 1 - eps:
            return time.time() - t0, tries, J
    return np.nan, max_tries, None


def az_time(Amat, w, k, eps, S0, max_seconds=900.0, chunk=None):
    """Algorithm 1 of Allen-Zhu et al. with eps' = eps/3; returns (time, iterations, success)."""
    t0 = time.time()
    X = whiten(Amat, w)
    m, r = X.shape
    e3 = eps / 3
    alpha, T = np.sqrt(r) / e3, int(np.ceil(k / e3))
    inS = np.zeros(m, bool)
    inS[S0] = True
    Z = X[inS].T @ X[inS]
    for t in range(T + 1):
        z, V = np.linalg.eigh(Z)
        if z[0] >= 1 - eps:
            return time.time() - t0, t, True
        if t == T or time.time() - t0 > max_seconds:
            return time.time() - t0, t, False
        c = _find_constant(z, alpha, r)
        d = c + alpha * z
        Y = (X @ V) ** 2
        a2, a1 = Y @ (1 / d**2), Y @ (1 / d)
        out = inS & (2 * alpha * a1 < 1)
        i = np.flatnonzero(out)[np.argmin(a2[out] / (1 - 2 * alpha * a1[out]))]
        cand = np.flatnonzero(~inS)
        j = cand[np.argmax(a2[cand] / (1 + 2 * alpha * a1[cand]))]
        inS[i], inS[j] = False, True
        Z += np.outer(X[j], X[j]) - np.outer(X[i], X[i])


# ------------------------------------------------------------------ instances (A, w) with sum w = k


def inst_uniform(rng, m, n, k):
    """Heterogeneous Gaussian points (log-normal row scales), uniform weights k/m."""
    A = rng.normal(size=(m, n)) * np.exp(0.7 * rng.normal(size=(m, 1)))
    return A, np.full(m, k / m)


def inst_rare(rng, m, n, k, rare_frac=0.25, copies=200):
    """Like inst_uniform, but a quarter of the directions are covered only by rare strong points, each with a
    small weight; the remaining weight is spread uniformly."""
    A = rng.normal(size=(m, n)) * np.exp(0.7 * rng.normal(size=(m, 1)))
    nr = int(rare_frac * n)
    A[:, :nr] *= 0.01
    heavy = rng.choice(m, nr * copies, replace=False)
    A[heavy] *= 0.01
    for j in range(nr):
        A[heavy[j * copies : (j + 1) * copies], j] = 3.0
    w = np.full(m, 1.0)
    w[heavy] = 0.5 / copies  # each rare direction gets total weight 0.5
    rest = np.setdiff1d(np.arange(m), heavy)
    w[rest] = (k - w[heavy].sum()) / len(rest)
    return A, w


def inst_adv(rng, n, N, M=50):
    """Diagonal adversarial family as rank-one vectors (shuffled): n/2 light coordinates with 2N copies of
    e_j/sqrt(N) and weight 1/2, n/2 heavy coordinates with M copies of e_j and weight 1/M."""
    rows, ws = [], []
    for j in range(n):
        v = np.zeros(n)
        if j < n // 2:
            v[j] = 1 / np.sqrt(N)
            rows += [v] * (2 * N)
            ws += [0.5] * (2 * N)
        else:
            v[j] = 1.0
            rows += [v] * M
            ws += [1 / M] * M
    perm = rng.permutation(len(ws))
    return np.array(rows)[perm], np.array(ws)[perm]


def inst_graded(rng, r, L, noise=0.05):
    """Each direction is covered by L light items sharing a weight q_j that decreases with j, so the k largest
    weights fill the first directions completely and miss the last ones (a concentrated start)."""
    q = 0.05 + 0.9 * (1 - np.arange(r) / r)
    A = np.repeat(np.eye(r), L, axis=0) + noise * rng.normal(size=(r * L, r)) / np.sqrt(
        r
    )
    w = np.repeat(q, L)
    k = int(np.floor(w.sum()))
    perm = rng.permutation(r * L)
    return A[perm], (w * k / w.sum())[perm], k


def starts(rng, w, k):
    """Return top-weight and sampled size-k initial subsets using the shared random stream."""
    top = np.argsort(-w)[:k]
    rnd = rng.choice(len(w), k, replace=False, p=w / w.sum())
    return {"top-k": top, "w-sample": rnd}


def az_line(rng, A, w, k, eps, max_seconds):
    """Format the benchmark timing and success of the two prescribed swapping starts."""
    out = ""
    for sname, S0 in starts(rng, w, k).items():
        ta, it, ok = az_time(A, w, k, eps, S0, max_seconds=max_seconds)
        out += f" | AZ[{sname}] {ta:7.2f}s {it:5d} it {'ok' if ok else 'FAIL/cap'}"
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    eps = 0.5
    print(
        "(1) time to a certified (1-eps)-rounding, eps = 0.5, budgets k = c r / eps^2 (r = 40)"
    )
    for c in [5, 10, 20, 45]:
        for name in ["uniform", "rare", "adversarial"]:
            r = 40
            k = int(c * r / eps**2)
            if name == "adversarial":
                A, w = inst_adv(rng, r, int(np.ceil(2 * k / r)) - 1)
                k = int(round(w.sum()))
            else:
                A, w = (inst_uniform if name == "uniform" else inst_rare)(
                    rng, 5 * k, r, k
                )
            tb, tries, J = boosted_time(A, w, k, eps, rng)
            ok = "fails (no certified draw within trial limit)" if J is None else f"{tb:6.3f}s ({tries} tries)"
            print(
                f"  c={c:3d} {name:11s} k={k:6d} m={len(w):6d} | boosted {ok}"
                + az_line(rng, A, w, k, eps, 600),
                flush=True,
            )

    print(
        "(2) concentrated top-k start (graded instance), eps = 0.5, k above both theoretical thresholds"
    )
    for r, L in [(25, 400), (50, 400), (50, 800), (100, 400)]:
        A, w, k = inst_graded(rng, r, L)
        tb, tries, J = boosted_time(A, w, k, eps, rng)
        print(
            f"  r={r:3d} m={len(w):6d} k={k:6d} | boosted {tb:6.3f}s ({tries} tries)"
            + az_line(rng, A, w, k, eps, 600),
            flush=True,
        )

    print(
        "(3) practical mode, D-optimal design with certified ratios (value / relaxation bound)"
    )
    from boosted_rounding.relax import solve_relaxation
    from boosted_rounding.pipeline import round_all
    from boosted_rounding.baselines import allen_zhu_swap, local_search
    from exp6_scale import design_instance

    for m, n, k in [
        (50000, 50, 250),
        (50000, 100, 500),
        (50000, 100, 2000),
        (100000, 200, 1000),
    ]:
        X = design_instance(rng, m, n, rare=n // 10)
        t = time.time()
        w, info = solve_relaxation(X, k, "D", iters=150, tol=1e-4)
        trel = time.time() - t
        C, bound = np.zeros((n, n)), info["bound"]
        t = time.time()
        out, _ = round_all(X, C, "D", k, w, bound, rng, derand=False)
        tb = time.time() - t
        bf = [v for key, v in out.items() if key.startswith("boosted")][0][0]
        t = time.time()
        v1, _ = allen_zhu_swap(X, C, "D", k, w, nus=(1.0,))
        t1 = time.time() - t
        t = time.time()
        vg, _ = allen_zhu_swap(X, C, "D", k, w)
        tg = time.time() - t
        t = time.time()
        vl, _, sw = local_search(X, C, "D", k, np.argsort(-w)[:k])
        tl = time.time() - t
        print(
            f"  m={m} n={n} k={k} | relaxation {trel:5.1f}s | BF {bf:.4f} {tb:5.2f}s | AZ(nu=1) {v1 / bound:.4f} {t1:5.2f}s"
            f" | AZ(grid) {vg / bound:.4f} {tg:5.2f}s | LS {vl / bound:.4f} {tl:5.2f}s ({sw} swaps)",
            flush=True,
        )
