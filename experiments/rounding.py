"""Experiments for boosted independent rounding of weighted PSD sums.

Each instance: factors G_i (n x rank_i), A_i = G_i G_i^T, weights w in [0,1]^m, sum w = k.
We whiten: F_i = Lambda^{-1/2} U^T G_i so that sum w_i F_i F_i^T = I_r.
"""

import numpy as np


def whiten(G, w, tol=1e-9):
    """Return whitened column factors, leverage values and retained rank for the theoretical experiments."""
    A = sum(wi * g @ g.T for wi, g in zip(w, G))
    ev, U = np.linalg.eigh(A)
    keep = ev > tol * ev.max()
    T = (U[:, keep] / np.sqrt(ev[keep])).T  # r x n
    F = [T @ g for g in G]
    lam = np.array([np.linalg.norm(f, 2) ** 2 for f in F])  # lambda_max(B_i)
    return F, lam, int(keep.sum())


def probs(method, w, lam, r, eps, c=1.0):
    """Construct plain, scaled or boosted inclusion probabilities on the whitened instance."""
    if method == "plain":
        return w.copy()
    if method == "scaled":
        return (1 - eps / 2) * w
    if method == "boosted":
        theta = c * 2 * np.log(4 * r) / eps
        return np.minimum(1.0, (1 - eps / 2) * w * (1 + theta * lam))
    raise ValueError(method)


def evaluate(F, w, lam, r, eps, method, trials, rng, c=1.0):
    """Estimate spectral and cardinality success from independent draws and retain summary statistics."""
    k = int(round(w.sum()))
    p = probs(method, w, lam, r, eps, c)
    Fcat = np.concatenate(F, axis=1)  # r x (sum of ranks)
    owner = np.concatenate([[i] * f.shape[1] for i, f in enumerate(F)])
    lmins, sizes = [], []
    for _ in range(trials):
        x = rng.random(len(w)) < p
        cols = Fcat[:, x[owner]]
        S = cols @ cols.T
        lmins.append(np.linalg.eigvalsh(S)[0])
        sizes.append(x.sum())
    lmins, sizes = np.array(lmins), np.array(sizes)
    spec = lmins >= 1 - eps
    size = sizes <= k
    return dict(
        spec=spec.mean(),
        size=size.mean(),
        both=(spec & size).mean(),
        Jk=sizes.mean() / k,
        lmin_med=np.median(lmins),
        Ep=p.sum() / k,
    )


# ---------------- instance generators ----------------


def capped_dopt_weights(X, k, iters=300):
    """Approximate D-optimal relaxation max logdet(sum w x x^T), 0<=w<=1, sum w = k,
    via a capped multiplicative update (heuristic; gives realistic weights)."""
    m, n = X.shape
    w = np.full(m, k / m)
    for _ in range(iters):
        M = X.T @ (w[:, None] * X)
        lev = np.einsum("ij,jk,ik->i", X, np.linalg.inv(M), X)
        w = w * lev / n
        # cap at 1 and redistribute to keep sum = k
        for _ in range(50):
            over = w > 1
            w[over] = 1
            free = ~over
            s = k - over.sum()
            w[free] *= s / w[free].sum()
            if (w <= 1 + 1e-12).all():
                break
    return np.minimum(w, 1)


def inst_gaussian(rng, n=20, m=2000, k=600):
    """Generate isotropic Gaussian row vectors and heuristic D-optimal fractional weights."""
    X = rng.normal(size=(m, n))
    w = capped_dopt_weights(X, k)
    return [x[:, None] for x in X], w


def inst_heavy_tailed(rng, n=20, m=2000, k=600):
    """Generate heavy-tailed Student-t candidates and heuristic D-optimal weights."""
    X = rng.standard_t(df=1.5, size=(m, n))  # very uneven leverage
    w = capped_dopt_weights(X, k)
    return [x[:, None] for x in X], w


def inst_higher_rank(rng, n=20, m=1500, k=500, rank=3):
    """Generate rank-controlled PSD factors with unequal scales and capped Dirichlet weights."""
    G = [rng.normal(size=(n, rank)) * rng.exponential() for _ in range(m)]
    w = rng.dirichlet(np.full(m, 0.3)) * k
    for _ in range(50):  # cap at 1, redistribute
        over = w > 1
        w[over] = 1
        w[~over] *= (k - over.sum()) / w[~over].sum()
        if (w <= 1 + 1e-12).all():
            break
    return G, np.minimum(w, 1)


def inst_graph(rng, n=40, k=300):
    """Graph augmentation: candidate edges = non-edges of a sparse random graph,
    plus random fractional weights (sum k)."""
    E = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(2 * n)}
    cand = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in E]
    G = []
    for i, j in cand:
        a = np.zeros(n)
        a[i], a[j] = 1, -1
        G.append(a[:, None])
    w = rng.random(len(cand)) ** 3
    w *= k / w.sum()
    w = np.minimum(w, 1)
    w *= k / w.sum()
    return G, np.minimum(w, 1)


def inst_adversarial(r=20, N=400, M=200):
    """r/2 'light' coords: 2N items, w=1/2, B=(1/N) e e^T;
    r/2 'heavy' coords: M items, w=1/M, B = e e^T."""
    G, w = [], []
    for j in range(r):
        e = np.zeros(r)
        e[j] = 1
        if j < r // 2:
            G += [e[:, None] / np.sqrt(N)] * (2 * N)
            w += [0.5] * (2 * N)
        else:
            G += [e[:, None]] * M
            w += [1 / M] * M
    return G, np.array(w)


def inst_draft_tight(n=20, N=200):
    """Draft's tight instance: 2N copies of e_i per coordinate, w = 1/2."""
    G, w = [], []
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1
        G += [e[:, None]] * (2 * N)
        w += [0.5] * (2 * N)
    return G, np.array(w)
