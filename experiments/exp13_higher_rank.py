"""Relax-and-round with PSD matrices of rank greater than one (Allen-Zhu et al. is not applicable here).

Instances:
  (a) multiclass Fisher-information selection: softmax model with C classes and p features, reference-class
      parametrization (n = (C-1)p); the Fisher information of example x is (diag(pi) - pi pi^T) (x) x x^T, rank C-1;
  (b) multiresponse design: each experiment returns d = 3 responses (block G_i of 3 rows), heterogeneous scales,
      and a few weakly covered directions that only rare experiments measure;
  (c) graph augmentation by stars: each candidate adds 3 edges from one vertex of the Dolphins network to 3 of its
      non-neighbours (Laplacian of rank 3); criteria: algebraic connectivity (E) and total effective resistance (A).
Ratios are certified against the relaxation bound (1 = certified optimal). Also: a theory-regime check where the
weakly covered directions are covered by many identical blocks, so that the relaxation spreads weight over them.
"""

import sys, time
import numpy as np
from boosted_rounding.rank_general import (
    solve_relaxation_groups,
    round_methods,
    whiten_groups,
)
from graph_inputs import laplacian_offset

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def fisher_blocks(X, P):
    """Fisher-information blocks of a softmax model in the reference-class parametrization: for example x with class
    probabilities pi, the Fisher information is (diag(pi') - pi' pi'^T) (x) x x^T, where pi' drops the last class;
    returned as G (m x (C-1) x (C-1)p) with A_i = G_i^T G_i."""
    m, p = X.shape
    Cc = P.shape[1]
    Pt = P[:, : Cc - 1]
    S = np.einsum("ij,jk->ijk", Pt, np.eye(Cc - 1)) - Pt[:, :, None] * Pt[:, None, :]
    Lc = np.linalg.cholesky(S + 1e-12 * np.eye(Cc - 1))  # S = Lc Lc^T
    return np.einsum("iab,ic->ibac", Lc, X).reshape(m, Cc - 1, (Cc - 1) * p)


def fisher_instance(rng, m=5000, p=10, Cc=5, sep=1.5):
    """Synthetic multiclass data: Gaussian mixture with class means mu, probabilities from a softmax with weights mu."""
    mu = sep * rng.normal(size=(Cc, p))
    y = rng.integers(Cc, size=m)
    X = mu[y] + rng.normal(size=(m, p))
    logits = X @ mu.T
    P = np.exp(logits - logits.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return fisher_blocks(X, P)


def multiresponse_instance(rng, m=10000, n=40, d=3, rare=4, per_rare=5, copies=1):
    """Generate (m, d, n) response blocks, with controlled candidate coverage of rare coordinates."""
    G = rng.normal(size=(m, d, n)) * np.exp(0.7 * rng.normal(size=(m, 1, 1)))
    G[:, :, :rare] *= 0.05
    idx = rng.choice(m, rare * per_rare * copies, replace=False).reshape(
        rare, per_rare, copies
    )
    for j in range(rare):
        for a in range(per_rare):
            block = 0.05 * rng.normal(size=(d, n))
            block[0, j] = 3.0
            G[idx[j, a]] = block  # identical copies of each rare block
    return G


def star_instance(rng, nv, E, per_vertex=30, size=3):
    """Generate incidence blocks for stars of nonedges in the supplied graph."""
    adj = {u: set() for u in range(nv)}
    for u, v in E:
        adj[u].add(v)
        adj[v].add(u)
    blocks = []
    for v in range(nv):
        non = [u for u in range(nv) if u != v and u not in adj[v]]
        for _ in range(per_vertex):
            if len(non) >= size:
                B = np.zeros((size, nv))
                for a, u in enumerate(rng.choice(non, size, replace=False)):
                    B[a, v], B[a, u] = 1, -1
                blocks.append(B)
    return np.array(blocks)


def run(name, G, C, kind, k, rng):
    """Solve and round one block design instance, then print its relaxation and objective ratios."""
    w, info = solve_relaxation_groups(G, k, kind, C=C)
    gap = abs(info["bound"] - info["value"]) / abs(info["value"])
    out, meta = round_methods(G, C, kind, k, w, info["bound"], rng)
    print(
        f"{name} [{kind}] m={len(G)} n={G.shape[2]} d={G.shape[1]} k={k} r={meta['r']} supp={meta['support']}"
        f" | relaxation {info['time']:.1f}s gap {gap:.1e} | LS swaps {meta['swaps']}",
        flush=True,
    )
    for meth, (ratio, t) in out.items():
        print(f"   {meth:6s} ratio {ratio:.4f}   time {t:6.2f}s", flush=True)


def theory_check(rng, eps=0.5, runs=200):
    """Compare plain and boosted independent draws in the block theory-regime example."""
    n, d = 10, 3
    r = n
    k = int(np.ceil((8 * r * np.log(4 * r) + 45) / eps**2))
    G = multiresponse_instance(rng, m=20000, n=n, d=d, rare=3, per_rare=1, copies=300)
    w, info = solve_relaxation_groups(G, k, "D")
    sup, Y, lam, r = whiten_groups(G, w)
    th = 2 * np.log(4 * r) / eps
    probs = {
        "plain": w[sup],
        "boosted": np.minimum(1, (1 - eps / 2) * w[sup] * (1 + th * lam)),
    }
    print(
        f"theory regime: m=20000 n={n} d={d} r={r} k={k} eps={eps}; relaxation gap "
        f"{(info['bound'] - info['value']) / info['value']:.1e}; max lambda_i = {lam.max():.1f}"
    )
    B = Y.transpose(0, 2, 1) @ Y
    for name, p in probs.items():
        ok = card = spec = 0
        for _ in range(runs):
            x = rng.random(len(sup)) < p
            sp = np.linalg.eigvalsh(np.einsum("ijk->jk", B[x]))[0] >= 1 - eps
            ca = x.sum() <= k
            ok += sp and ca
            spec += sp
            card += ca
        print(
            f"   {name:8s} P((1-eps)-rounding) = {ok / runs:.2f}  (spectral {spec / runs:.2f}, |J|<=k {card / runs:.2f}),"
            f" E|J|/k = {p.sum() / k:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DATA = Path(sys.argv[1])
    rng = np.random.default_rng(13)
    t0 = time.time()
    theory_check(rng)
    G = fisher_instance(rng)
    for k in (30, 100):
        for kind in "DAE":
            run("Fisher (C=5, p=10)", G, None, kind, k, rng)
    G = multiresponse_instance(rng)
    for k in (40, 130):
        for kind in "DAE":
            run("multiresponse (d=3)", G, None, kind, k, rng)
    E = np.load(DATA / "dolphins_edges.npy")
    G, C = star_instance(rng, 62, E), laplacian_offset(62, E)
    for k in (10, 30):
        for kind in "EA":
            run("Dolphins stars (3 edges)", G, C, kind, k, rng)
    print(f"total time {time.time() - t0:.0f}s")
