import numpy as np
from rounding import capped_dopt_weights, evaluate, inst_higher_rank, whiten

rng = np.random.default_rng(2)


def inst_rotated_adversarial(rng, n, k):
    """Light: Gaussian rank-one items with w=1/2. Heavy: n/2 random (non-axis) directions,
    each covered only by 200 copies with tiny weight 1/200."""
    nH = n // 2
    U = np.linalg.qr(rng.normal(size=(n, n)))[0][:, :nH]
    G, w = [], []
    for j in range(nH):
        G += [U[:, [j]] * 3.0] * 200
        w += [1 / 200] * 200
    nL = 2 * (k - nH)
    X = rng.normal(size=(nL, n)) * 0.05
    G += [x[:, None] for x in X]
    w += [0.5] * nL
    return G, np.array(w)


def inst_gauss_big(rng, n, k):
    """Generate heterogeneous Gaussian candidates with capped D-optimal fractional weights."""
    X = rng.normal(size=(3 * k, n)) * rng.exponential(size=(3 * k, 1))
    return [x[:, None] for x in X], capped_dopt_weights(X, k, iters=200)


def inst_rank3_big(rng, n, k):
    """Generate the rank-three block case at the given candidate dimension and budget."""
    return inst_higher_rank(rng, n=n, m=3 * k, k=k, rank=3)


def main():
    # (a) r-scaling on the adversarial diagonal family, eps = 0.2 (exact binomial simulation)
    """Run the rank-scaling and non-diagonal correctness experiments."""
    eps, M, TRIALS = 0.2, 10**7, 4000

    def succ(r, N):
        """Estimate joint spectral and cardinality success for a diagonal rank and replication count."""
        h = r // 2
        th = 2 * np.log(4 * r) / eps
        pL = min(1, (1 - eps / 2) * 0.5 * (1 + th / N))
        pH = min(1, (1 - eps / 2) / M * (1 + th))
        cL = rng.binomial(2 * N, pL, (TRIALS, h))
        cH = rng.binomial(M, pH, (TRIALS, h))
        ok = (
            (cL / N >= 1 - eps).all(1)
            & (cH >= 1).all(1)
            & (cL.sum(1) + cH.sum(1) <= h + h * N)
        )
        return ok.mean()

    print("(a) adversarial family, eps=0.2: minimal k vs r")
    for r in [4, 8, 16, 32, 64, 128]:
        hi = 2
        while succ(r, hi) < 0.5:
            hi *= 2
        lo = hi // 2
        while hi - lo > max(1, lo // 50):
            mid = (lo + hi) // 2
            (lo, hi) = (lo, mid) if succ(r, mid) >= 0.5 else (mid, hi)
        k = r // 2 * (1 + hi)
        print(
            f"  r={r:4d}  k_min={k:8d}  k_min/r={k / r:8.1f}  k_min*eps^2/(r ln 4r)={k * eps**2 / (r * np.log(4 * r)):5.2f}"
        )

    # (b) non-diagonal instances in the theorem's regime k = c * r ln(4r)/eps^2
    print(
        "\n(b) non-diagonal instances, n=10, eps=0.2, k = c * r ln(4r)/eps^2; 200 trials"
    )
    n, eps = 10, 0.2
    for name, gen in [
        ("rotated adversarial", inst_rotated_adversarial),
        ("gaussian x exp scale (D-opt w)", inst_gauss_big),
        ("rank-3 PSD", inst_rank3_big),
    ]:
        for c in [1, 2, 4, 8]:
            k = int(c * n * np.log(4 * n) / eps**2)
            G, w = gen(rng, n, k)
            F, lam, r = whiten(G, w)
            out = []
            for meth in ["plain", "scaled", "boosted"]:
                res = evaluate(F, w, lam, r, eps, meth, 200, rng)
                out.append(
                    f"{meth}: spec={res['spec']:.2f} size={res['size']:.2f} both={res['both']:.2f}"
                )
            print(
                f"  {name:31s} c={c} k={int(round(w.sum())):5d} maxlam={lam.max():6.3f} | "
                + " | ".join(out)
            )


if __name__ == "__main__":
    main()
