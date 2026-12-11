"""(a) packing constraints, (b) derandomized boosted rounding, (c) auto-eps heuristic for small k."""

import numpy as np
from boosted_rounding.rws import boosted_probabilities

rng = np.random.default_rng(4)


def boosted_p(w, lam, r, eps, theta=None):
    """Evaluate manuscript boost probabilities with an optional explicit theta."""
    return boosted_probabilities(w, lam, r, eps, theta=theta)


def derandomize(F, w, lam, r, eps, costs, budgets, hard_card=None):
    """Method of conditional expectations with the pessimistic estimator
    Psi = tr exp(theta(t I - S_dec - Q_undec)) + sum_j exp(s_j(c_j(J_dec) - C_j)) prod_undec (1 + p_i(e^{s_j c_ji} - 1))."""
    th = 2 * np.log(4 * r) / eps
    t = 1 - eps
    p = boosted_p(w, lam, r, eps)
    q = (1 - eps / 2) * w
    B = [f @ f.T for f in F]
    Q = sum(qi * b for qi, b in zip(q, B))
    S = np.zeros((r, r))
    beta = 1 - eps / 4
    s = [np.log(1 / beta) / c.max() for c in costs]
    used = [0.0] * len(costs)
    # log of prod over undecided of (1 + p_i(e^{s c_i} - 1)), per constraint
    logmgf = [np.log1p(p * np.expm1(sj * c)) for sj, c in zip(s, costs)]
    rest = [lm.sum() for lm in logmgf]
    x = np.zeros(len(w), bool)

    def trexp(M):
        """Compute the trace of a symmetric matrix exponential through its eigenvalues."""
        return np.exp(np.linalg.eigvalsh(M)).sum()

    for i in range(len(w)):
        Q = Q - q[i] * B[i]
        for j in range(len(costs)):
            rest[j] -= logmgf[j][i]
        vals = []
        for xi in (0, 1):
            Si = S + xi * B[i]
            psi = trexp(th * (t * np.eye(r) - Si - Q))
            for j in range(len(costs)):
                psi += np.exp(
                    s[j] * (used[j] + xi * costs[j][i] - budgets[j]) + rest[j]
                )
            vals.append(psi)
        xi = int(vals[1] < vals[0])
        if hard_card is not None and x.sum() >= hard_card:
            xi = 0
        x[i] = xi
        if xi:
            S += B[i]
            for j in range(len(costs)):
                used[j] += costs[j][i]
    return x, min(vals)
