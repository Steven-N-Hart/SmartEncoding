"""The exact sampling floor of uniform random tile selection (main text, "A sampling floor
for random tile selection").

Fig. 2 and Supplementary Table 4 (`figures/fig_floor.py`) and the floor check
(`aim1.annotations.floor_check`) use these functions, so the study has one version of the
floor.

Fraction budgets: a lesion of largest dimension d is a disc; tile centers form a
square grid of spacing s; the disc lands at a uniform random offset; the hit
probability is 1 - E[(1 - phi)^K], where K is the number of tile centers inside
the disc. `k_pmf()` takes the diameter in grid units, D = d / s. The offset average
uses a stratified M x M grid (U, V) over one grid cell. Count budgets use the exact
hypergeometric formula (main text, "A sampling floor for random tile selection").
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

M = 200
_g = (np.arange(M) + 0.5) / M
U, V = (a.ravel() for a in np.meshgrid(_g, _g))


def k_pmf(D):
    """Distribution of the number of unit-grid points inside a disc of diameter D."""
    r = D / 2.0
    i = np.arange(int(np.floor(-r)) - 1, int(np.ceil(1 + r)) + 2)
    h2 = r * r - (i[None, :] - U[:, None]) ** 2
    ok = h2 >= 0
    h = np.sqrt(np.where(ok, h2, 0.0))
    n = np.floor(V[:, None] + h) - np.ceil(V[:, None] - h) + 1
    k = np.where(ok, n, 0).sum(axis=1).astype(int)
    return np.bincount(k) / k.size


def p_hit(pmf, phi):
    """Probability that a random fraction phi of the tiles includes a lesion tile."""
    return 1.0 - np.sum(pmf * (1.0 - phi) ** np.arange(pmf.size))


def phi95(pmf):
    """The fraction budget with a hit probability of 0.95; NaN if phi = 1 cannot reach it."""
    if pmf[0] >= 0.05:  # even phi = 1 cannot reach 0.95 (n.r.)
        return np.nan
    return brentq(lambda f: p_hit(pmf, f) - 0.95, 1e-7, 1.0)


def p_hit_count(N, L, b):
    """Probability that b random tiles of N include one of the L lesion tiles (the hypergeometric formula)."""
    b = np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_miss = (gammaln(N - L + 1) - gammaln(N - L - b + 1)
                    - gammaln(N + 1) + gammaln(N - b + 1))
    return np.where(b <= N - L, 1.0 - np.exp(log_miss), 1.0)
