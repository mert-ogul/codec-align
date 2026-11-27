import dcor
import numpy as np
import ot
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

K = 10


def unit(x, ref=None):
    """Clip values as Huh et al. (2024) do by default (each row's 95th percentile of |ref|,
    averaged over rows; ref defaults to x), then scale rows to length 1."""
    ref = x if ref is None else ref
    c = np.quantile(np.abs(ref[valid(ref)]), 0.95, axis=1).mean()
    x = np.clip(x, -c, c).astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def valid(x):
    return ~np.isnan(x).any(1)


def knn(x, k=K):
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    m = np.zeros(s.shape, bool)
    np.put_along_axis(m, np.argpartition(-s, k, axis=1)[:, :k], True, axis=1)
    return m


def overlap(x, y, k=K):
    """Per clip: the share of its k nearest neighbours that both sides agree on."""
    return (knn(x, k) & knn(y, k)).sum(1) / k


def hsic(a, b):
    """Unbiased HSIC estimator (Song et al., 2012), written as in the Huh et al. (2024) code."""
    n = len(a)
    a, b = a.copy(), b.copy()
    np.fill_diagonal(a, 0)
    np.fill_diagonal(b, 0)
    return ((a * b.T).sum() + a.sum() * b.sum() / ((n - 1) * (n - 2)) - 2 * a.sum(0) @ b.sum(1) / (n - 2)) / (n * (n - 3))


def cka(a, b):
    return hsic(a, b) / np.sqrt(hsic(a, a) * hsic(b, b))


def mutual_knn(x, y, d):
    return overlap(x, y).mean()


def cknna(x, y, d):
    """HSIC over pairs that are neighbours on both sides, normalised by each side's own neighbour pairs."""
    kx, ky, mx, my = x @ x.T, y @ y.T, knn(x), knn(y)
    m = mx & my
    return hsic(m * kx, m * ky) / np.sqrt(hsic(mx * kx, mx * kx) * hsic(my * ky, my * ky))


def trust(x, y, d):
    return {"trust": trustworthiness(y, x, n_neighbors=K), "continuity": trustworthiness(x, y, n_neighbors=K)}


def debiased_cka(x, y, d):
    return cka(x @ x.T, y @ y.T)


def rsa(x, y, d):
    """Spearman between the two correlation-distance (1 - Pearson r) matrices, as in Kriegeskorte et al. (2008)."""
    i, j = np.triu_indices(len(x), 1)
    r = lambda a: np.corrcoef(a)[i, j]
    return spearmanr(r(x), r(y)).statistic


def distance_corr(x, y, d):
    return {"dcor": dcor.u_distance_correlation_sqr(x, y), "pdcor": dcor.partial_distance_correlation(x, y, d.z)}


def gromov(x, y, d):
    """As in Li et al. (2026): angular distances, audio side rescaled so the off-diagonal medians match, 1,000 iterations."""
    cx, cy = (np.arccos(np.clip(a @ a.T, -1, 1)) for a in (x, y))
    i, j = np.triu_indices(len(x), 1)
    cx *= np.median(cy[i, j]) / np.median(cx[i, j])
    plan, log = ot.gromov.gromov_wasserstein(cx, cy, log=True, max_iter=1000, numItermaxEmd=10**7)
    m = plan.argmax(1)
    return {
        "gw": log["gw_dist"],
        "gw_exact": (m == np.arange(len(m))).mean(),
        "gw_class": (d.labels[m] == d.labels).mean(),
        "gw_group": (d.groups[m] == d.groups).mean(),
    }


def purity(x, d):
    return (knn(x) & (d.labels[:, None] == d.labels)).sum(1).mean() / K


# each takes (audio-side vectors, text-side vectors, info on the same clips)
METRICS = {
    "mknn": mutual_knn,
    "cknna": cknna,
    "trust": trust,
    "cka": debiased_cka,
    "rsa": rsa,
    "dcor": distance_corr,
    "gw": gromov,
}


def pairwise(x, y, d):
    out = {"purity_audio": purity(x, d), "purity_text": purity(y, d)}
    for name, f in METRICS.items():
        v = f(x, y, d)
        out.update(v if isinstance(v, dict) else {name: v})
    return out


def chance(d, class_groups):
    """Expected scores when the pairing between clips and captions is random."""
    n = len(d.labels)
    same = lambda a: ((np.bincount(a) / n) ** 2).sum()
    return {
        "purity_audio": same(d.labels), "purity_text": same(d.labels),
        "mknn": K / (n - 1), "cknna": 0, "trust": 0.5, "continuity": 0.5, "cka": 0, "rsa": 0, "dcor": 0, "pdcor": 0,
        "gw_exact": 1 / n, "gw_class": same(d.labels), "gw_group": same(d.groups),
        **{a: 1 / len(class_groups) for a in ASIF},
        **{a + "_group": (class_groups[:, None] == d.groups).mean() for a in ASIF},
    }


# ASIF (Norelli et al., 2023) keeps the top k bank similarities and raises them to the power p.
# k=None, p=1 is the plain relative representation of Moschella et al. (2023).
ASIF = {"asif": (32, 8), "relrep": (None, 1)}


def asif_rep(a, bank, k, p):
    """As in the ASIF code: keep the k largest inner products, raise them to the power p, scale to length 1."""
    s = a @ bank.T
    if k:
        top = np.argpartition(-s, k, axis=1)[:, :k]
        v = np.take_along_axis(s, top, 1) ** p
        s = np.zeros_like(s)
        np.put_along_axis(s, top, v, 1)
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def asif(x_bank, y_bank, x_query, y_class, k, p):
    """Index of the best-matching class text for each query clip, found through the bank pairs."""
    return (asif_rep(x_query, x_bank, k, p) @ asif_rep(y_class, y_bank, k, p).T).argmax(1)
