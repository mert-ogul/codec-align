# Checks metrics.py against line-by-line ports of the reference code (platonic-rep metrics.py,
# ASIF relreps.py), independent formulas, and known values on synthetic data. Runs on CPU in about a minute.
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

import metrics as M

rng = np.random.default_rng(1)


def prh_prepare(f):  # measure_alignment.prepare_features with the CLI default exact=False, then F.normalize
    q = np.quantile(np.abs(f), 0.95, axis=1).mean()
    f = np.clip(f, -q, q)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def prh_knn(f, k):
    s = f @ f.T
    np.fill_diagonal(s, -1e8)
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def prh_mutual_knn(a, b, k=10):
    n = len(a)
    ma, mb = np.zeros((n, n)), np.zeros((n, n))
    np.put_along_axis(ma, prh_knn(a, k), 1, 1)
    np.put_along_axis(mb, prh_knn(b, k), 1, 1)
    return ((ma * mb).sum(1) / k).mean()


def prh_hsic(K, L):
    m = len(K)
    K, L = K.copy(), L.copy()
    np.fill_diagonal(K, 0)
    np.fill_diagonal(L, 0)
    return ((K * L.T).sum() + K.sum() * L.sum() / ((m - 1) * (m - 2)) - 2 * (K @ L).sum() / (m - 2)) / (m * (m - 3))


def prh_cknna(a, b, k=10):
    def sim(K, L):
        masks = []
        for A in (K, L):
            h = A.copy()
            np.fill_diagonal(h, -np.inf)
            m = np.zeros_like(A)
            np.put_along_axis(m, np.argsort(-h, 1)[:, :k], 1, 1)
            masks.append(m)
        mask = masks[0] * masks[1]
        return prh_hsic(mask * K, mask * L)
    K, L = a @ a.T, b @ b.T
    return sim(K, L) / (np.sqrt(sim(K, K) * sim(L, L)) + 1e-6)


def ucentred_cka(K, L):  # CKA from U-centred Gram matrices (Song et al., 2012)
    def uc(A):
        A = A.copy()
        np.fill_diagonal(A, 0)
        n = len(A)
        U = A - A.sum(0, keepdims=True) / (n - 2) - A.sum(1, keepdims=True) / (n - 2) + A.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(U, 0)
        return U
    Ku, Lu = uc(K), uc(L)
    return (Ku * Lu).sum() / np.sqrt((Ku * Ku).sum() * (Lu * Lu).sum())


def asif_ref(zimgs, ztxts, aimgs, atxts, k, p):  # relreps.zero_shot_classification, one anchor set, one template
    def rep(y, basis):
        ip = y @ basis.T
        idx = np.argsort(-ip, 1)[:, :k]
        out = np.zeros_like(ip)
        np.put_along_axis(out, idx, np.take_along_axis(ip, idx, 1) ** p, 1)
        return out / np.sqrt((out * out).sum(1, keepdims=True))
    return (rep(zimgs, aimgs) @ rep(ztxts, atxts).T).argmax(1)


def ravel_ref(frames, y, k=100):  # RAVEL code's small-set path (sklearn full-SVD PCA), eq. 6 as a double loop, top-k sets
    def white(a):
        p = PCA(svd_solver="full").fit(a)
        keep = p.explained_variance_ > 1e-10
        a = (a - p.mean_) @ p.components_[keep].T / np.sqrt(p.explained_variance_[keep] + 1e-4)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def top(s):
        np.fill_diagonal(s, -np.inf)
        return [set(np.argsort(-r)[:k]) for r in s]

    f = np.split(white(np.concatenate(frames)), np.cumsum([len(a) for a in frames])[:-1])
    sx = np.array([[((a @ b.T).max(1).mean() + (b @ a.T).max(1).mean()) / 2 for b in f] for a in f])
    y = white(y)
    return np.mean([len(a & b) / k for a, b in zip(top(sx), top(y @ y.T))])


def show(name, ours, ref):
    print(f"{name:42s} ours {ours: .6f}   reference {ref: .6f}")


n, C = 600, 30
labels = rng.integers(0, C, n)
d = SimpleNamespace(labels=labels, groups=labels // 10)
centres = rng.normal(size=(C, 48))
raw_x = centres[labels] + rng.normal(size=(n, 48)) + 3 * rng.normal(size=(1, 48))
raw_y = centres[labels] @ rng.normal(size=(48, 80)) + 2 * rng.normal(size=(n, 80))
raw_y[:, 5] *= 40
x, y = M.unit(raw_x), M.unit(raw_y)
px, py = prh_prepare(raw_x), prh_prepare(raw_y)
d.z = rng.normal(size=(n, 3))

print("Against the reference code")
show("preprocessing, largest difference", np.abs(x - px).max(), 0)
show("mutual kNN", M.mutual_knn(x, y, d), prh_mutual_knn(px, py))
show("debiased CKA vs reference hsic_unbiased", M.debiased_cka(x, y, d), prh_hsic(x @ x.T, y @ y.T) / np.sqrt(prh_hsic(x @ x.T, x @ x.T) * prh_hsic(y @ y.T, y @ y.T)))
show("debiased CKA vs U-centred formula", M.debiased_cka(x, y, d), ucentred_cka(x @ x.T, y @ y.T))
show("CKNNA (reference has +1e-6)", M.cknna(x, y, d), prh_cknna(px, py))
show("RSA vs scipy correlation distance", M.rsa(x, y, d), spearmanr(pdist(x, "correlation"), pdist(y, "correlation")).statistic)
test = np.arange(n) >= 450
y_class = M.unit(centres @ rng.normal(size=(48, 80)))
for k, p in M.ASIF.values():
    ours = M.asif(x[~test], y[~test], x[test], y_class, k, p)
    ref = asif_ref(x[test], y_class, x[~test], y[~test], k or len(x), p)
    show(f"ASIF k={k} p={p}, same predictions", (ours == ref).mean(), 1)
g = np.random.default_rng(2)  # own generator, so the draws below stay as they were
frames = [centres[c] + g.normal(size=(g.integers(2, 12), 48)) for c in labels[:300]]
one = lambda v: M.ravel_sim(list(v[:, None]), "cpu")
show("RAVEL, frames of different lengths", M.ravel(M.ravel_sim(frames, "cpu"), one(raw_y[:300])).mean(), ravel_ref(frames, raw_y[:300]))

print("\nKnown values: same geometry (rotation) and unrelated data")
a = rng.normal(size=(300, 32))
a /= np.linalg.norm(a, axis=1, keepdims=True)
rot = a @ np.linalg.qr(rng.normal(size=(32, 32)))[0]
rand = rng.normal(size=(300, 40))
rand /= np.linalg.norm(rand, axis=1, keepdims=True)
e = SimpleNamespace(labels=np.arange(300) % 10, groups=np.arange(300) % 2, z=rng.normal(size=(300, 3)))
for name, f in [("mknn", M.mutual_knn), ("cknna", M.cknna), ("cka", M.debiased_cka), ("trust", M.trust), ("dcor", M.distance_corr), ("gw", M.gromov)]:
    print(f"{name:6s} same: {f(a, rot, e)}\n       unrelated: {f(a, rand, e)}")
print(f"ravel  same: {M.ravel(one(a), one(rot)).mean()}\n       unrelated: {M.ravel(one(a), one(rand)).mean()}")
print("chance:", M.chance(e, np.arange(10) % 2))
