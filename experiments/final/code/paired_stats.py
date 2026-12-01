"""Paired uncertainty for two pre-specified comparisons on independent wines."""
import numpy as np

B_BOOT = 10_000
B_PERM = 100_000
BOOT_SEED = 54201
PERM_SEED = 54202


def paired(differences, permutations=True):
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 2 or not np.isfinite(d).all():
        raise ValueError("Expected one finite row per wine and two paired differences.")
    n = len(d)
    delta = d.mean(axis=0)
    bootstrap = np.empty((B_BOOT, 2))
    rng = np.random.default_rng(BOOT_SEED)
    for start in range(0, B_BOOT, 256):
        stop = min(start + 256, B_BOOT)
        indices = rng.integers(n, size=(stop - start, n))
        bootstrap[start:stop] = d[indices].mean(axis=1)
    lo, hi = np.quantile(bootstrap, [.025, .975], axis=0)
    out = [{"delta": delta[j], "ci_lo": lo[j], "ci_hi": hi[j]} for j in range(2)]
    if not permutations:
        return out
    rng = np.random.default_rng(PERM_SEED)
    exceed = np.zeros(2, dtype=int)
    tolerance = 32 * np.finfo(float).eps * np.mean(np.abs(d), axis=0)
    for start in range(0, B_PERM, 256):
        count = min(256, B_PERM - start)
        signs = 2 * rng.integers(0, 2, size=(count, n), dtype=np.int8) - 1
        t = signs @ d / n
        exceed += (np.abs(t) >= np.abs(delta) - tolerance).sum(axis=0)
    p = (1 + exceed) / (B_PERM + 1)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(2)
    adjusted[order] = np.minimum(1, np.maximum.accumulate([2 * p[order[0]], p[order[1]]]))
    for j in range(2):
        out[j].update(p=p[j], p_holm=adjusted[j], extreme=int(exceed[j]))
    return out


def self_check():
    zero = paired(np.zeros((8, 2)))
    assert all(x["delta"] == x["ci_lo"] == x["ci_hi"] == 0 and x["p"] == x["p_holm"] == 1 for x in zero)
    diff = np.column_stack([np.array([1., 0., 1., -1., 2., 1.]), np.ones(6)])
    positive, negative = paired(diff), paired(-diff)
    for a, b in zip(positive, negative):
        np.testing.assert_allclose([a["delta"], a["ci_lo"], a["ci_hi"]], [-b["delta"], -b["ci_hi"], -b["ci_lo"]])
        assert a["p"] == b["p"] and a["p_holm"] == b["p_holm"]
    # Six equal nonzero differences: the only equally extreme sign patterns are all + and all -.
    assert abs(positive[1]["p"] - 2 / 64) < .003
    return True


if __name__ == "__main__":
    assert self_check()
    print("Zero, sign reversal, interval reversal, ties and a six-wine exact null passed.")
