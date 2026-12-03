"""B10. How noisy is a 1-NNA on 500 + 500 leaflets?

    python analysis/veins_checks/bootstrap.py [--reps 1000]

Three estimates, per collection and statistic set (16 / 11), on the rows ideal, VeinFlow,
VeinFlow+repair of the final table (same leaflets as ``evaluate.py``):

1. ``bootstrap``: both sets resampled with replacement (B = ``--reps``) and the 1-NNA recomputed.
   A resampled leaflet must not find its own copy as nearest neighbour (that would inflate the
   accuracy), so copies of the same leaflet are mutually excluded from the neighbour search.
   Reported: standard deviation and 2.5-97.5 % percentiles.
2. ``null``: the real-vs-real spread. 500 training leaflets drawn at random from a pool of
   3000 (``--reps`` draws), each against the fixed 500 held-out leaflets; the spread of this
   1-NNA (true value 0.5) is the noise of the ``ideal`` row.
3. ``binomial``: sqrt(p (1 - p) / 2n), the standard error if the 2n leave-one-out decisions were
   independent (they are not quite: 1-NN decisions share neighbours).
Writes ``results/bootstrap.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.spatial.distance import cdist

from common import RESULTS, SUBSETS, load, veinflow
from leafgen.veins import metrics
from leafgen.veins.connect import bridge_loopcut


def nna_boot(gen: np.ndarray, real: np.ndarray, reps: int, rng) -> np.ndarray:
    n = min(len(gen), len(real))
    gen, real = gen[:n], real[:n]
    mu, sd = real.mean(0), real.std(0) + 1e-9
    x = np.vstack([(gen - mu) / sd, (real - mu) / sd])
    d = cdist(x, x)
    label = np.r_[np.zeros(n), np.ones(n)]
    out = np.empty(reps)
    for b in range(reps):
        idx = np.r_[rng.integers(0, n, n), n + rng.integers(0, n, n)]
        db = d[np.ix_(idx, idx)]
        db[idx[:, None] == idx[None, :]] = np.inf  # itself and its own copies
        out[b] = (label[idx][np.argmin(db, 1)] == label[idx]).mean()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=1000)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    result = {"reps": args.reps, "rows": []}
    for subset in SUBSETS:
        train, held, pick, some = load(subset)
        ids, masks = held["instance_id"][pick], held["masks"][pick]
        drawn = veinflow(subset, ids)
        repaired = np.array([(bridge_loopcut(v, m) * 255).round().astype(np.uint8) for v, m in zip(drawn, masks)])
        pool = np.sort(np.random.default_rng(1).permutation(len(train["instance_id"]))[:3000])
        for binary in (False, True):
            real = metrics.table(held["veins"][pick], masks, True, binary)
            sets = {
                "ideal": metrics.table(train["veins"][some], train["masks"][some], True, binary),
                "VeinFlow": metrics.table(drawn, masks, True, binary),
                "VeinFlow+repair": metrics.table(repaired, masks, True, binary),
            }
            pool_t = metrics.table(train["veins"][pool], train["masks"][pool], True, binary)
            n = len(pick)
            null = np.array([
                metrics.compare(pool_t[rng.choice(len(pool), n, replace=False)], real)["one_nna"]
                for _ in range(args.reps)
            ])
            result["rows"].append(dict(subset=subset, binary=binary, label="null (real vs real)", n=n,
                                       mean=float(null.mean()), sd=float(null.std()),
                                       p2_5=float(np.percentile(null, 2.5)), p97_5=float(np.percentile(null, 97.5))))
            for label, gen in sets.items():
                point = metrics.compare(gen, real)["one_nna"]
                boot = nna_boot(gen, real, args.reps, rng)
                result["rows"].append(dict(
                    subset=subset, binary=binary, label=label, n=n, one_nna=point,
                    boot_mean=float(boot.mean()), boot_sd=float(boot.std()),
                    p2_5=float(np.percentile(boot, 2.5)), p97_5=float(np.percentile(boot, 97.5)),
                    binomial_se=float(np.sqrt(point * (1 - point) / (2 * n))),
                ))
            print([r for r in result["rows"] if r["subset"] == subset and r["binary"] == binary], flush=True)
            (RESULTS / "bootstrap.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
