"""A2. Sensitivity of the vein feature spaces to controlled damage of REAL veins.

    python analysis/veins_checks/sensitivity.py [--subsets chamber field] [--spaces stats botany dinov2]

For each collection the held-out photos are split in two halves at random (seed 0, by photo, so
no photo is on both sides). Reference R: up to 500 leaflets of one half, undamaged. Set D: up to
500 leaflets of the other half, damaged with ``damage.py`` at growing strengths (strength 0 =
undamaged: the real-vs-real floor). Each damaged D is compared with R by the same code as the
tables (``veins.known.table`` / ``veins.known.compare``) in every space: 16 statistics, 11
order-free statistics, botanical characters, botanical + minor, VLA alone, DINOv2 on the grey and
on the binary raster. Damaging the leaflets of R themselves would make each damaged leaflet's
nearest neighbour its own original and push the 1-NNA below 0.5 for mild damage; hence two halves.
Rows: ``results/sensitivity.jsonl`` (resumable).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from common import RESULTS, SUBSETS, append, done, photo
from damage import KINDS, damage
from leafgen.paths import DATA
from leafgen.veins import known

OUT = RESULTS / "sensitivity.jsonl"
ALL = (
    ("stats", False),
    ("stats", True),
    ("botany", False),
    ("botany_minor", False),
    ("botany", True),
    ("dinov2", False),
    ("dinov2", True),
)


def halves(subset: str, n: int = 500, seed: int = 0):
    with np.load(DATA / f"sam3_{subset}_veins" / "raster256_split75_holdout.npz") as f:
        ids, veins, masks = f["instance_id"], f["veins"], f["masks"]
    ph = photo(ids)
    rng = np.random.default_rng(seed)
    photos = rng.permutation(np.unique(ph))
    a = np.isin(ph, photos[: len(photos) // 2])
    ia, ib = np.nonzero(a)[0], np.nonzero(~a)[0]
    k = min(n, len(ia), len(ib))
    ia, ib = np.sort(rng.choice(ia, k, replace=False)), np.sort(rng.choice(ib, k, replace=False))
    return (veins[ia], masks[ia]), (veins[ib], masks[ib]), len(np.unique(ph))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    p.add_argument("--spaces", nargs="+", default=["stats", "botany", "botany_minor", "dinov2"])
    args = p.parse_args()
    spaces = [s for s in ALL if s[0] in args.spaces]
    seen = done(OUT, ("subset", "kind", "strength", "space", "binary"))
    for subset in args.subsets:
        (rv, rm), (dv, dm), n_photos = halves(subset)
        real = {}
        for kind, (_, strengths) in KINDS.items():
            for strength in (0, *strengths):
                if strength == 0 and kind != "remove_minor":
                    continue  # one undamaged row per space and subset
                label = "none" if strength == 0 else kind
                todo = [s for s in spaces if (subset, label, strength, *s) not in seen]
                if not todo:
                    continue
                images = dv if strength == 0 else damage(dv, dm, kind, strength, seed=1)
                for space, binary in todo:
                    t0 = time.time()
                    if (space, binary) not in real:
                        real[space, binary] = known.table(space, rv, rm, True, binary)
                    gen = known.table(space, images, dm, True, binary)
                    r = known.compare(space, gen, real[space, binary])
                    row = dict(
                        subset=subset, kind=label, strength=strength, space=space, binary=binary,
                        n=len(rv), n_photos=n_photos,
                        **{k: v for k, v in r.items() if k in ("one_nna", "one_nna_raw", "w1_mean", "fd", "kid")},
                    )
                    append(OUT, row)
                    print(f"{subset:16} {label:18} {strength:5} {space:13} {binary!s:5} "
                          f"1-NNA {r['one_nna']:.3f}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
