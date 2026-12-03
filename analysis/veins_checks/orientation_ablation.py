"""A3. Orientation ablation: 1-NNA of the main rows with the six angle bins removed, or collapsed
into one value (the mean angle, from the bin centres 7.5 ... 82.5 degrees).

    python analysis/veins_checks/orientation_ablation.py [--extra DIR]

Rows computed here from the release data: ideal, VeinFlow, VeinFlow+repair (same leaflets and
code as ``evaluate.py``). ``--extra DIR``: also every ``DIR/<label>_<collection>.npz`` holding
``veins`` (uint8, 256 px) and ``masks`` for the same 500 held-out leaflets (``instance_id`` in the
order of ``common.load``'s ``pick``), e.g. the TPS and colonisation rows written by
``dump_baselines.py`` on a machine with the real_leaves data. Benfenati draws its own outlines:
its file holds its own ``masks``.
Rows: ``results/orientation_ablation.jsonl``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import RESULTS, SUBSETS, append, load, veinflow
from leafgen.veins import metrics
from leafgen.veins.connect import bridge_loopcut

OUT = RESULTS / "orientation_ablation.jsonl"
CENTRES = np.arange(6) * 15 + 7.5


def variants(table: np.ndarray, binary: bool) -> dict:
    names = metrics.BINARY if binary else (*metrics.NAMES, *metrics.FINE)
    ang = [i for i, k in enumerate(names) if k.startswith("angle_")]
    rest = [i for i in range(len(names)) if i not in ang]
    mean = table[:, ang] @ CENTRES / np.maximum(table[:, ang].sum(1), 1e-9)
    return {
        "full": table,
        "no_angle": table[:, rest],
        "mean_angle": np.column_stack([table[:, rest], mean]),
    }


def one_nna(gen: np.ndarray, real: np.ndarray) -> float:
    mu, sd = real.mean(0), real.std(0) + 1e-9
    return metrics._one_nna((gen - mu) / sd, (real - mu) / sd)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--extra", type=Path, default=None)
    args = p.parse_args()
    for subset in SUBSETS:
        train, held, pick, some = load(subset)
        ids, masks = held["instance_id"][pick], held["masks"][pick]
        drawn = veinflow(subset, ids)
        sets = {
            "ideal": (train["veins"][some], train["masks"][some]),
            "VeinFlow": (drawn, masks),
            "VeinFlow+repair": (
                np.array([(bridge_loopcut(v, m) * 255).round().astype(np.uint8) for v, m in zip(drawn, masks)]),
                masks,
            ),
        }
        if args.extra is not None:
            for f in sorted(args.extra.glob(f"*_{subset}.npz")):
                g = np.load(f)
                sets[f.name[: -len(f"_{subset}.npz")]] = (g["veins"], g["masks"])
        for binary in (False, True):
            real = variants(metrics.table(held["veins"][pick], masks, True, binary), binary)
            for label, (v, m) in sets.items():
                n = min(len(v), len(pick))
                gen = variants(metrics.table(v[:n], m[:n], True, binary), binary)
                for name in gen:
                    r = dict(subset=subset, label=label, binary=binary, variant=name, n=n,
                             dims=int(gen[name].shape[1]), one_nna=one_nna(gen[name], real[name]))
                    append(OUT, r)
                    print(r, flush=True)


if __name__ == "__main__":
    main()
