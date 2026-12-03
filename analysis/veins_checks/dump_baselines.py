"""Write the baseline drawings of the final held-out vein table as files for
``orientation_ablation.py --extra``. Needs the real_leaves checkout WITH its data
(``dataset/shape_2d/derived``: the vein trees, the outline banks and ``heldout_final/``), so it
runs on a machine restored from the backup, not on the public release data.

    cd ~/real_leaves   # or D:\\real_leaves_code\\real_leaves once the dataset is extracted
    uv run python <tomato-leaf-gen>/analysis/veins_checks/dump_baselines.py --output baselines/

For each collection, the same 500 held-out leaflets as ``veins.evaluate`` (seed 0) and the same
drawings as ``results/veins/heldout_final.sh``:
- ``tps``, ``colonization``: recomputed exactly as ``veins/evaluate.py`` lines 146-187;
- ``oracle``, ``ayub``: ``heldout_final/<row>_<collection>.npz``, put in the order of the 500;
- ``benfenati``: the first 500 of ``heldout_final/benfenati.npz`` with its own masks.
Writes ``<output>/<row>_<collection>.npz`` (``veins`` uint8 256 px, ``masks``, ``instance_id``).
Then, on any machine with the release data: ``python analysis/veins_checks/orientation_ablation.py --extra <output>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tomato_leaf_generator.veins.colonization import grow
from tomato_leaf_generator.veins.evaluate import DERIVED, _outlines
from tomato_leaf_generator.veins.raster import to_shape_frame, vein_image
from tomato_leaf_generator.veins.transfer import transfer
from tomato_leaf_generator.veins.tree import VeinTree

SUBSETS = ("chamber", "field", "BILs", "tomato_entire", "tomato_asymmetry")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    H = DERIVED / "heldout_final"
    for s in SUBSETS:
        folder, banks = DERIVED / f"sam3_{s}_veins", DERIVED / f"sam3_{s}_models"
        keys = ("instance_id", "veins", "masks")
        with np.load(folder / "raster256_split75.npz") as f:
            train = {k: f[k] for k in keys}
        with np.load(folder / "raster256_split75_holdout.npz") as f:
            held = {k: f[k] for k in keys}
        rng = np.random.default_rng(0)
        pick = np.sort(rng.permutation(len(held["instance_id"]))[:500])
        ids, masks = held["instance_id"][pick], held["masks"][pick]
        targets = _outlines(banks / "split75_holdout.npz", ids)
        t = masks.reshape(len(pick), -1).astype(np.float32)
        iou = np.zeros((2, len(pick), len(train["masks"])), np.float32)
        for i in range(0, len(train["masks"]), 1000):
            block = train["masks"][i : i + 1000]
            for j, d in enumerate((block, block[:, :, ::-1])):
                d = d.reshape(len(d), -1).astype(np.float32)
                inter = t @ d.T
                iou[j, :, i : i + 1000] = inter / (t.sum(1)[:, None] + d.sum(1) - inter)
        tps, col = [], []
        for n, (target, mask) in enumerate(zip(targets, masks, strict=True)):
            mirror = 1 if iou[0, n].max() >= iou[1, n].max() else -1
            k = int(np.argmax(iou[0, n] if mirror == 1 else iou[1, n]))
            donor_id = train["instance_id"][k]
            d = np.load(folder / f"{donor_id}.npz")
            tree = VeinTree(d["child"], d["parent"], d["flow"]).mapped(to_shape_frame)
            donor = _outlines(banks / "split75.npz", np.array([donor_id]))[0]
            moved = transfer(tree, donor, target, mirror=mirror)
            tps.append((vein_image(moved, 256, fine=True) * 255).astype(np.uint8) * mask)
            col.append((vein_image(grow(target, seed=0), 256, fine=True) * 255).astype(np.uint8) * mask)
        for label, v in (("tps", tps), ("colonization", col)):
            np.savez_compressed(args.output / f"{label}_{s}.npz", veins=np.array(v), masks=masks, instance_id=ids)
        for label in ("oracle", "ayub"):
            f = H / f"{label}_{s}.npz"
            if not f.exists():
                continue
            g = np.load(f)
            row = {k: i for i, k in enumerate(g["instance_id"])}
            keep = [i for i, k in enumerate(ids) if k in row]
            v = np.array([g["veins"][row[ids[i]]] for i in keep])
            np.savez_compressed(args.output / f"{label}_{s}.npz", veins=v, masks=masks[keep], instance_id=ids[keep])
        if (H / "benfenati.npz").exists():
            g = np.load(H / "benfenati.npz")
            np.savez_compressed(args.output / f"benfenati_{s}.npz", veins=g["veins"][:500], masks=g["masks"][:500])
        print(s, "done", flush=True)


if __name__ == "__main__":
    main()
