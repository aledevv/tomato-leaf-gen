"""Controlled damage of real vein rasters, for the sensitivity test of the vein feature spaces.

Works on the 256 px rasters of ``data/sam3_<collection>_veins`` (uint8, five levels: 0 background,
89 finer veins, 115 tertiary, 191 secondary, 255 midrib; ``veins.raster.VALUE``). Every function
takes one raster, its outline mask, a strength and a numpy Generator, and returns a new raster
of the same kind, clipped to the mask. Four kinds of damage, each at growing strengths:

- ``remove_minor``: drop a fraction of the minor-vein segments (tertiary and finer). The minor
  veins (values 89 and 115) are cut into segments at the junctions of their skeleton; each
  segment is dropped with probability ``strength``.
- ``cut``: break the network: ``strength`` cuts per 100 px of vein skeleton (every order), each
  a disk of radius 2 px set to background at a random skeleton pixel.
- ``thicken``: grey dilation with a square of side ``strength`` px (orders kept: max filter).
- ``rotate_secondaries``: every secondary (connected piece of value 191 outside the midrib) is
  rotated about its point nearest the midrib by ``strength`` degrees towards the tip, so its
  angle to the midrib becomes more acute; the minor veins it carried stay where they were.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EIGHT = np.ones((3, 3), bool)
FINE, TERT, SEC, MID = 89, 115, 191, 255


def _segments(skel: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the pieces of a skeleton between its junctions (pixels with 3+ neighbours)."""
    nb = ndi.convolve(skel.astype(np.int32), EIGHT.astype(np.int32), mode="constant") - 1
    junc = skel & (nb >= 3)
    lab, n = ndi.label(skel & ~ndi.binary_dilation(junc, EIGHT), EIGHT)
    return lab, n


def remove_minor(v: np.ndarray, m: np.ndarray, strength: float, rng) -> np.ndarray:
    minor = (v > 0) & (v <= TERT)
    if not minor.any() or strength <= 0:
        return v.copy()
    lab, n = _segments(skeletonize(minor))
    if n == 0:
        return v.copy()
    # every minor pixel belongs to the nearest labelled skeleton pixel
    _, (ri, ci) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    owner = lab[ri, ci] * minor
    drop = np.r_[False, rng.random(n) < strength]
    out = v.copy()
    out[drop[owner]] = 0
    return out * (m > 0)


def cut(v: np.ndarray, m: np.ndarray, strength: float, rng, radius: int = 2) -> np.ndarray:
    skel = skeletonize(v > 0)
    rr, cc = np.nonzero(skel)
    k = rng.poisson(strength * len(rr) / 100.0) if len(rr) else 0
    out = v.copy()
    if k == 0:
        return out
    pick = rng.choice(len(rr), size=min(k, len(rr)), replace=False)
    holes = np.zeros(v.shape, bool)
    holes[rr[pick], cc[pick]] = True
    disk = np.hypot(*np.mgrid[-radius : radius + 1, -radius : radius + 1]) <= radius
    holes = ndi.binary_dilation(holes, disk)
    out[holes] = 0
    return out * (m > 0)


def thicken(v: np.ndarray, m: np.ndarray, strength: float, rng) -> np.ndarray:
    side = int(strength)
    if side <= 1:
        return v.copy()
    return ndi.grey_dilation(v, size=(side, side)) * (m > 0)


def rotate_secondaries(v: np.ndarray, m: np.ndarray, strength: float, rng) -> np.ndarray:
    if strength == 0:
        return v.copy()
    mid = v == MID
    lab, n = ndi.label(v == SEC, EIGHT)
    out = v.copy()
    if n == 0:
        return out
    mr, mc = np.nonzero(mid)
    layer = np.zeros(v.shape, np.uint8)
    for i in range(1, n + 1):
        rr, cc = np.nonzero(lab == i)
        if len(rr) < 3:
            continue
        if len(mr):  # attachment: the pixel of the secondary nearest the midrib
            d = (rr[:, None] - mr[None, :: max(1, len(mr) // 400)]) ** 2 + (
                cc[:, None] - mc[None, :: max(1, len(mc) // 400)]
            ) ** 2
            j = int(np.argmin(d.min(1)))
        else:
            j = int(np.argmin(np.abs(cc - v.shape[1] / 2)))
        a = np.array([cc[j], rr[j]], float)  # (x = col, y = row); the tip is at larger rows
        side = np.sign(cc.mean() - a[0]) or 1.0
        phi = np.radians(strength) * side  # turns (dc, dr) towards +row for either side
        c, s = np.cos(phi), np.sin(phi)
        rot = np.array([[c, -s], [s, c]])
        M = np.hstack([rot, (a - rot @ a)[:, None]])
        piece = np.where(lab == i, SEC, 0).astype(np.uint8)
        moved = cv2.warpAffine(piece, M, v.shape[::-1], flags=cv2.INTER_NEAREST)
        layer = np.maximum(layer, moved)
        out[lab == i] = 0
    out = np.maximum(out, layer)
    out[mid] = MID
    return out * (m > 0)


KINDS = {
    "remove_minor": (remove_minor, (0.1, 0.25, 0.5, 0.75)),
    "cut": (cut, (0.5, 1.0, 2.0, 4.0)),
    "thicken": (thicken, (2, 3, 4, 5)),
    "rotate_secondaries": (rotate_secondaries, (5.0, 10.0, 20.0, 30.0)),
}


def damage(images: np.ndarray, masks: np.ndarray, kind: str, strength: float, seed: int = 0):
    fn = KINDS[kind][0]
    rng = np.random.default_rng(seed)
    return np.array(
        [fn(v, m, strength, rng).astype(np.uint8) for v, m in zip(images, masks, strict=True)]
    )
