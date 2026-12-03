# Vein evaluation: extra checks for the thesis (20 Nov 2026)

Evaluation code only. The generator is unchanged and nothing was retrained. Every new number is
in `results/`. Data: `data.zip` and `weights.zip` of release v0.1.0 (held-out vein rasters of the
`split75` vein split and the VeinFlow drawings). Code: `src/leafgen/veins` of this repository.
Environment: CPU, Python 3.12, the library versions pinned in `pyproject.toml`.

**Reproduction check.** The 16 and 11 statistics on chamber reproduce `expected/veins.json`:
ideal 0.548 / 0.488 and VeinFlow 0.648, w1_mean identical. One exception: VeinFlow order-free
gives 0.576 against the published 0.575. That is one leaflet of 1000, a nearest-neighbour tie or
a library rounding difference; w1_mean is identical.

**Held-out use.** Every check here reads the held-out split again. None of them selects a model
or a setting, so nothing is tuned on it, but the numbers are post-hoc analyses of the final test.

| file | content |
|---|---|
| `results/per_statistic.{json,md}` | A1: W1 / real std per statistic, every row, both sets |
| `results/sensitivity.{jsonl,md}` | A2: 1-NNA of damaged real veins, every space |
| `results/orientation_ablation.{jsonl,md}` | A3: 1-NNA without / with collapsed angle bins |
| `results/agreement.json` | A4: Spearman rho between spaces |
| `results/bootstrap.json` | B10: bootstrap, real-vs-real spread, binomial SE of the 1-NNA |
| `source/heldout_final.jsonl`, `source/heldout_known_spaces.jsonl` | copies of the real_leaves (`aledevv/tomato-leaf-generator`, branch `veins`) result files used by A1 and A4 |

## A1. Per-statistic breakdown

`per_statistic.py` reads the final held-out rows (`source/heldout_final.jsonl`). `metrics.compare`
(`src/leafgen/veins/metrics.py:201-210`) had already written every `w1_<stat>` there. Nothing is
recomputed except the mean over the five collections; repeated rows were checked to be identical.
The tables are in `results/per_statistic.md`.

Statistics that separate VeinFlow from TPS (VeinFlow W1 minus TPS W1, mean over collections,
negative = VeinFlow closer to real):

- 16 statistics: areoles -3.88, midrib -1.36, secondaries -0.62, areole_median -0.51,
  lobe_reach -0.48. All other differences are within ±0.17. TPS is slightly better on density
  (+0.07), gap_mean (+0.07) and fine_share (+0.17).
- 11 statistics: areoles -1.82, angle_0 -0.64, areole_median -0.47, angle_1 -0.24. Density and
  gaps differ by +0.07.

TPS moves a real tree from a donor leaflet, so its density, gaps and minor share are real. It
loses on how the tree fits the new outline: areoles, the midrib, spacing of the secondaries,
reaching the lobes.

Caveats:
- Benfenati draws its own outline. With only a midrib drawn, its "outline" is the stroke itself,
  so its statistics are measured inside a strip a few pixels wide. Its per-statistic W1 (density
  15.95) is not interpretable; only its 1-NNA of 1.00 is.
- Ayub and Benfenati exist only in the order-free table (one vein class).

## A2. Sensitivity to controlled damage of real veins

`damage.py` and `sensitivity.py`. In each collection the held-out photos are split in two halves
at random (seed 0). Up to 500 leaflets of one half are the undamaged reference. Up to 500 of the
other half are damaged and compared with the same code as the tables
(`veins.known.table` / `compare`). The reference is a different half, not the same leaflets:
damaging the reference leaflets themselves would let each damaged leaflet find its own original
as nearest neighbour and push the 1-NNA below 0.5.

Four damages, four strengths each:
- `remove_minor`: each minor segment (tertiary and finer, cut at the skeleton junctions) is dropped
  with probability 0.1 / 0.25 / 0.5 / 0.75;
- `cut`: 0.5 / 1 / 2 / 4 cuts per 100 px of skeleton, each a disk of radius 2 px set to background;
- `thicken`: grey dilation with a square of side 2 / 3 / 4 / 5 px (side 2 = one pixel wider);
- `rotate_secondaries`: each secondary rotated about its point nearest the midrib by
  5 / 10 / 20 / 30 degrees. The botanical secondary angle then drops from 71 to 58 / 54 / 47
  degrees at 10 / 20 / 30 (150 chamber leaflets).

Mean 1-NNA over the five collections (DINOv2: chamber and field only):

| damage | strength | 16 stats | 11 stats (order-free) | botanical | botanical + minor | VLA | DINOv2 grey | DINOv2 binary |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.50 (5) | 0.50 (5) | 0.51 (5) | 0.49 (5) | 0.49 (5) | 0.50 (2) | 0.51 (2) |
| remove_minor | 0.1 | 0.52 (5) | 0.51 (5) | 0.50 (5) | 0.55 (5) | 0.53 (5) | 0.54 (2) | 0.57 (2) |
| remove_minor | 0.25 | 0.60 (5) | 0.62 (5) | 0.59 (5) | 0.75 (5) | 0.61 (5) | 0.70 (2) | 0.71 (2) |
| remove_minor | 0.5 | 0.81 (5) | 0.82 (5) | 0.81 (5) | 0.95 (5) | 0.82 (5) | 0.93 (2) | 0.93 (2) |
| remove_minor | 0.75 | 0.96 (5) | 0.96 (5) | 0.96 (5) | 1.00 (5) | 0.98 (5) | 0.99 (2) | 0.99 (2) |
| cut | 0.5 | 0.50 (5) | 0.51 (5) | 0.56 (5) | 0.58 (5) | 0.51 (5) | 0.56 (2) | 0.55 (2) |
| cut | 1.0 | 0.51 (5) | 0.53 (5) | 0.66 (5) | 0.69 (5) | 0.50 (5) | 0.70 (2) | 0.61 (2) |
| cut | 2.0 | 0.54 (5) | 0.59 (5) | 0.79 (5) | 0.86 (5) | 0.50 (5) | 0.85 (2) | 0.76 (2) |
| cut | 4.0 | 0.67 (5) | 0.73 (5) | 0.92 (5) | 0.97 (5) | 0.57 (5) | 0.97 (2) | 0.93 (2) |
| thicken | 2 | 0.99 (5) | 1.00 (5) | 0.52 (5) | 0.57 (5) | 0.51 (5) | 0.96 (2) | 0.94 (2) |
| thicken | 3 | 1.00 (5) | 1.00 (5) | 0.58 (5) | 0.72 (5) | 0.49 (5) | 1.00 (2) | 1.00 (2) |
| thicken | 4 | 1.00 (5) | 1.00 (5) | 0.63 (5) | 0.84 (5) | 0.51 (5) | 1.00 (2) | 1.00 (2) |
| thicken | 5 | 1.00 (5) | 1.00 (5) | 0.72 (5) | 0.91 (5) | 0.52 (5) | 1.00 (2) | 1.00 (2) |
| rotate_secondaries | 5.0 | 0.50 (5) | 0.52 (5) | 0.52 (5) | 0.56 (5) | 0.51 (5) | 0.58 (2) | 0.56 (2) |
| rotate_secondaries | 10.0 | 0.56 (5) | 0.54 (5) | 0.57 (5) | 0.62 (5) | 0.51 (5) | 0.72 (2) | 0.66 (2) |
| rotate_secondaries | 20.0 | 0.72 (5) | 0.64 (5) | 0.64 (5) | 0.70 (5) | 0.50 (5) | 0.88 (2) | 0.83 (2) |
| rotate_secondaries | 30.0 | 0.82 (5) | 0.71 (5) | 0.74 (5) | 0.78 (5) | 0.49 (5) | 0.92 (2) | 0.89 (2) |

Per collection: `results/sensitivity.md`.

Reading:
- With no damage, every space is at 0.49-0.51.
- Every space but VLA rises with every damage, monotonically.
- The 16 and 11 statistics are **very sensitive to line width**: one pixel more already gives
  0.99-1.00, through density and gaps. VeinFlow draws at the raster's width, so this is no
  problem for the tables, but it explains why density/gap W1 are large for any generator with a
  different stroke.
- The 16 and 11 statistics are **almost blind to a broken network**: 2 cuts per 100 px give only
  0.54 / 0.59; botanical + minor gives 0.86 (through its freely ending veinlets). This is the
  defect of raw VeinFlow (detached pieces). It is why the repair leaves the 11-stat 1-NNA
  unchanged (0.60 -> 0.60) and moves the 16-stat one only through the areoles (0.66 -> 0.59),
  while botanical + minor goes from 0.99 to 0.60.
- **VLA alone is blind** to thickening (by design: it measures the skeleton), to rotation and
  almost to cuts. It sees only removal of veins.
- Rotation of the secondaries is seen by every space except VLA, at 10 degrees weakly
  (0.54-0.62) and at 20 degrees clearly (0.64-0.72).

- DINOv2 (grey and binary), chamber and field only (n = 2, Ale's choice; about 4 min per row on CPU):
  it **sees every damage**, monotonically. Unlike the statistics it sees a broken network
  (2 cuts per 100 px: grey 0.85, binary 0.76; 4 cuts: 0.97 / 0.93), and unlike VLA it sees
  rotation (20 degrees: 0.88 / 0.83). Like the statistics it is very sensitive to line width
  (2 px dilation: 0.96 / 0.94, 3 px: 1.00). For a fair comparison on the same two collections,
  the other spaces at 2 cuts per 100 px give: 16 stats 0.54, 11 stats 0.59, botanical 0.81,
  botanical + minor 0.89, VLA 0.52 (per-collection tables in `results/sensitivity.md`).
  So DINOv2 binary and botanical + minor are the two spaces that check connectivity.

Heusel et al. (2017, NIPS) justified the FID the same way: Figure 3 (main text) and Appendix A1,
Figure A8. They used CelebA with six disturbances (Gaussian noise, Gaussian blur, implanted black
rectangles, swirl, salt and pepper noise, contamination with ImageNet images), four levels each.
The FID rose monotonically with the level, while the Inception Score did not ("The FID captures
the disturbance level very well by monotonically increasing whereas the Inception Score
fluctuates", Fig. A8 caption).

## A3. Orientation ablation

`orientation_ablation.py`, `results/orientation_ablation.md`. Mean 1-NNA over the five
collections:

| table | row | full | without the 6 bins | bins collapsed to the mean angle |
|---|---|---|---|---|
| 16 statistics | ideal | 0.503 | 0.494 | 0.498 |
| | VeinFlow | 0.656 | 0.699 | 0.682 |
| | VeinFlow+repair | 0.588 | 0.560 | 0.569 |
| 11 statistics | ideal | 0.499 | 0.515 | 0.513 |
| | VeinFlow | 0.605 | 0.606 | 0.621 |
| | VeinFlow+repair | 0.603 | 0.597 | 0.602 |

The ranking of VeinFlow and VeinFlow+repair is the same in every variant. Changes are within
about 2 bootstrap SD (B10), except raw VeinFlow in the 16 stats (+0.04 without the angles: with
fewer dimensions the areole statistics, where raw VeinFlow is weakest, weigh more).

**Not done here: TPS, colonisation, Ayub, Benfenati, oracle.** Their per-leaflet images are not in
the release. TPS and colonisation need the vein trees and outline banks of
`dataset/shape_2d/derived`, and the three others need the drawings in
`dataset/shape_2d/derived/heldout_final/`. These folders are only in the backup
(`real_leaves.tar.zst` on the WD disk). To complete A3 on a restored machine:

```bash
cd ~/real_leaves   # with dataset/shape_2d/derived extracted
uv run python <tomato-leaf-gen>/analysis/veins_checks/dump_baselines.py --output /tmp/baselines
cd <tomato-leaf-gen> && python analysis/veins_checks/orientation_ablation.py --extra /tmp/baselines
python analysis/veins_checks/tables.py
```

Expectation (inference, not measured): the W1 of TPS on the angle bins (0.12-0.30 in the 16, up
to 0.81 in the 11) are not what separates it from VeinFlow (areoles, midrib, secondaries), so the
gap should stay. This needs the run above to be stated.

## A4. Agreement between spaces

`agreement.py`, `results/agreement.json`. The 1-NNA is averaged over the five collections, then
the rows are ranked; Spearman rho uses average ranks for ties.

| spaces | rows | n | rho |
|---|---|---|---|
| 16 stats vs botanical | generators (TPS, colonisation, VeinFlow, VeinFlow+repair) | 4 | 1.00 |
| | + real_coarse, real_coarse_fill, oracle | 7 | 0.54 |
| 11 stats vs DINOv2 binary | generators (+ Ayub, Benfenati) | 6 | 0.95 |
| | + real_coarse, real_coarse_fill, oracle | 9 | 0.97 |
| 16 stats vs botanical + minor | generators | 4 | 0.80 |
| 11 stats vs VLA | generators | 6 | 0.81 |

Per collection: 16 vs botanical 0.8-1.0, 11 vs DINOv2 binary 0.84-0.95.

Caveats:
- With 4 rows, rho = 1 is the only value that would be significant at 5 % one-sided
  (p = 1/24 = 0.042), so it is weak evidence.
- Three rows sit at 1.00 in DINOv2 binary (colonisation, Ayub, Benfenati), which helps the 0.95.
- The disagreement with all 7 rows comes from rows built from the real veins: real_coarse_fill
  (real secondaries + procedural minors) is 0.88 in the 16 stats but 0.45 in botanical, which
  measures only the midrib and secondaries, which are real there.

## B5. KID

`known.kid` (`src/leafgen/veins/known.py:314-326`) is the unbiased MMD² with
k(x, y) = (x·y / d + 1)³ on the DINOv2 CLS features (d = 1024). There is no ×10³ factor anywhere.
The stored values are raw: ideal rows are around 0 (-0.019 to 0.007). Bińkowski et al. define KID
exactly so (squared MMD, k(x,y) = (x^T y / d + 1)^3, unbiased estimator, Section 4 and Eq. 4).

Against dgm-eval (`dgm_eval/metrics/mmd.py`, `compute_mmd` and `compute_polynomial_mmd`): the
formula is identical. On the same features both give the same value: 0.305932279368 on random
features, and 0.0288897408817 on real DINOv2 binary features (chamber, two held-out halves of
the sensitivity test; dgm-eval with 10 subsets). dgm-eval averages 100 random subsets of size min(1000, n) drawn without
replacement. With n = 500 (450 for tomato_entire) each subset contains all the samples, so the
average equals our single value. Our code truncates to the first n when the two sets differ in
size; in the tables they never do. The one real difference is upstream, in the features:
DINOv2 is loaded from timm (`vit_large_patch14_dinov2.lvd142m`, Meta's weights) instead of
`torch.hub`, with the position embedding resampled as the hub code does
(`known.py:14-17`, `242-270`). This should give the same features up to floating point, but
it was not checked against a hub model run.

The thesis values, mean over the five collections, DINOv2 binary
(`source/heldout_known_spaces.jsonl`):
- VeinFlow 0.684 (0.645 / 0.745 / 0.675 / 0.759 / 0.597 for BILs / chamber / field /
  tomato_entire / tomato_asymmetry). Correct.
- Ayub 25.02. Correct.
- **Benfenati 35.67**, not 34.9. 34.93 is the tomato_entire value alone (BILs 36.60, chamber
  34.41, field 36.70, tomato_asymmetry 35.70).

## B6. References

- Runions, A., Fuhrer, M., Lane, B., Federl, P., Rolland-Lagan, A.-G., Prusinkiewicz, P. (2005).
  Modeling and visualization of leaf venation patterns. ACM Transactions on Graphics 24(3),
  702-711 (Proc. SIGGRAPH 2005). doi:10.1145/1073204.1073251.
- Benfenati, A., Bolzi, D., Causin, P., Oberti, R. (2022). A deep learning generative model
  approach for image synthesis of plant leaves. PLOS ONE 17(11), e0276972.
  doi:10.1371/journal.pone.0276972 (arXiv:2111.03388). Grapevine leaves, ResVAE.
- Ayub, Y., McGuire-Scullen, S., Percival, S., Weaver, W. N., Karki, N., ... Munch, E.,
  Chitwood, D. H. (2026). The Euler Characteristic Transform enables classification of complex
  plant shapes and prediction of leaf venation from blade geometry. bioRxiv preprint, v1 posted
  April 2026. doi:10.64898/2026.04.13.718293. 61 authors. Code: github.com/yemeen/ectnet.
- Bińkowski, M., Sutherland, D. J., Arbel, M., Gretton, A. (2018). Demystifying MMD GANs.
  International Conference on Learning Representations (ICLR). arXiv:1801.01401.
- Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S. (2017). GANs trained by a
  two time-scale update rule converge to a local Nash equilibrium. NIPS 30. arXiv:1706.08500.

## B7. Benfenati and Ayub ports

Benfenati (real_leaves `src/tomato_leaf_generator/veins/benfenati.py`):
- Docstring lines 1-28: their ResVAE layer for layer, their loss (summed BCE + 75 KL), Adam 1e-3,
  batch 64.
- Port check: their weights load and reconstruct their 80 leaves with Dice 0.99. Retraining
  their recipe on their leaves reaches Dice 0.89.
- Changes forced by our data:
  - input = our 1 px mask outline + every vein above 0.3;
  - no augmentation (about 25k leaflets);
  - a 90-minute budget instead of 2000 epochs;
  - development leaflets excluded.
- One change to the method: the encoder log variance is capped at 2 (`--max-logvar 2`,
  `benfenati.py:130, 147-148, 260-264`; launcher `results/veins/benfenati_stable.sh`). Their
  recipe diverged on our data (log variance ~50, KL ~1e24, blank samples).
- Failure mode, confirmed: the stable run collapses to the same midrib in every sample, with no
  outline and no secondaries (figure `benfenati_samples.png`; KL 3-5).

Ayub (real_leaves `src/tomato_leaf_generator/veins/ayub.py`):
- Docstring lines 1-25: their inputs (radial ECT image + blade mask in the ECT frame, 360 × 360,
  `ect` package), their U-Net, their loss, Adam 5e-4, batch 16, seed 42, 80/20 split, best
  validation Dice, their random rotation.
- Changes:
  - target = our vein tree as lines (threshold 0.3) instead of their filled landmark polygons;
  - the outline = our mask resampled to 456 points;
  - 120 minutes instead of 100 epochs;
  - development leaflets excluded;
  - prediction mapped back to our frame (round trip of real veins F1 about 0.87).
- Failure mode, confirmed: it predicts only a thick midrib (figure `ayub_vs_veinflow.png`,
  development set; val Dice 0.39). The held-out statistics agree: gap_mean W1 14.9 and gap_p90
  15.1 (no veins away from the axis), angle_0 9.1 (all vein pixels parallel to the axis), but
  density only 1.36 (the thick stroke makes up the pixel count).

## B8. Curvature indices

The definition is **not** in `docs/bending/g-series.md`, which only reports CI_t W1 and CI_l W1
in its tables (lines 54, 147, 164, 215). It is in:
- code: real_leaves `src/depth_maps/evaluation/fields.py:126-141` (`profile_ci`:
  (arc - chord) / chord of a profile) and `:157-178` (`descriptors`): the transverse index CI_t is
  the mean over the sections y = 0.3, 0.5, 0.7 (`SECTIONS`, line 23); the longitudinal CI_l is the
  midline x = 0. The sign is computed apart and not compared.
- spec: real_leaves `docs/bending/evaluation-spec.md:302`;
- thesis 3D chapter, section 6.3 (`tesi_3d/deformazione_3d.md:370-374`).

Source: Liu et al., J. Exp. Bot. 2010.

## B9. "Five seeds"

The five seeds of the outline tables (2D, `top_models_seeds.md`, built by
`top_models_seeds.py`) are **sampling seeds 0-4 of `evaluate.py`: the same trained models, new
draws**. The thesis 2D chapter says so (`tesi_2d/modelli_generativi_2d.md:275`). Those rows use
the old `split75` held-out and are exploratory. The final 2D table (`final75`) uses one sampling
seed (0) and a subsampling interval.

Not certain: whether thesis Table 5.9 is that table; the thesis numbering is not visible here.
No vein table has five seeds. The veins use one drawing per held-out leaflet (seed 0).

## B10. Noise of the 1-NNA

The sentence "with 500 leaflets the noise on the 1-NNA is about ±0.03"
(`tesi_venature/venature.md:327`, also `:639` and `notion/vein_metrics.md:9`) was **not**
computed from data. No script or result file produces it. It matches a back-of-envelope binomial
estimate (2 × sqrt(0.25 / 1000) = 0.032). Now measured (`bootstrap.py`, 1000 replicates,
`results/bootstrap.json`):

| estimate | 16 stats | 11 stats |
|---|---|---|
| real vs real spread (500 random training leaflets vs the 500 held-out), SD | 0.015-0.016 | 0.015-0.016 |
| same, 95 % range around 0.5 | about ±0.03 | about ±0.03 |
| bootstrap SD, VeinFlow / VeinFlow+repair rows | 0.020-0.023 | 0.021-0.023 |
| binomial SE sqrt(p (1-p) / 2n) | 0.015-0.017 | 0.015-0.017 |

So "±0.03" is right as a 95 % range under the null (two standard deviations). For a generator
row the bootstrap gives SD of about 0.02, so a 95 % interval of about ±0.04. Note: the published
chamber ideal 0.548 (16 stats) lies at the top of the null distribution (mean 0.505, SD 0.016,
97.5 % 0.535). It is an unlucky draw of the 500 training leaflets, not a property of chamber.

The bootstrap resamples both sets with replacement and excludes a leaflet's own copies from its
neighbour search; without that exclusion duplicates would inflate the accuracy.
