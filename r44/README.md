# r44: an ink reader trained not to see ink in voids

Ink readers for the Herculaneum scrolls often mark **air gaps in the papyrus as ink**.
r44 is Argus V3 fine-tuned with voids pasted into its training crops. With every reader
set to find the same share of real ink, r44 almost stops answering to voids. An identical
training run without the voids does not.

**What it costs:** r44 also marks less transplanted ink than that control. **What it is not:**
a better reader overall. See [Limits](#limits).

![Median test site of PHerc0841: Argus V3, control and r44](figures/voids_PHerc0841_median.png)

*Orange: pasted outline. Blue: read as ink. A1 is r44, A0 its control. One of four figures. Sites were picked by a rule fixed before viewing (median and worst r44 site
per scroll). The [worst PHerc0841 site](figures/voids_PHerc0841_worst.png), where r44 fails, is included.*

## Result

Void response = share of the pasted outline marked as ink when it holds air, minus the same outline
filled with papyrus. **0 is ideal.** Each reader uses its own threshold, the one that finds 80 % of the
labelled ink. Recto / verso; two training seeds (42 and 43).

| Test sites | r44 | Control, no voids | r44 minus control |
|---|---|---|---|
| PHerc0009B, 38 sites | −0.01 / +0.02 and −0.03 / +0.01 | +0.36 / +0.44 and +0.35 / +0.36 | −0.35 to −0.42 |
| PHerc0841, 47 sites | +0.03 / −0.02 and +0.03 / 0.00 | +0.45 / +0.32 and +0.44 / +0.31 | −0.31 to −0.42 |
| **PHerc0841, 92 confirmation sites** | −0.04 / −0.03 and −0.03 / −0.03 | +0.28 / +0.22 and +0.27 / +0.22 | −0.25 to −0.32 |

On two more scrolls, recto only and secondary: r44 minus control is −0.18 and −0.18 on PHerc1447 (27 sites),
and −0.40 and −0.37 on PHerc0846B (18 sites).

Every one of these differences has a 95 % interval that excludes zero (paired bootstrap over sites).
PHerc0841 is in neither r44's training data nor Argus V3's.

PHerc0009B is a training scroll. Its test segment is in no training set, but other training segments follow the same
papyrus or its neighbours: 27 of the 38 sites lie within 21 voxels of supervised training papyrus. The control shares
that exposure. On the 11 sites farther away the four differences still exclude zero (−0.28 to −0.51; checked after
seeing the results).

 The criteria for the second seed and for the
92 sites were written and dated before those runs ([protocol](protocol/)).

Against other readers, on the 38 PHerc0009B sites at 80 % of ink found:

| Reader | Void, recto / verso | Transplanted ink | Blank papyrus marked | AUC |
|---|---|---|---|---|
| **r44** (two seeds) | **−0.01 / +0.02, −0.03 / +0.01** | 0.36, 0.40 | 5.4 % | 0.958, 0.957 |
| Control, no voids | +0.36 / +0.44, +0.35 / +0.36 | 0.73, 0.75 | 5.2 % | 0.959, 0.958 |
| Studio | +0.03 / +0.04 | 0.41 | 4.4 % | 0.955 |
| Reader V5 | +0.04 / +0.10 | 0.32 | 5.4 % | 0.954 |
| Reader V3 | +0.17 / +0.38 | 0.68 | 6.7 % | 0.948 |
| Argus V3 (starting point) | +0.38 / +0.51 | 0.69 | 5.5 % | 0.954 |

r44, Studio and Reader V5 were trained with labels of this scroll; all of them
may have seen nearby papyrus, so read this table as a comparison, not as performance on unseen papyrus. Here r44
answers to voids less than Reader V5, on both sides and with both seeds (intervals exclude zero). Against Studio the
recto is borderline with one seed and the verso cannot be told apart. Transplanted ink cannot be told apart from either.
r44 has no paired comparison with them on PHerc0841.

## Limits

- **Transplanted ink.** r44 marks 41 to 54 % as much of it as the control on the first 85 sites, and 54 % and
  66 % on the 92. Everything pasted onto blank papyrus was labelled "no ink" in training, which may be
  why. Labelled ink is read as well as before (AUC within 0.002 of the control).
- **OneSheet Bench: no gain.** Blank papyrus marked at 80 % of ink, measured here, one seed: r44 17.8 %,
  control 17.8 %, Argus V3 16.8 %, Reader V3 19.4 %. Better figures are published for other readers.
- **It fails the full exam set in November 2026**, before training: blank papyrus on one PHerc0139 sheet, two
  PHerc1203 wraps (15 to 16 % marked, limit 8 %), and the inverted-CT and transplant controls. One seed also misses
  the void limit (0.053, limit 0.05).
- **Shared void source.** Half of the ink-free void cells in training used voids cut from PHerc1203. On PHerc0841 about
  half of the tests drew voids from the same region of that scroll. With voids from its other two regions only, all
  eight differences still exclude zero (−0.23 to −0.45); this check was added after seeing the results. The PHerc0009B
  tests never shared a region.
- PHerc0841 had been reserved for candidates that passed that exam. r44 did not pass and was read there anyway.
- The 38 and 47 sites were looked at during development. No r44 or r45 model had been tested with voids on the 92;
  other readers had, and r44 maps of overlapping OneSheet windows had already been scored for blank and AP.
- On PHerc1447 r44 marks voids less than the papyrus patch (−0.12 and −0.16), so there it is not neutral.
- On the 92 sites every reader is weak: at 80 % of ink, r44 and its control both mark about 25 % of blank papyrus.
- Voids were pasted on the recto side only in training; the verso is a test of transfer.
- Voids here are pasted from real scans or synthetic. Performance on untouched natural voids was not scored.

**r45, a fix that was not confirmed.** Adding real ink pasted onto blank papyrus, labelled as ink, recovers
the transplanted ink (93 % and 92 % of its control, against 54 % and 66 % for r44). But on the 92 sites its void
response fell clearly in only one of four comparisons, and the protocol asked for all four. Its results are
included; its weights are not.

## Use

```bash
pip install -r requirements.txt   # also needs villa's vesuvius package on PYTHONPATH, see the end of that file
python read_volume.py r44-A1.pth surface_volume.zarr ink.npy
```

The input is a uint8 surface volume (layers, height, width). The output is a uint8 map, 255 times an uncalibrated
probability: choose the threshold on labelled ink.

Weights are in the [releases](https://github.com/moisescorreo/vesuvius-uncertainty-bench/releases): `r44-A1` and
`r44-A1s2` (seeds 42 and 43), `r44-A0` and `r44-A0s2` (the controls). SHA-256 sums are in the release notes.

To train your own: the generator pastes voids into 72 crops of the public training segments, and the official villa
trainer (`vesuvius.ink_detection.training.train`) runs the configs in `configs/`. A run is 6,000 steps, about 11 minutes
and under 5 GB on an RTX 5090. The evaluation scripts are the ones used, with paths cleaned; they need the data
tree and have not been rerun from this folder.

Our training labels were shifted by about 8 pixels in each direction (about 10 in all), so runs use the corrected ones by evilaliv3. For 9 of the 66
segments no corrected version exists, and the mean shift of their scroll was applied.

## Prior work

- [vesuvius-3d-ink](https://github.com/greenbrettmichael/vesuvius-3d-ink) fine-tuned Argus V3 and Reader V3 with real cavities as hard negatives.
- [fakeink-check](https://github.com/daskaersan/villa/tree/fakeink-check-0.1.0) introduced paired pasting of ink and ink-free controls.
- Argus V3, Reader V3, Reader V5, Studio, [villa](https://github.com/ScrollPrize/villa) and [OneSheet Bench](https://github.com/praysimanjuntak/onesheet).

New here: training on pasted voids, against an identical control without them.

## Licence

Code MIT. Weights, results and figures CC BY-NC 4.0, because the corrected labels and the scans are. See [`NOTICE.md`](NOTICE.md).
