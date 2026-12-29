# PHerc1203 with Reader V3 and V4

**Result: no legible text** on seven surfaces, about 64 cm², in either layer direction.
This is inconclusive, not evidence that they are blank: see Limits.

## Second reading: seven levelled surfaces (2026-12-29)

**Still no legible text**, on about 64 cm² of distinct surface.

![Reader V3 on seven levelled surfaces, both directions](pherc1203-levelled.png)

*Reader V3 ink probability, 0.2 (black) to 0.7 (white), each surface forward and reverse.*

The seven largest PHerc1203 meshes in the public bucket were turned so that the
scroll axis runs down the image (`third_party/inkrepro/level_tifxyz.py`), then
rendered and read in both directions. Four of them were 37 to 44 degrees off, an
angle at which inkrepro reports that Reader V3 loses most strokes. After
levelling all are within 0.1 degrees.

| mesh | was off by | cm² | % pixels > 0.5, fwd / rev | tested, mm | z_mos, fwd / rev | p, fwd / rev |
|---|---|---|---|---|---|---|
| `auto_grown_20251005230830031` | 12.0° | 14.7 | 0.7 / 1.6 | 29.4 × 29.7 | −0.41 / 0.66 | 0.635 / 0.245 |
| `auto_grown_20250930104534929` | 40.0° | 7.8 | 7.1 / 3.0 | 25.3 × 25.3 | 1.01 / −0.27 | 0.145 / 0.555 |
| `auto_grown_20251005230118636` | 39.8° | 7.4 | 0.9 / 1.3 | 17.1 × 20.7 | −1.30 / 1.73 | 0.920 / 0.060 |
| `auto_grown_20250929222256117` | 36.7° | 7.1 | 7.7 / 3.3 | 21.6 × 23.5 | −0.68 / 1.20 | 0.740 / 0.105 |
| `auto_grown_20250930000321811` | 43.8° | 6.8 | 3.4 / 3.7 | 23.7 × 19.5 | −0.82 / −0.33 | 0.795 / 0.595 |
| `auto_grown_20251005231446965` | 12.8° | 11.4 | 0.6 / 0.7 | 24.3 × 24.0 | −1.64 / 0.07 | 0.965 / 0.455 |
| `auto_grown_20251005221856743` | 5.3° | 10.7 | 3.3 / 4.4 | 22.9 × 23.2 | 1.60 / −2.92 | 0.075 / 1.000 |

All 14 line tests are negative (`scripts/judge_ink_map.py`; a claim needs
`z_mos` >= 3 and p <= 0.01). Areas sum to 65.7 cm²; two meshes share 16 % of their
surface. Bright haze remains on `…30104534929` and `…29222256117` after
levelling; they were not read unlevelled, so its effect on them is unknown.

Reader V4 on `…30104534929`: no legible
text, bright streaks along the fibres and folds, z_mos 1.50 / −2.06, p 0.075 / 0.985.

### Two marks looked at more closely

On `auto_grown_20250929222256117`, reverse, around rows 2330–2560 and columns
2070–2550, there are two stroke-like marks about 2 mm tall. **They are not a letter
claim.** They were picked by eye out of 14 maps full of similar blobs.

![The two marks in three models](pherc1203-marks.png)

*6.0 × 4.8 mm crop, reverse on top. Readers 0.2 to 0.75, Studio 0.1 to 0.95.*

| check | outcome |
|---|---|
| Reader V3, tile grid moved by 96 px | same shapes (r = 0.96 over the crop) |
| Reader V4 | signal in the same places, different shapes (r = 0.80) |
| forward direction | also bright at the second mark, as a solid blob |
| raw CT | the second mark lies on a dense, cracked patch beside a break in the sheet |
| Studio (different model family) | signal in the same places, different shapes (r = 0.59 with V3, 0.67 with V4) |

So something physical is there, and all three models react to it, but they do not
agree on a letter shape. That agreement is not special: over the whole of
`…30104534929`, which has no readable text, V3 and V4 agree equally well (r = 0.86
forward, 0.80 reverse). Studio's agreement on ordinary surface was not measured. The place is worth a better surface and a wider Studio crop.

## First reading: one surface, not levelled (2026-12-28)

![Reader V3 and V4, both directions](pherc1203-readers.png)

*Ink probability, 0.2 (black) to 0.7 (white). Scale bar 8 mm.*

## What was run

| | |
|---|---|
| surface | `auto_grown_20251005230830031`, 9.362 µm / 113 keV, rendered by this repository |
| area read | rows 576–4032, columns 1536–4800 (32.4 × 30.6 mm) |
| models | `reader-v3`, `reader-v4` (Domenico Russo, MIT) |
| runner | ink-sdk `74a8217`, villa `3ea17f5`, CPU, tile 384, overlap 0.5, Hann |
| directions | `forward` is the layer order of the Challenge's surface volumes |

The render fetched 2 406 chunks (5.05 GB), against 2 378 / 4.98 GB recorded in the
recipe, and has a valid fraction of 0.670 against 0.680. The cause of that
difference was not established.

## Results

Line test: `incoherence` judge on the 29.1 × 28.9 mm rectangle, 199 mosaic draws,
seed 1203. A claim needs `z_mos` >= 3 and p <= 0.01.

| map | pixels > 0.5 | z_mos | p | verdict |
|---|---|---|---|---|
| V3 forward | 0.45 % | 0.19 | 0.405 | negative |
| V3 reverse | 0.90 % | −0.69 | 0.805 | negative |
| V4 forward | 0.53 % | −2.34 | 1.000 | negative |
| V4 reverse | 0.76 % | 0.25 | 0.380 | negative |

V3 and V4 agree with each other (r = 0.71 forward, 0.74 reverse). They share training
data, so that is not independent support for the bright spots. Several of those
follow folds, damaged edges and fibre directions.

## Control: the pipeline works

On `PHerc0343P/20250511003658`, Reader V3 run here reproduces the map published in
the Challenge catalogue (r = 0.99999 in the interior of the crop). That segment is
in the model's training labels, so it checks the plumbing, not the model.

**Align the tile grid.** The same crop shifted off the 192 px tile grid agreed only
at r = 0.73, and its AUC against gold116 was 0.89 where the published map scores
0.97 on that crop. Crops must start at multiples of 192 px, and a spot that moves
with the grid should not be trusted.

## Limits

- Everything here was read on the volume of August 2025. A new reconstruction of the
  same scan was published on 2026-12-23 and has not been read here yet.
- No mesh was checked against the true sheet surface.
- Reader V4 has read two surfaces and the crop with the two marks, not all seven.
- The line test has little power at this size (R7), so a negative is weak.
- Studio would take many hours on this CPU for the full area.
- PHerc1203 is not in the published training lists of Reader V2/V3. ink-sdk's
  registry records its status as unknown.

## Reproduce

Studio on the seven levelled surfaces, on a machine with an NVIDIA GPU:

```bash
bash scripts/studio_pherc1203.sh
```

Levelled surfaces: download the mesh folder, level it, point a copy of the recipe's
`mesh_prefix` at the result (drop `expected`), then render, export and read as below.

```bash
python third_party/inkrepro/level_tifxyz.py <mesh folder> work/levelled.tifxyz
python scripts/judge_ink_map.py --mask <mask.npy> --ink <probability.npy>
```

First surface:

```bash
python scripts/render_surface.py render --recipe rendering/recipes/PHerc1203_29mm.json --out work/p1203
python scripts/render_surface.py export --npy work/p1203/sv_PHerc1203_29mm.npy --out work/p1203/sv.zarr
ink-sdk infer -p ink_9um@reader-v3 --surface-volume work/p1203/sv.zarr --voxel-um 9.362 \
  --villa <villa checkout> --python <villa python> --roi 576,4032,1536,4800 --out work/p1203/reader-v3
```
