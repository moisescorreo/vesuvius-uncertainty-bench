# PHerc1203: first reading with Reader V3 and V4 (2026-12-28)

**Result: no legible text.** Neither model shows letters or line rhythm on this
surface, in either layer direction. This is inconclusive, not evidence that the
surface is blank: see Limits.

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

- One mesh, not levelled, not checked against the true sheet surface.
- The line test has little power at this size (R7), so a negative is weak.
- Studio runs here, but the full area would take hours on this CPU. Not run.
- PHerc1203 is not in the published training lists of Reader V2/V3. ink-sdk's
  registry records its status as unknown.

## Reproduce

```bash
python scripts/render_surface.py render --recipe rendering/recipes/PHerc1203_29mm.json --out work/p1203
python scripts/render_surface.py export --npy work/p1203/sv_PHerc1203_29mm.npy --out work/p1203/sv.zarr
ink-sdk infer -p ink_9um@reader-v3 --surface-volume work/p1203/sv.zarr --voxel-um 9.362 \
  --villa <villa checkout> --python <villa python> --roi 576,4032,1536,4800 --out work/p1203/reader-v3
```
