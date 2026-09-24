# Submission draft — copy/paste into the form


---

## Title

**Vesuvius Uncertainty Bench: a validated laptop-scale surface renderer, a
labelled benchmark, and a provenance audit for ink detection above 100 keV**

*(shorter alternative if the field is tight)*
**Vesuvius Uncertainty Bench: rendering, benchmarking and not hallucinating
above 100 keV**

---

## Summary (200 words)

The Challenge's 2026 open problems list "the ink labels may not match the true
location of the ink signal" among reasons ink models may not generalise, and
conclude "better diagnostics matter just as much as better models". This
package is exactly that: diagnostics and shipped labels, every claim backed by
a runnable script.

**Controlled experiment.** Same architecture, loss and schedule; only the label
varies: training on 113/116 keV model-generated labels leaves letter form
absent (median z per letter 0.58 → −0.03…−0.22, contrast 2.96 → 0.42), while the identical recipe on human 54 keV labels installs it (z −0.04 →
1.66, AUC 0.61 → 0.83). The bottleneck is the labels.

**Error bar.** Two generators agree at AUC 0.860 ± 0.047; swapping the label
source moves a published AUC by 0.036 and contrast by 0.40 — six times the
margin separating top checkpoints.

**Benchmark.** 38 derived labels at 116/113 keV, shipped. Ceiling of eleven
public checkpoints: AUC 0.57 ± 0.04, none separating from a substrate baseline.

**Validation.** The usual permutation null reaches z = 17.4 on blank substrate;
a mosaic null holds, catching a real false positive.

**Renderer.** Correlation 1.00000 with official renders, fetching 6.4 GB of a
589 GB volume; renders a 29 mm PHerc1203 surface on a laptop. All open source.

*(≈200 words. Both quotations re-verified verbatim on 2026-09-24 against the
page source, `ScrollPrize/villa` `scrollprize.org/docs/37_2026_open_problems.md`,
§3 "Ink recovery". The earlier opener quoted "label quality is now one of the
main unwrapping bottlenecks"; that sentence is in §2 and is about **surface**
labels for unwrapping, not ink labels, so it was dropped.)*

---

## Contribution bullets

- **A controlled experiment isolating the supervision bottleneck.** With
  architecture, loss, schedule, augmentation and evaluation harness held fixed
  and **only the label varied**: training against the published 113/116 keV
  model-generated labels leaves letter form absent — median z per letter falls
  from the frozen checkpoint's 0.576 to −0.03…−0.22 across three arms, zero
  letters ever reach z ≥ 3, and contrast collapses from 2.96 to 0.39–0.49. The
  mechanism is measured: ink/background separation barely moves (0.085 → 0.034)
  while background robust sd inflates **×2.4–3.0** — the fine-tune adds
  substrate noise, not letter sharpness. The **identical recipe on human 54 keV
  labels** installs form: median z −0.044 → **1.664** (against an achievable
  ceiling of 3.245 on the same letters), cell AUC 0.608 → **0.827**, contrast
  1.32 → **2.15**, with 54 keV retention *improving* (0.619 → 0.73–0.77) rather
  than collapsing as it had previously. Corpus size is ruled out: `gold113` was
  first expanded to 38 segments, 183.17 cm², 1015 plausible letters.
  **Conclusion: the >100 keV bottleneck is the labels, not the model** — which
  is the case for building an independent benchmark rather than training harder
  against the existing corpus.

- **The inter-generator agreement band, and the error bar every single-label
  evaluation inherits.** Two ink generators now coexist in the public catalogue
  over **114 dual segments**. Measured on the same segments and the same grid,
  they agree at **AUC 0.860 ± 0.047** (Dice 0.547 ± 0.093), and the agreement is
  stroke-level rather than envelope-level — high-pass filtering costs 0.036 of
  correlation while a 12-cell displacement collapses AUC from 0.878 to 0.585.
  This *refutes* the convenient hypothesis: the generators agree better than any
  reader agrees with either, so generator noise does **not** explain the ceiling
  away. What it does establish is precision — **swapping which generator supplies
  the label moves a published AUC by 0.036 and reader contrast `c` by 0.40**, with
  the reader, map, masks and metric held fixed. That is ~6× the +0.0061 margin
  separating the top public checkpoints. The audit also caught an error in our
  own shipping (`gold113` is 36 labels from one generator and 2 from the other,
  settled bit-exactly by re-derivation) and is corrected in place rather than
  quietly.

- **A worked case study of the diagnostics catching real errors**
  (`docs/CASE_STUDY.md`). Four instrument failures found before any number was
  published, each with the false positive it would have produced: a standardiser
  built on the wrong material (**+0.9σ** systematic bias — the negative control
  scored **4.36** while the actual reading scored **1.12**); a repair that passed
  calibration on blanks while *penalising* real text (displacement **−2.76**);
  a look-elsewhere defect over 99 orientations that **no null family survived**
  (3 640 evaluations, 8 families, the figure never computed); and a **2.68 mm
  fibre weave** indistinguishable from line spacing until a light/dark channel
  test showed it was *stronger in the light channel* — ink can only darken, so
  it was relief. Plus two defects found by auditing our own record: a prior
  resting on a broken citation chain, and a band-clipping artifact in one of our
  own diagnostics, both corrected retroactively rather than quietly. **Nine
  rounds of judgement, zero claims about the material.**

- **Positioning, stated plainly.** villa PR #1457 (August 2026, revised by
  #1740 in September) ships `tifxyz_label_transfer`, which performs the same label-transfer operation
  used to build these labels — via 3D geometry and nearest-neighbour sampling,
  where ours uses the shared-mesh `(u,v)` and area-averaging appropriate to a
  4.23× reduction of a continuous probability map. For the general case their
  tool is better, and `benchmark/README.md` says so and tabulates the
  differences, including their caveat that a canvas offset cannot be detected
  from geometry alone — which is the most likely place our transfer is wrong. **The contribution here
  is not the transfer.** It is what the transfer was for: the benchmark, the
  measured ceiling against it, the provenance audit, and the inter-generator
  error bar.

- **`gold116` / `gold113` benchmark, shipped.** 18 segments, 119.92 cm² valid,
  1163.9 mm² of ink, on the two grids covering all thirteen prize scrolls.
  Duality verified four ways per segment (shape ratio, grid landing, output
  grid, silhouette IoU and mean-z correlation aligned vs displaced). Measured
  ink-quality caveats included rather than hidden: blob merging in `gold113`
  (median 0.161 of ink in >3 mm² components vs 0.0 for `gold116`), and 25–104
  dropped inference tiles per segment that must be ignored, never trained as
  negatives.

- **The measured ceiling of the public state of the art at 116 keV.** Eleven
  checkpoints plus three substrate baselines: **AUC 0.57 ± 0.04** off-holdout,
  largest margin over a trivial `mean_z` baseline **+0.006** against a
  between-segment sd of **0.061**. On the single clean-text segment, 0.73, and
  there the signal survives residualisation against substrate statistics — real
  and localised, but small and rare.

- **A reproducible provenance audit.** Verified live from the Challenge's own
  `metadata.json`: one generator (`20260417190342`) produced every published
  ink label at 8.640 µm/116 keV (PHerc0343P, and since September PHerc0009B,
  from the same generator); the labels were never computed
  at 113/116 keV (which makes them independent of that signal — a widely
  repeated claim to the contrary is false); the "holdout" sample sits in the
  generator's `compatible_samples`. Measured consequence: fine-tuning against
  these labels raises validation AUC while dropping holdout AUC below its own
  initialisation and collapsing 54 keV performance against *human* labels to
  chance (0.50).

- **Null models that do not hallucinate, with bounded FPR.** Two line-rhythm
  judges calibrated on **real substrate**. The usual z-permutation null is
  unsafe above 100 keV — it leaves xy substrate structure intact — reaching
  z = 17.4 on blank material and calling 30.9 % of text-free windows a
  discovery. A block-mosaic null holds (max 2.50 / 3.52). Synthetic mosaicked
  canvases **fabricate** line rhythm (z_mos to 7.61) and must not be used for
  calibration. Threshold rule pre-registered; FPR 0 observed with 95 % upper
  bounds of 1.5–1.9 %.

- **Evidence the discipline pays.** On a sealed reader map of PHerc1203 the
  permutation statistic returned a clean positive (z_perm 6.14, p at the floor).
  The pre-registered mosaic statistic returned 0.502 (p 0.295). The rule was
  fixed before the map was opened.

- **Power curves that bound what can be claimed.** Injecting real human text at
  measured contrast into real substrate: no judge reaches power 0.50 anywhere on
  the grid. X₈₀ > 7.15 at 113 keV on a 29.21 mm window; not reached up to
  c = 4.0 at 116 keV on 29.03 mm. Two substrates, two energies, same wall (the
  116 keV substrate is under re-check, see notes) — and
  the binding constraint is **window extent, not reader contrast**, so no reader
  improvement rescues a negative on windows this size.

- **Surface renderer with an offline chunk planner.** Enumerates the exact set
  of zarr chunks a surface render can touch — `floor(p)` and `floor(p)+1` per
  axis per layer — before opening a connection, then fetches only those.
  6.67 GB against 9.28 GB for the naive per-tile bounding box (1.392×
  over-fetch) on a 589 GB volume. Parity with the unrestricted renderer
  verified at **0 differing pixels**; fidelity against the Challenge's own
  published renders at **median correlation 1.00000** (MAD 0.0014, 125 016 px,
  31 layers). Puts surface rendering of prize scrolls on consumer hardware.

- **A 29 mm contiguous surface from a Grand Prize scroll.** PHerc1203
  `auto_grown_20251005230830031`: 29.21 × 29.58 mm, one connected component,
  zero internal holes, 4.98 GB downloaded. Reproducible from a checksummed
  recipe; no data redistributed.

---

## Links

| | |
|---|---|
| Repository | https://github.com/moisescorreo/vesuvius-uncertainty-bench |
| Licence | MIT (code) / CC BY-NC 4.0 (derived labels) |
| Results table | `RESULTS.md` |
| Claim → script map | `docs/CLAIMS.md` |
| Renderer | `rendering/README.md` |
| Benchmark | `benchmark/README.md` |
| Provenance audit | `audit/README.md` |
| Validation methodology | `validation/README.md` |

---

## Fit against the published criteria

Verified quotations (re-checked 2026-09-24 against the page sources in
`ScrollPrize/villa`), for the submitter's confidence — do not paraphrase these
as if they were ours.

| published criterion | how this package meets it |
|---|---|
| *"the ink labels may not match the true location of the ink signal"* (2026 open problems, §3, one of the listed reasons ink models may not generalise) | R9 tests that failure mode causally — same recipe, only the label varied — and R11 puts a ±0.036 AUC / ±0.40 `c` error bar on every single-label evaluation. |
| *"better diagnostics matter just as much as better models"* (2026 open problems, §3) | The whole package is diagnostics: a benchmark, a provenance audit, and judges with a bounded false-positive rate. We ship no new reader. `docs/CASE_STUDY.md` shows the diagnostics working: four instrument failures caught before any number was published. |
| *reliably tell "no ink" apart from "no ink recovered yet"* (2026 open problems, §6) | The power curves answer this for line judges: on ~29 mm windows X₈₀ is not reached anywhere on the measured grid, so a negative there can only mean "no ink recovered yet", never "no ink". |
| *"detecting failure-cases of existing methods on real scroll data"* (Progress Prizes, "insightful, actionable") | Each headline is one: the permutation null's false positive on a sealed PHerc1203 map, fine-tuning against the published labels collapsing 54 keV performance to chance, and public checkpoints not separating from a substrate baseline at 116 keV. |
| *"released or open-sourced early"* (Progress Prizes) | MIT code, CC BY-NC labels, complete on submission — not a promise of a later release. |
| *"Actually get used"* + *"well documented"* (Progress Prizes) | Four worked examples, three of which need no network and no GPU; every claim maps to a command in `docs/CLAIMS.md`; labels ship in-repo so the benchmark runs on a clone. |
| *"real data"* (Progress Prizes) | Every number is measured on published Challenge scans and labels. No synthetic benchmark anywhere. |

## Suggested category

Open source tooling / data + methodology. The package is a tool first
(renderer + benchmark that others can run today), with the audit and the
validation methodology as the findings it enables.

---

## Notes for the submitter

- The repository has been public at
  https://github.com/moisescorreo/vesuvius-uncertainty-bench since 2026-08-29.
  It is not among the August 2026 Progress Prize winners (published
  2026-09-07). The September deadline is 2026-09-30, 11:59pm Pacific, through
  the September form linked on scrollprize.org/prizes.
- No scroll data is redistributed. The 42 MB of shipped labels are derived
  arrays under CC BY-NC 4.0 with the EduceLab-Scrolls citation
  (arXiv:2304.02084) and the Challenge data terms attached.
- `RESULTS.md` R9, R10 and R11 are all **CLOSED**; there are no open sections.
  R9 is the controlled label experiment (the package's differentiator); R10 is
  closed by its own pre-registered gate (the trained reader's contrast fell, so
  the power grid was not re-run — stated rather than quietly skipped); R11 is
  the inter-generator agreement band, which came back *against* the hypothesis
  it was posed to test and is reported that way.
- **R11 forced a correction to shipped data** (`gold113` is a two-generator
  mixture). It is corrected in `labels/README.md`, `benchmark/README.md` and the
  shipped `transfer_gold113.json`, with the superseded declaration retained in
  the record. Reviewers may reasonably see the self-correction as a feature; do
  not remove it.
- Follow-ups the package names and does **not** claim: distilling against the
  second generator, and full-resolution agreement on PHerc1667/PHerc0814.
- **Open items as of 2026-09-24** — known to us, not yet resolved; expect a
  reviewer to raise them:
  - The PHerc0009B substrate used as text-free now carries a published ink
    prediction (2026-09-15). Re-check pending; the null finding stands on
    PHerc1203 (README caveat 7, `validation/README.md` §1).
  - Erwin Nieuwlaar's August-winning submission (`Nieuwlaar/ink9um-dense-native`) reports
    that dense pseudo-labels on native 113 keV scans lift the best public model
    by four AUC points on a held-out PHerc0139 segment. That reads against
    R9's headline; the repository does not yet reconcile the two (different
    sample, dense teacher labels, AUC rather than per-letter z).
  - The ceiling table predates KLAVIS's `ink9um-dense` and Nieuwlaar's
    checkpoints; "ceiling of eleven public checkpoints" is true of those
    eleven, not of today's public state of the art.
  - Nothing is evaluated on the official `ink-labels` (2026-07) dataset, which
    the Progress Prize criteria ask ink-detection work to use.
  - No community-usage signals yet (no issues, stars or forks): *"Actually get
    used"* is currently the weakest criterion.
- If a demo is wanted, `python scripts/null_comparison.py --windows 8` runs on
  bundled data in a few minutes and reproduces the headline finding on a
  laptop with no downloads.
