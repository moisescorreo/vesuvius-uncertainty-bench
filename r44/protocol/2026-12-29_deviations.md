# r44 — desvíos y decisiones fijados el 2026-12-29 (~05:00 UTC), antes de ver ningún resultado de A1, B1 o A0

1. **A0, reparto del lote.** El PREREG pide A0 sin negativos y con 0139 ×3, pero esas cuotas suman 7 y el lote es 8.
   Arreglo mínimo: 0139 ×4 (resto igual: 0814 ×1, 0500P2 ×1, 0009B ×1, 0343P ×1). Los dos puestos de los negativos van a 0139.
   Efecto: A0 ve más 0139 que A1/B1 (4 de 8 frente a 2 de 8); A1−A0 mezcla "con negativos" y "menos 0139".
2. **Punto de control.** El resultado principal de cada corrida es el paso final (6,000, pesos EMA). Los pasos 1,500, 3,000 y
   4,500 se reportan solo como descripción; no se elige ninguno mirando los 38 sitios.
3. **Salidas** en work/r44_runs (nada nuevo dentro de work/r44_train). Rutas aparte, las configuraciones A1 y B1
   son las del generador de noviembre sin cambios.
4. **Evaluación** en PyTorch/CUDA en vez de Core ML; se valida reproduciendo los valores de noviembre antes de evaluar candidatos.
5. **Negativos:** 1,562 de los 1,600 previstos (faltan 38 no-tinta), como quedaron en noviembre.
Pasos, semillas (42), umbrales, sitios y criterios E1–E6: sin cambios.

## Deviations 6-10, fixed 2026-12-29 05:13 UTC, before any r44 result was seen

6. **Labels.** The published training labels (`reader-v2-labels`) are displaced. Measured against the corrected set evilaliv3/vesuvius-supervised-labels (rev. 865d5781, CC BY-NC 4.0): the labels must move by (row, col) = (-8,-7) px in 0139 and 0814, (-8,-8) in 0500P2, (-7,-7) in 0343P, (-5 to -8, -6 to -8) in 0009B, about 10 px. The first A1 run (04:59:57-05:09:55 UTC, about 1,800 steps, published labels) was stopped, its logs kept, and is not evaluated.
   All runs restart with corrected labels in a new tree. The segments absent from the corrected set are moved by the rigid shift of their scroll. The void negatives keep exactly the same image volumes and sites; only their ink and supervision masks were rebuilt with the corrected labels (the same procedure with the old labels reproduces November's masks with 0 differing pixels).
7. **Second seed.** A1 and A0 are repeated with seed 43 (A1s2, A0s2). A gain counts only if it appears in both seeds. Order: A1, A0, A1s2, A0s2, B1.
8. **Checkpoints** every 1,500 steps instead of 500 (disk). The primary result is still step 6000 EMA.
9. **Held-out labels of 0009B 125754.** November's criteria are computed with November's labels. AUC, AP and blank marked at 80 % recall are also reported with those labels moved by 0009B's rigid shift (-7,-7), because readers trained on corrected labels draw ink in another place.
10. **Extra evaluation.** OneSheet Bench (8 windows, 4 scrolls: 0841, 1447, 0306B, 0846B), at equal ink found (80 % recall, threshold per model). It includes PHerc0841, November's reserved test scroll, so running it uses that test. None of its scrolls is in the training. No retuning on held-out sites. Any follow-up variant is named separately as decided after seeing A1.

11. **A0 replaced before it started** (fixed 2026-12-29 05:22 UTC, no result seen). It no longer fills the slots of the negatives with PHerc0139. A0 and A0s2 use the same 72 crops, windows, masks, quotas and seed as A1 and A1s2, cut from the original volumes: the same papyrus without the injected voids. A1 against A0 differs only in the voids. This supersedes deviation 1.
12. **Label position in the evaluation.** On 0009B 125754 and on OneSheet Bench every model is measured (i) on November's labels as they are, with November's criteria as written; (ii) with the labels moved by the rigid shift of the scroll; (iii) at each model's best offset, by AUC, over the same search for all: rows and columns from -16 to +16 px in steps of 2.
13. **Main claim.** It rests on A1 against A0 in both seeds, not on A1 against a base reader.

14. **Queue order** (2026-12-29 05:27 UTC, no r44 result seen). A1 and A0 are evaluated before the second seeds and B1. Those start only if A1 marks less false ink than A0 at equal ink found, without losing ink. This supersedes the order in deviation 7.

## 2026-12-29 06:15 UTC: after seeing A1 and A0 (seed 42)
- Equal-ink comparison: `r44_igual_tinta.py` (80 % and 87.5 % recall, threshold per model on region (a)); output `r44/igual_tinta_A.txt`.
- The contrast "transplanted ink minus its ink-free patch" was added AFTER seeing the results: exploratory, not a criterion.
- Rule for second seeds/B1 not clearly met (transplanted ink 0.357 vs 0.728 in A0; ordinary false ink +0.21 points [0.01, 0.45]). Not launched; decision asked. Reader V5 on the new PHerc1203 volume resumed instead.
- Held-out labels of 0009B_125754: moving them (-7,-7) lowers AUC of all models; best offset (0,0) for all except Reader V3 (+4,+2). Published labels kept.
- 06:16 UTC: seed 43 (A1s2, A0s2) launched on the coordinator's decision, AFTER seeing seed 42; gate relaxed. B1 out. Criteria: `r44_criterios_semilla2.md`.
- 0841_w00 void test for 17-layer readers: `r40ar_inyectar.py`, same draws as November and Reader V5. Studio's run used `--sin-sinteticos`, which changes the random draw of the VERSO templates (recto identical): Studio's verso on 0841 is not template-paired with the others.
- Before/after images: rule fixed 2026-12-29 06:22 UTC, before viewing any A0/A1 map: ALL four OneSheet Bench scrolls (0841, 1447, 0306B, 0846B; published text, none in r44's training), first window of each in alphabetical order, whole window, threshold per model at 80 % of labelled ink in that window. No replacement of windows afterwards. Local only.

## Disclosure, written 2026-12-29 07:20 UTC, while preparing the release

- **PHerc0841 was read by candidates that had not passed validation.** The November plan reserved PHerc0841 for frozen candidates that passed the full exam (at most three). A1 and A0 (seeds 42 and 43) fail the full exam (A1 seed 43 passes E1 only) and were still read there: OneSheet Bench (8 windows, 3 of them 0841) and the 47 void sites of 0841 20260220213127, now development sites. r45 is confirmed on the 92 void sites of the other two 0841 segments, but its crops share the OneSheet Bench windows that A1 and A0 had already read, so the scroll is not untouched, only those void sites are.
- Transplanted ink: A1 marks less than half of what A0 marks on it. That is why r45 exists.

## r45 outcome, written 2026-12-29 08:04 UTC

r45 fails its frozen criterion 1 (void response below the control on both sides in both seeds: only recto of seed 42 has an interval excluding zero) and passes criteria 2, 3 and 4. It is reported as not confirmed. A1 against A0 holds on the same 92 sites in both seeds and on both sides.
The 92 sites had not been read with voids by any r44 or r45 model, but they were not unseen: in November Argus V3, Reader V3, Hecate, TRACE v3B, an ink_9um checkpoint (seed 43, step 20,000) and one more reader (v8in) were tested on them, and Studio on 2026-12-29. No r44 or r45 design choice was made from those readings of the 92 sites.

## Shared void templates, found while checking the README, 2026-12-29 08:10 UTC, after the results

On PHerc0841 (47 and 92 sites) the void templates were drawn from PHerc1203 bands A, B and C, but band A is the band used in training, so about half of those tests used templates from the training band. The PHerc0009B tests used band C only and are not affected; neither is the comparison with the scroll's own voids.
Check (`evaluation/check_donor_bands.py`, `results/check_donor_bands.txt`), not planned beforehand: with templates from bands B and C only, A1 minus A0 at 80 % of ink stays between -0.23 and -0.45, and all 8 intervals exclude zero (both seeds, both sides, 47 and 92 sites).

## The PHerc0009B test segment is not physically held out, found 2026-12-29 08:20 UTC, after the release

Segment 20250919125754 is in no training set of ours, but other PHerc0009B training segments follow the same papyrus or its neighbours. In scan coordinates 10 of the 38 test sites lie, at the median, less than 6 voxels from supervised training papyrus, and 27 less than 21 (the depth of the volumes). A1 and A0 share that exposure, so their difference stays fair, but the absolute values, AUC and blank on this scroll are not those of unseen papyrus.
No ink-free void cell pasted in training is near a test site (nearest: 382 voxels, about 3.3 mm). Checks not planned beforehand: on the 11 sites at 21 voxels or more (median), A1 minus A0 is -0.28 / -0.51 (seed 42) and -0.28 / -0.43 (seed 43), recto / verso, all intervals excluding zero. PHerc0841, the confirmation, is in no training set.
