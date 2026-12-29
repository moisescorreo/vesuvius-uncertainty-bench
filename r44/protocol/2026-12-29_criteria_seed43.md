# r44, seed 43 (A1s2, A0s2): criteria written 2026-12-29 06:14:04 UTC, before training starts

Running seed 43 was decided AFTER seeing seed 42. The earlier gate ("beats A0 without losing ink") was not clearly met by seed 42
and was relaxed by the coordinator to learn whether both effects (less void response, less transplanted ink) repeat. B1 stays out.
Nothing else changes: same configs, data, 6,000 steps, final-step EMA; no checkpoint selection.

Test: PHerc0009B_125754, 38 sites and region (a), published labels unmoved, threshold per model at 80 % of ink found
(`r44_igual_tinta.py`, bootstrap of 10,000 site resamples, RNG 42). Primary, A1s2 against A0s2, all four required:
1. Void response (hF - pF) recto: A1 - A0 < 0, 95 % interval excluding zero.
2. The same, verso (Vc).
3. AUC of A1 no more than 0.01 below A0.
4. False ink on ordinary blank at 80 % of ink: A1 no more than 0.5 percentage points above A0 (point estimate; interval reported).

Also reported, whatever they say: 87.5 % of ink; own voids; transplanted ink minus untouched site; both seeds; all November criteria,
including the failed ones. Secondary and post-hoc (chosen after seed 42): inked patch minus ink-free patch.

Second scroll: PHerc0841, 47 sites of 0841_w00, Argus V3, A0 and A1 (both seeds), same threshold method as for Reader V5 and Studio
(80 % and 87.5 %). Descriptive replication of 1 and 2 (same sign, interval excluding zero).
