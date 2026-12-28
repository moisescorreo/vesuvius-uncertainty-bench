#!/usr/bin/env python3
"""Verify the circularity audit against the Vesuvius Challenge public catalogue.

    python scripts/audit_provenance.py              # use the bundled snapshot
    python scripts/audit_provenance.py --fetch      # fetch the live catalogue
    python scripts/audit_provenance.py --fetch --out audit/data/provenance.json

Claims checked (see audit/README.md):

  C-A1  one model generated every label shipped in gold116;
  C-A2  that model ran on the fine volume, never on the 113/116 keV volumes
        the labels are evaluated against;
  C-A3  the 116 keV "holdout" sample is listed in the generator's own
        compatible_samples.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audit.provenance import audit, collect_ink_artifacts, load_catalogue  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT = os.path.join(HERE, "audit", "data", "catalogue_snapshot.json")

# The generator this repository's benchmark labels descend from.
EXPECTED_GENERATOR = "20260417190342"
FOCUS = ("PHerc0343P", "PHerc0500P2", "PHerc0139", "PHerc0009B")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true",
                    help="fetch the live catalogue instead of the bundled snapshot")
    ap.add_argument("--catalogue", default=None,
                    help="path to a local metadata.json (gzipped or plain)")
    ap.add_argument("--out", default=None, help="write the full audit JSON here")
    a = ap.parse_args()

    if a.catalogue:
        src, cat = a.catalogue, load_catalogue(a.catalogue)
    elif a.fetch:
        src, cat = "live: s3://vesuvius-challenge-open-data/metadata.json", load_catalogue()
    elif os.path.exists(SNAPSHOT):
        src, cat = SNAPSHOT, load_catalogue(SNAPSHOT)
    else:
        print("no bundled snapshot; re-run with --fetch", file=sys.stderr)
        return 2

    rep = audit(cat, focus_samples=FOCUS)
    t, models = rep["totals"], rep["models"]

    print(f"source: {src}")
    print(f"catalogue: {rep['catalogue']['n_samples']} samples, "
          f"{rep['catalogue']['n_models']} models")
    print(f"published ink-detection artifacts: {t['n_ink_artifacts']} "
          f"from {t['n_distinct_generators']} distinct generator(s)\n")

    print(f"{'model':<16} {'artifacts':>9}  {'target um':<12} architecture")
    print("-" * 74)
    for mid, m in list(models.items())[:12]:
        tr = m["target_resolution_um"]
        tr_s = f"{tr[0]}-{tr[1]}" if tr and tr[0] is not None else "-"
        print(f"{mid:<16} {m['n_artifacts']:>9}  {tr_s:<12} {m['architecture'] or '-'}")

    print("\nfocus corpus (the samples an evaluator at 113/116 keV will use)")
    print("-" * 74)
    ok = True
    for s in FOCUS:
        c = rep["focus_corpus"][s]
        gens = ",".join(c["generator_model_ids"]) or "(none)"
        comp = ",".join(c["in_compatible_samples_of"]) or "-"
        print(f"  {s}")
        print(f"    ink artifacts .............. {c['n_ink_artifacts']}")
        print(f"    distinct generators ........ {c['n_distinct_generators']}  [{gens}]")
        print(f"    labels COMPUTED on ......... "
              f"{', '.join(f'{u} um / {k} keV' for u, k in c['label_computed_on']) or '-'}")
        print(f"    surface volumes EXIST at ... "
              f"{', '.join(f'{u} um / {k} keV' for u, k in c['surface_volume_grids']) or '-'}")
        print(f"    in compatible_samples of ... {comp}")

    print("\nchecks")
    print("-" * 74)

    labelled = [s for s in FOCUS if rep["focus_corpus"][s]["n_ink_artifacts"] > 0]

    # Both checks are about the labels SHIPPED here, which do not change. What
    # the catalogue holds besides them does change, so that part is a note.
    kev116 = "PHerc0343P"
    arts = [x for x in collect_ink_artifacts(cat, samples=[kev116])]
    segs = {x.segment for x in arts}
    mine = [x for x in arts if x.model_id == EXPECTED_GENERATOR]
    c1 = bool(segs) and {x.segment for x in mine} == segs
    ok &= c1
    print(f"  [{'PASS' if c1 else 'FAIL'}] C-A1  the gold116 source generator "
          f"covers every labelled {kev116} segment ({len(segs)})")
    c2 = bool(mine) and all(x.energy_kev < 113.0 for x in mine)
    ok &= c2
    print(f"  [{'PASS' if c2 else 'FAIL'}] C-A2  the gold116 source was not computed "
          f"at 113/116 keV  -> {sorted({x.energy_kev for x in mine})} keV")

    for s in labelled:
        c = rep["focus_corpus"][s]
        extra = [g for g in c["generator_model_ids"] if g != EXPECTED_GENERATOR]
        if extra:
            print(f"  [note] {s} also has ink from {extra}")
    native = sorted({x.model_id for x in arts if (x.energy_kev or 0) >= 113.0})
    if native:
        print(f"  [note] {len(native)} generators now run natively at 116 keV on "
              f"{kev116}; score them with scripts/evaluate_published_readers.py")

    holdout = "PHerc0343P"
    c3 = EXPECTED_GENERATOR in rep["focus_corpus"][holdout]["in_compatible_samples_of"]
    ok &= c3
    print(f"  [{'PASS' if c3 else 'FAIL'}] C-A3  {holdout} is in the generator's "
          f"compatible_samples")

    gen = models.get(EXPECTED_GENERATOR)
    if gen:
        print(f"\n  generator {EXPECTED_GENERATOR}: {gen['long_id']}")
        print(f"    architecture ........ {gen['architecture']}")
        print(f"    target resolution ... {gen['target_resolution_um']} um")
        print(f"    compatible_samples .. {gen['compatible_samples']}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
        print(f"\nwrote {a.out}")

    print(f"\n{'ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
