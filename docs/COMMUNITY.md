# Community work this repository builds on

Inventory date: 2026-12-28, with releases of 22 to 28 December added on 2026-12-29. Performance figures belong to their authors unless a
script here reproduces them.

| Work | Use here | Licence | State |
|---|---|---|---|
| Reader V3 / V4, Argus V3 (Russo; De Puyfontaine), maps in the Challenge catalogue | scored on gold116, `scripts/evaluate_published_readers.py` | MIT | done |
| `domenicor046/reader-v2-labels` | which benchmark segments those models trained on | MIT per its card | done |
| [ink-sdk](https://github.com/LimeGS/ink-sdk) `74a8217` (Wainer, Camillo) | run Reader V3/V4 on our PHerc1203 render, both layer directions ([result](PHERC1203_READING.md)) | MIT | done |
| [inkrepro](https://github.com/rodriguescarson/inkrepro) `462f5ba`, `levelling/` | level meshes before reading, vendored in `third_party/inkrepro` ([result](PHERC1203_READING.md)) | MIT | done |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) `bf66f75` (Aranke) | second model family on PHerc1203 | code MIT, weights CC BY-NC 4.0 | done, no text ([result](PHERC1203_READING.md)) |
| ATLAS-15k (Lerognon) | more PHerc1203 surface (812 patches) | unclear: MIT on its card, CC BY-NC 4.0 elsewhere | blocked: Hugging Face rate-limits this machine without a login |
| [ScribblePU](https://github.com/DomRusso2/scribble-pu) `de1c223` (Russo) | redo the R9 label experiment on one scan | MIT | later |
| [Reader V5](https://github.com/DomRusso2/reader-v5) `6b9b3d2` (Russo) | 3D reader that finds the ink depth; read on the levelled PHerc1203 surfaces, no text ([result](PHERC1203_READING.md)) | code MIT, weights CC BY-NC 4.0 | done on the old and new volumes |
| `vctomo` volumes of 23 December (Vesuvius Challenge) | new reconstructions, PHerc1203 and PHerc0257 included; PHerc1203 read with Reader V5 | CC BY-NC 4.0 | done for PHerc1203 |
| [scroll-frame-maps](https://github.com/VendorBloom/scroll-frame-maps) | carries meshes to the new volumes; old coordinates are about 23 voxels off on PHerc1203 | MIT | used |
| [straight-from-projections](https://github.com/samvsnvsn/straight-from-projections) | where the old volumes lose detail: beyond 1 215 voxels from the axis on PHerc1203 (1.0 % difference), beyond 1 987 on PHerc0257 (1.9 %) | MIT | reference |
| [vctomo-ink](https://github.com/keethesh/vctomo-ink) | Reader V3 on 37 patches of five unread scrolls, PHerc1203 included, in the new volumes: no letters | code MIT, maps CC BY-NC 4.0 | reference |
| [ink-lookalikes](https://github.com/kamenlevi/ink-lookalikes) | one ink network also answers to bare papyrus made artificially smooth | MIT | reference |

Weights and data under non-commercial licences are linked, never copied in.
Fetching only the chunks a surface touches is also done by villa and ink-sdk; the
renderer here is a light CPU implementation, not a unique capability.
