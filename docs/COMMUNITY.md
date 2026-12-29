# Community work this repository builds on

Inventory date: 2026-12-28. Performance figures belong to their authors unless a
script here reproduces them.

| Work | Use here | Licence | State |
|---|---|---|---|
| Reader V3 / V4, Argus V3 (Russo; De Puyfontaine), maps in the Challenge catalogue | scored on gold116, `scripts/evaluate_published_readers.py` | MIT | done |
| `domenicor046/reader-v2-labels` | which benchmark segments those models trained on | MIT per its card | done |
| [ink-sdk](https://github.com/LimeGS/ink-sdk) `74a8217` (Wainer, Camillo) | run Reader V3/V4 on our PHerc1203 render, both layer directions ([result](PHERC1203_READING.md)) | MIT | done |
| [inkrepro](https://github.com/rodriguescarson/inkrepro) `462f5ba`, `levelling/` | level meshes before reading, vendored in `third_party/inkrepro` ([result](PHERC1203_READING.md)) | MIT | done |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) `bf66f75` (Aranke) | second model family on PHerc1203 | code MIT, weights CC BY-NC 4.0 | one 512 × 640 px crop; full areas need a GPU |
| ATLAS-15k (Lerognon) | more PHerc1203 surface (812 patches) | unclear: MIT on its card, CC BY-NC 4.0 elsewhere | blocked: Hugging Face rate-limits this machine without a login |
| [ScribblePU](https://github.com/DomRusso2/scribble-pu) `de1c223` (Russo) | redo the R9 label experiment on one scan | MIT | later |

Weights and data under non-commercial licences are linked, never copied in.
Fetching only the chunks a surface touches is also done by villa and ink-sdk; the
renderer here is a light CPU implementation, not a unique capability.
