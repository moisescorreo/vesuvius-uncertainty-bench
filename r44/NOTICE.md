# Licences and sources

- **Code in this folder:** MIT (`LICENSE`).
- **Weights (`r44-*.pth`), figures and `results/`:** CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/. Non-commercial use only: they are derived from scans and labels under that licence.

Built from:

- **Argus V3** (`ruiconte/argus-v3`, revision 0a61197da9e9c1188d2c6c7f286c03de4970eb9e), MIT: starting weights of every fine-tune. It is an average of fine-tunes of **Reader V3** (`domenicor046/reader-v3`), used here only as a comparison.
- **villa** (`ScrollPrize/villa`, commit e5707e413e61fc3e67af6b98ea5bd713fe0110d1): trainer and network. `trainer/ema_init.patch` is our change to it and falls under villa's licence (MIT).
- **Corrected ink labels** (evilaliv3, revision 865d5781), CC BY-NC 4.0: supervision. Changed here: void and pasted-ink cells added.
- **Vesuvius Challenge scans and segments** (EduceLab / Vesuvius Challenge), CC BY-NC 4.0: training crops, test sites and figures. No scan data is redistributed beyond the small crops in the figures.
- **OneSheet Bench**: external benchmark, used for scoring only.

No scan volumes, label files or third-party weights are included.
