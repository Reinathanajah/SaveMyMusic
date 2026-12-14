# Third-Party Notices & Licensing Policy

SaveMyMusic is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see `LICENSE`) to maintain full copyleft compatibility with vendored GPL-3.0 components.

## 1. Vendored Neural Architectures

### Transkun V2 (`engine/neural/transkun/`)
- **License**: MIT License (full text in `engine/neural/transkun/LICENSE`)
- **Copyright**: Copyright (c) 2021 Yujia Yan
- **Pretrained weights**: Not distributed in this repository (gitignored under `data/models/transkun/`).

### YourMT3+ (`engine/neural/yourmt3/`)
- **License**: GNU General Public License v3.0 (full text in `engine/neural/yourmt3/LICENSE`)
- **Pretrained weights**: Not distributed in this repository (gitignored under `data/models/yourmt3/`).

## 2. External CLI Tools (Invoked Strictly as Separate Subprocesses)

- **MuseScore 4 CLI (`MuseScore4.exe` / `mscore4`)**: GNU GPL-3.0. Invoked as an external CLI oracle (`-j` batch mode).
- **FFmpeg / FFprobe**: LGPL-2.1+ / GPL-2.0+. Invoked strictly as an external CLI subprocess for PCM decoding and codec simulation.

## 3. SoundFont, Calibration & Public Weight Policy

- **MuseSounds Libraries (`.sts`)**: Subject to the Muse Hub / MuseSounds End User License Agreement. Local calibration templates (`data/calibration.sqlite`, gitignored) and private local adapters are strictly for local personal development and are NEVER committed or publicly redistributed.
- **Publicly Distributed Fine-Tuned Weights / Adapters**: Must be trained strictly on permissive MIT/CC0 SoundFonts (`MS Basic.sf3` [MIT], `FluidR3_GM` [MIT], `Versilian Community Sample Library / VPO` [CC0]) and open real audio corpora.

## 4. Bundled DNA Corpus & Evaluation Holdout Policy

- **Bundled DNA Shards (`.smmdna`)**: Restricted to **Tier-A Global Public Domain** works (composer deceased `<= 1955` and publication `<= 1930`) and explicit `CC0` / `PDM` editions. Non-commercial or share-alike corpora (e.g., ASAP `CC-BY-NC-SA`, WJazzD `ODbL`) remain strictly opt-in local only.
- **Strict Blind Holdouts**: `HOLD_OUT_PATTERNS` in `engine/dna/CorpusCatalog.py` enforces zero leakage for blind benchmarks (`WinterWind`, `MountainKing`, `DonJuan`, `Kodaly`, `BWV 1007/1011/1004`, `Phenicx`, `Bach10`, `URMP-test`).

## 5. Core Python Dependencies

SaveMyMusic relies on open-source Python packages installed via `pyproject.toml`, including `numpy` (BSD-3), `scipy` (BSD-3), `librosa` (ISC), `soundfile` (BSD-3), `pydantic` (MIT), `mido` (MIT), `mir_eval` (MIT), and `torch` (BSD-3).
