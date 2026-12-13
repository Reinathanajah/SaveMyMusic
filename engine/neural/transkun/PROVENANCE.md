# Transkun V2 (Vendored In-Repo Core)

- **Upstream**: `transkun` v2.0.1 by Yujia Yan (`https://github.com/Yujia-Yan/Transkun`)
- **License**: MIT License (see `LICENSE` in this directory)
- **Weights**: Binary checkpoint `2.0.pt` (56.4 MB) is intentionally gitignored and loaded from `data/models/transkun/2.0.pt` (fallback: `.venv/Lib/site-packages/transkun/pretrained/2.0.pt`).
- **Purpose in SaveMyMusic**: Direct in-repo ownership of `ModelTransformer.py`, `LayersTransformer.py`, and `CRF/NeuralSemiCRFInterval.py` to enable next-phase **3-Way Fused SaveMyMusic <-> Transkun Semi-CRF Bus** control.
- **State-Dict Compatibility**: PyTorch `nn.Module` attribute names are intentionally preserved verbatim so pretrained `2.0.pt` loads with 100% key parity.
