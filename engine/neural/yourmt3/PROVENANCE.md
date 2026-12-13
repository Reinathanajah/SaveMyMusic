# YourMT3+ (Vendored In-Repo Core)

- **Upstream**: `mimbres/YourMT3` by Taegyun Kwon et al. (`https://github.com/mimbres/yourmt3` & `https://huggingface.co/spaces/mimbres/YourMT3`), Lightning-free PyTorch inference port originally adapted via `mt3-infer`.
- **License**: Upstream GNU GPL-3.0 (GitHub repository `LICENSE` included verbatim) / Apache-2.0 Spaces notice.
- **Weights**: Binary checkpoint `last.ckpt` (~561 MB) is intentionally gitignored under `data/models/yourmt3/`.
- **Purpose in SaveMyMusic**: Direct in-repo ownership of `model/ymt3.py`, `model/perceiver_mod.py`, `model/t5mod.py`, `model/ff_layer.py` (MoE), `model/RoPE/RoPE.py`, and `utils/tokenizer.py` for direct orchestral logit/cross-attention control in future phases.
- **State-Dict Compatibility**: PyTorch `nn.Module` attribute names are intentionally preserved verbatim so pretrained `last.ckpt` loads with 100% key parity.
