# SaveMyMusic

Local CPU-first audio-to-sheet-music recovery engine for **Solo Piano** (Transkun V2 Semi-CRF + `W5B` adapter/heads + Domain-2 Dilated-TCN edge priors + deterministic Viterbi quantization & MusicXML/MuseScore 4 engraving) with lean **Orchestra & Bowed-Strings / Cello** support (YourMT3+ MoE + Grammar FSM + transposing multi-part MusicXML export).

## Architecture (Lean `W5B` Pipeline)

```text
Audio Ingress (FFmpegLoader + CodecProfile + HallReverb)
  │
  ├── Solo Piano: Transkun V2 Semi-CRF + W5B Adapter/Heads (NeuralPiano + TranskunCacheBridge)
  │                 └─► PianoHandSplitter (Viterbi DP + E-H1 NeuralHandPrior)
  │                 └─► PedalCleaner + AcousticBleedAndEchoSanitizer + PosteriorAttributeFuser
  │
  ├── Orchestra / Cello: YourMT3+ MoE + Grammar FSM (NeuralOrchestra + YourMT3CacheBridge)
  │                 └─► Deterministic GM-to-Preset Routing (fail-loud if checkpoint missing)
  │
  ├── Structure: OnsetEnvelopes ─► TempogramViterbi ─► BeatDPTracker / BeatTracker
  │              ─► MeterTempoMap / BarGridSSOT ─► KeyDetector (+ E-H2 NeuralKeyPrior)
  │
  ├── Conductor: ChordClusterSSOT / ChordSlotHelpers ─► GridViterbiDP (+ E-H3)
  │              ─► RhythmQuantizer ─► VoiceAllocator (+ E-H5) ─► VoiceSlotCleaner
  │              ─► OrnamentPromoter (+ E-H4) ─► ArticulationFSM ─► PhraseDynamics
  │              ─► GlobalController / ConductorPass ─► BeamingRules
  │
  └── Export: HarmonicPitchSpeller ─► EngravingLayoutPass ─► ExportDirectionMaps
              ─► MeasureXMLEmitter / NoteXMLBuilder / OrnamentXMLBuilder / ScoreXMLAssembler
              ─► MusicXMLWriter / MuseScoreBridge (.musicxml / .mscz via MuseScore 4 CLI)
              ─► EngravingForensicGate (deterministic MusicXML structural integrity validator)
```

## Quick Start (Windows PowerShell)

```powershell
# Verify CLI & local runtime dependencies
.venv\Scripts\savemymusic.exe verify

# Run piano or solo cello score recovery
.venv\Scripts\savemymusic.exe recover path\to\recording.mp4 --preset solo_piano -o out\run1
.venv\Scripts\savemymusic.exe recover path\to\cello.wav --preset solo_cello -o out\cello1

# Run element-based PascalCase unit & contract tests (tests/Test*.py)
.venv\Scripts\python.exe -m pytest -m "not live_ms4 and not live_weights and not live_ffmpeg and not slow and not benchmark" -q
```

## Active Training Scripts (`scripts/`)
- `scripts/TrainTranskunAdapter.py` — `W5B` Transkun V2 `downConvSkip (9,5)` + LoRA + `B-H1..B-H3` GPU trainer (with Colab Pro quota guard).
- `scripts/TrainPianoHandTCN.py`, `TrainKeyModulationTCN.py`, `TrainGridSubdivTCN.py`, `TrainOrnamentCadenzaTCN.py`, `TrainVoiceAllocationTCN.py` — Domain-2 CPU Dilated-TCN edge-head trainers (`E-H1..E-H5`), all gated by `engine/dna/CorpusCatalog.py` holdout firewall.

## Verification Standard (ZERO Numeric Scores)
Live inference is evaluated strictly by **manual bar-by-bar visual parity against all 9 Ground Truth benchmarks** (7 Solo Piano = 1,085 bars + Solo Cello Kodály Op. 8 + Full Orchestra Strauss *Don Juan* Bar × N instruments) logged under `HasilLive/HASILTES_<YYYY-MM-DD>.md` using ONLY 4 categorical verdicts: **`COCOK`**, **`AMAN / PLAYABLE`**, **`TOLERANSI`**, **`GAGAL`**, paired with deterministic MusicXML structural integrity (`0` duration mismatches, `0` unclosed slurs/octaves/pedals). Proxy F1 and synthetic audio-flow metrics are permanently excluded.

## Licensing & Third-Party Notices
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [engine/neural/transkun/PROVENANCE.md](engine/neural/transkun/PROVENANCE.md), and [engine/neural/yourmt3/PROVENANCE.md](engine/neural/yourmt3/PROVENANCE.md).
