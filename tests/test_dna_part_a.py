from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.calibration.DeTailStore import DeTailStore
from engine.calibration.MuseScoreOracle import runMusescoreBatch
from engine.Config import CQTConfig
from engine.dna import (
    MASK_ALL,
    MASK_BASIS1,
    MASK_BASIS2,
    MASK_BASIS3,
    MASK_MELODY_ORNAMENT,
    complexShardDistance,
    computeInternalNorm,
    decodeMortonU24,
    extractLaplaceShard,
    maskedHammingDistance,
    packGraphToBarFootprints,
)
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import (
    CandidateNoteGraph,
    HairpinEvent,
    InstrumentationPreset,
    NoteEvent,
    TempoCurveEvent,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Part A verification failed: {message}")


def test_part_a_3basis_locality_preserving_bitstrings_and_masks(
    duet_preset: InstrumentationPreset,
) -> None:
    """
    Real verification of 3-Basis Planar Bar Footprint packing, 64-bit partitioned SimHash
    locality preservation, exact O(1) basis masking orthogonality, 24-bit Morton Z-order
    round-trip, and Internal Norm metric ordering across contrasting musical idioms.
    """
    beat = 60.0 / 96.0  # 0.625 s per beat, 2.5 s per 4/4 bar

    # 1. Bach-like Baroque stepwise diatonic C-major eighth-note counterpoint
    bachA = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0 * beat, offsetSec=0.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=62, onsetSec=0.5 * beat, offsetSec=0.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=1.0 * beat, offsetSec=1.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=65, onsetSec=1.5 * beat, offsetSec=1.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=2.0 * beat, offsetSec=2.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=65, onsetSec=2.5 * beat, offsetSec=2.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=3.0 * beat, offsetSec=3.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=62, onsetSec=3.5 * beat, offsetSec=3.95 * beat, dynamic="mf", articulation="none"),
        ],
    )

    # 2. Close Baroque sibling (nearly identical contour & rhythm, 1 passing-note variation)
    bachB = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0 * beat, offsetSec=0.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=62, onsetSec=0.5 * beat, offsetSec=0.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=1.0 * beat, offsetSec=1.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=65, onsetSec=1.5 * beat, offsetSec=1.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=2.0 * beat, offsetSec=2.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=2.5 * beat, offsetSec=2.95 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=67, onsetSec=3.0 * beat, offsetSec=3.45 * beat, dynamic="mf", articulation="none"),
            NoteEvent(instrumentId="violin", midiPitch=64, onsetSec=3.5 * beat, offsetSec=3.95 * beat, dynamic="mf", articulation="none"),
        ],
    )

    # 3. Identical melody as bach_a, ONLY ornament/dynamics/hairpin/tempo changed
    bachAOrnamentFlipped = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(
                instrumentId="violin",
                midiPitch=n.midiPitch,
                onsetSec=n.onsetSec,
                offsetSec=n.offsetSec,
                dynamic="ff" if idx >= 4 else "p",
                articulation="legato" if idx % 2 == 0 else "appoggiatura",
            )
            for idx, n in enumerate(bachA.notes)
        ],
        hairpins=[
            HairpinEvent(
                instrumentId="violin",
                wedgeType="crescendo",
                startSec=0.0,
                endSec=4.0 * beat,
                startDynamic="p",
                endDynamic="ff",
            )
        ],
        tempoCurves=[
            TempoCurveEvent(
                label="rit.",
                startSec=0.0,
                endSec=4.0 * beat,
                startBpm=96.0,
                endBpm=82.0,
            )
        ],
    )

    # 4. Identical melody as bach_a, ONLY instrument switched from violin -> cello (same MIDI 60..67 range)
    bachACelloFlipped = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(
                instrumentId="cello",
                midiPitch=n.midiPitch,
                onsetSec=n.onsetSec,
                offsetSec=n.offsetSec,
                dynamic=n.dynamic,
                articulation=n.articulation,
            )
            for n in bachA.notes
        ],
    )

    # 5. Romantic Liszt/Chopin expressive chromatic ornamented bar
    romantic = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=66, onsetSec=0.0 * beat, offsetSec=0.95 * beat, dynamic="p", articulation="appoggiatura"),
            NoteEvent(instrumentId="violin", midiPitch=75, onsetSec=1.0 * beat, offsetSec=1.95 * beat, dynamic="mf", articulation="legato"),
            NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=2.0 * beat, offsetSec=2.95 * beat, dynamic="f", articulation="legato"),
            NoteEvent(instrumentId="violin", midiPitch=85, onsetSec=3.0 * beat, offsetSec=3.95 * beat, dynamic="ff", articulation="accent"),
        ],
        hairpins=[
            HairpinEvent(
                instrumentId="violin",
                wedgeType="crescendo",
                startSec=0.0,
                endSec=4.0 * beat,
                startDynamic="p",
                endDynamic="ff",
            )
        ],
        tempoCurves=[
            TempoCurveEvent(
                label="rit.",
                startSec=2.0 * beat,
                endSec=4.0 * beat,
                startBpm=96.0,
                endBpm=78.0,
            )
        ],
    )

    # 6. Modern extended-harmony / polychordal high-tension syncopated cello + clash voice
    modern = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            # Cello syncopated wide chromatic leaps + sharp tensions against violin
            NoteEvent(instrumentId="cello", midiPitch=42, onsetSec=0.25 * beat, offsetSec=1.10 * beat, dynamic="ff", articulation="accent", voice=1),
            NoteEvent(instrumentId="cello", midiPitch=53, onsetSec=1.35 * beat, offsetSec=2.25 * beat, dynamic="ff", articulation="staccato", voice=1),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=2.30 * beat, offsetSec=3.20 * beat, dynamic="ff", articulation="staccato", voice=2),
            NoteEvent(instrumentId="cello", midiPitch=58, onsetSec=3.25 * beat, offsetSec=3.95 * beat, dynamic="ff", articulation="accent", voice=1),
            # Simultaneous upper harmonic cluster creating m2/tritone/M7 tensions
            NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0 * beat, offsetSec=2.0 * beat, dynamic="f"),
            NoteEvent(instrumentId="violin", midiPitch=61, onsetSec=2.0 * beat, offsetSec=4.0 * beat, dynamic="f"),
        ],
    )

    nBachA = packGraphToBarFootprints(bachA, duet_preset, pieceId="bach_a", styleLabel="bach")[0]
    nBachB = packGraphToBarFootprints(bachB, duet_preset, pieceId="bach_b", styleLabel="bach")[0]
    nOrn = packGraphToBarFootprints(bachAOrnamentFlipped, duet_preset, pieceId="bach_orn")[0]
    nCello = packGraphToBarFootprints(bachACelloFlipped, duet_preset, pieceId="bach_cello")[0]
    nRom = packGraphToBarFootprints(romantic, duet_preset, pieceId="rom", styleLabel="liszt")[0]
    nModList = packGraphToBarFootprints(modern, duet_preset, pieceId="mod", styleLabel="extended_modern")
    nMod = next(x for x in nModList if x.instrumentId == "cello")

    # Verify 48D vector shape, finiteness, and [0, 1] bounds across all nodes
    for node in (nBachA, nBachB, nOrn, nCello, nRom, nMod):
        vec48 = node.planarVector48()
        _require(vec48.shape == (48,), f"Expected 48D planar vector, got {vec48.shape}")
        _require(bool(np.all(np.isfinite(vec48))), f"Non-finite values in planar vector for {node.pieceId}")
        _require(bool(np.all((vec48 >= 0.0) & (vec48 <= 1.0))), f"Vector values outside [0,1] for {node.pieceId}")
        _require(0 <= node.mortonU24 < (1 << 24), f"Morton key out of 24-bit bounds: {node.mortonU24}")
        q1, q2, q3 = decodeMortonU24(node.mortonU24)
        _require(0 <= q1 <= 255 and 0 <= q2 <= 255 and 0 <= q3 <= 255, f"Decoded Morton out of range: {(q1, q2, q3)}")

    # Verify deterministic repeatability
    nBachARepeat = packGraphToBarFootprints(bachA, duet_preset, pieceId="bach_a", styleLabel="bach")[0]
    _require(nBachA.bitstringU64 == nBachARepeat.bitstringU64, "64-bit SimHash is non-deterministic")
    _require(nBachA.mortonU24 == nBachARepeat.mortonU24, "24-bit Morton key is non-deterministic")

    # Verify locality preservation: Bach_A <-> Bach_B strictly closer than Bach_A <-> Romantic and Bach_A <-> Modern
    hAb = maskedHammingDistance(nBachA.bitstringU64, nBachB.bitstringU64, MASK_ALL)
    hArom = maskedHammingDistance(nBachA.bitstringU64, nRom.bitstringU64, MASK_ALL)
    hAmod = maskedHammingDistance(nBachA.bitstringU64, nMod.bitstringU64, MASK_ALL)

    dAb = computeInternalNorm(nBachA, nBachB, MASK_ALL)
    dArom = computeInternalNorm(nBachA, nRom, MASK_ALL)
    dAmod = computeInternalNorm(nBachA, nMod, MASK_ALL)

    print(
        f"\n[Part A Locality] Hamming(bach_a, bach_b)={hAb:.4f} | "
        f"Hamming(bach_a, romantic)={hArom:.4f} | Hamming(bach_a, modern)={hAmod:.4f}"
    )
    print(
        f"[Part A InternalNorm] d(bach_a, bach_b)={dAb:.4f} | "
        f"d(bach_a, romantic)={dArom:.4f} | d(bach_a, modern)={dAmod:.4f}"
    )

    _require(hAb < hArom, f"Expected Hamming(bach_a, bach_b)={hAb} < Hamming(bach_a, rom)={hArom}")
    _require(hAb < hAmod, f"Expected Hamming(bach_a, bach_b)={hAb} < Hamming(bach_a, mod)={hAmod}")
    _require(dAb < dArom, f"Expected InternalNorm(bach_a, bach_b)={dAb} < d(bach_a, rom)={dArom}")
    _require(dAb < dAmod, f"Expected InternalNorm(bach_a, bach_b)={dAb} < d(bach_a, mod)={dAmod}")

    # Verify exact O(1) basis mask orthogonality:
    # A) Ornament-only edit -> Basis 1 = 0.0, Basis 3 = 0.0, Basis 2 strongly flipped (> 0.25)
    hOrnB1 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS1)
    hOrnB2 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS2)
    hOrnB3 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS3)
    hOrnB12 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_MELODY_ORNAMENT)
    print(
        f"[Part A Ornament Mask] dB1={hOrnB1:.4f}, dB2={hOrnB2:.4f}, "
        f"dB3={hOrnB3:.4f}, dB1|B2={hOrnB12:.4f}"
    )
    _require(hOrnB1 == 0.0, f"Ornament-only edit leaked into Basis 1: {hOrnB1}")
    _require(hOrnB2 >= 0.25, f"Ornament-only edit did not strongly shift Basis 2: {hOrnB2}")
    _require(hOrnB3 == 0.0, f"Ornament-only edit leaked into Basis 3: {hOrnB3}")

    # B) Instrument-only edit (violin -> cello, same notes) -> Basis 1 = 0.0, Basis 2 = 0.0, Basis 3 flipped!
    hInstB1 = maskedHammingDistance(nBachA.bitstringU64, nCello.bitstringU64, MASK_BASIS1)
    hInstB2 = maskedHammingDistance(nBachA.bitstringU64, nCello.bitstringU64, MASK_BASIS2)
    hInstB3 = maskedHammingDistance(nBachA.bitstringU64, nCello.bitstringU64, MASK_BASIS3)
    print(f"[Part A Instrument Mask] dB1={hInstB1:.4f}, dB2={hInstB2:.4f}, dB3={hInstB3:.4f}")
    _require(hInstB1 == 0.0, f"Instrument-only edit leaked into Basis 1: {hInstB1}")
    _require(hInstB2 == 0.0, f"Instrument-only edit leaked into Basis 2: {hInstB2}")
    _require(hInstB3 >= 0.20, f"Instrument-only edit did not strongly shift Basis 3: {hInstB3}")

    # Verify modern bar captured elevated chromatic_ratio + harmonic_tension + syncopation
    _require(
        nMod.basis1.harmonicTension > nBachA.basis1.harmonicTension + 0.30,
        f"Modern harmonic_tension ({nMod.basis1.harmonicTension}) should exceed Bach ({nBachA.basis1.harmonicTension})",
    )
    _require(
        nMod.basis1.syncopationRatio > 0.70,
        f"Modern syncopation_ratio ({nMod.basis1.syncopationRatio}) expected > 0.70",
    )


def test_part_a_live_musescore4_laplace_shard_and_opus_invariance(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL MuseScore 4.7.4 + FFmpeg YouTube Opus 128k Laplace Complex Shard test:
      - Renders crisp staccato Violin bar vs sustained legato Violin bar through real MuseScore4.exe.
      - Transcodes the legato WAV through real FFmpeg `youtube_opus128` lossy channel.
      - Proves empirically:
          1. Staccato exhibits strictly steeper negative damping sigma than sustained legato.
          2. Laplace Complex Shard is invariant to YouTube Opus 128k lossy compression
             (d(legato_wav, legato_opus128) << d(legato_wav, staccato_wav) and < 0.20).
    """
    beat = 60.0 / 90.0  # 0.6667 s per beat, 2.6667 s per bar

    staccatoGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=90.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0 * beat, offsetSec=0.25 * beat, dynamic="mf", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=1.0 * beat, offsetSec=1.25 * beat, dynamic="mf", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=2.0 * beat, offsetSec=2.25 * beat, dynamic="mf", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=3.0 * beat, offsetSec=3.25 * beat, dynamic="mf", articulation="staccato"),
        ],
    )

    legatoGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=90.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="C",
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0 * beat, offsetSec=4.0 * beat, dynamic="mf", articulation="legato"),
        ],
    )

    staccXml = writeMusicxmlScore(staccatoGraph, duet_preset, tmp_path / "staccato.musicxml", title="Staccato Probe")
    legXml = writeMusicxmlScore(legatoGraph, duet_preset, tmp_path / "legato.musicxml", title="Legato Probe")
    staccWav = tmp_path / "staccato.wav"
    legWav = tmp_path / "legato.wav"

    runMusescoreBatch([(staccXml, staccWav), (legXml, legWav)], musescorePath=musescore_bin)

    staccPcm, sr = decodeAudio(staccWav, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    legPcm, _ = decodeAudio(legWav, sampleRate=44100, ffmpegPath=ffmpeg_bin)
    legOpusPcm, _ = applyForwardCodecFile(legWav, "youtube_opus128", sampleRate=44100, ffmpegPath=ffmpeg_bin)

    # Slice strictly to the 1-bar duration window
    barN = int(round(4.0 * beat * sr))
    staccBar = staccPcm[: min(len(staccPcm), barN)]
    legBar = legPcm[: min(len(legPcm), barN)]
    legOpusBar = legOpusPcm[: min(len(legOpusPcm), barN)]

    cqtCfg = CQTConfig(sampleRate=sr)
    shardStacc = extractLaplaceShard(staccBar, sr, staccatoGraph.notes, cqtCfg=cqtCfg)
    shardLeg = extractLaplaceShard(legBar, sr, legatoGraph.notes, cqtCfg=cqtCfg)
    shardLegOpus = extractLaplaceShard(legOpusBar, sr, legatoGraph.notes, cqtCfg=cqtCfg)

    dLegOpus = complexShardDistance(shardLeg, shardLegOpus)
    dLegStacc = complexShardDistance(shardLeg, shardStacc)

    print(
        f"\n[Part A Live MS4 Laplace] "
        f"staccato(sigma={shardStacc.meanDampingSigma:.3f}, onset={shardStacc.onsetSharpness:.3f}, vib={shardStacc.meanVibratoCents:.1f}c) | "
        f"legato(sigma={shardLeg.meanDampingSigma:.3f}, onset={shardLeg.onsetSharpness:.3f}, vib={shardLeg.meanVibratoCents:.1f}c) | "
        f"legato_opus128(sigma={shardLegOpus.meanDampingSigma:.3f}, onset={shardLegOpus.onsetSharpness:.3f})"
    )
    print(
        f"[Part A Complex Distance] d(legato_wav, legato_opus128)={dLegOpus:.5f} vs "
        f"d(legato_wav, staccato_wav)={dLegStacc:.5f}"
    )

    _require(
        shardStacc.meanDampingSigma < shardLeg.meanDampingSigma - 1.5,
        f"Staccato damping sigma ({shardStacc.meanDampingSigma}) must be strictly steeper than legato ({shardLeg.meanDampingSigma})",
    )
    _require(
        shardStacc.onsetSharpness > shardLeg.onsetSharpness,
        f"Staccato onset_sharpness ({shardStacc.onsetSharpness}) expected > legato ({shardLeg.onsetSharpness})",
    )
    _require(
        dLegOpus < 0.20,
        f"YouTube Opus 128k drift too large in Laplace space: {dLegOpus:.5f}",
    )
    _require(
        dLegOpus < dLegStacc,
        f"Opus lossy distance ({dLegOpus:.5f}) must stay strictly smaller than articulation contrast ({dLegStacc:.5f})",
    )


def test_part_a_full_bar_packer_with_live_musescore4_and_sqlite_store(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL integration of `pack_graph_to_bar_footprints` with:
      - 4-bar Violin + Cello chamber duet rendered by real MuseScore 4.7.4
      - Real calibrated SQLite DeTailStore providing empirically measured spectral centroids,
        harmonic overtone fingerprints, and tail decay durations into Basis 3.
    """
    store, _ = calibrated_duet_store
    beat = 60.0 / 96.0
    duetGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyTonic="G",
        keyMode="major",
        keyFifths=1,
        durationSec=16.0 * beat,
        notes=[
            # Bar 1
            NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.0 * beat, offsetSec=2.0 * beat, dynamic="mp", articulation="legato"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.0 * beat, offsetSec=4.0 * beat, dynamic="mp", articulation="legato"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=0.0 * beat, offsetSec=4.0 * beat, dynamic="mp", articulation="tenuto"),
            # Bar 2
            NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=4.0 * beat, offsetSec=6.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=6.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=4.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
            # Bar 3 (staccato violin over cello bass)
            NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=8.0 * beat, offsetSec=8.35 * beat, dynamic="f", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=83, onsetSec=9.0 * beat, offsetSec=9.35 * beat, dynamic="f", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=10.0 * beat, offsetSec=11.9 * beat, dynamic="f"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=8.0 * beat, offsetSec=12.0 * beat, dynamic="f"),
            # Bar 4 (cadence)
            NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=12.0 * beat, offsetSec=14.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=14.0 * beat, offsetSec=16.0 * beat, dynamic="f"),
            NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=12.0 * beat, offsetSec=14.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=14.0 * beat, offsetSec=16.0 * beat, dynamic="f"),
        ],
    )

    xmlPath = writeMusicxmlScore(duetGraph, duet_preset, tmp_path / "duet4.musicxml", title="Part A Duet")
    wavPath = tmp_path / "duet4.wav"
    runMusescoreBatch([(xmlPath, wavPath)], musescorePath=musescore_bin)
    pcm, sr = decodeAudio(wavPath, sampleRate=44100, ffmpegPath=ffmpeg_bin)

    nodes1 = packGraphToBarFootprints(
        graph=duetGraph,
        preset=duet_preset,
        audio=pcm,
        sampleRate=sr,
        store=store,
        dynamicKey="mf",
        pieceId="duet_demo",
        styleLabel="classical",
    )
    nodes2 = packGraphToBarFootprints(
        graph=duetGraph,
        preset=duet_preset,
        audio=pcm,
        sampleRate=sr,
        store=store,
        dynamicKey="mf",
        pieceId="duet_demo",
        styleLabel="classical",
    )

    _require(len(nodes1) == 8, f"Expected 8 (bar, instrument) nodes (4 bars x 2 instruments), got {len(nodes1)}")
    for a, b in zip(nodes1, nodes2):
        _require(a.bitstringU64 == b.bitstringU64, "Non-deterministic bitstring_u64 across runs")
        _require(a.mortonU24 == b.mortonU24, "Non-deterministic morton_u24 across runs")
        _require(max(a.laplaceShard.magnitudes) > 0.5, f"Empty Laplace shard magnitude in bar {a.measureNumber} {a.instrumentId}")

    vlnNodes = [n for n in nodes1 if n.instrumentId == "violin"]
    celNodes = [n for n in nodes1 if n.instrumentId == "cello"]
    _require(len(vlnNodes) == 4 and len(celNodes) == 4, "Expected 4 violin and 4 cello nodes")

    meanVlnReg = float(np.mean([n.basis3.registerNorm for n in vlnNodes]))
    meanCelReg = float(np.mean([n.basis3.registerNorm for n in celNodes]))
    meanVlnCent = float(np.mean([n.basis3.spectralCentroidLogNorm for n in vlnNodes]))
    meanCelCent = float(np.mean([n.basis3.spectralCentroidLogNorm for n in celNodes]))

    print(
        f"\n[Part A Full Packer Live MS4+SQLite] packed={len(nodes1)} nodes | "
        f"Violin(reg={meanVlnReg:.3f}, centroid={meanVlnCent:.3f}) vs "
        f"Cello(reg={meanCelReg:.3f}, centroid={meanCelCent:.3f})"
    )

    _require(meanVlnReg > meanCelReg + 0.15, f"Violin register ({meanVlnReg}) must exceed Cello ({meanCelReg})")
    _require(
        meanVlnCent > meanCelCent + 0.08,
        f"Calibrated Violin centroid ({meanVlnCent}) must exceed Cello ({meanCelCent})",
    )
