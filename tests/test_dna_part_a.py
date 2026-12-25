from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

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
    encodeMortonU24,
    extractLaplaceShard,
    maskedHammingDistance,
    packGraphToBarFootprints,
)
from engine.export.MusicXMLWriter import writeMusicxmlScore
from engine.ingress.CodecProfile import applyForwardCodecFile
from engine.ingress.FFmpegLoader import decodeAudio
from engine.Schema import (
    CandidateNoteGraph,
    DeTailRecord,
    HairpinEvent,
    InstrumentationPreset,
    InstrumentSpec,
    NoteEvent,
    TempoCurveEvent,
)


def _synthTone(midiPitch: int, durSec: float, sr: int = 44100, amp: float = 0.25) -> np.ndarray:
    n = max(1, int(round(durSec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midiPitch - 69) / 12.0))
    sig = amp * (np.sin(2.0 * np.pi * f0 * t) + 0.45 * np.sin(2.0 * np.pi * 2.0 * f0 * t))
    return sig.astype(np.float32)


def test_part_a_3basis_locality_preserving_bitstrings_and_masks(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
) -> None:
    """
    Real verification of 3-Basis Planar Bar Footprint packing, 64-bit partitioned SimHash
    locality preservation, exact O(1) basis masking orthogonality, bijective 24-bit Morton
    round-trip, FX153 syncopation invariants, and DeTailStore Basis-3 grounding.
    """
    beat = 60.0 / 96.0  # 0.625 s per beat, 2.5 s per 4/4 bar

    # 1. Bach-like Baroque stepwise diatonic C-major straight-eighth counterpoint
    bachA = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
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

    # 1b. Straight 16th-note Bach bar (MUST stay non-syncopated < 0.15 after FX153!)
    bachStraight16th = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            NoteEvent(
                instrumentId="violin",
                midiPitch=60 + (k % 8),
                onsetSec=k * 0.25 * beat,
                offsetSec=(k + 0.9) * 0.25 * beat,
                dynamic="mf",
                articulation="none",
            )
            for k in range(16)
        ],
    )

    # 2. Close Baroque sibling (nearly identical contour & rhythm, 1 passing-note variation)
    bachB = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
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

    # 3. Identical melody as bachA, ONLY ornament/dynamics/hairpin/tempo changed
    bachAOrnamentFlipped = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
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

    # 4. Identical melody as bachA, ONLY instrument family switched (violin strings -> trumpet brass)
    crossFamPreset = InstrumentationPreset(
        name="violin_trumpet_probe",
        instruments=[
            duet_preset.byId("violin"),
            InstrumentSpec(
                id="trumpet",
                name="Trumpet",
                abbreviation="Tpt.",
                family="brass",
                musicxmlSound="brass.trumpet",
                midiProgram=57,
                midiMin=52,
                midiMax=82,
            ),
        ],
    )
    bachABrassFlipped = CandidateNoteGraph(
        presetName=crossFamPreset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[n.model_copy(update={"instrumentId": "trumpet"}) for n in bachA.notes],
    )

    # 5. Romantic Liszt/Chopin expressive chromatic ornamented bar
    romantic = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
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

    # 6. Modern extended-harmony / polychordal high-tension truly syncopated jazz/off-beat bar
    modern = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyMode="major",
        keyFifths=0,
        durationSec=4.0 * beat,
        notes=[
            # True off-beat syncopation crossing strong beats (0.5->1.5, 1.5->2.5, 2.5->3.5, 3.5->3.95)
            NoteEvent(instrumentId="cello", midiPitch=42, onsetSec=0.50 * beat, offsetSec=1.45 * beat, dynamic="ff", articulation="accent", voice=1),
            NoteEvent(instrumentId="cello", midiPitch=53, onsetSec=1.50 * beat, offsetSec=2.45 * beat, dynamic="ff", articulation="staccato", voice=1),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=2.50 * beat, offsetSec=3.45 * beat, dynamic="ff", articulation="staccato", voice=2),
            NoteEvent(instrumentId="cello", midiPitch=58, onsetSec=3.50 * beat, offsetSec=3.95 * beat, dynamic="ff", articulation="accent", voice=1),
            # Simultaneous upper harmonic cluster creating m2/tritone/M7 tensions
            NoteEvent(instrumentId="violin", midiPitch=60, onsetSec=0.0 * beat, offsetSec=2.0 * beat, dynamic="f"),
            NoteEvent(instrumentId="violin", midiPitch=61, onsetSec=2.0 * beat, offsetSec=4.0 * beat, dynamic="f"),
        ],
    )

    nBachAList = packGraphToBarFootprints(bachA, duet_preset, pieceId="bach_a", styleLabel="bach")
    nBach16List = packGraphToBarFootprints(bachStraight16th, duet_preset, pieceId="bach_16", styleLabel="bach")
    nBachBList = packGraphToBarFootprints(bachB, duet_preset, pieceId="bach_b", styleLabel="bach")
    nOrnList = packGraphToBarFootprints(bachAOrnamentFlipped, duet_preset, pieceId="bach_orn")
    nBrassList = packGraphToBarFootprints(bachABrassFlipped, crossFamPreset, pieceId="bach_brass")
    nRomList = packGraphToBarFootprints(romantic, duet_preset, pieceId="rom", styleLabel="liszt")
    nModList = packGraphToBarFootprints(modern, duet_preset, pieceId="mod", styleLabel="extended_modern")

    assert len(nBachAList) == 1 and len(nBach16List) == 1 and len(nBachBList) == 1
    assert len(nOrnList) == 1 and len(nBrassList) == 1 and len(nRomList) == 1
    assert {x.instrumentId for x in nModList} == {"cello", "violin"}

    nBachA, nBach16, nBachB = nBachAList[0], nBach16List[0], nBachBList[0]
    nOrn, nBrass, nRom = nOrnList[0], nBrassList[0], nRomList[0]
    nMod = next(x for x in nModList if x.instrumentId == "cello")

    # Verify 48D vector shape, finiteness, [0, 1] bounds, and bijective Morton round-trip
    for node in (nBachA, nBach16, nBachB, nOrn, nBrass, nRom, nMod):
        vec48 = node.planarVector48()
        assert vec48.shape == (48,)
        assert bool(np.all(np.isfinite(vec48)))
        assert bool(np.all((vec48 >= 0.0) & (vec48 <= 1.0)))
        assert 0 <= node.mortonU24 < (1 << 24)
        q1, q2, q3 = decodeMortonU24(node.mortonU24)
        assert encodeMortonU24(node.basis1, node.basis2, node.basis3) == node.mortonU24
        repacked = sum(
            (((q1 >> bit) & 1) << (3 * bit + 2))
            | (((q2 >> bit) & 1) << (3 * bit + 1))
            | (((q3 >> bit) & 1) << (3 * bit))
            for bit in range(8)
        )
        assert repacked == node.mortonU24, "decodeMortonU24 is not exact bit-interleaving inverse!"

    # Verify deterministic repeatability, identity d(x,x)==0, and symmetry d(a,b)==d(b,a)
    nBachARepeat = packGraphToBarFootprints(bachA, duet_preset, pieceId="bach_a", styleLabel="bach")[0]
    assert nBachA.bitstringU64 == nBachARepeat.bitstringU64
    assert nBachA.mortonU24 == nBachARepeat.mortonU24
    assert maskedHammingDistance(nBachA.bitstringU64, nBachA.bitstringU64, MASK_ALL) == 0.0
    assert computeInternalNorm(nBachA, nBachA, MASK_ALL) == 0.0
    assert maskedHammingDistance(nBachA.bitstringU64, nRom.bitstringU64, MASK_ALL) == maskedHammingDistance(nRom.bitstringU64, nBachA.bitstringU64, MASK_ALL)
    assert abs(computeInternalNorm(nBachA, nRom, MASK_ALL) - computeInternalNorm(nRom, nBachA, MASK_ALL)) < 1e-9

    # Boundary guards on maskedHammingDistance (FX152): mask <= 0 MUST raise ValueError
    with pytest.raises(ValueError):
        maskedHammingDistance(nBachA.bitstringU64, nBachB.bitstringU64, 0)
    with pytest.raises(ValueError):
        maskedHammingDistance(nBachA.bitstringU64, nBachB.bitstringU64, -1)

    # Verify locality preservation: Bach_A <-> Bach_B strictly closer than Bach_A <-> Romantic and Bach_A <-> Modern
    hAb = maskedHammingDistance(nBachA.bitstringU64, nBachB.bitstringU64, MASK_ALL)
    hArom = maskedHammingDistance(nBachA.bitstringU64, nRom.bitstringU64, MASK_ALL)
    hAmod = maskedHammingDistance(nBachA.bitstringU64, nMod.bitstringU64, MASK_ALL)
    dAb = computeInternalNorm(nBachA, nBachB, MASK_ALL)
    dArom = computeInternalNorm(nBachA, nRom, MASK_ALL)
    dAmod = computeInternalNorm(nBachA, nMod, MASK_ALL)

    assert hAb < hArom and hAb < hAmod
    assert dAb < dArom and dAb < dAmod

    # Exact O(1) basis mask orthogonality:
    # A) Ornament-only edit -> Basis 1 = 0.0, Basis 3 = 0.0, Basis 2 strongly flipped, and hOrnB12 asserted!
    hOrnB1 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS1)
    hOrnB2 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS2)
    hOrnB3 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_BASIS3)
    hOrnB12 = maskedHammingDistance(nBachA.bitstringU64, nOrn.bitstringU64, MASK_MELODY_ORNAMENT)
    assert hOrnB1 == 0.0
    assert hOrnB2 >= 0.25
    assert hOrnB3 == 0.0
    assert 0.0 < hOrnB12 < hOrnB2, f"Expected 0 < hOrnB12 ({hOrnB12}) < hOrnB2 ({hOrnB2})"

    # B) Instrument-family edit (violin -> trumpet, same notes) -> Basis 1 = 0.0, Basis 2 = 0.0, Basis 3 flipped!
    hInstB1 = maskedHammingDistance(nBachA.bitstringU64, nBrass.bitstringU64, MASK_BASIS1)
    hInstB2 = maskedHammingDistance(nBachA.bitstringU64, nBrass.bitstringU64, MASK_BASIS2)
    hInstB3 = maskedHammingDistance(nBachA.bitstringU64, nBrass.bitstringU64, MASK_BASIS3)
    assert hInstB1 == 0.0
    assert hInstB2 == 0.0
    assert hInstB3 >= 0.20, f"Instrument family edit did not strongly shift Basis 3: {hInstB3}"

    # FX153 syncopation invariants: straight 8th & 16th Bach < 0.15; truly syncopated off-beat bar > 0.45!
    assert nBachA.basis1.syncopationRatio < 0.15, f"Straight-8th Bach falsely syncopated: {nBachA.basis1.syncopationRatio}"
    assert nBach16.basis1.syncopationRatio < 0.15, f"Straight-16th Bach falsely syncopated: {nBach16.basis1.syncopationRatio}"
    assert nMod.basis1.syncopationRatio > 0.45, f"True off-beat syncopated bar too low: {nMod.basis1.syncopationRatio}"
    assert nMod.basis1.harmonicTension > nBachA.basis1.harmonicTension + 0.30

    # Unit proof that DeTailStore genuinely alters Basis 3 (not static fallback)
    store = DeTailStore(tmp_path / "basis3_probe.sqlite")
    nBins = CQTConfig().nBins
    vec = np.ones(nBins, dtype=np.float32)
    customHarm = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
    for p in {n.midiPitch for n in bachA.notes}:
        rec = DeTailRecord(
            instrumentId="violin",
            midiPitch=p,
            dynamic="mf",
            sampleRate=44100,
            nCqtBins=nBins,
            spectralCentroidHz=3800.0,
            attackRms=0.15,
            sustainRms=0.10,
            sustainCqtNorm=1.0,
            tailCqtNorm=0.5,
            tailDecaySec=1.8,
            harmonicRatios=customHarm,
        )
        store.upsertTemplate(duet_preset.name, rec, vec, vec)
    nWithStore = packGraphToBarFootprints(bachA, duet_preset, store=store, dynamicKey="mf", pieceId="with_store")[0]
    nWithoutStore = packGraphToBarFootprints(bachA, duet_preset, store=None, dynamicKey="mf", pieceId="no_store")[0]
    assert nWithStore.basis3.harmonicProfile8 != nWithoutStore.basis3.harmonicProfile8, "DeTailStore did not affect Basis 3 harmonicProfile8!"
    assert nWithStore.basis3.tailDecayNorm > nWithoutStore.basis3.tailDecayNorm + 0.20, "DeTailStore did not affect Basis 3 tailDecayNorm!"
    assert nWithStore.basis3.spectralCentroidLogNorm > nWithoutStore.basis3.spectralCentroidLogNorm + 0.10


def test_part_a_laplace_onset_sharpness_16_staccato_vs_soft_legato() -> None:
    """FX154/FX178.1 unit proof: 16 rapid sharp staccato attacks have strictly HIGHER onsetSharpness than soft legato."""
    sr = 44100
    beat = 0.5
    barDur = 4.0 * beat
    nBar = int(round(barDur * sr))
    cqtCfg = CQTConfig(sampleRate=sr)

    # 16 rapid sharp staccato attacks (each 40ms with crisp 2ms onset & steep decay)
    staccAudio = np.zeros(nBar, dtype=np.float32)
    staccNotes: list[NoteEvent] = []
    for k in range(16):
        on = k * 0.25 * beat
        dur = 0.045
        seg = _synthTone(69, dur, sr=sr, amp=0.30)
        env = np.exp(-np.linspace(0.0, 5.0, len(seg), dtype=np.float32))
        env[: min(64, len(env))] = np.linspace(0.0, 1.0, min(64, len(env)), dtype=np.float32)
        s0 = int(round(on * sr))
        s1 = min(nBar, s0 + len(seg))
        staccAudio[s0:s1] += (seg * env)[: s1 - s0]
        staccNotes.append(NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=on, offsetSec=on + dur, articulation="staccato"))

    # 1 soft legato sustained note (slow 250ms linear fade-in, sustained across bar)
    legAudio = _synthTone(69, barDur, sr=sr, amp=0.25)
    fadeN = int(0.25 * sr)
    legAudio[:fadeN] *= np.linspace(0.0, 1.0, fadeN, dtype=np.float32)
    legNotes = [NoteEvent(instrumentId="violin", midiPitch=69, onsetSec=0.0, offsetSec=barDur, articulation="legato")]

    shardStacc = extractLaplaceShard(staccAudio, sr, staccNotes, cqtCfg=cqtCfg)
    shardLeg = extractLaplaceShard(legAudio, sr, legNotes, cqtCfg=cqtCfg)

    assert shardStacc.onsetSharpness > shardLeg.onsetSharpness, (
        f"16-staccato onsetSharpness ({shardStacc.onsetSharpness}) must exceed soft legato ({shardLeg.onsetSharpness})!"
    )
    assert shardStacc.magnitudes[0] > 0.30 and shardLeg.magnitudes[0] > 0.30
    assert math.isfinite(shardStacc.meanDampingSigma) and math.isfinite(shardLeg.meanDampingSigma)


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
def test_part_a_live_musescore4_laplace_shard_and_opus_invariance(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL MuseScore 4 + FFmpeg YouTube Opus 128k Laplace Complex Shard test:
      - Renders crisp staccato Violin bar vs sustained legato Violin bar through real MuseScore4.exe.
      - Transcodes the legato WAV through real FFmpeg `youtube_opus128` lossy channel.
    """
    beat = 60.0 / 90.0  # 0.6667 s per beat, 2.6667 s per bar

    staccatoGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=90.0,
        timeSigNum=4,
        timeSigDen=4,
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

    assert shardStacc.meanDampingSigma < shardLeg.meanDampingSigma - 1.5
    assert shardStacc.onsetSharpness > shardLeg.onsetSharpness
    assert shardStacc.magnitudes[0] > 0.30 and shardLeg.magnitudes[0] > 0.30
    assert dLegOpus < 0.20
    assert dLegOpus < dLegStacc


@pytest.mark.live_ms4
@pytest.mark.live_ffmpeg
def test_part_a_full_bar_packer_with_live_musescore4_and_sqlite_store(
    tmp_path: Path,
    duet_preset: InstrumentationPreset,
    calibrated_duet_store: tuple[DeTailStore, Path],
    musescore_bin: Path,
    ffmpeg_bin: Path,
) -> None:
    """
    100% REAL integration of `packGraphToBarFootprints` with:
      - 4-bar Violin + Cello chamber duet rendered by real MuseScore 4
      - Real calibrated SQLite DeTailStore verified against `store=None` baseline.
    """
    store, _ = calibrated_duet_store
    beat = 60.0 / 96.0
    duetGraph = CandidateNoteGraph(
        presetName=duet_preset.name,
        tempoBpm=96.0,
        timeSigNum=4,
        timeSigDen=4,
        keyMode="major",
        keyFifths=1,
        durationSec=16.0 * beat,
        notes=[
            NoteEvent(instrumentId="violin", midiPitch=74, onsetSec=0.0 * beat, offsetSec=2.0 * beat, dynamic="mp", articulation="legato"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=2.0 * beat, offsetSec=4.0 * beat, dynamic="mp", articulation="legato"),
            NoteEvent(instrumentId="cello", midiPitch=43, onsetSec=0.0 * beat, offsetSec=4.0 * beat, dynamic="mp", articulation="tenuto"),
            NoteEvent(instrumentId="violin", midiPitch=78, onsetSec=4.0 * beat, offsetSec=6.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=6.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="cello", midiPitch=50, onsetSec=4.0 * beat, offsetSec=8.0 * beat, dynamic="mf"),
            NoteEvent(instrumentId="violin", midiPitch=81, onsetSec=8.0 * beat, offsetSec=8.35 * beat, dynamic="f", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=83, onsetSec=9.0 * beat, offsetSec=9.35 * beat, dynamic="f", articulation="staccato"),
            NoteEvent(instrumentId="violin", midiPitch=79, onsetSec=10.0 * beat, offsetSec=11.9 * beat, dynamic="f"),
            NoteEvent(instrumentId="cello", midiPitch=48, onsetSec=8.0 * beat, offsetSec=12.0 * beat, dynamic="f"),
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
        graph=duetGraph, preset=duet_preset, audio=pcm, sampleRate=sr,
        store=store, dynamicKey="mf", pieceId="duet_demo", styleLabel="mozart",
    )
    nodes2 = packGraphToBarFootprints(
        graph=duetGraph, preset=duet_preset, audio=pcm, sampleRate=sr,
        store=store, dynamicKey="mf", pieceId="duet_demo", styleLabel="mozart",
    )
    nodesNoStore = packGraphToBarFootprints(
        graph=duetGraph, preset=duet_preset, audio=pcm, sampleRate=sr,
        store=None, dynamicKey="mf", pieceId="duet_demo", styleLabel="mozart",
    )

    assert len(nodes1) == 8 and len(nodesNoStore) == 8
    for a, b in zip(nodes1, nodes2):
        assert a.bitstringU64 == b.bitstringU64
        assert a.mortonU24 == b.mortonU24
        assert a.laplaceShard.magnitudes[0] > 0.30, f"Fundamental H1 collapsed in bar {a.measureNumber} {a.instrumentId}"
        assert math.isfinite(a.laplaceShard.meanDampingSigma)

    # Prove DeTailStore actually altered Basis 3 compared to store=None fallback
    assert any(
        (a.basis3.harmonicProfile8 != b.basis3.harmonicProfile8) or (abs(a.basis3.tailDecayNorm - b.basis3.tailDecayNorm) > 1e-4)
        for a, b in zip(nodes1, nodesNoStore)
    ), "DeTailStore had zero effect on Basis 3 vs store=None!"

    vlnNodes = [n for n in nodes1 if n.instrumentId == "violin"]
    celNodes = [n for n in nodes1 if n.instrumentId == "cello"]
    assert len(vlnNodes) == 4 and len(celNodes) == 4
    meanVlnReg = float(np.mean([n.basis3.registerNorm for n in vlnNodes]))
    meanCelReg = float(np.mean([n.basis3.registerNorm for n in celNodes]))
    meanVlnCent = float(np.mean([n.basis3.spectralCentroidLogNorm for n in vlnNodes]))
    meanCelCent = float(np.mean([n.basis3.spectralCentroidLogNorm for n in celNodes]))
    assert meanVlnReg > meanCelReg + 0.15
    assert meanVlnCent > meanCelCent + 0.08
