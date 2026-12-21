from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engine.dna.BarPacker import packGraphToBarFootprints
    from engine.dna.BarPackerFeatures import (
        computeLogNoteDensity,
        computeOnsetClusterPolyphony,
        computeRelRegisterNorm,
    )
    from engine.dna.Benchmark import (
        Stage3ppBenchmarkReport,
        StyleBenchmarkRow,
        buildUnseenBenchmarkPieces,
        runStage3ppLiveBenchmark,
    )
    from engine.dna.BitstringCodec import (
        MASK_ALL,
        MASK_BASIS1,
        MASK_BASIS2,
        MASK_BASIS3,
        MASK_MELODY_ORNAMENT,
        computeInternalNorm,
        decodeMortonU24,
        encodeBitstringU64,
        encodeMortonU24,
        maskedHammingDistance,
    )
    from engine.dna.CorpusBuilder import (
        STYLE_CATALOG,
        compileDnaUniverse,
        compileScaledDnaUniverse,
        parseExternalMidiToGraph,
        parseExternalMusicxmlToGraph,
    )
    from engine.dna.CSRIndex import (
        CSRHotIndex,
        buildCsrIndex,
        viterbiStyleTrajectory,
    )
    from engine.dna.DNABridge import (
        adaptPriorToDna,
        applyDnaConductorReinforcement,
        buildDnaPromptContext,
        isProtectedNoteOvercorrection,
    )
    from engine.dna.DNASolver import (
        BarDNAResult,
        BarPairMatch,
        SongDNAProfile,
        StyleTransition,
        solveSongDna,
    )
    from engine.dna.ExternalFetcher import (
        BLIND_BENCHMARK_SPECS,
        DEFAULT_BLIND_BENCHMARK_DIR,
        DEFAULT_EXTERNAL_CORPUS_DIR,
        DEFAULT_SCALED_CORPUS_DIR,
        HOLD_OUT_PATTERNS,
        REAL_EXTERNAL_CORPUS_SPECS,
        alignLiveAudioToScoreBars,
        fetchBlindBenchmarkAssets,
        fetchRealExternalCorpus,
        fetchScaledExternalCorpus,
        isHeldOutPath,
    )
    from engine.dna.InstrumentTaxonomy import (
        CANONICAL_INSTRUMENTS,
        INSTRUMENT_BY_ID,
        INSTRUMENT_ID_BY_NAME,
        TOTAL_PROTOTYPE_BUDGET,
        UNPITCHED_RHYTHMIC_MASK_48,
        CanonicalInstrumentSpec,
        CompiledUniverseV2,
        ProvenanceRecord,
        applyInstrumentFeatureMask,
        auditCoverageFloor,
        compileUniverseV2,
        empiricalBayesAlpha,
        isTierAGlobalPd,
        resolveCanonicalInstrumentId,
        shrinkToFamilySimilarity,
    )
    from engine.dna.LaplaceShard import complexShardDistance, extractLaplaceShard
    from engine.dna.Schema import (
        BarFootprintNode,
        Basis1MelodicVector,
        Basis2OrnamentVector,
        Basis3SoundVector,
        LaplaceComplexShard,
    )
    from engine.dna.VEBUniverse import (
        BLACKBOX_SCHEMA_VERSION,
        DNAUniverseStore,
        UniverseManifest,
        UniverseQueryHit,
        packNodeBlob,
        unpackNodeBlob,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "packGraphToBarFootprints": ("engine.dna.BarPacker", "packGraphToBarFootprints"),
    "computeLogNoteDensity": ("engine.dna.BarPackerFeatures", "computeLogNoteDensity"),
    "computeOnsetClusterPolyphony": ("engine.dna.BarPackerFeatures", "computeOnsetClusterPolyphony"),
    "computeRelRegisterNorm": ("engine.dna.BarPackerFeatures", "computeRelRegisterNorm"),
    "CSRHotIndex": ("engine.dna.CSRIndex", "CSRHotIndex"),
    "buildCsrIndex": ("engine.dna.CSRIndex", "buildCsrIndex"),
    "viterbiStyleTrajectory": ("engine.dna.CSRIndex", "viterbiStyleTrajectory"),
    "Stage3ppBenchmarkReport": ("engine.dna.Benchmark", "Stage3ppBenchmarkReport"),
    "StyleBenchmarkRow": ("engine.dna.Benchmark", "StyleBenchmarkRow"),
    "buildUnseenBenchmarkPieces": ("engine.dna.Benchmark", "buildUnseenBenchmarkPieces"),
    "runStage3ppLiveBenchmark": ("engine.dna.Benchmark", "runStage3ppLiveBenchmark"),
    "MASK_ALL": ("engine.dna.BitstringCodec", "MASK_ALL"),
    "MASK_BASIS1": ("engine.dna.BitstringCodec", "MASK_BASIS1"),
    "MASK_BASIS2": ("engine.dna.BitstringCodec", "MASK_BASIS2"),
    "MASK_BASIS3": ("engine.dna.BitstringCodec", "MASK_BASIS3"),
    "MASK_MELODY_ORNAMENT": ("engine.dna.BitstringCodec", "MASK_MELODY_ORNAMENT"),
    "computeInternalNorm": ("engine.dna.BitstringCodec", "computeInternalNorm"),
    "decodeMortonU24": ("engine.dna.BitstringCodec", "decodeMortonU24"),
    "encodeBitstringU64": ("engine.dna.BitstringCodec", "encodeBitstringU64"),
    "encodeMortonU24": ("engine.dna.BitstringCodec", "encodeMortonU24"),
    "maskedHammingDistance": ("engine.dna.BitstringCodec", "maskedHammingDistance"),
    "STYLE_CATALOG": ("engine.dna.CorpusBuilder", "STYLE_CATALOG"),
    "compileDnaUniverse": ("engine.dna.CorpusBuilder", "compileDnaUniverse"),
    "compileScaledDnaUniverse": ("engine.dna.CorpusBuilder", "compileScaledDnaUniverse"),
    "parseExternalMidiToGraph": ("engine.dna.CorpusBuilder", "parseExternalMidiToGraph"),
    "parseExternalMusicxmlToGraph": ("engine.dna.CorpusBuilder", "parseExternalMusicxmlToGraph"),
    "adaptPriorToDna": ("engine.dna.DNABridge", "adaptPriorToDna"),
    "applyDnaConductorReinforcement": ("engine.dna.DNABridge", "applyDnaConductorReinforcement"),
    "buildDnaPromptContext": ("engine.dna.DNABridge", "buildDnaPromptContext"),
    "isProtectedNoteOvercorrection": ("engine.dna.DNABridge", "isProtectedNoteOvercorrection"),
    "BarDNAResult": ("engine.dna.DNASolver", "BarDNAResult"),
    "BarPairMatch": ("engine.dna.DNASolver", "BarPairMatch"),
    "SongDNAProfile": ("engine.dna.DNASolver", "SongDNAProfile"),
    "StyleTransition": ("engine.dna.DNASolver", "StyleTransition"),
    "solveSongDna": ("engine.dna.DNASolver", "solveSongDna"),
    "BLIND_BENCHMARK_SPECS": ("engine.dna.ExternalFetcher", "BLIND_BENCHMARK_SPECS"),
    "DEFAULT_BLIND_BENCHMARK_DIR": ("engine.dna.ExternalFetcher", "DEFAULT_BLIND_BENCHMARK_DIR"),
    "DEFAULT_EXTERNAL_CORPUS_DIR": ("engine.dna.ExternalFetcher", "DEFAULT_EXTERNAL_CORPUS_DIR"),
    "DEFAULT_SCALED_CORPUS_DIR": ("engine.dna.ExternalFetcher", "DEFAULT_SCALED_CORPUS_DIR"),
    "HOLD_OUT_PATTERNS": ("engine.dna.ExternalFetcher", "HOLD_OUT_PATTERNS"),
    "REAL_EXTERNAL_CORPUS_SPECS": ("engine.dna.ExternalFetcher", "REAL_EXTERNAL_CORPUS_SPECS"),
    "alignLiveAudioToScoreBars": ("engine.dna.ExternalFetcher", "alignLiveAudioToScoreBars"),
    "fetchBlindBenchmarkAssets": ("engine.dna.ExternalFetcher", "fetchBlindBenchmarkAssets"),
    "fetchRealExternalCorpus": ("engine.dna.ExternalFetcher", "fetchRealExternalCorpus"),
    "fetchScaledExternalCorpus": ("engine.dna.ExternalFetcher", "fetchScaledExternalCorpus"),
    "isHeldOutPath": ("engine.dna.ExternalFetcher", "isHeldOutPath"),
    "CANONICAL_INSTRUMENTS": ("engine.dna.InstrumentTaxonomy", "CANONICAL_INSTRUMENTS"),
    "INSTRUMENT_BY_ID": ("engine.dna.InstrumentTaxonomy", "INSTRUMENT_BY_ID"),
    "INSTRUMENT_ID_BY_NAME": ("engine.dna.InstrumentTaxonomy", "INSTRUMENT_ID_BY_NAME"),
    "TOTAL_PROTOTYPE_BUDGET": ("engine.dna.InstrumentTaxonomy", "TOTAL_PROTOTYPE_BUDGET"),
    "UNPITCHED_RHYTHMIC_MASK_48": ("engine.dna.InstrumentTaxonomy", "UNPITCHED_RHYTHMIC_MASK_48"),
    "CanonicalInstrumentSpec": ("engine.dna.InstrumentTaxonomy", "CanonicalInstrumentSpec"),
    "CompiledUniverseV2": ("engine.dna.InstrumentTaxonomy", "CompiledUniverseV2"),
    "ProvenanceRecord": ("engine.dna.InstrumentTaxonomy", "ProvenanceRecord"),
    "applyInstrumentFeatureMask": ("engine.dna.InstrumentTaxonomy", "applyInstrumentFeatureMask"),
    "auditCoverageFloor": ("engine.dna.InstrumentTaxonomy", "auditCoverageFloor"),
    "compileUniverseV2": ("engine.dna.InstrumentTaxonomy", "compileUniverseV2"),
    "empiricalBayesAlpha": ("engine.dna.InstrumentTaxonomy", "empiricalBayesAlpha"),
    "isTierAGlobalPd": ("engine.dna.InstrumentTaxonomy", "isTierAGlobalPd"),
    "resolveCanonicalInstrumentId": ("engine.dna.InstrumentTaxonomy", "resolveCanonicalInstrumentId"),
    "shrinkToFamilySimilarity": ("engine.dna.InstrumentTaxonomy", "shrinkToFamilySimilarity"),
    "complexShardDistance": ("engine.dna.LaplaceShard", "complexShardDistance"),
    "extractLaplaceShard": ("engine.dna.LaplaceShard", "extractLaplaceShard"),
    "BarFootprintNode": ("engine.dna.Schema", "BarFootprintNode"),
    "Basis1MelodicVector": ("engine.dna.Schema", "Basis1MelodicVector"),
    "Basis2OrnamentVector": ("engine.dna.Schema", "Basis2OrnamentVector"),
    "Basis3SoundVector": ("engine.dna.Schema", "Basis3SoundVector"),
    "LaplaceComplexShard": ("engine.dna.Schema", "LaplaceComplexShard"),
    "BLACKBOX_SCHEMA_VERSION": ("engine.dna.VEBUniverse", "BLACKBOX_SCHEMA_VERSION"),
    "DNAUniverseStore": ("engine.dna.VEBUniverse", "DNAUniverseStore"),
    "UniverseManifest": ("engine.dna.VEBUniverse", "UniverseManifest"),
    "UniverseQueryHit": ("engine.dna.VEBUniverse", "UniverseQueryHit"),
    "packNodeBlob": ("engine.dna.VEBUniverse", "packNodeBlob"),
    "unpackNodeBlob": ("engine.dna.VEBUniverse", "unpackNodeBlob"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    modName, attrName = target
    attr = getattr(import_module(modName), attrName)
    globals()[name] = attr
    return attr


def __dir__() -> list[str]:
    return sorted(__all__)
