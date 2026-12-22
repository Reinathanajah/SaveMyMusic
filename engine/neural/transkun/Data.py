import math
import copy
import numpy as np
from pathlib import Path
import os
import wave

import json
import pickle
import torch
import random
from collections import defaultdict
import csv


# a local definition of the midi note object
class Note:
    def __init__(self, start, end, pitch, velocity, hasOnset=True, hasOffset=True):
        self.start = start
        self.end = end
        self.pitch = pitch
        self.velocity = velocity
        self.hasOnset = hasOnset 
        self.hasOffset = hasOffset

    def __repr__(self):
        return str(self.__dict__)

def parseControlChangeSwitch(ccSeq, controlNumber, onThreshold = 64, endT = None):
    runningStatus = False
    seqEvent = []
    currentEvent = None
    currentStatus = False
    tCur = 0.0

    for c in sorted(ccSeq, key=lambda x: x.time):
        if c.number != controlNumber:
            continue
        tCur = c.time
        currentStatus = c.value >= onThreshold

        if runningStatus != currentStatus:
            if currentStatus:
                # Negative pitch encodes control change event
                currentEvent = Note(tCur, None, -controlNumber, 127)
            elif currentEvent is not None:
                currentEvent.end = tCur
                if currentEvent.end > currentEvent.start:
                    seqEvent.append(currentEvent)
                currentEvent = None

        runningStatus = currentStatus

    if runningStatus and endT is not None and currentEvent is not None:
        currentEvent.end = max(endT, tCur)
        if currentEvent.end > currentEvent.start:
            seqEvent.append(currentEvent)

    return seqEvent

def parseEventAll(notesList, ccList, supportedCC = (64, 66, 67), extendSustainPedal = False, pedal_ext_offset = 0.0):
    # CC 64: sustain, CC 66: sostenuto, CC 67: una corda
    notesList = [
        Note(
            n.start,
            n.end,
            n.pitch,
            n.velocity,
            getattr(n, "hasOnset", True),
            getattr(n, "hasOffset", True),
        )
        for n in notesList
    ]
    notesList.sort(key = lambda x: (x.start, x.end, x.pitch))

    for n in notesList:
        if not (n.start < n.end):
            raise ValueError(f"Invalid note with start >= end: {n}")

    lastT = max((n.end for n in notesList), default=0.0)

    sustainEvents = None
    if extendSustainPedal:
        sustainEvents = parseControlChangeSwitch(ccList, controlNumber = 64, endT = lastT)
        sustainEvents.sort(key = lambda x: (x.start, x.end, x.pitch))
        if pedal_ext_offset != 0.0:
            shifted = []
            for n in sustainEvents:
                sNew = max(0.0, n.start + pedal_ext_offset)
                eNew = n.end + pedal_ext_offset
                if eNew > sNew:
                    shifted.append(Note(sNew, eNew, n.pitch, n.velocity))
            sustainEvents = shifted
        notesList = extendPedal(notesList, sustainEvents)
    else:
        notesList = resolveOverlapping(notesList)
    validateNotes(notesList)

    eventSeqs = [notesList]
    for ccNum in supportedCC:
        if ccNum == 64 and sustainEvents is not None:
            ccSeq = [Note(p.start, p.end, p.pitch, p.velocity) for p in sustainEvents]
        else:
            ccSeq = parseControlChangeSwitch(ccList, controlNumber = ccNum, endT = lastT)
        eventSeqs.append(ccSeq)

    events = sum(eventSeqs, [])
    events.sort(key = lambda x: (x.start, x.end, x.pitch))
    return events

def extendPedal(note_events, pedal_events):
    cloned = [
        Note(
            n.start,
            n.end,
            n.pitch,
            n.velocity,
            getattr(n, "hasOnset", True),
            getattr(n, "hasOffset", True),
        )
        for n in note_events
    ]
    cloned.sort(key = lambda x: (x.start, x.end, x.pitch))
    peds = sorted(pedal_events, key = lambda x: (x.start, x.end, x.pitch))

    # Resolve same-pitch overlap before pedal extension
    bufferDict = {}
    for idx, noteEvent in enumerate(cloned):
        midiNote = noteEvent.pitch
        if midiNote in bufferDict:
            prevIdx = bufferDict[midiNote]
            if cloned[prevIdx].end > noteEvent.start:
                cloned[prevIdx].end = noteEvent.start
        bufferDict[midiNote] = idx

    # O((N + P) log(N + P)) two-pointer sweep without multi-pedal chain extension
    orderByEnd = sorted(range(len(cloned)), key = lambda i: cloned[i].end)
    pIdx = 0
    nPeds = len(peds)
    for i in orderByEnd:
        origEnd = cloned[i].end
        while pIdx < nPeds and peds[pIdx].end <= origEnd:
            pIdx += 1
        if pIdx < nPeds and peds[pIdx].start <= origEnd < peds[pIdx].end:
            cloned[i].end = peds[pIdx].end

    cloned.sort(key = lambda x: (x.start, x.end, x.pitch))
    if len(cloned) != len(note_events):
        raise ValueError("extendPedal changed note count unexpectedly")

    exNoteEvents = resolveOverlapping(cloned)
    validateNotes(exNoteEvents)
    return exNoteEvents

def resolveOverlapping(note_events):
    note_events.sort(key = lambda x: (x.start, x.end, x.pitch))

    ex_note_events = []
    buffer_dict = {}
    for idx, note_event in enumerate(note_events):
        midi_note = note_event.pitch
        if midi_note in buffer_dict:
            prevIdx = buffer_dict[midi_note]
            if ex_note_events[prevIdx].end > note_event.start:
                ex_note_events[prevIdx].end = note_event.start
        buffer_dict[midi_note] = idx
        ex_note_events.append(note_event)

    ex_note_events.sort(key = lambda x: (x.start, x.end, x.pitch))
    ex_note_events = [n for n in ex_note_events if n.start < n.end]
    validateNotes(ex_note_events)
    return ex_note_events


def validateNotes(notes):
    pitches = defaultdict(list)
    for n in notes:
        if len(pitches[n.pitch]) > 0:
            nPrev = pitches[n.pitch][-1]
            if n.start < nPrev.end:
                raise ValueError(f"Overlapping or unsorted notes for pitch {n.pitch}: {nPrev} followed by {n}")
        if not (n.start < n.end):
            raise ValueError(f"Non-positive duration note: {n}")
        pitches[n.pitch].append(n)



def createIndexEvents(eventList):
    from ncls import FNCLS
    # internally uses ncls package
    starts = np.array([_.start for _ in eventList])
    ends = np.array([_.end for _ in eventList])

    index = FNCLS(starts, ends, np.arange(len(eventList)))

    return index


def querySingleInterval(start, end, index):
    starts = np.array([start], dtype = np.double)
    ends = np.array([end], dtype = np.double)
    queryIds = np.array([0])
    r_id, r_loc = index.all_overlaps_both(starts, ends, queryIds)

    return r_loc


def _normalizePcmArray(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(arr.dtype, np.integer):
        scale = float(-np.iinfo(arr.dtype).min)
        return np.divide(arr, scale, dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def createDataset(datasetPath, extendPedal = True):
    import pretty_midi
    samplesAll = []
    for path in Path(datasetPath).rglob('*/*.midi'):
        midiFile = pretty_midi.PrettyMIDI(str(path))
        if len(midiFile.instruments) != 1:
            raise ValueError(f"Expected 1 MIDI instrument track in {path}, got {len(midiFile.instruments)}")

        inst = midiFile.instruments[0]
        events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendPedal)
        relPath = path.relative_to(datasetPath)
        wavPath = path.with_suffix(".wav")

        with wave.open(str(wavPath)) as f:
            fs = f.getframerate()
            nSamples = f.getnframes()
            nChannel = f.getnchannels()

        samplesAll.append({"relPath": relPath, "nSamples": nSamples, "fs": fs, "nChannel": nChannel, "notes": events})
    return samplesAll


def parseMIDIFile(midiPath, extendSustainPedal=False, pedal_ext_offset = 0.0):
    import pretty_midi
    origMaxTick = pretty_midi.pretty_midi.MAX_TICK
    try:
        pretty_midi.pretty_midi.MAX_TICK = 1e10
        midiFile = pretty_midi.PrettyMIDI(midiPath)
    finally:
        pretty_midi.pretty_midi.MAX_TICK = origMaxTick
    if len(midiFile.instruments) != 1:
        raise ValueError(f"Expected 1 MIDI instrument track in {midiPath}, got {len(midiFile.instruments)}")

    inst = midiFile.instruments[0]
    return parseEventAll(
        inst.notes,
        inst.control_changes,
        extendSustainPedal=extendSustainPedal,
        pedal_ext_offset=pedal_ext_offset,
    )


def _loadMaestroEntries(datasetPath, entries, extendSustainPedal):
    import pretty_midi
    samplesAll = []
    for raw in entries:
        e = dict(raw)
        midiPath = os.path.join(datasetPath, e["midi_filename"])
        audioPath = os.path.join(datasetPath, e["audio_filename"])
        midiFile = pretty_midi.PrettyMIDI(midiPath)
        if len(midiFile.instruments) != 1:
            raise ValueError(f"Expected 1 MIDI instrument track in {midiPath}, got {len(midiFile.instruments)}")
        inst = midiFile.instruments[0]
        events = parseEventAll(inst.notes, inst.control_changes, extendSustainPedal=extendSustainPedal)
        with wave.open(audioPath) as f:
            fs = f.getframerate()
            nSamples = f.getnframes()
            nChannel = f.getnchannels()
        e["notes"] = events
        e["fs"] = fs
        e["nSamples"] = nSamples
        e["nChannel"] = nChannel
        samplesAll.append(e)
    return samplesAll


def createDatasetMaestro(datasetPath, datasetMetaJsonPath, extendSustainPedal=False):
    datasetMetaJsonPath = Path(datasetMetaJsonPath)
    with datasetMetaJsonPath.open() as f:
        return _loadMaestroEntries(datasetPath, json.load(f), extendSustainPedal)


def createDatasetMaestroCSV(datasetPath, datasetMetaCSVPath, extendSustainPedal=False):
    datasetMetaCSVPath = Path(datasetMetaCSVPath)
    with datasetMetaCSVPath.open() as f:
        return _loadMaestroEntries(datasetPath, csv.DictReader(f), extendSustainPedal)


def readAudioSlice(audioPath, begin, end, normalize=True, targetFs=None):
    if begin > end:
        raise ValueError(f"readAudioSlice begin ({begin}) must be <= end ({end})")
    from scipy.io import wavfile
    fs, data = wavfile.read(audioPath, mmap = True)
    try:
        b = math.floor(begin * fs)
        e = math.floor(end * fs)
        dur = max(0, e - b)
        l = data.shape[0]
        nCh = 1 if data.ndim == 1 else data.shape[1]

        lo = max(0, min(b, l))
        hi = max(lo, min(e, l))
        sliced = data[lo:hi]
        if sliced.ndim == 1:
            sliced = sliced[:, np.newaxis]
        result = np.array(sliced, copy=True)
    finally:
        mm = getattr(data, "_mmap", None)
        if mm is not None:
            mm.close()

    if hi == lo:
        lPad, rPad = dur, 0
    else:
        lPad, rPad = max(0, -b), max(0, e - l)

    if normalize:
        result = _normalizePcmArray(result)

    if lPad > 0 or rPad > 0:
        result = np.pad(result, ((lPad, rPad), (0, 0)), 'constant')
    elif result.shape[0] == 0:
        result = result.reshape(0, nCh)

    if targetFs is not None and fs != int(targetFs):
        if result.shape[0] > 0:
            import soxr
            result = soxr.resample(np.asarray(result, dtype=np.float32), fs, int(targetFs)).astype(np.float32)
        fs = int(targetFs)

    return result, fs

# resolution can be as high as 32767, however it may not be supported by certain DAW
def writeMidi(notes, resolution = 960):
    import pretty_midi
    validateNotes(notes)
    outputMidi = pretty_midi.PrettyMIDI(resolution=resolution)
    piano_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
    piano = pretty_midi.Instrument(program = piano_program)

    for note in notes:
        vel = max(0, min(127, int(round(note.velocity))))
        if note.pitch >= 0:
            pVal = max(0, min(127, int(note.pitch)))
            piano.notes.append(pretty_midi.Note(start=note.start, end=note.end, pitch=pVal, velocity=vel))
        else:
            ccNum = max(0, min(127, int(-note.pitch)))
            piano.control_changes.append(pretty_midi.ControlChange(ccNum, vel, note.start))
            piano.control_changes.append(pretty_midi.ControlChange(ccNum, 0, note.end))

    outputMidi.instruments.append(piano)
    return outputMidi


class DatasetMaestro:
    def __init__(self, datasetPath, datasetAnnotationPicklePath):
        self.datasetPath = datasetPath
        self.datasetAnnotationPicklePath = datasetAnnotationPicklePath

        with open(datasetAnnotationPicklePath, "rb") as f:
            self.data = pickle.load(f)

        self.durations = [float(_["duration"]) for _ in self.data]
        for e in self.data:
            e["index"] = createIndexEvents(e["notes"])

    def __getstate__(self):
        return {"datasetPath": self.datasetPath, "datasetAnnotationPicklePath": self.datasetAnnotationPicklePath}

    def __setstate__(self, d):
        self.__init__(d["datasetPath"], d["datasetAnnotationPicklePath"])

    def getSample(self, idx, normalize=True):
        e = self.data[idx]
        notes = e["notes"]
        audioName = e["audio_filename"]
        audioPath = os.path.join(self.datasetPath, audioName)
        from scipy.io import wavfile
        fs, result = wavfile.read(audioPath, mmap = False)
        if normalize:
            result = _normalizePcmArray(result)
        return audioName, notes, result, fs

    def getPath(self, idx):
        e = self.data[idx]
        return os.path.join(self.datasetPath, e["audio_filename"])

    def fetchData(self, idx, begin, end, audioNormalize, notesStrictlyContained):
        e = self.data[idx]
        if end < 0 and begin < 0:
            noteIndices = []
        else:
            noteIndices = querySingleInterval(max(begin, 0.0), max(end, 0.0), e["index"])

        rawNotes = [e["notes"][int(_)] for _ in noteIndices]
        if notesStrictlyContained:
            notes = [
                Note(_.start - begin, _.end - begin, _.pitch, _.velocity)
                for _ in rawNotes
                if _.start >= begin and _.end < end and _.end > _.start
            ]
        else:
            notes = []
            for _ in rawNotes:
                s = max(_.start, begin) - begin
                tEnd = min(_.end, end) - begin
                if tEnd > s:
                    notes.append(Note(s, tEnd, _.pitch, _.velocity, _.start >= begin, _.end < end))

        # FNCLS does not guarantee chronological order; sort before downstream validateNotes/prepareIntervals
        notes.sort(key=lambda x: (x.start, x.end, x.pitch))

        audioPath = os.path.join(self.datasetPath, e["audio_filename"])
        audioSlice, fs = readAudioSlice(audioPath, begin, end, audioNormalize)
        return notes, audioSlice, fs

        
    def sampleSlice(self, durationInSecond, audioNormalize= True, notesStrictlyContained=True):
        # the last argument indicate whether or not to include notes that is not entirely inside the region


        # sample an entry  from the dataset 
        idx = random.choices(list(range(len(self.durations))), self.durations)[0]
        dur = self.durations[idx]

        # then sample a specific chunk inside that audio
        if dur<durationInSecond:
            begin = 0
            end = dur
        else:
            begin = random.random()*(dur-durationInSecond)
            end = begin + durationInSecond

        notes, audioSlice, fs = self.fetchData(idx, begin,end, audioNormalize, notesStrictlyContained)

        return notes, audioSlice, fs

def sampleFromRange(valRange, log=False, triangular = False):
    l, r = valRange

    sampler = random.uniform

    if triangular:
        sampler = random.triangular

    if not log:
        v = sampler(l,r)
    else:
        l = math.log(l)
        r = math.log(r)
        v = sampler(l,r)
        v = math.exp(v)

    return v


class AugmentatorPitchShiftOnly:
    def __init__(self, sampleRate,
            pitchShiftRange = (-0.30, 0.30),
            byPassProb = 0.1
            ):
        self.sampleRate = sampleRate
        self.pitchShiftRange = pitchShiftRange
        self.byPassProb = byPassProb
    
    

    def __call__(self, x):
        if random.random()<self.byPassProb:
            return x
        nSample = x.shape[0] 
        import sox
        tfm = sox.Transformer()
        
        pitchShift = sampleFromRange(self.pitchShiftRange)
        tfm.pitch(pitchShift)

        y_out = tfm.build_array(input_array=x, sample_rate_in=self.sampleRate)

        nSampleOut = y_out.shape[0]
        if nSampleOut != nSample:
            if nSampleOut > nSample:
                y_out = y_out[:nSample]
            else:
                padSpec = ((0, nSample - nSampleOut),) + ((0, 0),) * (y_out.ndim - 1)
                y_out = np.pad(y_out, padSpec, 'constant')
        return y_out

class Augmentator:
    def __init__(self, sampleRate,
            pitchShiftRange = (-0.3, 0.3),
            reverbRange = (0,70),
            reverbRoomScale = (0, 100),
            reverbPreDelay = (0, 100),
            freqRange1 = (32, 12000),
            width_q1 = (1,4),
            gain_db1 = (-10, 5),
            noiseGain = (0, 0.01),
            contrastRange = (0, 100),
            gainRange = (0.25,4),
            # gainRange = (1, 1),
            byPassProb = 0.1,
            ):
        self.sampleRate = sampleRate
        self.pitchShiftRange = pitchShiftRange
        self.reverbRange = reverbRange
        self.reverbRoomScale = reverbRoomScale
        self.reverbPreDelay = reverbPreDelay

        # eq
        self.eqFreqRange1 = freqRange1
        self.eqWidthRange1 = width_q1
        self.eqGainRange1 = gain_db1

        self.noiseGain = noiseGain
        self.gainRange = gainRange
        self.contrastRange = contrastRange
        self.byPassProb=byPassProb
    

    def __call__(self, x):
        if random.random()<self.byPassProb:
            return x
        nSample = x.shape[0] 
        import sox
        tfm = sox.Transformer()
        
        pitchShift = sampleFromRange(self.pitchShiftRange, triangular=True)
        tfm.pitch(pitchShift)


        reverbAmount = sampleFromRange(self.reverbRange)
        roomScale = sampleFromRange(self.reverbRoomScale)
        predelay = sampleFromRange(self.reverbPreDelay)
        if reverbAmount>0:
            if random.random()>self.byPassProb:
                # print("reverb")
                tfm.reverb(reverbAmount, room_scale = roomScale, pre_delay =predelay)


        for i in range(4):
            eq1Freq = sampleFromRange(self.eqFreqRange1, log=True)
            q1 = sampleFromRange(self.eqWidthRange1)
            gain1 = sampleFromRange(self.eqGainRange1)

            if random.random()>self.byPassProb:
                # print("eq")
                tfm.equalizer(eq1Freq, q1, gain1)

        if random.random()>self.byPassProb:
            # print("compression")
            tfm.contrast(sampleFromRange(self.contrastRange))

        y_out = tfm.build_array(input_array=x, sample_rate_in=self.sampleRate)

        noiseGain = sampleFromRange(self.noiseGain)
        gain = sampleFromRange(self.gainRange, log=True)

        if random.random()<self.byPassProb:
            # print("no noise")
            noiseGain = 0


        noise =  np.random.normal(0., 1., y_out.shape).astype(np.float32)

        y_out = y_out + noiseGain*noise
        y_out = y_out*gain

        if random.random()>self.byPassProb:
            y_out = np.clip(y_out, -1,1)

        nSampleOut = y_out.shape[0]
        if nSampleOut != nSample:
            if nSampleOut > nSample:
                y_out = y_out[:nSample]
            else:
                padSpec = ((0, nSample - nSampleOut),) + ((0, 0),) * (y_out.ndim - 1)
                y_out = np.pad(y_out, padSpec, 'constant')
        return y_out

class AugmentatorAudiomentations:
    def __init__(self,
                 sampleRate = 44100,
                 pitchShiftRange = (-0.2, 0.2),
                 eqDBRange =  (-3, 3),
                 snrRange = (3, 40),
                 convIRFolder = None,
                 noiseFolder = None,
                 ):
        from audiomentations import AddGaussianSNR, Compose, PitchShift, ApplyImpulseResponse, AddBackgroundNoise, SevenBandParametricEQ, PolarityInversion, Reverse

        transformList = [
                    PitchShift(*pitchShiftRange, p = 0.5),
                    SevenBandParametricEQ( *eqDBRange, p = 0.5)
                ]

        self.transform = Compose(transformList)
        
        
        if convIRFolder is not None:
            irPath = Path(convIRFolder)
            fileList = list(irPath.glob(os.path.join('**','*.wav')))
            self.reverb = ApplyImpulseResponse(fileList, p = 0.5, lru_cache_size = 2000, leave_length_unchanged = True) if fileList else None
        else:
            self.reverb = None

        transformNoiseList = []
        if noiseFolder is not None:
            noisePath = Path(noiseFolder)
            fileList = list(noisePath.glob(os.path.join('**','*.wav')))
            if fileList:
                noiseTrans = Compose([
                        PolarityInversion(),
                        Reverse(),
                        ])
                transformNoiseList.append(
                        AddBackgroundNoise(
                            fileList,
                            *snrRange,
                            p = 0.5,
                            lru_cache_size = 256,
                            noise_transform = noiseTrans))

        transformNoiseList.append(
            AddGaussianSNR(
                    min_snr_db = snrRange[0],
                    max_snr_db = snrRange[1],
                    p = 0.5)
            )

        self.transformNoise = Compose(transformNoiseList)
        self.sampleRate = sampleRate

    def __call__(self, x):
        was1D = (x.ndim == 1)
        x = np.array(x, copy=True)
        if x.ndim == 2:
            x = x.T
            nChannel = x.shape[0]
            # Non-negative convex downmix weights prevent stereo phase cancellation
            weight = np.random.rand(1, nChannel) + 1e-8
            weight = weight / np.sum(weight)
            x = np.matmul(weight, x).astype(np.float32).squeeze(0)
        else:
            x = x.astype(np.float32)

        x = self.transform(x, sample_rate = self.sampleRate)
        if self.reverb is not None:
            xReverb = self.reverb(x, sample_rate = self.sampleRate)
            alpha = random.random()
            x = alpha * x + (1 - alpha) * xReverb
        x = self.transformNoise(x, sample_rate = self.sampleRate)
        return x if was1D else x[:, None]


class DatasetMaestroIterator(torch.utils.data.Dataset):
    def __init__(self,
                 dataset,
                 hopSizeInSecond,
                 chunkSizeInSecond,
                 audioNormalize=True,
                 notesStrictlyContained=True,
                 ditheringFrames = True,
                 seed = 1234,
                 augmentator = None):
        super().__init__()
        self.dataset = dataset
        self.hopSizeInSecond = hopSizeInSecond
        self.chunkSizeInSecond = chunkSizeInSecond
        self.audioNormalize = audioNormalize
        self.notesStrictlyContained = notesStrictlyContained
        self.ditheringFrames = ditheringFrames
        self.augmentator = augmentator


        randGen = random.Random(seed)

        chunksAll = []
        for idx, e in enumerate(self.dataset.data):
            duration = float(e["duration"])
            chunkSizeInSecond = self.chunkSizeInSecond
            hopSizeInSecond = self.hopSizeInSecond

            # split the duration into equal size chunks
            # add 1 more for safe guarding the boundary
            nChunks = math.ceil((duration+chunkSizeInSecond)/self.hopSizeInSecond)

            hopPerChunk = math.ceil(chunkSizeInSecond/self.hopSizeInSecond)

            for j in range(-hopPerChunk, nChunks+hopPerChunk):
                if self.ditheringFrames:
                    shift = randGen.random()-0.5
                else:
                    shift = 0
                begin = (j+ shift)*hopSizeInSecond - chunkSizeInSecond/2
                # end = (j+ shift)*hopSizeInSecond + chunkSizeInSecond/2
                end = begin+chunkSizeInSecond

                # if duration-begin> hopSizeInSecond:

                # add empty frames
                if begin<duration and end > 0:
                    chunksAll.append((idx, begin, end))

   
        randGen.shuffle(chunksAll)
        self.chunksAll = chunksAll                   

    def __len__(self):
        return len(self.chunksAll)

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.__len__():
            raise IndexError(f"Index {idx} out of range [0, {self.__len__()})")

        idx, begin, end = self.chunksAll[idx]
        notes, audioSlice, fs = self.dataset.fetchData(idx,
                               begin,
                               end,
                               audioNormalize = self.audioNormalize,
                               notesStrictlyContained = self.notesStrictlyContained)
        if self.augmentator is not None:
            audioSlice = self.augmentator(audioSlice)

        return {"notes": notes, "audioSlice": audioSlice, "fs": fs, "begin": begin}

def collate_fn(batch):
    return batch

def collate_fn_batching(batch):
    if not batch:
        raise ValueError("collate_fn_batching received an empty batch")
    notesBatch = [sample["notes"] for sample in batch]
    audioSlices = [torch.from_numpy(sample["audioSlice"]) for sample in batch]

    nAudioSamplesMin = min(_.shape[0] for _ in audioSlices)
    nAudioSamplesMax = max(_.shape[0] for _ in audioSlices)
    if nAudioSamplesMax - nAudioSamplesMin >= 2:
        raise ValueError(f"Audio slice lengths differ by >= 2 samples: min={nAudioSamplesMin}, max={nAudioSamplesMax}")

    audioSlices = [_[:nAudioSamplesMin] for _ in audioSlices]
    audioSlices = torch.stack(audioSlices, dim = 0)
    return {"notes": notesBatch, "audioSlices": audioSlices}


def collate_fn_randmized_len(batch):
    batchNew = []
    r = random.random() * 0.5 + 0.5

    for sample in batch:
        sampleCopy = dict(sample)
        fs = sampleCopy["fs"]
        nSample = sampleCopy["audioSlice"].shape[0]
        cutLen = math.ceil(nSample * r)
        sampleCopy["audioSlice"] = sampleCopy["audioSlice"][:cutLen, :]
        T = cutLen / fs
        trimmed = []
        for n in sampleCopy["notes"]:
            if n.start < T:
                if n.end <= T:
                    trimmed.append(n)
                else:
                    trimmed.append(Note(n.start, T, n.pitch, n.velocity, n.hasOnset, False))
        sampleCopy["notes"] = trimmed
        batchNew.append(sampleCopy)

    return batchNew



def midiToKeyNumber(midiNumber):
    # piano has a midi number range of [21, 108]
    # this function maps the range to [0, 87]
    return midiNumber-21

def prepareIntervalsNoQuantize(notes, targetPitch):
    validateNotes(notes)
    tracks = defaultdict(list)
    for n in notes:
        tracks[n.pitch].append(n)

    intervals_all = []
    velocity_all = []
    endPointRefine_all = []

    for p in targetPitch:
        intervals = []
        endPointRefine = []
        velocity = []
        for n in tracks[p]:
            if n.start < 0 or n.end < 0:
                raise ValueError(f"Negative note timestamp in prepareIntervalsNoQuantize: {n}")
            intervals.append((n.start, n.end))
            endPointRefine.append((0, 0))
            velocity.append(n.velocity)
        intervals_all.append(intervals)
        endPointRefine_all.append(endPointRefine)
        velocity_all.append(velocity)

    return {"intervals": intervals_all, "endPointRefine": endPointRefine_all, "velocity": velocity_all}


def prepareIntervals(notes, hopSizeInSecond, targetPitch, maxFrameIdx=None):
    if hopSizeInSecond <= 0:
        raise ValueError(f"hopSizeInSecond must be > 0, got {hopSizeInSecond}")
    validateNotes(notes)

    tracks = defaultdict(list)
    for n in notes:
        tracks[n.pitch].append(n)

    intervals_all = []
    velocity_all = []
    endPointRefine_all = []
    endPointPresence_all = []

    for p in targetPitch:
        intervals = []
        endPointRefine = []
        endPointPresence = []
        velocity = []
        for n in tracks[p]:
            if n.start < 0 or n.end < 0:
                raise ValueError(f"Negative note timestamp in prepareIntervals: {n}")

            start_quantized = int(round(n.start / hopSizeInSecond))
            end_quantized = int(round(n.end / hopSizeInSecond))
            if maxFrameIdx is not None:
                maxIdx = int(maxFrameIdx)
                start_quantized = max(0, min(maxIdx, start_quantized))
                end_quantized = max(start_quantized, min(maxIdx, end_quantized))

            # Drop zero-duration quantized intervals (start == end) to prevent Semi-CRF degenerate spans
            if end_quantized <= start_quantized:
                continue

            # Clamp sub-frame refine residuals to [-0.5, 0.5] so ContinuousBernoulli targets stay in (0, 1)
            start_refine = max(-0.5, min(0.5, n.start / hopSizeInSecond - start_quantized))
            end_refine = max(-0.5, min(0.5, n.end / hopSizeInSecond - end_quantized))

            tmp = (start_quantized, end_quantized)
            tmpPresence = (n.hasOnset, n.hasOffset)

            if len(intervals) > 0 and start_quantized < intervals[-1][1]:
                newEnd = max(intervals[-1][1], end_quantized)
                intervals[-1] = (intervals[-1][0], newEnd)
                if newEnd == end_quantized:
                    endPointRefine[-1] = (endPointRefine[-1][0], end_refine)
                    endPointPresence[-1] = (endPointPresence[-1][0], n.hasOffset)
            else:
                intervals.append(tmp)
                endPointRefine.append((start_refine, end_refine))
                endPointPresence.append(tmpPresence)
                velocity.append(n.velocity)

        intervals_all.append(intervals)
        endPointRefine_all.append(endPointRefine)
        endPointPresence_all.append(endPointPresence)
        velocity_all.append(velocity)

    return {
        "intervals": intervals_all,
        "endPointRefine": endPointRefine_all,
        "endPointPresence": endPointPresence_all,
        "velocity": velocity_all,
    }

    
