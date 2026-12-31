# TOBEFIX.md — 15 Kekurangan Arsitektur Internal SaveMyMusic (Terkunci dari Audit Live `main @ 91aab07`)

> **Dasar Empiris**: Audit visual manual penuh terhadap **9 benchmark live `HEAD` post-purge (`1,246` unit)** pada [HASILTES_2026-12-31.md](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/HasilLive/HASILTES_2026-12-31.md) + inspeksi manual langsung kode aktif `main @ 91aab07` dan berkas MusicXML mentah (tanpa skrip analisis, tanpa skor angka terlarang, tanpa label prioritas, tanpa overengineering visioner).
> **Ringkasan Distribusi Live**: `85 COCOK (6,8%)` · `82 AMAN / PLAYABLE (6,6%)` · `82 TOLERANSI (6,6%)` · **`997 GAGAL (80,0%)`** (`durErr=0`, `unclosedSlurs=0`, `octaveShiftPlacementErrors=0`, `negativeOffsetPedals=9`, `dynamicWedgeOverlaps=92`).

---

## Ringkasan Data Live per Karya

| # | Karya Benchmark | Jalur Aktif | Unit GT -> REC | COCOK | AMAN / PLAYABLE | TOLERANSI | GAGAL | Cacat Struktural XML |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | Kissin — Chopin Op. 25/11 | `solo_piano` (`Transkun V2`) | 96 -> 92 bar | 5 | 6 | 7 | 78 | `negPed=1, wedgeOv=5` |
| 2 | Yuja — Cziffra Bumblebee | `solo_piano` (`Transkun V2`) | 147 -> 148 bar | 0 | 0 | 0 | 147 | `wedgeOv=20` |
| 3 | Volodos — Mozart Turkish March | `solo_piano` (`Transkun V2`) | 168 -> 171 bar | 0 | 27 | 9 | 132 | `wedgeOv=7` |
| 4 | Bach — WTC I BWV 866 (Full) | `solo_piano` (`Transkun V2`) | 48 -> 147 bar | 0 | 0 | 0 | 48 | `wedgeOv=1` |
| 5 | Debussy — Pour le Piano I (Full) | `solo_piano` (`Transkun V2`) | 162 -> 182 bar | 0 | 0 | 3 | 159 | `wedgeOv=14` |
| 6 | Beethoven — Moonlight 14-3 (Full) | `solo_piano` (`Transkun V2`) | 200 -> 207 bar | 72 | 49 | 41 | 38 | `wedgeOv=18` |
| 7 | Chopin — Ballade No. 1 (Full) | `solo_piano` (`Transkun V2`) | 264 -> 263 bar | 0 | 0 | 0 | 264 | `negPed=8, wedgeOv=22` |
| 8 | Kodály — Solo Cello Op. 8 Mvt. I | `solo_cello` (`YourMT3+`) | 31 -> 83 bar | 0 | 0 | 0 | 31 | `wedgeOv=5` |
| 9 | Strauss — *Don Juan* Bars 1–10 | `full_orchestra` (`YourMT3+`) | 130 sel (`10×13`) | 8 | 0 | 22 | 100 | `wedgeOv=1` |
| — | **TOTAL 9 BENCHMARK** | **9/9 FRESH `HEAD`** | **1,246 unit** | **85** | **82** | **82** | **997** | **`negPed=9, wedgeOv=92`** |

> **Catatan Audit XML Mentah Kodály**: Pembacaan langsung [KodalyOp8Mvt1Ms4Recovered.musicxml](file:///D:/SaveMyMusicScratch/live_9_post_purge/head_runs/08_Kodaly_Cello_Sonata_Op8/KodalyOp8Mvt1Ms4Recovered.musicxml) (M7–9, M16–17, M23–29) membuktikan bahwa engine hanya mencetak 1 `<dynamics>` per bar; tampilan `p p` / `mf mf` pada plate PNG adalah artefak margin potong *plate renderer*, bukan bug emisi XML. Cacat nyata yang terbukti pada XML mentah Kodály adalah akor fisik mustahil 6 nada serempak (`M9`), 8× serangan ulang 16-an berurutan pada nada tahanan (`M16`), inversi dinamika ke `pp`, `5` `dynamicWedgeOverlaps`, dan `E5` terjebak 6 garis bantu di atas kunci Bas.

---

## Daftar Terkunci 15 Kekurangan Arsitektur Internal

### A. Frontend Akustik & Penugasan Instrumen

#### `FIX-01` — Bottleneck Temporal `185,76 ms` Transkun V2 & Ketiadaan Sensitivitas Adaptif Lokal untuk Passage `ppp`
- **Bukti Data Live**: Yuja (`147/147 GAGAL`, 40–60% oktaf 213-BPM hilang + jitter onset), Debussy `GT B148–B154` (7 bar glissando `ppp` terhapus total menjadi bar diam), Beethoven `GT B187` (`p dim.` hilang), Volodos `B101` (grace `~14 ms` terhimpit).
- **Akar di Kode Aktif**:
  - [LayersTransformer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/neural/transkun/LayersTransformer.py#L341-L361): `Backbone.downConv` melakukan 3× stride-2 temporal (`8×` downsampling -> `185,76 ms` per token sebelum attention).
  - [NeuralPiano.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralPiano.py#L266-L270): `applySoftKneeQuietGain` diterapkan global satu trek, sehingga bagian `ppp` di dalam karya `fff` tetap jatuh di bawah ambang aktivasi Semi-CRF.
- **Kapabilitas yang Harus Ada**: Jalur resolusi temporal `< 185,76 ms` pada frontend piano (termasuk adapter terlatih `downConvSkip` + penyetelan layer atas) serta penguatan/sensitivitas onset adaptif berbasis jendela lokal untuk bagian lembut di tengah rentang dinamik ekstrem.

#### `FIX-02` — Kolaps Timbre Orkestra `YourMT3+` ke Grup Gesek & Tabrakan Kanal Decoding
- **Bukti Data Live**: *Don Juan* (`100/130 GAGAL`): `536/554` nada (`96,8%`) tersedot ke 4 staf gesek; 6 instrumen utama (`Flute, Oboe, Horn, Trombone, Tuba, Timpani`) kosong `0` nada sepanjang 10 bar tutti `ff`.
- **Akar di Kode Aktif**:
  - [NeuralOrchestra.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L129-L135), [L179-L206](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L179-L206), [L240-L265](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L240-L265): `_gmToTargetFamily` menjatuhkan program GM tidak cocok / `0..7` / `80..111` / String Ensemble `48–51` ke `fallbackFam = "strings"`, lalu `_registerStratifiedChoice` menyebarnya ke 4 staf gesek hanya lewat tessitura.
  - [YourMT3LogitController.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/coupled/YourMT3LogitController.py#L23-L25): `_ENSEMBLE_CHANNELS_BY_FAMILY` memetakan `"percussion": (5,)` pada kanal yang sama dengan `"strings": (5,)`.
  - [NeuralOrchestra.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L451): `if n.isDrum: continue` membuang seluruh token perkusi secara keras.
- **Kapabilitas yang Harus Ada**: Pemisahan dan pengenalan timbre per famili tanpa fallback default ke `strings`, pemisahan kanal/jalur perkusi bernada & tak bernada (termasuk timpani) tanpa pembuangan buta `isDrum`, serta pemetaan instrumen berbasis fitur akustik/peran spektral.

#### `FIX-03` — Pemotongan Nada Lintas Jendela `YourMT3+`, Absennya Sanitizer Gema Non-Piano, & `maxPolyphony` Fisik Tidak Ditegakkan
- **Bukti Data Live**: *Don Juan* (blok akor `6:4` mesin senapan pada nada tahanan gesek); Kodály (`M16` 8× serangan ulang 16-an pada nada tahanan busur `B4+G#2`, `M9` akor fisik mustahil **6 nada serempak** pada cello 4-senar).
- **Akar di Kode Aktif**:
  - [YourMT3CacheBridge.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/coupled/YourMT3CacheBridge.py#L204-L216): `hopFraction = 1.0` (tanpa overlap antar jendela 2 detik) untuk preset non-solo, memotong/memicu ulang nada tahanan lintas batas jendela.
  - [PipelineFrontend.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/PipelineFrontend.py#L263-L291) & [L316-L370](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/PipelineFrontend.py#L316-L370): `sanitizeAcousticBleedAndEchoes` hanya dipanggil di `_cleanPianoGraph`, tidak pernah pada jalur `YourMT3+` (`solo_cello`, `full_orchestra`).
  - [Schema.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/Schema.py#L194): `InstrumentSpec.maxPolyphony` ada di skema tetapi tidak diisi di preset dan tidak ditegakkan di `_assignFamilyClusterToSpecs` ([NeuralOrchestra.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L209-L237)).
- **Kapabilitas yang Harus Ada**: Stitching overlap lintas batas jendela untuk jalur ensemble `YourMT3+`, pembersih re-attack/echo untuk instrumen gesek & tiup bertahanan panjang, serta penegakan keras `maxPolyphony` fisik per instrumen (mis. maks 4 senar cello, 1–2 suara tiup).

#### `FIX-04` — Definisi Preset Instrumen Belum Akurat (Skordatura Terpotong, Transposisi Dinolkan, Cakupan Ansambel Kaku)
- **Bukti Data Live**: Kodály kehilangan 100% nada skordatura `B1` (`MIDI 35`) di seluruh 31 bar; *Don Juan* menulis `Clarinet in Bb`, `Horn in F`, dan `Trumpet in Bb` tanpa transposisi tertulis; 18 instrumen tambahan pada skor *Don Juan* tidak terwakili di preset 13-part.
- **Akar di Kode Aktif**:
  - [solo_cello.json](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/data/instrumentation_presets/solo_cello.json#L13-L14): `midi_min: 36` memotong `B1=35`, `midi_max: 76` memotong posisi ibu jari/harmonik tinggi di atas `E5`.
  - [full_orchestra.json](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/data/instrumentation_presets/full_orchestra.json#L34-L82): mengisi `"transpose_semitones": 0` pada seluruh instrumen transposisi padahal [ScoreXMLAssembler.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L372-L384) & [L424-L433](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L424-L433) sudah mendukung `<transpose>` dan `_writtenKeyFifths`.
- **Kapabilitas yang Harus Ada**: Rentang MIDI preset realistis (termasuk skordatura bawah & harmonik atas), nilai `transpose_semitones` standar pada instrumen transposisi, serta preset/pemetaan ansambel fleksibel termasuk perkusi tak bernada.

---

### B. Struktur Metrik, Tempo, Fermata, & Tanda Kunci

#### `FIX-05` — Sukat Global Tunggal Statis & Ketiadaan Perubahan Sukat Tengah Karya (`timeSigChanges`)
- **Bukti Data Live**: Chopin (`264/264 GAGAL`: `Largo 4/4 -> Moderato 6/4 -> Presto 2/2` terkunci `4/4`), Kissin (`2/2 -> 4/4`), *Don Juan* (`2/2 -> 4/4`), Bach (`3/4 -> 2/4`), Kodály (`3/4 -> 2/4`).
- **Akar di Kode Aktif**:
  - [Schema.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/Schema.py#L243-L263): `StructureMap` hanya menyimpan skalar `globalTimeSigNum/Den`, tanpa `timeSigChanges`.
  - [MeterTempoMap.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/MeterTempoMap.py#L223-L287): `_alignMeterAndDownbeats` memilih satu sukat global dan memetakan `bestM == 6` secara permanen ke `6/8` sehingga `6/4` dan `2/2` tidak pernah dapat dihasilkan.
  - [ScoreXMLAssembler.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L276-L277) & [L418-L420](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L418-L420): `measureDivs` tunggal konstan dan `<time>` hanya ditulis saat `mIdx == 0`.
- **Kapabilitas yang Harus Ada**: Representasi, deteksi, dan emisi sukat per-rezim/per-bar (`timeSigChanges`) yang mencakup `2/2`, `4/4`, `3/4`, `6/8`, `6/4`, `9/8`, `12/8`, beserta `measureDivs` dinamis di `BarGridSSOT`, `RhythmQuantizer`, dan `ScoreXMLAssembler`.

#### `FIX-06` — Asimetri Disambiguasi Oktaf Tempo (Terkunci *Double/Triple-Time*) & Prior Bas Khusus Piano
- **Bukti Data Live**: Bach meledak **3×** (`48 -> 147` bar, `quarter=241`), Kodály meledak **2,68×** (`31 -> 83` bar), Chopin `Largo` terbelah **2×** (`B01–B07 -> REC B001–B014`).
- **Akar di Kode Aktif**:
  - [TempogramViterbi.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/TempogramViterbi.py#L75-L109) & [L275-L285](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/TempogramViterbi.py#L275-L285): `_estimateBassPrior` memakai median IOI mentah `piano_lh` / `midiPitch <= 52` (mengunci figurasi cepat Bach dan seluruh cello Kodály dengan penalti berat `3.20 * d`).
  - [BeatTracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/BeatTracker.py#L204-L261): `disambiguateHalfTimeBeats` hanya mengoreksi *half-time -> normal*, tanpa kebalikannya untuk *double/triple-time -> normal*.
  - [OnsetEnvelopes.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/OnsetEnvelopes.py#L415-L420): `_computeDensityJumpScores` mewajibkan `hiRate >= 3.0` dan `ratio >= 3.0`, sehingga transisi lambat-ke-sedang (`Largo -> Moderato`) gagal terdeteksi.
- **Kapabilitas yang Harus Ada**: Disambiguasi oktaf tempo dua arah berbasis laju perubahan harmoni dan aksen metrik, prior tempo bebas asumsi `midiPitch <= 52 == ketukan perempat`, dan detektor batas rezim tempo yang peka pada rezim lambat-sedang.

#### `FIX-07` — Subdivisi Ketukan Virtual Buta pada Fermata, Akor Adagio Tahanan, & Jeda Cadenza
- **Bukti Data Live**: Beethoven `B165–B200` (`36/38 GAGAL` setelah 164 bar selaras sempurna: fermata `GT B164` menggeser `+1` bar, lalu `GT B188–B189` `adagio` mekar menjadi **9 bar whole-note berikat** `REC B188–B196`, menggeser coda `+7` bar); Debussy `B148–B155` mekar menjadi 16 bar kosong (`+20` bar).
- **Akar di Kode Aktif**:
  - [OnsetEnvelopes.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/OnsetEnvelopes.py#L510-L547): `_coalesceSparseBeatAnchors` memecah celah `1.65 * localRef <= dt <= 24.0 * localRef` menjadi hingga **24 ketukan virtual (= 6 bar penuh)** tanpa membedakan akor fermata tahanan vs tanda diam metrik.
  - [BeatTracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/BeatTracker.py#L365-L370): mengeksekusi jalur sparse tersebut langsung saat `rRate < 2.2`.
- **Kapabilitas yang Harus Ada**: Pembedaan antara akor fermata / tahanan rubato lokal (menghasilkan `<fermata>` + peregangan tempo lokal) vs istirahat metrik multi-bar sebelum membangkitkan ketukan virtual.

#### `FIX-08` — Penggabungan Ejaan Lokal dengan Tanda Kunci Cetak (`<key>`) & Pewarisan Kunci Lewat Bar Kosong
- **Bukti Data Live**: >200 unit rusak — Kissin (`43` bar terjebak `1#`), Chopin (`57` bar terjebak `4#` E mayor saat waltz Eb mayor), Beethoven (`15` bar `3#`), Debussy (`B162–B177` `0# -> 2# -> 3#` melintasi bar kosong), Kodály (`5#` pada pizzicato `Gb-Db-Bb`), *Don Juan* (`Bar 5–10` `4# -> 6#` mencemari 78 sel).
- **Akar di Kode Aktif**:
  - [KeyDetector.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/KeyDetector.py#L328-L375): satu urutan `barLocalKeys` sensitif kromatik (`stepScale = 1 - 0.35 * modProb`) dipakai sekaligus untuk ejaan enharmonik dan perubahan `<key>` cetak.
  - [EngravingLayoutPass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/EngravingLayoutPass.py#L57-L98): `computePrintedKeyChanges` mencetak `<key>` baru pada `_MIN_PERSISTENT_KEY_BARS = 8` bar dan meneruskan `curLocal` melintasi bar kosong ([L62-L67](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/EngravingLayoutPass.py#L62-L67)).
  - [ScoreXMLAssembler.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L998-L1023): `_emitEnsembleMeasureAttrs` mencetak `<key>` ke seluruh part termasuk Timpani.
- **Kapabilitas yang Harus Ada**: Pemisahan tegas antara tonalitas lokal (khusus ejaan aksidental) dan tanda kunci cetak struktural (konservatif, hanya pada batas seksi/kadensa, tidak menghitung bar kosong), serta pengecualian `<key>` untuk instrumen perkusi/timpani.

---

### C. Pembagian Tangan, Akor, Ornamen, & Kuantisasi Ritme

#### `FIX-09` — Pemisahan Tangan Tanpa Konteks Metrik & Penyatuan Akor Terbatas Jendela Fisik `46 ms`
- **Bukti Data Live**: Sisa akor pecah (*broken chords*) pada arpeggio/akor lebar Volodos, Kissin, Yuja, serta pemindahan tangan/kunci kurang sadar batas ketukan di pasase silang tangan.
- **Akar di Kode Aktif**:
  - [PipelineFrontend.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/PipelineFrontend.py#L316-L378): `transcribeSoloPianoNeural` (`PianoHandSplitter`) berjalan **sebelum** `_syncNeuralBeatsAndKeys`, sehingga pembagian RH/LH buta posisi ketukan dan garis bar.
  - [ChordClusterSSOT.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/ChordClusterSSOT.py#L156-L185): penyatuan akor fisik berhenti di `min(0.046, 0.16 * spb)`; hook `bh1Prob` selalu `None` pada live run karena belum ada produsen sinyal atomisitas akor terlatih.
- **Kapabilitas yang Harus Ada**: Konteks metrik/bar saat pembagian tangan (atau penyelarasan pasca-beat) serta sinyal atomisitas akor yang membedakan akor tersebar `> 46 ms` dari melodi/arpeggio cepat.

#### `FIX-10` — Promosi *Free Cadenza* Buta Stabilitas Metrik & Gerbang Kaku Arpeggio `nStages >= 3`
- **Bukti Data Live**: Kissin kehilangan 4 bar penuh (`96 -> 92`) karena `GT B67` dipromosikan menjadi cadenza 30-nada palsu di `REC B66` dan `B95` menelan `B96`; Chopin memicu cadenza palsu 33-nada di `REC B245`; arpeggio gulung 2-tahap lebar tangan kiri di Kissin (`B18, B22, B35, B40, B53–54, B81–82`) hilang.
- **Akar di Kode Aktif**:
  - [OrnamentPromoter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/OrnamentPromoter.py#L252-L348): `detectFreeCadenzaRuns` / `_altHandBarFlags` memicu cadenza hanya dari kepadatan klaster + hilangnya bas `<= 48` + rentang pitch tanpa mengecek apakah pulsa tempo ametris/rubato.
  - [OrnamentPromoter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/OrnamentPromoter.py#L793-L809): `_passesArpSpanShape` menolak keras `nStages < 3` tanpa memperhitungkan bentangan anatomis `> 12` semiton.
- **Kapabilitas yang Harus Ada**: Syarat bukti ametrik/rubato sebelum promosi *free cadenza* dan aturan arpeggio yang mengizinkan gulungan 2-tahap lebar (`> 12` semiton) secara anatomis.

#### `FIX-11` — Kebocoran Tuplet (`6:4` / `3:2`) di `GridViterbiDP` Akibat Outlier Onset & Buta Sukat/Instrumen
- **Bukti Data Live**: Banjir tuplet campuran di Yuja, puluhan bar `TOLERANSI` + kolaps `B84` di Beethoven, distorsi ketukan di Kissin (`B45–50, B61`), dan blok `6:4` pada gesek *Don Juan*.
- **Akar di Kode Aktif**:
  - [GridViterbiDP.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/GridViterbiDP.py#L345-L370): `_gateGridBasePenalty` menurunkan penalti `"1/24"` ke `0.004` saat `cnt >= 5` sambil menghukum `"1/16"` sebesar `0.35 + 0.08 * (cnt - 4)` secara identik di semua sukat dan famili instrumen, sehingga 1 chord-split atau re-trigger langsung membanting ketukan 4×16-an ke `6:4`.
- **Kapabilitas yang Harus Ada**: Pemilihan subdivisi sadar sukat (biner vs majemuk), sadar instrumen (gesek/tiup vs piano), dan tahan terhadap 1–2 serangan outlier.

#### `FIX-12` — Ornamen & Teknik Permainan Dideklarasikan di Schema/Export Tetapi Belum Punya Detektor Aktif
- **Bukti Data Live**: Beethoven (`B30, B32, B36` trill & `B59–B62` turn), Kodály (`B25–B26` `pizz.` & `B27` `arco`), *Don Juan* (`Bar 3–4, 7` roll timpani & `Bar 8` `pizz.`), Debussy (`B148–B154` glissando).
- **Akar di Kode Aktif**:
  - [Schema.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/Schema.py#L98-L102) & [ExportDirectionMaps.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ExportDirectionMaps.py#L18-L21) sudah mendefinisikan `trill`, `mordent`, `turn`, `tremolo_single`, `glissando`, `pizz.`, `arco`, `trem.`, tetapi belum ada detektor aktif yang memproduksinya di `engine/`.
- **Kapabilitas yang Harus Ada**: Detektor berbasis audio/onset untuk trill, turn/mordent, glissando, tremolo/roll, dan klasifikasi transien `pizz.` vs `arco`.

---

### D. Dinamika, Hairpin, Clef, & Emisi MusicXML

#### `FIX-13` — Plafon Absolut `-14 dBFS`, RMS Mono Gabungan untuk Orkestra, & Bentrokan Dinamika–Hairpin (`92` Kasus)
- **Bukti Data Live**: Inversi polaritas dinamika Kodály ke `pp` pada `f risoluto / sfz / ff`; total **`92` `dynamicWedgeOverlaps`** lintas 9 skor (Chopin `22`, Yuja `20`, Beethoven `18`, Debussy `14`, Volodos `7`, Kissin `5`, Kodály `5`, Bach `1`, *Don Juan* `1`).
- **Akar di Kode Aktif**:
  - [PhraseDynamics.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/synthesis/PhraseDynamics.py#L17) & [L168-L170](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/synthesis/PhraseDynamics.py#L168-L170): `_ABSOLUTE_REF_FLOOR_DB = -14.0` menekan rekaman/render ber-RMS rendah ke pita `pp/p`.
  - [NeuralOrchestra.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/NeuralOrchestra.py#L429-L437): seluruh 13 instrumen orkestra diberi velocity dari satu kurva RMS mono gabungan.
  - [ConductorPass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/ConductorPass.py#L173-L204) & [MeasureXMLEmitter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/MeasureXMLEmitter.py#L157-L189), [L250-L256](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/MeasureXMLEmitter.py#L250-L256): hairpin melintasi beberapa peringkat dinamika sementara emitter tetap mencetak `<dynamics>` perantara di dalam `<wedge>` terbuka.
- **Kapabilitas yang Harus Ada**: Referensi dinamika adaptif terhadap dynamic range/p95 aktual tanpa lantai `-14 dBFS`, estimasi dinamika per-part untuk ansambel, dan koordinasi eksklusif `<wedge>` vs `<dynamics>`.

#### `FIX-14` — Perencanaan Kunci Cello/Ansambel Terjebak Gerbang `minP` & Tanpa *Mid-Measure Clef* 3-Kunci
- **Bukti Data Live**: Kodály `REC B009–B021` menjebak melodi tinggi `B4–E5` pada 5–6 garis bantu di atas kunci Bas setiap kali bar juga berisi nada rendah.
- **Akar di Kode Aktif**:
  - [EngravingLayoutPass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/EngravingLayoutPass.py#L397-L421): `planCelloBarClefs` mewajibkan `minP >= 62` (Treble) / `minP >= 53` (Tenor), sehingga satu nada rendah mengunci seluruh bar di kunci Bas.
  - [ScoreXMLAssembler.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/ScoreXMLAssembler.py#L1030-L1110) tidak memanggil `planMidMeasureClefs` untuk ensemble, dan [EngravingLayoutPass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/EngravingLayoutPass.py#L228-L259) baru mendukung 2 kunci (`G2 <-> F4`), belum 3 kunci (`F4 <-> C4 <-> G2`).
- **Kapabilitas yang Harus Ada**: Perencanaan kunci 3-tingkat (`F4 <-> C4 <-> G2`) antar-bar dan *mid-measure* berbasis distribusi register lokal.

#### `FIX-15` — Emisi `<offset>` Negatif pada Arah Pedal
- **Bukti Data Live**: `negativeOffsetPedals = 9` (Chopin `8`, Kissin `1`).
- **Akar di Kode Aktif**:
  - [MeasureXMLEmitter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/MeasureXMLEmitter.py#L131-L143): `_emitOffsetDirections` menulis `offDiv = d - cursorDiv < 0` saat event pedal `d` jatuh di dalam durasi not panjang yang sudah memajukan `cursorDiv`.
- **Kapabilitas yang Harus Ada**: Emisi arah pedal kronologis non-negatif agar `<offset>` negatif tidak pernah tertulis ke MusicXML.
