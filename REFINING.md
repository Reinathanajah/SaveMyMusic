# SaveMyMusic: Master Internal Architecture Audit & Hybrid Refining Blueprint (`REFINING.md`)

Dokumen ini menyatukan secara utuh tanpa dipangkas:
1. **Seluruh inventaris fitur arsitektur internal SaveMyMusic** (Bagian A aktif, Bagian B ter-bypass, Bagian C wajib dibangun).
2. **Seluruh 6 mesin optimasi Viterbi / DP / Beam / Dijkstra internal**.
3. **Seluruh 4 Jembatan Stage 3++ & Circle ("Jembatan Kemarin Tengah Malam")**.
4. **Hasil telaah residu mendalam dari sejarah desain dua hari terakhir**: blueprint asli commit `775784a` ([README.md](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/README.md) Layer Pre-1 sampai Layer 6), 9 diagram publikasi di `assets/diagrams/fig_*.png`, isi aktual `data/calibration.sqlite`, seluruh modul `.py` di `engine/`, serta audit visual *Winter Wind* Halaman 1, 7, dan 13 di MuseScore 4.7.8.

Prinsip tegas: **Kalau mesin ini cuma jadi wrapper 90% stack eksternal (`Transkun/YourMT3 -> LLM -> MusicXML`), itu tidak ada bedanya dengan `n8n + Fable 5.2`.** Frontend neural pretrained hanya bertindak sebagai proposal awal ber-recall tinggi, sementara **seluruh 34+ fitur internal, 6 Viterbi/DP/Beam/Dijkstra, 4 Jembatan vEB/Laplace/Circle, kalibrasi MuseSounds Core multi-dinamika, Hall Reverb RT60, dan `deepseek-reasoner`** harus menyatu penuh dalam arsitektur hibrida tertutup (*closed-loop hybrid architecture*).

---

## 1. Inventaris Lengkap Fitur Internal (Basis Kode Nyata `engine/`)

### A. Fitur Internal yang SUDAH Dibangun & Aktif di Pipeline

1. **FFmpeg Multi-Format Ingress & Probe** ([ffmpeg_loader.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ingress/ffmpeg_loader.py))
   - Decode `.mp4/.ogg/.flac/.wav` ke 44,1 kHz mono PCM + metadata probing + time-slicing presisi.
2. **Dynamic Beat, Downbeat & Multi-Tempo Tracker** ([beat_tracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/beat_tracker.py))
   - Hybrid 100 Hz acoustic + symbolic onset envelope, macro-regime cliff detector (*Lento -> Allegro*), 4/4-hierarchy Viterbi tempogram, 50 Hz Ellis DP beat tracker, sparse-intro backfill.
   - *Catatan cacat tersisa di Winter Wind:* masih lepas naik ke sub-beat `168-187 BPM` di tengah lagu sehingga menghasilkan **112 bar vs 96 bar asli**.
3. **Symbolic + Overtone-Debiased Key Detector** ([key_detector.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/key_detector.py))
   - Deteksi kunci dari simbolik (kebal overtone harmonik ke-3) dengan pembobotan durasi, bass, dan kadens final (*Winter Wind* = `A minor`, *Mountain King* = `B minor`).
4. **Ergonomic Beam-Viterbi Piano Hand Splitter** ([neural_piano.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/neural_piano.py))
   - Memisahkan 88-key menjadi RH/LH berdasarkan span fisik 10th tangan manusia, kontinuitas voice leading, dan pembagian akor (akurasi `96,58%`).
5. **Beat-Relative Per-Staff Viterbi DP Quantizer** ([rhythm_quantizer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/rhythm_quantizer.py))
   - Kuantisasi relatif terhadap beat dinamis dengan pilihan grid `1/16`, `1/12`, `1/24` (sextuplet), `1/32` (density-gated), chord snapping, barline tie splitting, dan `0` duration error.
   - *Catatan cacat tersisa:* sextuplet `1/24` masih ditulis sebagai pasangan bracket `3` `3` alih-alih grup `6` beamed yang rapi.
6. **Meter Beaming Rules Engine** ([beaming_rules.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/beaming_rules.py))
   - Aturan grouping beam sesuai birama (invisible barline ketukan ke-3 di 4/4, compound meter 6/8, 9/8, 12/8).
7. **Look-Ahead Articulation FSM & Chord-Preserving Voice Splitter** ([articulation_fsm.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/synthesis/articulation_fsm.py), [detail_store.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/calibration/detail_store.py))
   - Klasifikasi `staccato`, `legato` slur, `tenuto`, `accent`, `appoggiatura` via rasio `D_i / IOI` + fast-run guard + Voice 1/2 untuk pedal/counterpoint tanpa memecah akor simultan.
8. **Global Phrase-Level Dynamics + Spectral Centroid + SciPy LSQ Mixer** ([dynamic_mixer_solver.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/synthesis/dynamic_mixer_solver.py))
   - Estimasi dinamika frasa (`pp..ff`) berbasis RMS global 72% + velocity 28% + hysteresis 2-3 bar + subito guard + solver gain mixer terregularisasi dengan smart bypass.
9. **2D R-Tree Spatial Conductor** ([rtree_2d.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/rtree_2d.py), [conductor_pass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/conductor_pass.py))
   - Indeks spasial 2D `(waktu, instrumen)` untuk konsolidasi hairpin (`crescendo`/`diminuendo`), kurva `rit.`/`accel.`, dan promosi dinamika antar-famili.
10. **Stage 3++ Van Emde Boas Dynamic Music DNA Blackbox (Full 7-Modul Stack)**
    - 3-Basis Planar Tree 48D ([schema.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/schema.py), [bar_packer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/bar_packer.py))
    - Phase-Invariant 3D Laplace Complex Shard `s = sigma + j*domega` 8-harmonik ([laplace_shard.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/laplace_shard.py))
    - 64-bit Partitioned SimHash + 24-bit Morton Z-Order + Internal Norm Bridge ([bitstring_codec.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/bitstring_codec.py))
    - Sparse Van Emde Boas Tree `U = 2^24` + SHA-256 Binary Blackbox `100.508` node dari 399 partitur + 19 konser live ([veb_universe.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/veb_universe.py), [corpus_builder.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/corpus_builder.py), [external_fetcher.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/external_fetcher.py))
    - Bidirectional Dijkstra Recursive Confidence Trajectory Solver + inverse-frequency balancing ([dna_solver.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/dna_solver.py))
    - DNA Bridge untuk prior harmoni, guardrail anti-over-correction, dan konteks simbolik BYOK ([dna_bridge.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/dna_bridge.py))
11. **Zero-Audio-Egress BYOK Symbolic Refiner + Monotonic Rollback Guard** ([prompts.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/refiner/prompts.py), [llm_client.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/refiner/llm_client.py))
    - Validasi Pydantic ketat, JSON repair & retry, proteksi bar kromatik DNA, rollback otomatis jika norma DNA atau jumlah not regresi.
12. **MusicXML 4.0 Writer & Native MuseScore 4 `.mscz` Exporter** ([musicxml_writer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/musicxml_writer.py))
    - Braced Piano Grand Staff, key-aware enharmonic spelling, tuplet containment, separate slur numbering, multi-tempo `<metronome>` + `<sound tempo/>`.

---

### B. Fitur Internal BERHARGA yang SUDAH ADA tapi TER-BYPASS di Mode Neural (Wajib Di-Hybridize!)

Inilah dosa utama di [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L289-L349) yang membuat mode Piano & Orkestra sempat terasa seperti stack eksternal semata:

1. **Sustain Pedal & Una Corda (`PedalSpan` CC64 / CC67)** ([neural_piano.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/neural_piano.py#L24-L110))
   - Sudah diekstrak oleh Transkun 2.0, tapi langsung dibuang (`graph, _ = transcribe_solo_piano_neural(...)`) dan belum masuk ke `CandidateNoteGraph` maupun `<pedal>` di `musicxml_writer.py`.
2. **Closed-Loop MuseScore 4 / MuseSounds Core Dirty-Slice Audio Oracle** ([residual_evaluator.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/synthesis/residual_evaluator.py))
   - Di-bypass total. Padahal sekarang **MuseSounds Core sudah terpasang** di MuseScore 4.7.8. Setiap slice 2-4 bar yang residual CQT-nya tinggi terhadap rekaman live seharusnya dirender ulang lewat MuseSounds Core untuk mendeteksi persis bar mana yang meleset (not hilang, ghost note, pedal salah, atau timing drift).
3. **Adaptive Rope-Tree (`O(log N)` Breadth x Family Depth)** ([rope_tree.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ropetree/rope_tree.py), [rope_coordinator.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ropetree/rope_coordinator.py))
   - Di-bypass total. Seharusnya menjadi **mesin iterasi dirty-slice** untuk mode hybrid: bar yang sudah bersih (`residual < tau`) langsung di-freeze, hanya bar kotor yang diekspansi kedalaman analisisnya dan diiterasi ulang sampai konvergen.
4. **Catch-and-Grab Iterative Residual Peeling (`alpha_dry + beta_tail`)** ([catch_and_grab.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/catch_and_grab.py))
   - Di-bypass total. Dalam mode hybrid, setelah neural AMT memberi proposal awal dan MuseSounds Core merender balik, **sisa energi residual CQT** (`V_live - alpha*V_render - beta*V_reverb_tail`) dipakai untuk **menangkap not pelan yang terlewat neural AMT** (inner voices, bass sustain, woodwind/English horn tersembunyi) sekaligus **memangkas ghost note neural yang tidak punya dukungan energi CQT di audio asli**.
5. **Phase-Invariant CQT + Tuning Deviation Estimator (`estimate_audio_tuning_bins`)** ([cqt_nmf.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/cqt_nmf.py))
   - Di-bypass total. Rekaman konser live sering disetel `A=442 Hz` atau `443 Hz` (orkestra Eropa seperti Czech Symphony / Vienna / Berlin) atau piano tua `438 Hz`. Tanpa kompensasi tuning internal ini, CQT & NMF meleset seperempat nada.
6. **MuseSounds Core De-Tail Timbre & Harmonic Ratio Calibration (`H1..H10`)** ([musescore_oracle.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/calibration/musescore_oracle.py), [detail_store.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/calibration/detail_store.py))
   - Di-bypass di Piano & Orchestra. Padahal untuk membedakan **Oboe vs English Horn vs Clarinet vs Horn in F** (yang semua tercampur di kelas `Reed`/`Brass` kasar milik YourMT3+ `mc13`), sidik jari harmonik `H1..H10` + spectral centroid + tail decay dari **MuseSounds Core lokal** adalah senjata pembeda utama kita.
7. **Social/YouTube Lossy Multi-Platform Convolution Profile** ([codec_profile.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ingress/codec_profile.py))
   - `apply_social_lossy_ensemble_file` dan `compute_empirical_codec_weights` (pembobotan frekuensi terdistorsi kompresi Opus/AAC) ter-bypass di cabang neural padahal sangat penting agar residual evaluator tidak terkecoh oleh rolloff frekuensi tinggi YouTube/MP4.
8. **Empirical Bayesian Orchestration Prior (Co-occurrence + Voice-Leading)** ([orchestration_prior.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ropetree/orchestration_prior.py))
   - Sudah di-adaptasikan oleh `adapt_prior_to_dna`, tapi **tidak pernah dipakai untuk memilih instrumen/suara** pada cabang neural karena Rope-Tree di-bypass.
9. **Silence Movement Segmenter** ([silence_segmenter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/silence_segmenter.py))
   - Di-bypass di cabang neural; penting untuk memisahkan movement panjang (misal Concerto 3 movement atau jeda dramatis).
10. **Per-Bar Residual Heatmap HTML/JSON Diagnostics** ([residual_heatmap.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/residual_heatmap.py))
    - Di cabang neural `residual_bars = []`, sehingga heatmap diagnostik per-bar tidak ter-generate sama sekali, dan BYOK refiner kehilangan peta bar mana yang benar-benar bermasalah.

---

### C. Fitur Internal Kritis yang BELUM ADA (Wajib Dibangun untuk Rekonstruksi Konser Penuh)

1. **Concert Hall Acoustics / Reverb RT60 & Room-Impulse Estimator** *(modul baru `engine/ingress/hall_reverb.py`)*
   - Mengukur waktu dengung ruangan (`RT60`, pre-delay, wet/dry ratio, EQ decay per band) dari rekaman konser live (e.g. hall simfoni *Don Juan* / *Rachmaninoff PC2* / recital *Winter Wind*).
   - Fungsi ganda: (a) **diterapkan ke render MuseSounds Core** saat menghitung residual CQT (agar residual tidak terpolusi oleh gema hall yang menyebabkan `Live_CQT_Residual` artifisial `0.95`), dan (b) menulis profil hall/reverb & keseimbangan mixer orkestra yang realistis.
2. **Unified Hybrid Neural + Acoustic Verification & Iterative Self-Correction Loop** *(revamp `engine/ropetree/hybrid_refiner.py`)*
   - Menggabungkan semua fitur di Bagian B dengan neural frontend:
     - Proposal neural (Transkun / YourMT3+) -> **De-Tail Spectral Support Audit** (pangkas ghost note tanpa energi CQT, tambah missed note dari residual CQT Catch-and-Grab) -> **MuseSounds Core + Hall-Matched Dirty-Slice Render** -> **Rope-Tree Dirty-Slice Loop** (iterasi berulang sampai `bar_residual`, `bar_count`, dan `onset/frame fidelity` konvergen, bukan sekali jalan langsung pasrah).
3. **Full Piano & Orchestral Notation Completeness di Schema + MusicXML Writer** ([schema.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/schema.py), [musicxml_writer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/musicxml_writer.py))
   - **Damper Pedal (`<pedal type="start|change|stop" line="yes"/>`) & Una Corda (`una corda` / `tre corde`)** gabungan dari Transkun CC64/CC67 + verifikasi decay akustik `DeTailStore`.
   - **True Beamed Sextuplets (`6` per beat, bukan pasangan bracket `3` `3`)** untuk figurasi virtuoso Chopin/Liszt/Rachmaninoff.
   - **Octave Clef Lines (`8va` / `8vb` `<octave-shift/>`)** otomatis ketika melodi naik di atas `E6` (`>= 88`) selama `>= 2` ketuk (menghilangkan tumpukan 5-6 ledger line seperti di Bar 5 dan Page 13 *Winter Wind*).
   - **Structural Form, Repeat Barlines, 1st/2nd Endings, Coda, Segno, Rehearsal Marks & Double Barlines** *(modul baru `engine/structure/form_analyzer.py`)*:
     - Menggunakan Self-Similarity Matrix (SSM) chroma + ritme per bar untuk mendeteksi:
       - **Double barline (`light-light`)** di setiap perubahan seksi/tempo mayor (seperti Bar 5 *Allegro con brio* di *Winter Wind*) dan **Final barline (`light-heavy`)** di akhir.
       - **Repeat barlines (`forward`/`backward`)**, **Volta 1st/2nd Endings (`<ending number="1|2"/>`)**, **`D.S. / D.C. al Coda`**, simbol **`<segno/>`** & **`<coda/>`**, serta **Rehearsal Letters (`A, B, C...`)** untuk partitur orkestra besar.
   - **Ornament & Articulation Expansion:** Trills (`tr` + wavy line), tremolos, arpeggios (`<arpeggiate/>`), fermata (`<fermata/>` di jeda panjang seperti Bar 4 *Winter Wind*), `sfz`/`fp`, `pizz.`/`arco` (untuk strings orkestra).
   - **Character & Idiom Expression Engine (Anti-Spam + `deepseek-reasoner`):**
     - Mengganti spam `molto colorato` dengan penandaan karakter musikal autentik di titik seksi nyata (`Lento, mesto`, `Allegro con brio`, `con fuoco`, `leggiero`, `espressivo`, `cantabile`, `dim. e rit.`, `appassionato`) yang disintesis dari **vEB DNA 100.508 node + `deepseek-reasoner` (xhigh reasoning)** dengan aturan anti-duplikasi ketat.
4. **DeepSeek Reasoning Integration (`deepseek-reasoner`)** ([llm_client.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/refiner/llm_client.py))
   - Upgrade konfigurasi BYOK agar mendukung mode reasoning tinggi (`deepseek-reasoner`, timeout panjang, `reasoning_content` handling, token budget cukup) untuk keputusan musikologis level tinggi: verifikasi transisi tempo/barline, penentuan karakter musikal & pedal phrasing, pemisahan suara dalam orkestra padat (misal memisahkan solo Piano Concerto vs orkestra, atau Violin I vs Violin II vs English Horn pada bar residual kotor).
5. **Big Orchestra 25+ Instrument Hybrid Architecture (`big_orchestra.json` + Piano Concerto Mode)**
   - Preset **25 instrumen simfoni lengkap** berdasar **MuseSounds Core**:
     - *Woodwinds (8):* Piccolo, Flute, Oboe, **English Horn**, Clarinet in Bb, Bass Clarinet, Bassoon, Contrabassoon
     - *Brass (5):* Horn in F, Trumpet in Bb, Trombone, Bass Trombone, Tuba
     - *Percussion & Harp/Solo (7):* Timpani, Crash Cymbals, Bass Drum, Triangle/Snare, Harp, **Solo Piano RH & LH (Grand Staff)** (untuk Concerto seperti Rachmaninoff No. 2)
     - *Strings (5):* Violin I, Violin II, Viola, Violoncello, Contrabass
   - **Multi-Stage Hybrid Separation & Routing (bukan cuma YourMT3+ mentah!):**
     - Jika ada **Solo Piano + Orchestra** (Rachmaninoff Piano Concerto No. 2): jalankan **Dual-Head Hybrid AMT** (Transkun 2.0 untuk Grand Staff Solo Piano + YourMT3+ MoE untuk Orkestra + deduplikasi silang berbasis timbre CQT De-Tail agar nada piano tidak bocor ke Violin/Harp dan sebaliknya).
     - Untuk **25 instrumen orkestra** (termasuk **English Horn, Piccolo, Bass Clarinet, Contrabassoon, Violin I vs II**): YourMT3+ hanya punya 13 kelas kasar (`mc13`), sehingga **disambiguasi ke 25 instrumen WAJIB dikerjakan oleh mesin internal kita**:
       1. Kalibrasi spektral **MuseSounds Core De-Tail (`H1..H10` + spectral centroid + attack transient)** untuk ke-25 instrumen.
       2. **Bayesian Orchestration Prior + Voice-Leading DP** untuk memisahkan Violin I vs Violin II dan Oboe vs **English Horn** (rentang alt `E3-A5`, formant nasal gelap `~1.0-1.4 kHz` dibanding Oboe terang `~1.6-2.4 kHz`).
       3. **Adaptive Rope-Tree Dirty-Slice Closed-Loop vs MuseSounds Core Render + Hall RT60** + **vEB DNA 100.508 node** + **`deepseek-reasoner`**.

---

## 2. Seluruh 6 Mesin Optimasi Viterbi / DP / Beam / Dijkstra Internal

1. **Viterbi #1: Log-Frequency Tempogram Viterbi DP** ([beat_tracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/beat_tracker.py#L245-L420))
   - Menghitung tempogram autokorelasi dengan comb hierarki `4/4` (`c1, c2, c4`), lalu menjalankan **Viterbi DP di ruang log-oktaf BPM** per macro-regime agar mampu menangkap transisi tajam (*Lento -> Allegro*) maupun *accelerando* kontinu tanpa kolaps setengah oktaf.
2. **DP #2: Time-Varying Ellis 50 Hz Beat-Tracking DP** ([beat_tracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/beat_tracker.py#L430-L520))
   - Menarik posisi beat presisi per 20 ms dengan penalti log-interval dinamis `tightness * log(delta / tau_50)^2` + micro-snapping ke klaster serangan bass/LH dalam `+-45 ms`.
3. **Viterbi #3: Beam-Viterbi Ergonomic Piano Hand Splitter (`beam_width=12`)** ([neural_piano.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/neural_piano.py#L235-L340))
   - Menjalankan trellis Beam-Viterbi atas urutan klaster not 88-key untuk memisahkan RH dan LH berdasarkan span fisik tangan manusia (`<= 10th`), penalti voice-crossing, dan kontinuitas lintasan `(p_lh, p_rh)`.
4. **Viterbi #4: Per-Staff Beat-Relative Rhythm Grid Viterbi DP** ([rhythm_quantizer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/rhythm_quantizer.py#L79-L175))
   - Memilih grid optimal per ketukan per staf di antara `{'1/16', '1/12', '1/24', '1/32'}` secara deterministik dengan penalti perpindahan grid (`dp_grid_switch_penalty`) + complexity penalty + strict per-beat grid invariant.
5. **Beam Search #5: Adaptive Rope-Tree Tutti Beam Search** ([rope_coordinator.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ropetree/rope_coordinator.py#L209-L260)) *(status saat ini: TER-BYPASS di mode neural)*
   - Pada kedalaman `depth=3` (bagian tutti padat), menjalankan beam search atas beberapa hipotesis threshold & peeling lalu memilih kombinasi terbaik berdasarkan skor CQT residual + `OrchestrationPrior`.
6. **Dijkstra / Viterbi #6: Bidirectional Forward+Backward Dijkstra Recursive Confidence Trajectory** ([dna_solver.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/dna_solver.py#L141-L245))
   - Bagian inti dari jembatan kemarin tengah malam: menjalankan **exact forward + backward Dijkstra (`heapq`)** melintasi birama `1..B` dengan biaya emisi `c_obs(b, s) = -ln P(s | bar b)` dan biaya transisi antar-gaya/era `switch_penalty * (1 + cross_era_bonus)`. Dari `dist_fwd[b,s] + dist_bwd[b,s] - obs_cost[b,s]` lahir **exact min-path marginal recursive confidence** per birama dan daftar `StyleTransition` yang stabil.

---

## 3. Seluruh 4 "Jembatan Kemarin Tengah Malam" (Stage 3++ & Frequency/Spatial Bridges)

1. **Jembatan #1: Van Emde Boas Universe & Masked Joint Lookup Bridge** ([veb_universe.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/veb_universe.py), [bar_packer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/bar_packer.py), [bitstring_codec.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/bitstring_codec.py))
   - Mem-pack setiap `(bar, instrument)` lagu target secara dinamis menjadi **Planar 3-Basis Tree Vector 48D** (`Basis 1` melodi/ritme/tensi 20D + `Basis 2` ornamen/artikulasi/mixer 12D + `Basis 3` famili/register/centroid/H1..H8/de-tail 16D).
   - Menjembatani node target ke **Blackbox Invariant Universe** (`100.508` node biner SHA-256 terkompilasi) lewat dua jalur serentak:
     - **Sparse Van Emde Boas Tree (`U = 2^24`)** atas **24-bit Morton Z-Order Key** dalam `O(R log log U)`.
     - **64-bit Partitioned Locality-Preserving SimHash (`24+20+20 bit`)** dengan operasi bitwise mask (`MASK_ALL`, `MASK_BASIS1`, `MASK_BASIS2`, `MASK_BASIS3`, `MASK_MELODY_ORNAMENT`).
2. **Jembatan #2: Internal Norm Bridge (Symbolic Space <-> 3D Laplace Complex Domain `s = sigma + j*domega`)** ([bitstring_codec.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/bitstring_codec.py), [laplace_shard.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/laplace_shard.py))
   - Mengawinkan fitur simbolik partitur dengan **3D Laplace Complex Acoustic Shard** bebas fase mentah:
     $$z_{b,i}(k) = A_k \cdot \exp(\sigma_k + j\,\Delta\omega_k), \qquad d_{\text{norm}}(b,i;\,u \mid M) = \lambda_1 \|M \odot (\mathbf{x}_{b,i} - \mathbf{x}_u)\|_2 + \lambda_2 \|\mathbf{z}_{b,i} - \mathbf{z}_u\|_{\mathbb{C}}$$
   - Lalu menjumlahkan seluruh pasangan piecewise lewat bipolar bit-vote (`_accumulate_piecewise_bitstring`) menjadi satu **64-bit Dynamic Song DNA (`song_dna_u64` / `song_dna_hex`)** unik per lagu.
3. **Jembatan #3: Bidirectional Reinforcement Bridge (DNA <-> Prior <-> Conductor <-> BYOK <-> Post-DNA Verifier)** ([dna_bridge.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/dna/dna_bridge.py), [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L465-L541))
   - **Arah maju:**
     - `adapt_prior_to_dna`: mengadaptasi bobot disonansi & voice-leading `OrchestrationPrior` sesuai `chromatic_tolerance` lagu.
     - `apply_dna_conductor_reinforcement`: menyuntikkan karakter ekspresi autentik ke seksi/transisi birama.
     - `build_dna_prompt_context` + `is_protected_note_overcorrection`: memasok konteks DNA simbolik ke DeepSeek + memblokir paksa over-correction pada bar kromatik terproteksi.
   - **Arah balik (Closed-Loop Rollback):**
     - Sesudah BYOK mengembalikan patch, mesin menjalankan ulang `post_dna = solve_song_dna(refined_graph)`; jika `mean_internal_norm` memburuk `> +0.05` atau jumlah not turun, patch di-rollback otomatis.
   - **Bug wiring jujur yang ketahuan saat audit:** di [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L484), baris `prior = adapt_prior_to_dna(prior, song_dna)` dipanggil **setelah** transkripsi selesai dan variabel `prior` yang baru diadaptasi itu **tidak pernah dipakai ulang** ke Rope-Tree / pemisah suara. Pada revamp hybrid, urutan ini dibalik menjadi **2-pass closed loop** sehingga DNA benar-benar mengarahkan Rope-Tree, disambiguasi instrumen, pedal/sextuplet prior, dan `deepseek-reasoner`.
4. **Jembatan #4: Frequency-Response Superposition Circle (`Catch-and-Grab` NNLS `alpha*V_dry + beta*V_tail`) & Dual-Circle 2D R-Tree Conductor** ([catch_and_grab.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/catch_and_grab.py), [cqt_nmf.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/cqt_nmf.py), [rtree_2d.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/rtree_2d.py), [conductor_pass.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/conductor_pass.py))
   - **Frequency-Response Superposition Circle (`catch_and_grab.py`):** pemetaan iteratif 3 putaran ke lingkaran frekuensi kosong via OMP + NNLS `alpha_dry * V_dry + beta_tail * V_tail` + low-register anchor + top-down `+12/+19` harmonic ghost peeling *(ter-bypass di mode neural, wajib di-hybridize jadi verifier & residual note catcher setelah neural AMT + MuseSounds Core render)*.
   - **Dual-Circle 2D R-Tree (`rtree_2d.py`):** Circle 1 horizontal (sapuan temporal hairpin & `rit.`/`accel.`) + Circle 2 vertikal (sapuan ensemble untuk promosi dinamika antar-famili).

---

## 4. Hasil Telaah Residu Mendalam (Commit Asli `775784a`, 9 Diagram `README.md`, `calibration.sqlite`, & Audit Visual)

Penggalian langsung pada commit blueprint asli (`775784a` tanggal 7 Desember, 2 hari sebelum implementasi), 9 diagram publikasi `assets/diagrams/fig_*.png` (commit `413ac42`), tabel SQLite `data/calibration.sqlite`, serta seluruh file `.py` menemukan **15 residu arsitektural konkret** yang tertinggal, disederhanakan terlalu jauh, atau terputus di tengah jalan:

| # | Sumber Residu | Desain Asli (`775784a` / `fig_*.png` / `.py`) | Kondisi Aktual Sekarang | Aksi Revamp Wajib |
|---|---|---|---|---|
| **R1** | `775784a` Layer 0 + `fig_calibration.png` + [musescore_oracle.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/calibration/musescore_oracle.py) | **Kalibrasi Multi-Dimensi `Instrument x Pitch x pp..ff x Articulation`** (`attack`, `H1..H10`, `release de-tail`, `centroid` per dinamika & artikulasi). | `calibration.sqlite` hanya punya 538 template **1 dinamika (`mf` saja), 0 artikulasi**, dan dirender **sebelum MuseSounds Core dipasang**. | Re-kalibrasi **MuseSounds Core** untuk `solo_piano` (multi-dinamika `pp, mf, ff` + sustain/staccato) dan `big_orchestra` 25 instrumen agar centroid & `H1..H10` akurat membedakan timbre & dinamika asli. |
| **R2** | `775784a` Layer 1 + `fig_spectral.png` + [cqt_nmf.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/cqt_nmf.py) | **Multi-Resolution CQT + STFT Magnitude (Phase-Invariant)** digabung lewat **Candidate Merger (`NMF + Neural Proposal`)** ke Rope-Tree. | Di [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L289-L349), neural AMT dibuat `if/else` terpisah yang memotong NMF, CQT, Catch-and-Grab, dan Rope-Tree; STFT attack resolution belum dipadukan dengan CQT pitch resolution. | Kembalikan arsitektur asli `fig_spectral.png`: **Multi-Resolution CQT+STFT + Neural Proposal + Spectral Support Verifier + Catch-and-Grab Residual Peeling -> Rope-Tree**. |
| **R3** | `775784a` Layer 2 + `fig_ropetree.png` + `calibration.sqlite` (`orchestration_priors = 0`) | **Offline CPU HMM / LightGBM Orchestration Prior Trainer** dari korpus partitur terbuka (`P(orchestration \| audio, harmony, context)` `< 2ms`). | Tabel `orchestration_priors` di `calibration.sqlite` **0 baris (kosong)** padahal kita sudah memiliki **399 partitur asli** di `data/external_corpus_scaled/`. | Latih Bayesian/HMM `OrchestrationPrior` + LightGBM/timbre disambiguator pada 399 partitur asli (`solo_piano`, `full_orchestra`, `big_orchestra`), simpan ke SQLite, dan umpankan ke Pass 2 Rope-Tree. |
| **R4** | `data/calibration.sqlite` (`codec_weights = 0`) + [codec_profile.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/ingress/codec_profile.py) | **4-Platform Social Lossy Ensemble** (`YouTube Opus`, `AAC`, `TikTok`, `Instagram`) -> bobot frekuensi empiris `w_emp(f)`. | Tabel `codec_weights` **0 baris (kosong)** dan tidak dipakai oleh residual evaluator di mode neural. | Hitung & simpan `w_emp(f)` saat kalibrasi, lalu gunakan untuk membobot CQT residual & peeling agar rolloff kompresi MP4/YouTube tidak menghasilkan ghost note. |
| **R5** | `775784a` Layer Pre-1 + `fig_structure.png` + `fig_conductor.png` + [meter_tempo.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/meter_tempo.py) | **1-Beat-Hop Overlap Windows (`BeatWindow`: `1/4-4/4`, `2/4-5/4`, `3/4-6/4`)** masuk ke Conductor 2D R-Tree agar tempo, slur, dan barline mulus melintasi batas birama. | Dihitung di `StructureMap.segments[].windows`, tetapi **0 pemanggil** di `beat_tracker.py` dan `conductor_pass.py`. | Pakai overlap window 1-beat-hop untuk menstabilkan beat/tempo di paruh tengah *Winter Wind* (menghentikan drift `168-187 BPM` -> tepat 96 bar) dan cross-bar slur/hairpin. |
| **R6** | `775784a` Layer Pre-1 + `fig_structure.png` + [silence_segmenter.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/silence_segmenter.py) | **Per-Movement Silence Split (`>= 1.5s`, `<= -50 dBFS`) + Per-Segment Key Map & Tempo**. | `pipeline.py` hanya mengambil 1 kunci global & 1 tempo map tunggal, mengabaikan modulasi seksi / jeda antar-movement. | Aktifkan segmentasi movement & modulasi kunci lokal (wajib untuk *Rachmaninoff PC2* dan *Don Juan*). |
| **R7** | `775784a` Layer 3 + `fig_synthesis.png` + [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L417-L448) | Di `fig_synthesis.png`, **Dynamic & Mixer + Articulation FSM berjalan SEBELUM Residual Evaluator (`MS4 -j`)** di dalam loop dirty-slice. | Di `pipeline.py`, urutan terbalik (Dynamics & Articulation dijalankan sesudah loop) dan di mode neural loop residual tidak jalan sama sekali -> render MS4 datar (`mf`, tanpa pedal/hall) -> residual artifisial `0.95`. | Jalankan Dynamics + Articulation + **Pedal** + **Hall RT60** di **DALAM** loop dirty-slice sebelum `Residual Evaluator` membandingkan render MuseSounds Core vs audio live. |
| **R8** | `775784a` Layer 6 + `fig_export.png` + [residual_heatmap.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/residual_heatmap.py) | Setiap recovery menghasilkan `ResidualBar` per bar -> `residual_heatmap.html` + `flagged_bars` untuk BYOK refiner + MS4 CLI open & render integrity check. | Di mode neural `residual_bars = []` sehingga heatmap tidak ter-generate dan DeepSeek buta terhadap bar yang bermasalah. | Selalu hitung `ResidualBar` berbasis Hall-matched MuseSounds Core + codec-weighted CQT untuk semua mode (Piano maupun Orkestra). |
| **R9** | [pipeline.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/pipeline.py#L484) (`adapt_prior_to_dna`) | `adapt_prior_to_dna(prior, song_dna)` mengalirkan `chromatic_tolerance` dan karakter komposer ke pemilih suara/orkestrasi. | Variabel `prior` hasil adaptasi **mati di baris 484** tanpa pernah dipakai lagi. | Jadikan **2-Pass Closed-Loop**: Pass 1 -> Initial DNA -> `adapt_prior_to_dna` -> Pass 2 Rope-Tree, voice/hand optimization, pedal prior, dan `deepseek-reasoner`. |
| **R10** | [neural_piano.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/spectral/neural_piano.py#L24-L110) (`PedalSpan`) | `transcribe_piano_raw_transkun` sudah mengekstrak `PedalSpan` (`CC64` sustain + `CC67` una corda). | `pipeline.py:292` langsung membuang `PedalSpan` (`graph, _ = ...`); belum ada field `pedals` di `CandidateNoteGraph` dan belum ada tag `<pedal>` di `musicxml_writer.py`. | Simpan `PedalEvent` di `schema.py`, kalibrasi ulang terhadap decay akustik `DeTailStore` + Hall RT60, dan tulis `<pedal type="start|change|stop" line="yes"/>` + `una corda` / `tre corde`. |
| **R11** | [musicxml_writer.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/export/musicxml_writer.py#L140-L240) + [beaming_rules.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/conductor/beaming_rules.py) | Notasi sextuplet virtuoso bersih `6` per beat, plus `8va` / `8vb` otomatis untuk register ekstrem. | `1/24` sextuplet ditulis 2 bracket `3` `3`; not `E7/C7` di Bar 5 & Page 13 *Winter Wind* menumpuk 5-6 ledger line tanpa `8va`. | Upgrade `musicxml_writer.py` untuk menulis true beamed `6:4` sextuplet (`<actual-notes>6</actual-notes><normal-notes>4</normal-notes>`) dan `<octave-shift/>` `8va`/`8vb` otomatis. |
| **R12** | Audit Visual *Winter Wind* Page 1, 7, 13 + GT ASAP MusicXML | Struktur formal lengkap: Double Barline di Bar 5 (*Lento -> Allegro con brio*), Fermata, Repeat/Volta 1-2, Segno/Coda, Rehearsal Marks, Final Barline. | `musicxml_writer.py` belum menulis `<barline>` khusus, `<fermata/>`, `<repeat/>`, `<ending/>`, `<segno/>`, `<coda/>`, `<rehearsal/>`, `<arpeggiate/>`, `<trill-mark/>`. | Bangun `engine/structure/form_analyzer.py` (SSM chroma+ritme) + dukung seluruh elemen struktur & ornamen tersebut di `schema.py` dan `musicxml_writer.py`. |
| **R13** | [beat_tracker.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/structure/beat_tracker.py) (Audit *Winter Wind* 112 vs 96 bar) | Tempo dinamis mengikuti *Lento* (Bar 1-4) -> *Allegro* (~122-135 BPM, Bar 5-96) tepat **96 bar**. | Di Bars 60-96 tempogram lepas naik ke `151 -> 176 -> 187 BPM` (mengunci sub-beat cepat sextuplet), menyisipkan **16 birama palsu**. | Tambah harmonic-change / LH-march periodicity anchor + macro-regime tempo envelope constraint agar *Winter Wind* terkunci tepat **96 bar** tanpa merusak accelerando *Mountain King*. |
| **R14** | `fig_refiner.png` + [llm_client.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/refiner/llm_client.py) + [prompts.py](file:///C:/Users/Reinathan/Downloads/SaveMyMusic/engine/refiner/prompts.py) | Reasoning musikologis mendalam pada bar kotor + anti-spam ekspresi. | Default `deepseek-chat` sempat spam `molto colorato` di Bar 1, 2, 3 *Winter Wind*; hanya punya 3 tipe patch sempit. | Upgrade ke **`deepseek-reasoner`** (high reasoning + `reasoning_content` handling), tambah anti-spam ekspresi di `apply_symbolic_patches`, dan perluas patch untuk pedal, karakter seksi, dan voice/instrument reassignment orkestra. |
| **R15** | `data/instrumentation_presets/` + `out/` | Preset orkestra baru punya 13 instrumen (`full_orchestra.json`), belum ada **English Horn**, Piccolo, Bass Clarinet, Contrabassoon, Bass Trombone, Harp, Violin I/II terpisah, atau Dual-Head Solo Piano Concerto. | Belum mampu merekonstruksi orkestra simfoni besar (*Don Juan*) atau Piano Concerto (*Rachmaninoff No. 2*) secara utuh. | Buat `big_orchestra.json` (25+ instrumen MuseSounds Core) + Dual-Head Hybrid AMT (`Transkun 2.0` + `YourMT3+ MoE`) + De-Tail `H1..H10` & Bayesian/HMM disambiguator. |

---

## 5. Arsitektur Hibrida Terpadu (500+ Jalur Dependency Graph)

Total jalur dependensi saat seluruh 25+ instrumen simfoni (termasuk English Horn & Solo Piano Concerto) dikalikan dengan ~22 subsistem internal + neural backbone (`25 x 22 = 550+` jalur dependensi):

```mermaid
flowchart TD
    IN["Live Concert MP4 / FLAC / OGG"] --> ING["Ingress: FFmpeg + Tuning Estimator + Hall RT60 + Codec w_emp(f)"]
    ING --> STR["Structure: Silence Split + 1-Beat Overlap Windows + Viterbi Tempogram + Ellis Beat DP + Form/Repeat/Coda SSM"]

    STR --> PROP["Dual-Head Neural Proposal: Transkun 2.0 (Piano + Pedal CC64/67) + YourMT3+ MoE (Multi-Track)"]
    PROP --> MERGE["Hybrid Candidate Merger: Multi-Res CQT+STFT + De-Tail H1..H10 Spectral Audit + Catch-and-Grab NNLS Peeling"]

    MERGE --> DNA1["Pass 1 vEB DNA Bridge (100,508 Real Bar Footprints, Morton + SimHash + Laplace + Bidirectional Dijkstra)"]
    DNA1 -->|"adapt_prior_to_dna + Style Guardrails"| LOOP

    subgraph LOOP["Iterative Closed-Loop Hybrid Rope-Tree (Infinite / Convergent Until Verified)"]
        direction TB
        RT["Adaptive Rope-Tree (2-4 Bar Dirty Slices x 25-Instrument Family Depth + Tutti Beam Search)"]
        DYN["Phrase Dynamics + Multi-Dyn Centroid + Ridge LSQ Mixer + Articulation FSM + Pedal Fusion"]
        MS4["MuseSounds Core Batch Render (-j) + Hall RT60 Convolution"]
        RES["Codec-Weighted CQT Residual Evaluator -> ResidualBar Heatmap"]
        RT --> DYN --> MS4 --> RES
        RES -->|"Dirty Bar Residual >= tol"| RT
    end

    LOOP --> COND["Dual-Circle 2D R-Tree Conductor + Viterbi Rhythm DP (6-Sextuplets) + 8va + Form/Repeat/Coda/Barlines"]
    COND --> BYOK["DeepSeek Reasoner (xhigh) + DNA Context + Dirty Bars -> Monotonic Post-DNA Rollback Guard"]
    BYOK --> EXP["MusicXML 4.0 -> MuseScore 4.7.8 MuseSounds .mscz + PDF + Residual Heatmap HTML"]
```

---

## 6. Peta Urutan Eksekusi & Kontrak Lock Gate 1-2-3 (*Winter Wind* Sampai Benar)

### Tahap 1 (KUNCI DI SINI SAMPAI BENAR!): Revamp & Kalibrasi Gate 1-2-3 + Hibridisasi Penuh untuk *Chopin Winter Wind* (96 Bar Penuh)

Tidak akan lanjut ke Gate 4-5-6 maupun Big Orchestra sebelum *Winter Wind* lulus **SEMUA** target objektif & inspeksi visual berikut terhadap transkrip asli ASAP (`96` bar, `3.185` not):

1. **Gate 1 Hybrid + MuseSounds Core Calibration + Hall RT60:**
   - Re-kalibrasi `solo_piano` pada **MuseSounds Core** (multi-dinamika `pp, mf, ff`) + isi `codec_weights` + latih `OrchestrationPrior` pada 399 partitur asli.
   - Aktifkan `PedalSpan` (CC64/CC67) dari Transkun + kalibrasi tuning + **Hall Reverb RT60 Estimator** + **CQT Spectral Support Audit & Catch-and-Grab Residual Peeling** + **MuseSounds Core Closed-Loop Dirty-Slice Rope-Tree** + `residual_heatmap.html`.
2. **Gate 2 Exact 96-Bar Dynamic Meter & Tempo Map:**
   - Perbaiki tempo drift `168-187 BPM` memakai overlap window + harmonic/LH-march periodicity anchor sehingga jumlah birama terkunci tepat **95-97 bar (target `96` bar)** dan Bar 5 *Allegro* jatuh tepat di `t=18.78s`.
3. **Gate 3 Concert Engraving + Form + Pedal + `deepseek-reasoner`:**
   - True beamed `6` sextuplets (`6:4`), `<pedal type="start|change|stop" line="yes"/>`, automatic `8va` / `8vb`, Double Barline di Bar 5 + Fermata/Final Barline + Form/Repeat/Coda support, `deepseek-reasoner` + anti-spam ekspresi autentik (*Lento, mesto*, *Allegro con brio*, *con fuoco*).
4. **Infinite Self-Refinement Loop Sampai Lulus Penuh:**
   - Target keras: `measures in [95..97]`, `mir_eval_onset_100ms_F1 >= 0.91`, `exact_MIDI_frame_F1 >= 0.82`, `hand_split >= 0.965`, `0` duration error, `0` 32nd rest, `0` expression spam, `<pedal>` aktif, `8va` aktif, Hall-matched MuseSounds residual turun nyata, dan **verifikasi visual PNG 120 DPI Halaman Awal (Page 1), Tengah (Page 5-7), dan Coda (Page terakhir)** di MuseScore 4.7.8 benar-benar bersih.

### Tahap 2 (Baru Lanjut Setelah *Winter Wind* Lulus 100%)
- Bangun **`big_orchestra.json` (25+ instrumen MuseSounds Core termasuk English Horn, Piccolo, Bass Clarinet, Contrabassoon, Bass Trombone, Harp, Violin I & II, Solo Piano Grand Staff)** + Dual-Head Hybrid AMT (`Transkun 2.0` + `YourMT3+ MoE`) + MuseSounds Core De-Tail `H1..H10` Disambiguator + Bayesian/HMM Prior + Rope-Tree Closed-Loop + Hall RT60 + vEB DNA 100.508 node + `deepseek-reasoner`.

### Tahap 3 (Verdict Akhir terhadap Transkrip Asli)
- Benchmark buta penuh terhadap transkrip asli **Rachmaninoff Piano Concerto No. 2** (Dual-Head Solo Piano + Big Orchestra) dan/atau **Richard Strauss *Don Juan*** (Big Orchestra 25 instrumen + English Horn), dengan perbandingan visual MuseScore 4.7.8, `mir_eval`, dan audit residual MuseSounds Core + Hall RT60.
