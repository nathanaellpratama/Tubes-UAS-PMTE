# DECISIONS

Keputusan yang tidak tercakup langsung oleh rencana kerja, atau yang perlu dicatat (format: keputusan, alasan, alternatif).

## Lingkungan

### D1. Env conda dibuat dari channel `conda-forge`
- **Keputusan:** `conda create -n tubes-har python=3.11 -c conda-forge --override-channels`.
- **Alasan:** `conda create` default gagal karena Terms of Service channel Anaconda (`repo.anaconda.com/pkgs/main`, `r`, `msys2`) belum diterima di mesin ini. Menerima ToS adalah keputusan pemilik, bukan agen. conda-forge tidak memerlukan ToS dan hanya dipakai untuk interpreter Python; semua paket lain dipasang lewat pip.
- **Alternatif:** pemilik menjalankan `conda tos accept ...` lalu membuat ulang env dari channel default (hasil tidak berubah).

### D2. Lokasi env: folder `.conda\envs` di profil pengguna
- **Keputusan:** dipakai apa adanya (conda menaruh env `tubes-har` di folder `.conda\envs` di profil pengguna, bukan di folder `envs` instalasi Anaconda).
- **Alasan:** perilaku default conda bila folder `envs` di instalasi tidak bisa ditulis. Skrip memanggil interpreter lewat `conda run -n tubes-har python`, jadi lokasi env tidak berpengaruh.
- **Alternatif:** `--prefix <folder instalasi Anaconda>\envs\tubes-har` (butuh hak tulis).

### D3. PyTorch 2.15.0 + CUDA 13.4 (`--index-url https://download.pytorch.org/whl/cu134`)
- **Keputusan:** indeks CUDA terbaru yang memiliki wheel Windows/cp311 di `download.pytorch.org` saat eksekusi (cu134; cu135 belum ada). Driver NVIDIA mendukung CUDA 13.5.
- **Alasan:** halaman pytorch.org/get-started dirender dengan JavaScript sehingga perintahnya tidak bisa dibaca otomatis; isi indeks wheel resmi diperiksa langsung.
- **Alternatif:** cu132 / cu130 / cu128 (semua tersedia).

## Data

### D4. Pembulatan sinyal P ke 4 angka signifikan, fitur ke 5 angka signifikan
- **Keputusan:** sinyal P dibulatkan `'%.4g'` (meniru `dlmwrite(..., 'precision', 4)`), fitur statistik dihitung dari sinyal SEBELUM pembulatan lalu dibulatkan `'%.5g'` (default `dlmwrite` tanpa `precision` = 5 angka signifikan, seperti `csvwrite`).
- **Alasan:** setia pada file CSV yang benar-benar dibaca `cnn_uci.py`. Flag `round_signal=False` tersedia.
- **Alternatif:** tanpa pembulatan (selisih sangat kecil, lihat `results/gate_checks.json`).

### D5. Histogram dibagi N
- **Keputusan:** histogram 10 bin dibagi panjang jendela N, seperti di paper/rencana kerja.
- **Alasan:** di MATLAB `Extract_basic_features` dipanggil dengan vektor BARIS, sehingga `n = size(x,1) = 1` dan histogram yang ditulis sebenarnya hitungan mentah. Karena semua fitur di-z-score setelahnya, faktor skala konstan tidak mengubah input model sama sekali. Dicatat sebagai temuan kecil.
- **Alternatif:** tanpa pembagian (hasil identik setelah z-score).

### D6. Histogram jendela konstan (min == max)
- **Keputusan:** semua sampel masuk bin indeks 5 (0-based, bin ke-6 dari 10), nilai = 1 setelah dibagi N.
- **Alasan:** `hist` MATLAB melebarkan rentang menjadi `[v - floor(10/2) - 0.5, v + ceil(10/2) - 0.5]` sehingga nilai jatuh di bin ke-6. Kasus ini praktis tidak terjadi pada data nyata.
- **Alternatif:** bin ke-5 (indeks 4).

### D7. Batas bin histogram
- **Keputusan:** aritmetika identik dengan jalur cepat `np.histogram(range=(min,max))` (termasuk koreksi tepi). MATLAB `hist` memakai titik tengah bin; perbedaan hanya mungkin untuk sampel yang tepat berada di tepi bin.
- **Alasan:** Rencana kerja menetapkan `np.histogram`.

## Model / training

### D8. Padding SAME dibuat eksplisit
- **Keputusan:** konvolusi memakai `F.pad(x, (7, 8))` + `Conv1d(padding=0)`; max-pool SAME untuk W=50 memakai pad (1, 1) (TF: total pad 2, dibagi kiri 1 / kanan 1) → 13 langkah waktu, flatten 13×196 = 2548.
- **Alasan:** meniru TF secara persis; kesetaraan dengan `padding='same'` PyTorch diverifikasi di `src/checks.py`. Karena keluaran ReLU ≥ 0, padding nol pada max-pool setara dengan TF yang mengabaikan padding. `ceil_mode=True` PyTorch akan menaruh padding di kanan saja (beda dari TF).

### D9. Urutan flatten mengikuti TF (NHWC)
- **Keputusan:** setelah pooling, tensor (B,196,32) di-permute ke (B,32,196) sebelum flatten.
- **Alasan:** TF meratakan `h_pool1` berbentuk (B,1,32,196) dengan filter sebagai sumbu tercepat. Secara matematis tidak berpengaruh (FC penuh), tetapi menjaga kesetaraan bobot dengan kode asli.

### D10. Loss memakai `F.cross_entropy(reduction='sum')`
- **Keputusan:** sesuai rencana kerja. Kode asli menghitung `-sum(y*log(clip(softmax,1e-10,1)))`; klip 1e-10 hanya berpengaruh bila probabilitas kelas benar < 1e-10 (gradien jadi nol di TF). Perbedaan dianggap dapat diabaikan.

### D11. Seleksi checkpoint
- **P:** max-over-test dengan aturan kode asli (`if max_accuracy < acc`, jadi kemunculan PERTAMA dari nilai maksimum). Dilaporkan bersama akurasi di iterasi terakhir (99.999).
- **C:** akurasi validasi terbaik, seri → iterasi lebih akhir; test hanya dievaluasi untuk checkpoint terpilih dan checkpoint terakhir (kurva test TIDAK dihitung selama training C, supaya test tidak pernah dilihat saat seleksi).
- Evaluasi pada i = 0, 1000, …, 99000 (setelah langkah optimasi ke-i, seperti kode asli) dan i = 99999.

### D12. Non-determinisme GPU
- **Keputusan:** `cudnn.benchmark=True`, tanpa mode deterministik penuh.
- **Alasan:** kecepatan; variasi antar-seed jauh lebih besar dari noise non-determinisme. Seed tetap untuk `random`, `numpy`, `torch`, `torch.cuda`, dan generator `torch.randint` untuk batch.

### D13. TF32 untuk matmul diaktifkan (`Config.tf32=True`)
- **Keputusan:** `torch.backends.cuda.matmul.allow_tf32 = True` (konvolusi cuDNN di PyTorch sudah TF32 secara default).
- **Alasan:** GPU laptop mengalami *thermal throttling* berat saat training panjang (89 °C, "SW thermal slowdown" aktif, clock SM turun hingga ~210 MHz): waktu per iterasi naik dari 5,5 ms (GPU dingin, smoke test) ke ~24 ms, sehingga estimasi total ±23 jam. Uji cepat 300 iterasi pada kondisi panas: FP32 15,6 ms/iter vs TF32 9,1 ms/iter. TF32 (mantissa 10-bit pada perkalian, akumulasi FP32) praktis tidak memengaruhi akurasi klasifikasi; kode asli berjalan FP32 di Titan X (Maxwell, tanpa TF32). Run P_author_w128_s0 parsial (FP32) dibuang dan seluruh pipeline dimulai ulang agar semua run konsisten.
- **Alternatif:** FP32 penuh (`tf32=False`, ±1,7× lebih lama), atau AMP bf16 (lebih cepat, deviasi numerik lebih besar).

### D14. Run dijalankan berurutan, bukan paralel
- **Keputusan:** satu proses training pada satu waktu (urutan: MAIN → ablation 1–3 → ablation 4–5 → benchmark, masing-masing lewat `python -m src.run_experiments` / `python -m src.benchmark`).
- **Alasan:** dua proses paralel di GPU yang sama (WDDM) memberi ~20 ms/iter per proses, lebih lambat dari dua run berurutan. Urutan ini juga sesuai prioritas rencana kerja (butir 1–3 dulu karena estimasi ablation > 6 jam akibat throttling).

### D15. Latensi CPU diukur dengan flush-to-zero (FTZ) subnormal
- **Keputusan:** `src/benchmark.py` mengukur CPU dua kali: `cpu` (default) dan `cpu_ftz` (`torch.set_flush_denormal(True)`); tabel utama memakai `cpu_ftz`, angka tanpa FTZ tetap dilaporkan.
- **Alasan:** benchmark pertama memberi latensi CPU yang berbeda hingga 10× untuk arsitektur yang sama (1,0 / 6,1 / 10,7 ms). Penyebabnya: L2 pada FC1 + dropout 95% membuat banyak bobot FC1 meluruh ke rentang *subnormal* float32 (1,2% bobot di P_author_w128_s0, 12% di C_correct_w128_s0, 35% di C_acc_only_s0), dan aritmetika subnormal sangat lambat di CPU x86. Dengan FTZ semua model ±0,3 ms. FTZ adalah praktik deployment standar dan tidak mengubah prediksi secara berarti (nilai < 1,2e-38).
- **Alternatif:** melaporkan angka tanpa FTZ saja (menyesatkan: mengukur artefak numerik, bukan model).

### D16. GPU benchmark memakai FP32 matmul
- **Keputusan:** saat benchmark, `allow_tf32` untuk matmul dibiarkan default PyTorch (False); konvolusi cuDNN default TF32. Benchmark dijalankan setelah semua training selesai (GPU idle).

### D17. Baris "CNN+stat+centering" pada ablation Tabel 5, dropout, dan acc-only memakai ulang run MAIN `C_correct_w128` seed 0–2
- **Alasan:** konfigurasi identik (rencana kerja); hanya seed 0–2 yang dipakai agar setara dengan 3 seed ablation. Angka MAIN 5-seed (97,23 ± 0,33) sedikit berbeda dari versi 3-seed (97,17 ± 0,39).

### D18. Skrip bantu lokal (tidak dipublikasikan)
- **Keputusan:** urutan run, pencatatan suhu GPU, dan pembangkitan notebook dijalankan dengan skrip bantu lokal yang tidak ikut repositori. Repositori hanya memuat kode inti (`src/`), notebook tereksekusi, dan hasil; semua eksperimen bisa diulang dengan `python -m src.run_experiments`.
- **Alasan:** notebook dibangkitkan dari skrip supaya narasi dan kode tetap sinkron; notebook hasil eksekusi disimpan dengan output sehingga bisa dibaca dan dijalankan ulang (Run All) tanpa skrip tersebut.

### D19. PDF tidak di-commit
- **Keputusan:** `*.pdf` ditambahkan ke `.gitignore` (paper Ignatov dan panduan tugas tetap ada di folder lokal, tidak dihapus).
- **Alasan:** paper berhak cipta (Elsevier) dan repo direncanakan menjadi repo GitHub untuk pengumpulan tugas; README cukup mencantumkan DOI.
- **Alternatif:** commit PDF bila repo tetap privat.

## Fase 1 — eksperimen pelengkap replikasi

### D20. Tabel 5 di protokol P
- **Keputusan:** 5 varian (`P_t5_cnn`, `_center`, `_norm`, `_stat`, `_stat_norm`; 3 seed) dengan resep `P_author_w128` (data penulis, layout author, fitur test di-z-score dengan statistik test sendiri, max-over-test + iterasi terakhir). "CNN+stat+centering" = `P_author_w128` yang sudah ada. Pra-pemrosesan diterapkan per kanal sensor SEBELUM reshape layout author (sama dengan kode asli: `norm()` dijalankan per blok kanal lalu `tf.reshape`).
- **Alternatif:** layout correct (tidak dipilih: paper dibuat dengan kode ber-layout author).

### D21. 10-fold CV berbasis subjek (0b)
- **Keputusan:** data P dari 30 subjek (train+test penulis digabung), fold f = subjek {f+1, f+11, f+21} (subjek diurutkan menurut ID, indeks f, f+10, f+20). Satu seed (0) per fold, 100k iterasi, resep `P_author_w128`. Fitur fold yang ditahan di-z-score dengan statistik fold itu sendiri (meniru perlakuan test di kode penulis). Dilaporkan max-over-test dan iterasi terakhir per fold.
- **Alasan:** paper tidak menjelaskan pembagian fold; pembagian tetap dan berselang ini memberi 3 subjek per fold dan bisa direproduksi.
- **Alternatif:** fold acak; z-score dengan statistik train fold.

### D22. Sapuan dropout dinyatakan dalam `keep_prob`
- **Keputusan:** `keep_prob` ∈ {0,02; 0,1; 0,3; 0,5; 0,8; 1,0} → `dropout_p = 1 − keep_prob`; 0,05 = `P_author_w128_s0`. Run ID `P_keepXXX_s0` (XXX = keep_prob × 100).
- **Alasan:** Gambar 6 paper berlabel "Dropout rate", tetapi titik 1,0 bernilai ±95,5%. Dengan *rate* 1,0 semua unit tersembunyi dibuang sehingga model tidak bisa belajar, jadi sumbu itu hampir pasti `keep_prob` (yang dipakai `tf.nn.dropout` di kode). Sapuan ini menguji tafsiran tersebut.

### D23. Tiny CNN dan sapuan arsitektur memakai dropout default (keep_prob 0,05)
- **Keputusan:** "parameter lain default" ditafsirkan sebagai resep `P_author_w128` utuh, termasuk dropout 95%, juga untuk FC 8/32 neuron dan tiny CNN (32 neuron, ±1,6 unit aktif per langkah).
- **Alasan:** paper tidak menyebut penyesuaian dropout untuk jaringan kecil.
- **Alternatif:** menskalakan dropout dengan lebar FC (tidak dilakukan; di luar plan).

### D24. Varian arsitektur dari teks §4.3
- **+1 konvolusi:** Conv1d(196→196, k=16, TF SAME) + aktivasi + MaxPool(2) setelah blok pertama → panjang 16, flatten 16×196 + 40 = 3176 (parameter 3.893.262, lebih kecil dari model asli karena FC1 menyempit).
- **+1 FC:** FC1(6312→1024) → aktivasi → dropout → FC1b(1024→1024) → aktivasi → dropout(p sama) → softmax. L2 tetap hanya pada FC1 (seperti kode).
- **tanh / sigmoid:** menggantikan ReLU di konvolusi DAN di lapis FC tersembunyi.
- **Alasan:** konfigurasi tidak dijelaskan di paper (rencana kerja meminta konvolusi 196×16 + ReLU + pool 2 dan FC 1024 kedua).

### D25. Padding max-pool SAME memakai −∞
- **Keputusan:** padding pool (bila ada) diisi −∞, bukan 0.
- **Alasan:** setara dengan TF (padding diabaikan) untuk aktivasi apa pun, termasuk tanh yang bisa negatif. Untuk ReLU identik dengan implementasi sebelumnya, jadi hasil W=50 tidak berubah.

### D26. Nilai Gambar 3–6 paper dibaca manual
- **Keputusan:** nilai kurva dibaca kira-kira dari PDF (presisi ±0,2 poin) dan disimpan di `src/report.py` (`PAPER_FIGS`). Perbandingan difokuskan pada pola/tren; klaim numerik dari teks (96,62; 97,35; 97,11; 97,26; 97,33; +1,5%) dibandingkan langsung.
- **Catatan:** `pymupdf` dipasang di env hanya untuk merender halaman PDF (tidak dipakai kode proyek).

### D27. Urutan run "termurah dulu"
- **Keputusan:** run pelengkap Fase 1 (suite `phase1_extra`) diurutkan menurut estimasi MAC per sampel (`run_experiments.est_macs`, `--cheapest_first`). Satu proses berurutan; suhu GPU dicatat tiap 10 menit dengan `nvidia-smi` (skrip bantu lokal).

### D28. Diagnostik tambahan: dropout pada FC sempit (grup `diag`, 4 run)
- **Pemicu:** dengan resep default (D23), tiny CNN = 89,69 ± 0,74% (paper 96,62), FC 32 neuron = 89,11% (paper ±97,3), FC 8 neuron = 64,72% (paper ±94,6), padahal sapuan filter, kernel, dan FC lebar cocok dengan paper.
- **Hipotesis:** `keep_prob` 0,05 menyisakan rata-rata $0{,}05H$ unit per langkah, yaitu 1,6 unit untuk $H=32$ dan 0,4 untuk $H=8$. Jaringan praktis tidak bisa belajar, sehingga paper kemungkinan tidak memakai dropout 95% untuk Gambar 4 dan tiny CNN.
- **Keputusan:** tambah 4 run seed 0 dengan resep P yang sama, hanya `keep_prob` diubah: `P_tiny_keep050_s0`, `P_tiny_keep100_s0`, `P_hid32_keep050_s0`, `P_hid8_keep050_s0` (`--group diag`). Hasil default (D23) TETAP dilaporkan sebagai replikasi utama Gambar 4/tiny CNN, dan run diagnostik dilaporkan terpisah (nb02 §7.1).
- **Alasan:** murah (±4 menit per run) dan menjelaskan satu-satunya ketidakcocokan besar di analisis CNN. Ini bukan tuning terhadap test: nilai 0,5 dan 1,0 ditetapkan sebelum run (nilai standar), tanpa pencarian.

## Fase 2 — metode usulan (Tahap A: seleksi lewat CV per subjek, Tahap B: konfirmasi di test resmi)

### D29. Data 9 kanal dan gravitasi
- **Keputusan:** kandidat fase 2 memakai 9 kanal resmi `[total_acc xyz, body_acc xyz, body_gyro xyz]` (`data.load_C9`), gravitasi $g = \text{total\_acc} - \text{body\_acc}$. Input M0/M1/M2-lite = `[total_acc, body_gyro]` di-centering (sama dengan M0); input M2/M3/turunannya = `[body_acc, body_gyro]` di-centering + $g$ tanpa centering. 40 fitur selalu dari `total_acc` mentah (seperti M0).
- **Jendela 1 s (data P, W=50):** rekaman mentah P tidak punya pemisahan body/gravitasi, jadi gravitasi diestimasi per rekaman dengan Butterworth low-pass orde 3, 0,3 Hz (frekuensi potong dataset UCI HAR), zero-phase (`sosfiltfilt`) pada seluruh rekaman sebelum segmentasi; body = acc − gravitasi (`data.load_P9`). Sinyal tidak dibulatkan 4 digit (pembulatan P hanya meniru ekspor CSV penulis). Jumlah jendela identik dengan `load_P(50)` (20372/8264).
- **Alasan:** orde filter tidak disebut di dokumentasi dataset; orde 3 dipakai pula untuk filter 20 Hz di dataset. Filter zero-phase bersifat offline; untuk aplikasi real-time filter kausal diperlukan (dicatat sebagai keterbatasan).

### D30. Detail arsitektur yang tidak ditentukan rencana kerja
- **Inisialisasi:** Conv1d/Linear di semua kandidat = M0 (truncated normal σ 0,01, bias 0,01), termasuk SE; GRU memakai inisialisasi default PyTorch. Alasan: perbandingan dengan M0 tidak tercampur efek inisialisasi.
- **Padding:** semua konvolusi memakai TF SAME (seperti M0), max-pool SAME dengan −∞ (D25).
- **[GAP, GMP]:** rata-rata dan maksimum sepanjang waktu dari peta fitur SETELAH MaxPool(4) (196 → 392 nilai).
- **SE:** rasio reduksi 8 (192 → 24 → 192), squeeze = rata-rata waktu, gating sigmoid.
- **A3d (M3 + residual):** blok MS-SE(6 → 192) → MaxPool(2) → $h + \text{MS-SE}(192\to192)(h)$ → MaxPool(2) → [GAP, GMP]; total pooling tetap 4. Blok kedua memakai kernel 4/16/32 yang sama.
- **A5 (end-to-end):** hanya 40 fitur + sudut yang dibuang; aliran gravitasi konvolusi (dipelajari, bukan fitur buatan tangan) tetap ada. BiGRU(192 → 2×64) setelah MaxPool(4), lalu [GAP, GMP] atas keluaran GRU (256) + gravitasi (32).
- **M2-lite (A2b):** input M1 (total_acc + gyro di-centering) + 46 fitur (40 + 3 sudut + 3 mean gravitasi), semuanya di-z-score dengan statistik train.
- **Sudut kemiringan:** $\theta_k=\arccos(\bar g_k/\lVert\bar g\rVert)$ dalam radian, lalu di-z-score bersama fitur lain.

### D31. Detail augmentasi (A4, A4n)
- **Urutan:** scaling → time-warp (hanya A4) → jitter, per jendela, di GPU (`src/augment.py`), dengan generator acak terpisah (seed 10000 + seed run) agar urutan indeks batch sama dengan run tanpa augmentasi.
- **Jitter:** σ kanal = std kanal dihitung atas seluruh jendela train (bersih) fold tersebut; noise yang SAMA ditambahkan ke `body_acc_k` dan `total_acc_k` (gravitasi tidak berubah), giroskop punya noise sendiri. Alasan: noise adalah gangguan dinamis; menambahkan noise independen ke total dan body akan mengotori gravitasi.
- **Scaling:** $s\sim\mathcal N(1,0{,}1^2)$ per sumbu, faktor sama untuk total_acc dan body_acc sumbu itu (jadi gravitasi ikut terskala, sesuai rencana kerja); giroskop faktor sendiri.
- **Time-warp:** $f\sim U(0{,}9;1{,}1)$, jendela di-resample linier ke panjang $\text{round}(128f)$; jika lebih panjang di-crop acak, jika lebih pendek di-pad dengan nilai terakhir.
- **Fitur:** 40 fitur dan sudut dihitung ulang dari sinyal teraugmentasi (`features_torch`), standardisasi memakai statistik train TANPA augmentasi. Label smoothing 0,1 pada CE yang dijumlah.

### D32. Fitur di GPU
- **Keputusan:** `features_torch` menghitung dalam float64. Tepi bin histogram (`linspace`) dihitung di CPU: di GPU satu tepi yang hampir nol (pembatalan, ±1e-10) bisa berbeda di bit terakhir sehingga sampel yang tepat di tepi pindah bin (selisih 0,14 pada 1 jendela P W=50 sebelum perbaikan). Setelah perbaikan selisih maksimum ≈ 1e-15 di seluruh data C (train+test) dan P W=50 (gate < 1e-5).

### D33. Evaluasi CV
- **Keputusan:** fold yang ditahan dievaluasi tiap 1000 iterasi hanya untuk kurva (tidak dipakai memilih apa pun); metrik CV = iterasi terakhir. Fold tidak sama besar (1788/1409/1409/1356/1390 jendela) karena jumlah jendela per subjek berbeda; mean ± std dihitung atas 5 akurasi fold (bobot sama), akurasi gabungan juga dilaporkan.
- **Smoke test:** ms/iter dari 2000 iterasi termasuk evaluasi dan autotuning cuDNN, jadi hanya estimasi kasar (A3 4,0 vs A3h 8,5 ms/iter padahal arsitekturnya sama).

### D34. Training paralel (beberapa proses di satu GPU)
- **Pengukuran** (`python -m src.run_phase2 --suite throughput`, 3000 iterasi per proses, ms/iter diukur setelah 200 iterasi pemanasan; `results/phase2/throughput.json`, `throughput_extra.json`). Run per jam (50k iterasi) dengan 1/2/3 proses serentak:

  | Kandidat | 1 proses | 2 proses | 3 proses |
  |---|---|---|---|
  | A1 (kecil, conv tunggal) | 19,9 | 25,5 | **26,5** |
  | A4 (augmentasi, terikat CPU) | 6,9 | 12,1 | **12,4** |
  | A3d (besar, 2 blok MS-SE) | **6,6** | 4,8 | 4,7 |
  | A0 (M0, FC 6,5 M) | **13,7** | 11,8 | – |
  | A3 (MS-SE) | **19,2** | 16,5 | – |
  | A5 (BiGRU) | **14,7** | 13,0 | – |

  Suhu maksimum 86 °C (lihat catatan suhu di bawah), memori GPU cukup (< 3,1 GB di semua pengukuran kecuali satu sampel 5,9 GB saat A4 k=2, kemungkinan alokasi sementara cuDNN).
- **Keputusan:** 3 worker. Run "berbagi" (M1, M2, M2-lite, dan semua run berargumentasi) berjalan paralel; run "eksklusif" (M0, M3 termasuk A3h, M3+residual, end-to-end) berjalan sendirian: worker yang mengambilnya memasang kunci `_exclusive.lock` dan menunggu run lain selesai (`results/phase2/parallel_policy.json`). M2 dan M2-lite tidak diukur terpisah dan diperlakukan seperti A1 (tipe arsitektur sama).
- **Catatan suhu selama Tahap A:** sejak 10 menit pertama `sw_thermal_slowdown` terbaca **Active** di ±86 °C, termasuk saat run eksklusif berjalan sendirian; clock SM 1860–1950 MHz (vs ±1990–2030 MHz tanpa throttling, turun ≤ 7%). Filter throttling di pengukuran throughput awalnya salah (string "Not Active" ikut terhitung), jadi pengukuran tidak membuktikan tidak ada throttling. Karena penurunan clock kecil dan juga terjadi pada 1 proses (suhu target laptop), 3 worker dipertahankan; suhu tercatat tiap 10 menit di `logs/phase2_gpu.log`.
- **Yang tidak berubah:** matematika training, seed, urutan batch, dan resep tiap run sama persis dengan run berurutan; hanya penjadwalan yang berbeda. Urutan tetap fold demi fold (worker mengambil run menurut urutan daftar). Runner bisa dilanjutkan: run yang sudah punya JSON hasil dilewati, klaim basi dihapus saat start.
### D35. Aturan pemecah seri pada aturan 1-SE
- **Masalah:** implementasi pertama memilih kandidat setara dengan urutan leksikografis (parameter dulu, lalu latensi). Hasilnya A5 (BiGRU, 432 rb parameter) terpilih, padahal latensi CPU-nya ±9× A1 dan arsitekturnya paling rumit. Ini tidak sesuai maksud rencana kerja ("paling sederhana/ringan, parameter dan latensi lebih kecil").
- **Keputusan:** "paling ringan" = **FLOP per jendela paling sedikit** (dibulatkan ke 0,1 MFLOP, sehingga beda beberapa fitur input tidak dihitung), lalu **parameter paling sedikit**. FLOP dipakai sebagai pengganti latensi karena deterministik; latensi CPU terukur sangat berderau (diukur saat GPU sedang training) dan hanya dilaporkan sebagai informasi.
- **Catatan kejujuran:** aturan ini ditetapkan **setelah** melihat tabel CV tahap A (masih tanpa test). Dengan aturan lama pilihan tahap A = A5, dengan aturan baru = A1. Keduanya dilaporkan di notebook 03.
- **Hasil tahap A:** terbaik A5 95,80 ± 2,78 (SE 1,24), ambang 94,55; setara: A5, A4, A2b, A1, A4n, A3d, A0; pilihan = **A1** (5,71 MFLOP, 468.554 parameter; A2b 5,73 MFLOP seri, kalah di parameter).

### D36. Putaran penyempurnaan
- **Kandidat:** dua teratas menurut rata-rata CV tahap A: A5 (95,80) dan A4 (95,54).
- **8 konfigurasi** (anggaran maksimum): A5 dan A4 masing-masing 30k iterasi, 100k iterasi, lr 1e-3; A4 lr 2,5e-4; kombinasi A5 + augmentasi A4 (+ label smoothing 0,1). Alasan: kurva CV fold yang ditahan datar sejak ±10k iterasi, jadi panjang training diuji ke dua arah; augmentasi adalah komponen yang paling membantu di tahap A (A4 vs A3: +1,36 poin), sehingga ditambahkan ke A5. lr 2,5e-4 hanya untuk A4 karena run teraugmentasi paling berderau (batas 8 konfigurasi).
- **Seleksi final:** aturan 1-SE yang sama (D35) atas **semua** konfigurasi yang dievaluasi lewat CV (10 kandidat tahap A + 8 konfigurasi penyempurnaan), sehingga kandidat sederhana dari tahap A tetap bisa menang bila penyempurnaan tidak memberi peningkatan yang melampaui 1 SE.
### D37. Pemecah seri terakhir dan model final
- **Situasi:** setelah penyempurnaan, aturan 1-SE atas 18 konfigurasi menyisakan tiga konfigurasi setara yang arsitekturnya sama (A5 dengan 30k, 50k, 100k iterasi). FLOP dan parameter seri, jadi aturan D35 tidak bisa memutuskan.
- **Keputusan:** jika biaya model identik, pilih rata-rata CV tertinggi → **A5_it100k** (96,61 ± 1,88). Panjang training tidak mengubah ukuran/latensi model yang dipakai; 100k juga resep M0, sehingga M0 fase 1 bisa dipakai ulang tanpa run tambahan. Aturan ini juga ditetapkan setelah melihat tabel CV (tanpa test) dan sudah tercantum di `FINAL_MODEL.md` sebelum Tahap B.
- **Catatan:** selisih berpasangan per fold A5_it100k − A0 = +1,60 poin rata-rata, tetapi berkisar −2,34 s.d. +7,17 (1 seed per fold). Bukti CV bahwa model final lebih baik dari M0 lemah; ini dicatat sebelum test dilihat.
- **Rantai ablasi Tahap B:** M1 → M2 → M3 → final (M3e2e), resep sama (100k, lr 5e-4), 5 seed; M0 = `C_correct_w128_s0..4` dipakai ulang (resep identik).
### D38. Analisis post-hoc penjelas (setelah test)
- **Situasi:** setelah Tahap B, ditambahkan analisis untuk *menjelaskan* hasil: (a) final tanpa aliran gravitasi, (b) final tanpa BiGRU ([GAP, GMP] langsung setelah MaxPool), (c) final + 40 fitur statistik; analisis per subjek test; jendela 1 s dengan gravitasi kausal.
- **Keputusan:** semuanya diberi label **"post-hoc explanatory"** (run ID `H_*`, `results/phase2/posthoc_runs.json`, `results/posthoc_*.csv`, notebook 04 bagian 12). Protokol dan resep identik dengan Tahap B (protokol C, 5 seed, 100k iterasi, iterasi terakhir; W = 50: dataset P, 3 seed). Model final, resepnya, dan semua angka Tahap B **tidak diubah**. Hasil post-hoc tidak dipakai untuk memilih model apa pun.
- **Uji:** paired t-test per seed terhadap final dan terhadap M0, ditambah McNemar per seed. Per subjek: Wilcoxon signed-rank (exact) atas 9 subjek test, rata-rata 5 seed; unit replikasinya subjek, bukan jendela.
- **Koreksi tafsiran:** dugaan di diskusi Tahap B bahwa galat Walking→Downstairs muncul karena fitur amplitudo hilang **tidak didukung** (ablasi c), dan galat itu hampir seluruhnya berasal dari subjek 10. Diskusi notebook 04 §11 diberi catatan post-hoc; teks aslinya tetap.

### D39. Gravitasi kausal untuk jendela 1 s (kontrol post-hoc)
- **Masalah:** pada dataset P, gravitasi (D29) diestimasi dengan Butterworth orde 3, 0,3 Hz, **zero-phase** (`sosfiltfilt`) atas seluruh rekaman. Estimasi gravitasi untuk sebuah jendela dengan demikian ikut memakai sampel *sesudah* jendela itu.
- **Keputusan:** opsi `PConfig.gravity="causal"` / `load_P9(causal=True)`. Filter yang sama diterapkan **satu arah** (`sosfilt`), dengan state awal = steady state sampel pertama rekaman (`sosfilt_zi` × sampel pertama). Gravitasi pada waktu t hanya bergantung pada sampel ≤ t. Diverifikasi di `results/phase2/gates_posthoc.json`: hasil filter pada rekaman yang dipotong tepat setelah t identik (selisih 0); segmentasi, label, dan `total_acc` identik dengan versi zero-phase.
- **Keterbatasan:**
  1. Filter kausal tetap memakai sampel *sebelum* jendela (konstanta waktu beberapa detik), sedangkan M0 hanya melihat jendela 1 s itu sendiri. Ini adil untuk sistem streaming real-time (masa lalu tersedia), tetapi bukan perbandingan "hanya satu jendela".
  2. Filter satu arah tertinggal (phase lag) setelah perubahan postur.
  3. Untuk W = 128, `body_acc` resmi dibuat offline oleh penyusun dataset (non-kausal) dan tidak diubah.

### D40. Pengukuran ulang latensi dalam satu sesi
- **Masalah:** latensi CPU model kecil (< 1 ms) berbeda hingga ±50 % antar sesi benchmark di laptop ini (status daya/boost CPU). Contoh: M0 0,34 ms di sesi Tahap B dan 0,53 ms setelah run post-hoc; dua pengukuran pertama varian post-hoc tepat setelah training juga tidak konsisten (2,0 vs 3,1 ms).
- **Keputusan:** semua model (M0, M1, M2, M3, final, dan ketiga ablasi) diukur ulang **bersama dalam satu sesi**, dua putaran berturut-turut, dengan laptop terhubung ke listrik AC dan GPU idle. Yang dilaporkan adalah putaran kedua (`results/phase2/timing_*.json`, `results/proposed_efficiency.csv`).
- **Dampak:** model GRU stabil di ±3,1–3,3 ms. Rasio CPU final/M0 menjadi ±6× (sebelumnya ±10×). Kesimpulan kualitatifnya tetap: parameter dan FLOP lebih kecil, latensi batch-1 lebih tinggi karena BiGRU, tetapi masih jauh di bawah anggaran real-time. Angka di README diperbarui.

### D41. Angka utama jendela 1 s = gravitasi kausal
- **Situasi:** run W = 50 yang direncanakan sebelum test (`B_final_P50_s*`) memakai pemisahan gravitasi zero-phase, sehingga ikut memakai sampel sesudah jendela. Kontrol kausal (`H_final_P50causal_s*`, D39) ditambahkan setelah test.
- **Keputusan (dari pemilik proyek):** untuk jendela 1 s, angka utama di README dan notebook 04 (§9 dan diskusi §11) adalah hasil **kausal**, 95,91 ± 0,20 (iterasi terakhir) / 96,30 ± 0,16 (max-over-test). Hasil zero-phase (96,20 ± 0,74 / 96,26 ± 0,76) tetap ditampilkan sebagai catatan.
- **Alasan:** pengaturan kausal adalah yang adil untuk klaim real-time. Arsitektur dan resep model final tidak berubah; yang berbeda hanya pra-pemrosesan dataset P.
- **Transparansi:** pilihan ini dibuat setelah kedua hasil terlihat. Hasil kausal sedikit lebih rendah di iterasi terakhir (−0,29) dan setara di max-over-test (+0,04), jadi pilihan ini tidak menguntungkan model usulan.
- **Penomoran:** notebook 04 kini memiliki bagian "Core implementation" (§2). Bagian lain bergeser satu nomor: hasil utama §3, jendela 1 s §9, diskusi §11, post-hoc §12.
