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