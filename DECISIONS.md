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
- **Keputusan:** histogram 10 bin dibagi panjang jendela N, seperti di paper/PLAN.
- **Alasan:** di MATLAB `Extract_basic_features` dipanggil dengan vektor BARIS, sehingga `n = size(x,1) = 1` dan histogram yang ditulis sebenarnya hitungan mentah. Karena semua fitur di-z-score setelahnya, faktor skala konstan tidak mengubah input model sama sekali. Dicatat sebagai temuan kecil.
- **Alternatif:** tanpa pembagian (hasil identik setelah z-score).

### D6. Histogram jendela konstan (min == max)
- **Keputusan:** semua sampel masuk bin indeks 5 (0-based, bin ke-6 dari 10), nilai = 1 setelah dibagi N.
- **Alasan:** `hist` MATLAB melebarkan rentang menjadi `[v - floor(10/2) - 0.5, v + ceil(10/2) - 0.5]` sehingga nilai jatuh di bin ke-6. Kasus ini praktis tidak terjadi pada data nyata.
- **Alternatif:** bin ke-5 (indeks 4).

### D7. Batas bin histogram
- **Keputusan:** aritmetika identik dengan jalur cepat `np.histogram(range=(min,max))` (termasuk koreksi tepi). MATLAB `hist` memakai titik tengah bin; perbedaan hanya mungkin untuk sampel yang tepat berada di tepi bin.
- **Alasan:** PLAN §3.1 menetapkan `np.histogram`.

## Model / training

### D8. Padding SAME dibuat eksplisit
- **Keputusan:** konvolusi memakai `F.pad(x, (7, 8))` + `Conv1d(padding=0)`; max-pool SAME untuk W=50 memakai pad (1, 1) (TF: total pad 2, dibagi kiri 1 / kanan 1) → 13 langkah waktu, flatten 13×196 = 2548.
- **Alasan:** meniru TF secara persis; kesetaraan dengan `padding='same'` PyTorch diverifikasi di `src/checks.py`. Karena keluaran ReLU ≥ 0, padding nol pada max-pool setara dengan TF yang mengabaikan padding. `ceil_mode=True` PyTorch akan menaruh padding di kanan saja (beda dari TF).

### D9. Urutan flatten mengikuti TF (NHWC)
- **Keputusan:** setelah pooling, tensor (B,196,32) di-permute ke (B,32,196) sebelum flatten.
- **Alasan:** TF meratakan `h_pool1` berbentuk (B,1,32,196) dengan filter sebagai sumbu tercepat. Secara matematis tidak berpengaruh (FC penuh), tetapi menjaga kesetaraan bobot dengan kode asli.

### D10. Loss memakai `F.cross_entropy(reduction='sum')`
- **Keputusan:** sesuai PLAN. Kode asli menghitung `-sum(y*log(clip(softmax,1e-10,1)))`; klip 1e-10 hanya berpengaruh bila probabilitas kelas benar < 1e-10 (gradien jadi nol di TF). Perbedaan dianggap dapat diabaikan.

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
- **Keputusan:** satu proses training pada satu waktu (`scripts/run_pipeline.ps1`: MAIN → ablation 1–3 → ablation 4–5 → benchmark).
- **Alasan:** dua proses paralel di GPU yang sama (WDDM) memberi ~20 ms/iter per proses, lebih lambat dari dua run berurutan. Urutan ini juga sesuai prioritas PLAN §6 (butir 1–3 dulu karena estimasi ablation > 6 jam akibat throttling).

### D15. Latensi CPU diukur dengan flush-to-zero (FTZ) subnormal
- **Keputusan:** `src/benchmark.py` mengukur CPU dua kali: `cpu` (default) dan `cpu_ftz` (`torch.set_flush_denormal(True)`); tabel utama memakai `cpu_ftz`, angka tanpa FTZ tetap dilaporkan.
- **Alasan:** benchmark pertama memberi latensi CPU yang berbeda hingga 10× untuk arsitektur yang sama (1,0 / 6,1 / 10,7 ms). Penyebabnya: L2 pada FC1 + dropout 95% membuat banyak bobot FC1 meluruh ke rentang *subnormal* float32 (1,2% bobot di P_author_w128_s0, 12% di C_correct_w128_s0, 35% di C_acc_only_s0), dan aritmetika subnormal sangat lambat di CPU x86. Dengan FTZ semua model ±0,3 ms. FTZ adalah praktik deployment standar dan tidak mengubah prediksi secara berarti (nilai < 1,2e-38).
- **Alternatif:** melaporkan angka tanpa FTZ saja (menyesatkan: mengukur artefak numerik, bukan model).

### D16. GPU benchmark memakai FP32 matmul
- **Keputusan:** saat benchmark, `allow_tf32` untuk matmul dibiarkan default PyTorch (False); konvolusi cuDNN default TF32. Benchmark dijalankan setelah semua training selesai (GPU idle).

### D17. Baris "CNN+stat+centering" pada ablation Tabel 5, dropout, dan acc-only memakai ulang run MAIN `C_correct_w128` seed 0–2
- **Alasan:** konfigurasi identik (PLAN §6 butir 3); hanya seed 0–2 yang dipakai agar setara dengan 3 seed ablation. Angka MAIN 5-seed (97,23 ± 0,33) sedikit berbeda dari versi 3-seed (97,17 ± 0,39).

### D18. Folder tambahan `scripts/`
- **Keputusan:** `scripts/run_pipeline.ps1` (urutan run yang benar-benar dipakai), `scripts/build_nb01.py`/`build_nb02.py` (membangkitkan notebook), `scripts/nb0*_discussion.md` (teks diskusi yang disisipkan ke notebook).
- **Alasan:** notebook dibangkitkan ulang dari skrip supaya narasi dan kode tetap sinkron; notebook hasil eksekusi tetap disimpan dengan output.

### D19. PDF tidak di-commit
- **Keputusan:** `*.pdf` ditambahkan ke `.gitignore` (paper Ignatov dan panduan tugas tetap ada di folder lokal, tidak dihapus).
- **Alasan:** paper berhak cipta (Elsevier) dan repo direncanakan menjadi repo GitHub untuk pengumpulan (fase 6); README cukup mencantumkan DOI.
- **Alternatif:** commit PDF bila repo tetap privat.
