# Tugas Besar UAS Pembelajaran Mendalam — Replikasi Ignatov (2018) dan Metode Usulan untuk HAR di UCI HAR

> **Run All aman (hanya membaca results/, ±beberapa menit). JANGAN set RETRAIN=True: melatih ulang semua run memakan ±12+ jam GPU.**
>
> Keempat notebook dapat dijalankan dengan *Run All* tanpa dataset, tanpa checkpoint, dan tanpa GPU: semua tabel dan figur dibangun ulang dari `results/`. Jika folder `data/` tidak ada, sel yang memuat dataset dilewati dan hasil gate check yang tersimpan (`results/gate_checks.json`) ditampilkan sebagai gantinya.

Tugas Besar mata kuliah Pembelajaran Mendalam untuk Teknik Elektro (S2, Telkom University), kelompok 10. Proyek ini terdiri atas dua fase:

| Fase | Isi | Status |
|---|---|---|
| 1 | Replikasi CNN Ignatov (2018) di UCI HAR (PyTorch), termasuk ablasi dan analisis CNN paper | ✅ selesai |
| 2 | Metode usulan (seleksi via CV per subjek, konfirmasi di test resmi), dibandingkan dengan replikasi | ✅ selesai |

Metrik yang dilaporkan: akurasi, F1 per kelas (dan macro-F1), serta waktu inferensi. Setiap keputusan implementasi yang tidak trivial dicatat di [`DECISIONS.md`](DECISIONS.md).

## Dokumen

| File | Isi |
|---|---|
| [`report/Laporan_IEEE_Kelompok10.pdf`](report/Laporan_IEEE_Kelompok10.pdf) · [`.docx`](report/Laporan_IEEE_Kelompok10.docx) | Laporan akhir (template IEEE conference, bahasa Inggris) |
| [`report/Perbandingan_Paper_UCI_HAR.pdf`](report/Perbandingan_Paper_UCI_HAR.pdf) · [`.docx`](report/Perbandingan_Paper_UCI_HAR.docx) | Perbandingan hasil dengan 9 paper 2023–2026 yang memakai UCI HAR |

---

## Fase 1 — Replikasi Ignatov (2018) (selesai)

> A. Ignatov, "Real-time human activity recognition from accelerometer data using Convolutional Neural Networks," *Applied Soft Computing*, vol. 62, pp. 915–922, 2018. doi:10.1016/j.asoc.2017.09.027

Re-implementasi PyTorch dari kode resmi penulis (TensorFlow 1). Evaluasi dilakukan dengan dua protokol (lihat [Protocols](#protocols)): **P** setia pada paper (data dan kode penulis, akurasi maksimum atas evaluasi test) dan **C** bersih (data resmi, seleksi checkpoint via subjek validasi).

### Ringkasan hasil

| Eksperimen (UCI HAR) | Paper | Replikasi ini |
|---|---|---|
| Akurasi, jendela 128, protokol P (max-over-test, 3 seed) | 97,63 | **97,44 ± 0,18** |
| — sama, model di iterasi terakhir | – | 96,65 ± 0,08 |
| Akurasi, protokol C bersih (val terbaik, 5 seed) | – | **97,23 ± 0,33** |
| Akurasi, jendela 50 (P, max-over-test, 3 seed) | 94,35 | 94,19 ± 0,16 |
| 10-fold CV per subjek (P, max-over-test) | 97,47 ± 1,17 | 97,05 ± 2,01 |
| Tabel 5 (pra-pemrosesan × fitur statistik, P) | 6 varian | 5 dari 6 dalam 0,6 poin; korelasi peringkat ρ = 0,83 |
| Throughput GPU (seluruh test set satu batch) | ≈149.600 segmen/s (Titan X) | ≈210.000 segmen/s (RTX 3060 Laptop) |
| Latensi per jendela (batch 1) | – | ≈0,3 ms model saja; ≈0,75 ms end-to-end (CPU/GPU) (sesi pengukuran Fase 1; untuk perbandingan antar-model pakai tabel Fase 2) |

Temuan utama:
- Replikasi berhasil (−0,19 poin dari paper di protokol paper). Kelemahan yang sama dengan paper: Sitting ↔ Standing.
- Angka paper optimistis ±0,8 poin karena checkpoint dipilih dari test set (97,44 − 96,65 = 0,79 di protokol yang sama).
- Kode penulis memakai `keep_prob = 0.05` (95% unit dibuang), bukan *dropout rate* 0,05 seperti di teks. Kode juga memakai 6 kanal (akselerometer + giroskop) dan memiliki bug *reshape* layout input (efeknya pada akurasi setara noise).
- Gambar 3–6 dan klaim teks §4.3 tereproduksi. Tiny CNN (73 ribu parameter, paper 96,62%) hanya tereproduksi jika dropout dilonggarkan untuk lapisan FC sempit (96,39% dengan `keep_prob` 0,5; DECISIONS D28).

Detail lengkap, tabel, dan figur ada di notebook `01_replikasi_ignatov.ipynb` (replikasi utama) dan `02_ablasi_replikasi.ipynb` (ablasi, 10-fold CV, analisis CNN), serta di `results/`.

### Repository layout

```
src/
  data.py            dataset P (author's raw data, run_UCI.m segmentation) and C (official Inertial Signals)
  features.py        40 statistical features (Extract_basic_features.m), z-scoring
  models.py          IgnatovCNN (+ the author's input-layout reshape, TF "SAME" padding)
  train.py           training loop faithful to cnn_uci.py (sum CE + L2 on FC1, Adam, 100k iters, batch 200 with replacement)
  metrics.py         accuracy, per-class F1/recall, confusion matrix, timing helpers
  run_experiments.py MAIN, ABLATION and PHASE1_EXTRA suites (CLI; --cheapest_first, --list, --group)
  benchmark.py       latency (batch=1, CPU/GPU, model-only and end-to-end) and GPU throughput
  checks.py          gate checks (window counts, shapes, parameter count, padding, layout)
  report.py          tables / figures for the notebooks
notebooks/
  01_replikasi_ignatov.ipynb   main replication (protocols P and C)
  02_ablasi_replikasi.ipynb    ablations (layout bug, W=50 + per class, Table 5 under P and C, dropout, accelerometer only,
                               10-fold subject CV, CNN analysis of paper Sec. 4.3 / Figs. 3-6)
  03_seleksi_metode_usulan.ipynb  phase 2 stage A: subject-wise CV of 10 candidates, refinement, 1-SE selection
  04_konfirmasi_test.ipynb        phase 2 stage B: official test, ablation chain, significance, efficiency
results/             per-run JSON (config, curves, metrics, test predictions), CSV tables (UTF-8 with BOM), figures/, timing_*.json
checkpoints/         (git-ignored) best and last weights of every run
data/                (git-ignored) datasets, see below
```

### Setup (Windows 11, conda, NVIDIA GPU)

```powershell
conda create -n tubes-har python=3.11 -c conda-forge --override-channels -y
conda run -n tubes-har pip install torch --index-url https://download.pytorch.org/whl/cu134
conda run -n tubes-har pip install -r requirements.txt
conda run -n tubes-har python -m ipykernel install --user --name tubes-har --display-name "Python (tubes-har)"
conda run -n tubes-har python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Versions used for the reported results: Python 3.11, PyTorch 2.15.0 (CUDA 13.4), NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 (see `requirements.txt`). Hardware: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB).

### Data

The datasets are only needed to retrain or to re-run the dataset cells of notebook 01; the notebooks run without them.

1. **UCI HAR Dataset** (official): download "Human Activity Recognition Using Smartphones" from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/240), unzip it and the inner `UCI HAR Dataset.zip` into `data/uci_har/` so that `data/uci_har/UCI HAR Dataset/train/Inertial Signals/` exists.
2. **Raw recordings used by the author** (protocol P): `git clone https://github.com/aiff22/HAR data/aiff22_HAR`, then unzip `data/aiff22_HAR/data_processing/datasets.zip` and move `datasets/uci_raw_data/` to `data/uci_raw/uci_raw_data/` (files `labels.txt`, `acc_expXX_userYY.txt`, `gyro_expXX_userYY.txt`; these are the raw HAPT recordings of the same 30 subjects).

```powershell
mkdir data\uci_har, data\uci_raw
Expand-Archive "human+activity+recognition+using+smartphones.zip" data\uci_har\outer
Expand-Archive "data\uci_har\outer\UCI HAR Dataset.zip" data\uci_har
git clone https://github.com/aiff22/HAR data\aiff22_HAR
Expand-Archive data\aiff22_HAR\data_processing\datasets.zip data\uci_raw\_tmp
Move-Item data\uci_raw\_tmp\datasets\uci_raw_data data\uci_raw\uci_raw_data
```

Pre-processed arrays are cached in `data/cache/` on first use.

### Running

```powershell
conda activate tubes-har
python -m src.checks                                   # gate checks -> results/gate_checks.json
python -m src.run_experiments --suite main --quick     # 2000-iteration smoke test (results/quick/, git-ignored)
python -m src.run_experiments --suite main             # 8 runs x 100k iterations
python -m src.run_experiments --suite ablation         # 27 runs (use --group 1,2,3 to prioritise)
python -m src.run_experiments --suite phase1_extra --cheapest_first   # 57 runs: Table 5-P, 10-fold CV, CNN analysis
python -m src.run_experiments --suite phase1_extra --group cv10 --list # show runs of one group with params / MACs
python -m src.benchmark --runs P_author_w128_s0 C_correct_w128_s0
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\01_replikasi_ignatov.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\02_ablasi_replikasi.ipynb
```

PHASE1_EXTRA groups (complementary phase-1 replication experiments; `--group`, comma-separated): `t5p` (Table 5 under protocol P, 5 variants x 3 seeds), `cv10` (10-fold subject-wise CV on the 30 subjects of dataset P, fold *f* = subjects {f+1, f+11, f+21}), `core` (tiny CNN x 3 seeds, keep_prob sweep), `full` (filters / hidden neurons / kernel sweeps, +1 conv, +1 FC, tanh, sigmoid), `diag` (narrow FC nets with keep_prob 0.5 / 1.0, DECISIONS D28). All use the protocol-P recipe; the run IDs are listed in `src/run_experiments.py`.

To retrain, the `python -m src.run_experiments` commands above are all that is needed; runs are executed one after another and finished runs are skipped (delete `results/<run_id>.json` or pass `--force` to retrain). The notebooks only read `results/` when `RETRAIN = False` (default). **Do not set `RETRAIN = True`** unless you really want to retrain every run inside the notebook (±12+ GPU hours; requires `data/`).

The phase-1 extra suite took 7 h 53 min for the first 53 runs (+ ~16 min for the 4 `diag` runs) (3.6-23 min each; the GPU ran at 86-88 °C with software thermal slowdown the whole time). Training time: ~5.5 ms/iteration on a cool RTX 3060 Laptop GPU (≈9 min per 100k-iteration run); under sustained load the laptop GPU throttled thermally to ~22 ms/iteration (≈38 min per run).

### Protocols

* **P (paper-faithful):** author's raw data and segmentation (train 7406 / test 2993 windows, test users 2, 4, 9, 10, 12, 13, 18, 20, 24), signals rounded to 4 significant digits like the author's CSV files, author's input layout, test features standardised with test statistics (as in the code), accuracy reported as the **maximum over the 101 test evaluations** (as in the paper) and at the last iteration; seeds 0–2.
* **C (clean):** official `Inertial Signals` (`total_acc` + `body_gyro`, train 7352 / test 2947), correct (time × channel) layout, features standardised with train statistics, validation subjects {1, 11, 21, 30}, checkpoint chosen by validation accuracy, test evaluated once; seeds 0–4.

### Differences from the original TF1 code

| Aspect | Original (`cnn_uci.py`, TF1) | This repo (PyTorch) |
|---|---|---|
| Framework | TensorFlow 1 (FP32 on Maxwell Titan X) | PyTorch 2.15, TF32 matmul/conv on Ampere (see DECISIONS D13) |
| Conv padding | `SAME` (7 left / 8 right) | explicit `F.pad(7, 8)` + `Conv1d(padding=0)` (verified equal) |
| Loss | `-sum(y log clip(softmax, 1e-10, 1))` | `cross_entropy(reduction='sum')` (no clipping) |
| Dropout | `tf.nn.dropout(keep_prob=0.05)` | `nn.Dropout(p=0.95)` (same scaling 1/0.05) |
| Input layout | `tf.reshape(flat, [-1,1,128,6])` (bug) | `layout="author"` reproduces it; `layout="correct"` fixes it |
| Model selection | prints the max test accuracy | P: max-over-test + last; C: best validation |
| Batch sampling | `np.random.randint` (with replacement) | `torch.randint` on GPU (with replacement) |
| Features | MATLAB, written with 5 significant digits | NumPy port (vectorised), rounded to 5 significant digits for P |

---

## Fase 2 — Metode usulan

Seleksi dilakukan **tanpa menyentuh test set**: 10 kandidat dievaluasi dengan 5-fold CV per subjek pada 21 subjek train resmi (Tahap A), disempurnakan satu putaran (8 konfigurasi), lalu dipilih dengan aturan 1-SE. Spesifikasi model final dibekukan di [`FINAL_MODEL.md`](FINAL_MODEL.md) dan di-commit **sebelum** evaluasi test (Tahap B). Keputusan D29–D37 ada di `DECISIONS.md`.

**Model final (`A5_it100k`, arsitektur `M3e2e`):** konvolusi multi-skala (k = 4/16/32) + squeeze-excitation pada `body_acc` + giroskop, BiGRU, pooling [mean, max], aliran gravitasi terpisah (tidak di-centering), head M0 (FC 1024, dropout 0,95); **tanpa** 40 fitur statistik. 432.318 parameter (M0: 6,49 juta), resep M0 (Adam 5e-4, 100k iterasi).

| Tahap B, test resmi (protokol C, 5 seed, iterasi terakhir) | Akurasi | Macro F1 | Params | MFLOP | Latensi CPU (model) |
|---|---|---|---|---|---|
| M0 Ignatov (Fase 1) | 96,80 ± 0,27 | 96,77 | 6.489.674 | 17,8 | 0,53 ms |
| M1 = M0 + [GAP, GMP] | 96,54 ± 0,32 | 96,56 | 468.554 | 5,7 | 0,34 ms |
| M2 = M1 + aliran gravitasi | 96,28 ± 0,51 | 96,31 | 505.962 | 6,2 | 0,48 ms |
| M3 = M2 + multi-skala + SE | 96,02 ± 0,19 | 96,00 | 508.350 | 6,5 | 0,77 ms |
| **Final (M3 end-to-end + BiGRU)** | **97,16 ± 0,24** | **97,12** | 432.318 | 12,4 | 3,23 ms |

- Final vs M0: +0,36 poin, lebih baik di kelima seed (paired t-test p = 0,002), tetapi McNemar per seed tidak signifikan (p = 0,19–0,67). Peningkatannya konsisten tetapi kecil.
- Galat Sitting→Standing turun 9,5 % → 6,5 %, Standing→Sitting 2,7 % → 0,9 %; Walking→Downstairs naik 2,0 % → 4,9 %.
- BiGRU membuat latensi batch-1 lebih tinggi meski FLOP lebih kecil (tetap jauh di bawah 1 jendela per 1,28 s).
- **Catatan latensi:** angka latensi Fase 1 (≈0,33 ms untuk M0) dan tabel Fase 2 (M0 0,53 ms) berasal dari **sesi pengukuran berbeda**. Latensi CPU di bawah 1 ms di laptop ini bisa berubah hingga ±50 % antar sesi. **Acuan perbandingan antar-model adalah tabel Fase 2**, karena semua model di tabel itu diukur bersama dalam satu sesi (DECISIONS D40).
- Jendela 1 s (dataset P, W = 50), gravitasi dipisah secara **kausal** (filter satu arah; angka utama, D41): **95,91 ± 0,20** (iterasi terakhir) / 96,30 ± 0,16 (max-over-test) vs M0 93,71 ± 0,20 / 94,19 ± 0,16 (paper 94,35). *Catatan:* run yang direncanakan sebelum test memakai filter zero-phase non-kausal (juga memakai sampel sesudah jendela): 96,20 ± 0,74 / 96,26 ± 0,76.

**Analisis post-hoc penjelas** (setelah test, tidak mengubah model final; notebook 04 bagian 12, `results/posthoc_*.csv`, DECISIONS D38–D40):

| Post-hoc explanatory (protokol C, 5 seed) | Akurasi | Δ vs final (p) | Δ vs M0 (p) | Sit→Stand | Latensi CPU |
|---|---|---|---|---|---|
| (a) final tanpa aliran gravitasi | 93,92 ± 2,08 | −3,24 (0,018) | −2,88 (0,024) | 5,2 % | 3,14 ms |
| (b) final tanpa BiGRU | 95,79 ± 0,58 | −1,36 (0,006) | −1,00 (0,011) | 12,6 % | 0,73 ms |
| (c) final + 40 fitur statistik | 96,47 ± 0,25 | −0,69 (0,007) | −0,33 (0,071) | 7,7 % | 3,30 ms |

- Aliran gravitasi wajib (tanpa itu Lying rusak, F1 99,6 → 90,9); BiGRU yang memberi perbaikan Sitting/Standing; 40 fitur statistik tidak membantu lagi.
- Per subjek test: final lebih baik di 6 dari 9 subjek (median +0,27 poin), Wilcoxon p = 0,195. Peningkatan konsisten antar-seed, tetapi belum terbukti antar-orang. Hampir semua galat Walking→Downstairs berasal dari subjek 10.
- Kontrol kausal vs non-kausal (jendela 1 s): filter zero-phase hanya menjelaskan ±0,3 poin. Keterbatasan filter kausal (memakai masa lalu sebelum jendela, phase lag setelah transisi postur): D39.

Notebook: `03_seleksi_metode_usulan.ipynb` (Tahap A, CV, seleksi) dan `04_konfirmasi_test.ipynb` (implementasi inti model final, Tahap B, ablasi, signifikansi, efisiensi, analisis post-hoc). Tabel: `results/cv_candidates.csv`, `cv_refinement.csv`, `proposed_*.csv`; run per-JSON di `results/phase2/`.

### Kode fase 2 dan cara menjalankan

```
src/
  cv.py               5-fold CV per subjek (21 subjek train), agregasi, aturan 1-SE
  models_proposed.py  M1, M2, M2lite, M3, M3res, M3e2e (ProposedNet) + ARCH registry
  features_torch.py   40 fitur + fitur gravitasi di GPU (setara NumPy < 1e-5)
  augment.py          scaling, time-warp, jitter (konsisten untuk total/body)
  train_proposed.py   loop training fase 2 (resep M0; data cv / C / P)
  run_phase2.py       runner bisa-dilanjutkan, paralel dengan claim file (suite stageA / refine / stageB)
  gates_phase2.py     gate check fase 2 -> results/phase2/gates.json
  benchmark_phase2.py latensi, throughput, FLOP -> results/phase2/timing_*.json
  report_phase2.py    tabel / figur notebook 03-04
```

```powershell
python -m src.gates_phase2
python -m src.run_phase2 --suite stageA --workers 3     # 50 run CV (±3,5 jam di RTX 3060 Laptop)
python -m src.run_phase2 --suite refine --workers 3     # 40 run penyempurnaan (±3,6 jam)
python -m src.run_phase2 --suite stageB --workers 3     # 24 run test (±2,8 jam)
python -m src.gates_phase2 posthoc                     # gate analisis post-hoc -> results/phase2/gates_posthoc.json
python -m src.run_phase2 --suite posthoc --workers 3    # 18 run post-hoc penjelas (±2,3 jam)
python -m src.benchmark_phase2 --models M0 B_M1 B_M2 B_M3 B_final H_nograv H_nornn H_f40
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\03_seleksi_metode_usulan.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\04_konfirmasi_test.ipynb
```

Run yang sudah punya hasil di `results/phase2/` dilewati. Paralelisme hanya mengubah urutan eksekusi, bukan matematika training atau seed (pengukuran throughput: DECISIONS D34). Perbandingan dengan paper 2023–2026 ditempatkan di laporan.

---
## Menjalankan di Google Colab

1. Buka notebook dari GitHub di Colab (*File → Open notebook → GitHub*, tempel URL repositori ini, lalu pilih salah satu notebook di `notebooks/`).
2. Sisipkan satu sel di paling atas agar folder `src/` dan `results/` tersedia, lalu jalankan *Runtime → Run all*:

   ```python
   !git clone -q https://github.com/nathanaellpratama/Tubes-UAS-PMTE.git /content/repo
   %cd /content/repo
   ```

   Paket bawaan Colab (PyTorch, NumPy, pandas, SciPy, scikit-learn, matplotlib, seaborn) cukup untuk *Run All*; runtime CPU sudah cukup. Versi persis yang dipakai untuk hasil ada di `requirements.txt`. Jika ada error versi, jalankan `!pip install -q -r requirements.txt` lalu *Runtime → Restart session*.
3. (Opsional, hanya untuk melatih ulang atau menjalankan sel dataset notebook 01) unduh dataset ke `data/` dengan runtime GPU:

   ```python
   !mkdir -p data/uci_har data/uci_raw
   !wget -q -O data/uci_har/outer.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
   !unzip -q data/uci_har/outer.zip -d data/uci_har/outer && unzip -q "data/uci_har/outer/UCI HAR Dataset.zip" -d data/uci_har
   !git clone -q https://github.com/aiff22/HAR data/aiff22_HAR
   !unzip -q data/aiff22_HAR/data_processing/datasets.zip -d data/uci_raw/_tmp && mv data/uci_raw/_tmp/datasets/uci_raw_data data/uci_raw/uci_raw_data
   ```

   Satu run 100k iterasi bisa dilatih dari terminal, misalnya `!python -m src.run_experiments --suite main --only P_author_w128_s0 --force`. Tetap **jangan** set `RETRAIN=True` di notebook: melatih ulang semua run memakan ±12+ jam GPU, melebihi batas sesi Colab.

---

## Atribusi

* Original method, MATLAB pre-processing and TensorFlow code: Andrey Ignatov, https://github.com/aiff22/HAR. The segmentation (`run_UCI.m`), feature extraction (`Extract_basic_features.m`) and training procedure (`cnn_uci.py`) were ported to Python/PyTorch; the raw recordings in `datasets.zip` are redistributed by that repository. No code from that repository is included verbatim here.
* Dataset: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones," *ESANN 2013*. UCI Machine Learning Repository, doi:10.24432/C54S4K. Raw recordings: J.-L. Reyes-Ortiz et al., "Transition-Aware Human Activity Recognition Using Smartphones," *Neurocomputing* 171 (2016) (HAPT).
* Code in this repository was written with the assistance of an AI coding assistant; see the AI-use statement in the report.
