# Tugas Besar UAS Pembelajaran Mendalam — Replikasi Ignatov (2018) dan Metode Usulan untuk HAR di UCI HAR

> **Run All aman (hanya membaca results/, ±beberapa menit). JANGAN set RETRAIN=True: melatih ulang semua run memakan ±12+ jam GPU.**
>
> Kedua notebook dapat dijalankan dengan *Run All* tanpa dataset, tanpa checkpoint, dan tanpa GPU: semua tabel dan figur dibangun ulang dari `results/`. Jika folder `data/` tidak ada, sel yang memuat dataset dilewati dan hasil gate check yang tersimpan (`results/gate_checks.json`) ditampilkan sebagai gantinya.

Tugas Besar mata kuliah Pembelajaran Mendalam untuk Teknik Elektro (S2, Telkom University), kelompok 10. Proyek ini terdiri atas dua fase:

| Fase | Isi | Status |
|---|---|---|
| 1 | Replikasi CNN Ignatov (2018) di UCI HAR (PyTorch), termasuk ablasi dan analisis CNN paper | ✅ selesai |
| 2 | Metode usulan, dibandingkan dengan replikasi dan dengan paper 2023–2026 di UCI HAR | 🚧 dalam pengerjaan |

Metrik yang dilaporkan: akurasi, F1 per kelas (dan macro-F1), serta waktu inferensi. Setiap keputusan implementasi yang tidak trivial dicatat di [`DECISIONS.md`](DECISIONS.md).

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
| Latensi per jendela (batch 1) | – | ≈0,3 ms model saja; ≈0,75 ms end-to-end (CPU/GPU) |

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
scripts/
  run_pipeline.ps1   runs MAIN -> ABLATION -> benchmark sequentially (what was used for the reported results)
  run_phase1_extra.ps1 runs the PHASE1_EXTRA suite (57 runs incl. diag, cheapest first) -> logs/phase1_extra.log
  gpu_temp_logger.ps1 logs GPU temperature / clock / throttling every 10 min while a pipeline PID is alive
  build_nb01.py, build_nb02.py  generate the notebooks (narrative in nb01_discussion.md, nb02_discussion.md)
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
python scripts\build_nb01.py; python scripts\build_nb02.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\01_replikasi_ignatov.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tubes-har notebooks\02_ablasi_replikasi.ipynb
```

PHASE1_EXTRA groups (complementary phase-1 replication experiments; `--group`, comma-separated): `t5p` (Table 5 under protocol P, 5 variants x 3 seeds), `cv10` (10-fold subject-wise CV on the 30 subjects of dataset P, fold *f* = subjects {f+1, f+11, f+21}), `core` (tiny CNN x 3 seeds, keep_prob sweep), `full` (filters / hidden neurons / kernel sweeps, +1 conv, +1 FC, tanh, sigmoid), `diag` (narrow FC nets with keep_prob 0.5 / 1.0, DECISIONS D28). All use the protocol-P recipe; the run IDs are listed in `src/run_experiments.py`.

or simply `powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1` for the whole chain. Finished runs are skipped (delete `results/<run_id>.json` or pass `--force` to retrain). The notebooks only read `results/` when `RETRAIN = False` (default). **Do not set `RETRAIN = True`** unless you really want to retrain every run inside the notebook (±12+ GPU hours; requires `data/`).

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

## Fase 2 — Metode usulan (dalam pengerjaan)

Metode usulan (modifikasi atau pengganti arsitektur Ignatov) sedang dikerjakan. Metode ini akan dievaluasi dengan protokol C yang sama seperti baseline replikasi (97,23 ± 0,33%, 5 seed), memakai metrik yang sama (akurasi, F1 per kelas, waktu inferensi, jumlah parameter). Hasilnya akan dibandingkan dalam satu tabel dengan replikasi, paper Ignatov, dan minimal dua paper 2023–2026 yang memakai UCI HAR. Kode dan notebook fase 2 akan ditambahkan ke repositori ini.

---

## Menjalankan di Google Colab

1. Buka notebook dari GitHub di Colab (*File → Open notebook → GitHub*, tempel URL repositori ini, lalu pilih `notebooks/01_replikasi_ignatov.ipynb` atau `02_ablasi_replikasi.ipynb`).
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
