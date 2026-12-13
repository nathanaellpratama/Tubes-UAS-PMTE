## Fase 2b — Usulan William: voting mayoritas antar-jendela (post-processing)

**Ide.** Model tidak diubah, dan tidak ada training ulang. Prediksi tiap jendela (2,56 s, overlap 50 %, langkah 1,28 s) dihaluskan dengan voting mayoritas atas *k* prediksi jendela yang berurutan dari subjek yang sama. Kesalahan yang "berkedip" (satu jendela salah di tengah aktivitas yang sama, terutama Sitting↔Standing) bisa dikoreksi oleh jendela tetangganya. Kalau voting seri, prediksi asli jendela itu dipertahankan.

Dua varian diuji:
- **Delayed (utama):** label jendela ke-*t* baru dikeluarkan setelah *k*//2 jendela berikutnya tersedia. Voting dilakukan atas jendela di sekitar *t*, sehingga ada latensi tetap (*k*//2) × 1,28 s.
- **Causal:** label dikeluarkan langsung dari voting *k* jendela terakhir, tanpa jendela masa depan.

Metode diterapkan pada prediksi test yang sudah tersimpan dari Fase 1 dan Fase 2: M0 = `results/C_correct_w128_s0..4.json` (`pred_test_last`) dan Final = `results/phase2/B_final_s0..4.json` (`pred_last`). Protokol C, 5 seed, iterasi terakhir. Urutan jendela test mengikuti file resmi UCI HAR (`subject_eval`), yang berurutan waktu per subjek. Voting tidak melewati batas antarsubjek.

**Hasil — varian delayed (test resmi, 5 seed)**

| Model | *k* | Latensi tambahan | Akurasi | Macro F1 | Sit→Stand | Stand→Sit | Δ vs *k*=1 (menang/5, p t-test berpasangan) |
|---|---|---|---|---|---|---|---|
| M0 | 1 | 0 s | 96,80 ± 0,27 | 96,77 | 9,49 % | 2,71 % | – |
| M0 | 3 | 1,28 s | 97,18 ± 0,38 | 97,15 | 8,51 % | 1,84 % | +0,38 (5/5, p = 0,003) |
| M0 | **5** | **2,56 s** | **97,35 ± 0,37** | **97,30** | **7,17 %** | **1,54 %** | **+0,55 (5/5, p = 0,001)** |
| M0 | 9 | 5,12 s | 97,35 ± 0,31 | 97,30 | 6,80 % | 1,05 % | +0,56 (5/5, p < 0,001) |
| Final | 1 | 0 s | 97,16 ± 0,24 | 97,12 | 6,52 % | 0,90 % | – |
| Final | **5** | **2,56 s** | **97,66 ± 0,37** | **97,61** | **5,05 %** | **0,15 %** | **+0,50 (5/5, p = 0,014)** |
| Final | 9 | 5,12 s | 97,71 ± 0,43 | 97,66 | 4,89 % | 0,30 % | +0,56 (5/5, p = 0,025) |

- Semua nilai *k* = 3–9 menaikkan akurasi di kelima seed, untuk M0 maupun Final. Kenaikan berhenti setelah *k* = 5, sedangkan latensi terus bertambah.
- McNemar per seed untuk M0 *k* = 5: p = 0,0003–0,07. Peningkatannya konsisten antar-seed, tetapi tidak semua seed signifikan secara individual.
- Galat Walking→Downstairs tidak berubah (M0 2,0 % → 1,9 %). Galat sistematis, seperti pada subjek 10, tidak bisa diperbaiki dengan voting.

**Hasil — varian causal (kontrol).** Akurasi turun: M0 96,80 → 93,79 (*k* = 3) → 90,41 (*k* = 5). Penyebabnya, setiap pergantian aktivitas baru dikenali setelah sekitar *k*//2 jendela, dan galatnya menumpuk di jendela awal tiap aktivitas baru. Voting baru menguntungkan bila sistem boleh menunda keputusan, jadi inti usulan ini adalah **trade-off akurasi vs latensi**.

**Catatan dan keterbatasan**
1. **Pemilihan *k* bersifat post-hoc.** *k* = 5 dipilih setelah melihat hasil test. Validitas klaim ditunjukkan oleh konsistensi di seluruh rentang *k* = 3–9, bukan oleh satu nilai *k*. Idealnya *k* dipilih dengan data validasi (subjek 1, 11, 21, 30) atau CV per subjek. Ini belum dilakukan karena prediksi validasi tidak disimpan di run sebelumnya.
2. Data test UCI HAR tidak memuat jendela transisi postur (sit-to-stand dan sebagainya). Pada aliran data nyata, efek di titik transisi bisa lebih besar.
3. Latensi 2,56 s masih wajar untuk pemantauan aktivitas harian, tetapi tidak cocok untuk aplikasi yang butuh respons instan, misalnya deteksi jatuh.
4. Biaya komputasi praktis nol: tidak ada parameter tambahan, cukup menyimpan *k* label terakhir.

**Cara menjalankan** (tanpa GPU, beberapa detik):

```
python usulan_smoothing.py
```

Output: `results/usulan_smoothing_{delayed,causal}_{summary,per_seed,significance}.csv`.
