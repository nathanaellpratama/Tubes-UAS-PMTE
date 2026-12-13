"""Usulan metode: majority voting antar-jendela (post-processing) pada prediksi test yang sudah tersimpan.
Letakkan file ini di root repo Tubes-UAS-PMTE, lalu jalankan:  python usulan_smoothing.py
Tidak perlu training/GPU: memakai results/C_correct_w128_s*.json (M0) dan results/phase2/B_final_s*.json (Final).
Output: results/usulan_smoothing_*.csv
"""
import json
from collections import Counter
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, confusion_matrix

R = "results"
KS = [1, 3, 5, 7, 9]
ref = json.load(open(f"{R}/phase2/B_final_s0.json"))
subj = np.array(ref["subject_eval"])        # urutan jendela test resmi (berurutan waktu per subjek)


def vote(pred, k, centered):
    """centered=False: kausal (k jendela terakhir, label langsung).
    centered=True: keputusan ditunda k//2 jendela (k//2 x 1,28 s), jendela tengah yang dilabeli."""
    out, h = pred.copy(), k // 2
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]; p = pred[idx]
        for j in range(len(p)):
            lo, hi = (j - h, j + h + 1) if centered else (j - k + 1, j + 1)
            win = p[max(0, lo):hi]; c = Counter(win); m = max(c.values())
            tied = [a for a, v in c.items() if v == m]
            if p[j] in tied: out[idx[j]] = p[j]                     # seri -> pertahankan prediksi asli
            else:
                ctr = min(h, j) if centered else len(win) - 1
                out[idx[j]] = min(tied, key=lambda q: np.abs(np.where(win == q)[0] - ctr).min())
    return out


def metrics(y, p):
    r = confusion_matrix(y, p, labels=range(6)); r = r / r.sum(1, keepdims=True)
    return dict(acc=100 * (y == p).mean(), f1=100 * f1_score(y, p, average="macro"),
                sit2stand=100 * r[3, 4], stand2sit=100 * r[4, 3], walk2down=100 * r[0, 2])


def mcnemar_p(c1, ck):
    b, c = int(np.sum(c1 & ~ck)), int(np.sum(~c1 & ck))
    return stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0


for centered, tag in [(True, "delayed"), (False, "causal")]:
    rows, P = [], {}
    for model, fn, key in [("M0", "C_correct_w128_s{}.json", "pred_test_last"),
                           ("Final", "phase2/B_final_s{}.json", "pred_last")]:
        for sd in range(5):
            d = json.load(open(f"{R}/" + fn.format(sd)))
            p = np.array(d[key]); y = np.array(d.get("y_test", d.get("y_eval")))
            for k in KS:
                pk = vote(p, k, centered); P[(model, sd, k)] = (y, pk)
                rows.append(dict(model=model, seed=sd, k=k, delay_s=(k // 2) * 1.28, **metrics(y, pk)))
    df = pd.DataFrame(rows)
    summ = df.groupby(["model", "k"]).agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), f1=("f1", "mean"),
                                         sit2stand=("sit2stand", "mean"), stand2sit=("stand2sit", "mean"),
                                         walk2down=("walk2down", "mean"), delay_s=("delay_s", "first")).round(2)
    sig = []
    for model in ["M0", "Final"]:
        b = df[(df.model == model) & (df.k == 1)].acc.values
        for k in KS[1:]:
            a = df[(df.model == model) & (df.k == k)].acc.values
            mc = [mcnemar_p(P[(model, s, 1)][1] == P[(model, s, 1)][0], P[(model, s, k)][1] == P[(model, s, k)][0])
                  for s in range(5)]
            sig.append(dict(model=model, k=k, delta=round((a - b).mean(), 2), wins=f"{(a > b).sum()}/5",
                            p_ttest=round(stats.ttest_rel(a, b).pvalue, 4), mcnemar_p=f"{min(mc):.3g}-{max(mc):.3g}"))
    print(f"\n===== {tag} =====\n", summ.to_string(), "\n", pd.DataFrame(sig).to_string())
    df.round(3).to_csv(f"{R}/usulan_smoothing_{tag}_per_seed.csv", index=False)
    summ.to_csv(f"{R}/usulan_smoothing_{tag}_summary.csv")
    pd.DataFrame(sig).to_csv(f"{R}/usulan_smoothing_{tag}_significance.csv", index=False)
