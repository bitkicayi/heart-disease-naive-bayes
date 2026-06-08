import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from pgmpy.models import NaiveBayes as BBN

R = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FFC107"]

def kaydet(ad):
    plt.tight_layout()
    plt.savefig(ad, dpi=150, bbox_inches="tight")
    plt.close()

sutunlar = ["yas","cinsiyet","gogus_agrisi","kan_basinci","kolesterol",
            "kan_sekeri","ekg","max_kalp_hizi","egzersiz_angini",
            "st_depresyonu","st_egrimi","major_damar","talasemi","hedef"]

df = pd.read_csv("processed.cleveland.data", header=None,names=sutunlar, na_values="?")
print(f"Veri boyutu: {df.shape}  |  Eksik değer: {df.isnull().sum().sum()}")
df.fillna(df.mean(numeric_only=True), inplace=True)
df["hedef"] = (df["hedef"] > 0).astype(int)

X = df.drop(columns="hedef").values
y = df["hedef"].values
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

gnb = GaussianNB()
gnb.fit(X_egitim, y_egitim)
y_gnb      = gnb.predict(X_test)
y_gnb_prob = gnb.predict_proba(X_test)[:, 1]

cm_gnb = confusion_matrix(y_test, y_gnb)
TN, FP, FN, TP = cm_gnb.ravel()
gnb_acc  = accuracy_score(y_test, y_gnb)
gnb_sens = TP / (TP + FN)
gnb_spec = TN / (TN + FP)
gnb_prec = TP / (TP + FP)
gnb_f1   = 2 * gnb_prec * gnb_sens / (gnb_prec + gnb_sens)
fpr_gnb, tpr_gnb, _ = roc_curve(y_test, y_gnb_prob)
gnb_auc  = auc(fpr_gnb, tpr_gnb)
gnb_cv   = cross_val_score(gnb, X, y,
               cv=StratifiedKFold(10, shuffle=True, random_state=42))

df_bbn = df.copy()
for c in ["yas","kan_basinci","kolesterol","max_kalp_hizi","st_depresyonu"]:
    df_bbn[c] = pd.cut(df_bbn[c], bins=3, labels=[0,1,2]).astype(int)
df_bbn = df_bbn.astype(int)

idx_e, idx_t = train_test_split(
    df_bbn.index, test_size=0.20, random_state=42, stratify=df_bbn["hedef"])
df_e, df_t = df_bbn.loc[idx_e].copy(), df_bbn.loc[idx_t].copy()

bbn = BBN()
bbn.fit(df_e, "hedef")

prior_cpd  = bbn.get_cpds("hedef")
ozellikler = [c for c in df_t.columns if c != "hedef"]

y_bbn, y_bbn_prob = [], []
for _, row in df_t.iterrows():
    log_p = {0: 0.0, 1: 0.0}
    for k in [0, 1]:
        log_p[k] += np.log(prior_cpd.values[k] + 1e-10)
        for oz in ozellikler:
            cpd = bbn.get_cpds(oz)
            val = int(row[oz])
            try:
                idx_val = cpd.state_names[oz].index(val)
                log_p[k] += np.log(cpd.values[idx_val, k] + 1e-10)
            except Exception:
                pass
    p1 = np.exp(log_p[1]) / (np.exp(log_p[0]) + np.exp(log_p[1]) + 1e-10)
    y_bbn.append(1 if p1 >= 0.5 else 0)
    y_bbn_prob.append(p1)

y_true_bbn = df_t["hedef"].values
cm_bbn = confusion_matrix(y_true_bbn, y_bbn)
TN2, FP2, FN2, TP2 = cm_bbn.ravel()
bbn_acc  = accuracy_score(y_true_bbn, y_bbn)
bbn_sens = TP2 / (TP2 + FN2)
bbn_spec = TN2 / (TN2 + FP2)
bbn_prec = TP2 / (TP2 + FP2)
bbn_f1   = 2 * bbn_prec * bbn_sens / (bbn_prec + bbn_sens)
fpr_bbn, tpr_bbn, _ = roc_curve(y_true_bbn, y_bbn_prob)
bbn_auc  = auc(fpr_bbn, tpr_bbn)

print("\n" + "="*52)
print(f"  {'Metrik':<26} {'GNB':>10} {'BBN':>10}")
print("  " + "-"*48)
for ad, gv, bv in [
    ("Accuracy",    gnb_acc,  bbn_acc),
    ("Sensitivity", gnb_sens, bbn_sens),
    ("Specificity", gnb_spec, bbn_spec),
    ("Precision",   gnb_prec, bbn_prec),
    ("F1-Score",    gnb_f1,   bbn_f1),
    ("ROC-AUC",     gnb_auc,  bbn_auc),
]:
    print(f"  {ad:<26} {gv:>10.4f} {bv:>10.4f}")
print(f"\n  GNB  → TP={TP}  TN={TN}  FP={FP}  FN={FN}")
print(f"  BBN  → TP={TP2}  TN={TN2}  FP={FP2}  FN={FN2}")
print(f"\n  GNB 10-Kat CV: {gnb_cv.mean():.4f} ± {gnb_cv.std():.4f}")
print("="*52)

print("\nGörseller kaydediliyor...")

sinif = pd.Series(y).value_counts().sort_index()
plt.figure(figsize=(5,4))
plt.bar(["Hasta Değil","Hasta"], sinif.values, color=R[:2], edgecolor="white")
[plt.text(i, v+1.5, str(v), ha="center", fontweight="bold")
 for i, v in enumerate(sinif.values)]
plt.title("Sınıf Dağılımı"); plt.ylabel("Örnek Sayısı")
kaydet("gorsel_1_sinif_dagilimi.png")

# özellik histogramları
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, kolon, baslik in zip(axes,
    ["yas","kan_basinci","kolesterol"],
    ["Yaş","Kan Basıncı (mmHg)","Kolesterol (mg/dl)"]):
    for sv, renk, etiket in zip([0,1], R[:2], ["Hasta Değil","Hasta"]):
        ax.hist(df[df["hedef"]==sv][kolon], bins=15,
                alpha=0.65, color=renk, label=etiket, edgecolor="white")
    ax.set_title(baslik); ax.legend(fontsize=8)
plt.suptitle("Sayısal Özellik Dağılımları", fontweight="bold")
kaydet("gorsel_2_ozellik_histogramlari.png")

#korelasyon matrisi
plt.figure(figsize=(9,7))
maske = np.triu(np.ones(df.shape[1], dtype=bool))
sns.heatmap(df.corr(), mask=maske, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.4, annot_kws={"size":7})
plt.title("Korelasyon Matrisi", fontweight="bold")
kaydet("gorsel_3_korelasyon_matrisi.png")

#karışıklık matrisleri
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, baslik in zip(axes,
    [cm_gnb, cm_bbn],
    [f"GNB  (Accuracy: {gnb_acc:.2%})", f"BBN  (Accuracy: {bbn_acc:.2%})"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Hasta Değil","Hasta"],
                yticklabels=["Hasta Değil","Hasta"])
    ax.set_title(baslik); ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
kaydet("gorsel_4_karisiklik_matrisleri.png")

#ROC eğrileri
plt.figure(figsize=(7, 5))
plt.plot(fpr_gnb, tpr_gnb, color=R[0], lw=2,
         label=f"GNB  (AUC = {gnb_auc:.3f})")
plt.plot(fpr_bbn, tpr_bbn, color=R[1], lw=2, ls="--",
         label=f"BBN  (AUC = {bbn_auc:.3f})")
plt.plot([0,1],[0,1],"k--", lw=1, label="Rastgele (AUC = 0.500)")
plt.fill_between(fpr_gnb, tpr_gnb, alpha=0.08, color=R[0])
plt.fill_between(fpr_bbn, tpr_bbn, alpha=0.08, color=R[1])
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Eğrileri — GNB vs BBN"); plt.legend(); plt.grid(alpha=0.3)
kaydet("gorsel_5_roc_egrisi.png")

#karşılaştırmalı metrik çubuğu
metrikler = ["Accuracy","Sensitivity","Specificity","Precision","F1-Score","AUC"]
gnb_vals  = [gnb_acc, gnb_sens, gnb_spec, gnb_prec, gnb_f1, gnb_auc]
bbn_vals  = [bbn_acc, bbn_sens, bbn_spec, bbn_prec, bbn_f1, bbn_auc]
x = np.arange(len(metrikler)); w = 0.35
fig, ax = plt.subplots(figsize=(11, 5))
b1 = ax.bar(x - w/2, gnb_vals, w, label="GNB", color=R[0], edgecolor="white")
b2 = ax.bar(x + w/2, bbn_vals, w, label="BBN", color=R[1], edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(metrikler)
ax.set_ylim(0, 1.2); ax.axhline(0.8, ls="--", color="gray", lw=1, alpha=0.5)
ax.set_title("GNB vs BBN — Performans Karşılaştırması", fontweight="bold")
ax.legend()
for b, v in [(b1, gnb_vals), (b2, bbn_vals)]:
    for bar, val in zip(b, v):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.015, f"{val:.3f}",
                ha="center", fontsize=8, fontweight="bold")
kaydet("gorsel_6_karsilastirma.png")

#10-Kat CV
plt.figure(figsize=(8,4))
plt.bar([f"K{i+1}" for i in range(10)], gnb_cv, color=R[2], edgecolor="white")
plt.axhline(gnb_cv.mean(), ls="--", color=R[1], lw=2,
            label=f"Ort: {gnb_cv.mean():.3f}")
plt.ylim(0.6, 1.05); plt.ylabel("Accuracy")
plt.title("GNB — 10-Kat Çapraz Doğrulama Sonuçları", fontweight="bold")
plt.legend()
kaydet("gorsel_7_capraz_dogrulama.png")
print("\nTüm görseller kaydedildi.")