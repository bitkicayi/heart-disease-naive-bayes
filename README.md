# 🫀 Kalp Hastalığı Sınıflandırması — Naive Bayes & Bayes Belief Network

> **Veri Madenciliğine Giriş** dersi proje ödevi  
> Cleveland Heart Disease veri seti üzerinde GNB ve BBN modellerinin karşılaştırmalı analizi

[▶️ Proje Sunum Videosunu İzle](https://www.youtube.com/watch?v=HpI0VleB20g)
---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Veri Seti](#-veri-seti)
- [Kullanılan Modeller](#-kullanılan-modeller)
- [Sonuçlar](#-sonuçlar)
- [Görseller](#-görseller)
- [Kurulum & Çalıştırma](#-kurulum--çalıştırma)
- [Dosya Yapısı](#-dosya-yapısı)

---

## 🎯 Proje Hakkında

Bu proje, Cleveland Kalp Hastalığı veri seti kullanılarak iki farklı olasılıksal sınıflandırma algoritmasının karşılaştırmalı analizini sunmaktadır:

- **Gaussian Naive Bayes (GNB)** — sürekli özellikler için Gaussian dağılım varsayımıyla çalışan Naive Bayes
- **Bayes Belief Network (BBN)** — özellikler arasındaki koşullu bağımlılık yapısını modelleyen Bayesçi ağ

Amaç, her iki modelin kalp hastalığı teşhisindeki sınıflandırma başarısını Accuracy, Sensitivity, Specificity, Precision, F1-Score ve AUC metrikleri üzerinden değerlendirmektir.

---

## 📊 Veri Seti

| Özellik | Değer |
|---|---|
| Kaynak | [UCI Machine Learning Repository — Cleveland Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| Toplam örnek | 303 |
| Özellik sayısı | 13 |
| Hedef sınıf | Binary (0: Hasta Değil, 1: Hasta) |
| Sınıf dağılımı | 164 Hasta Değil / 139 Hasta |
| Eksik değer işlemi | Sütun ortalaması ile doldurma |

### Özellikler

| Sütun | Açıklama |
|---|---|
| `yas` | Yaş |
| `cinsiyet` | Cinsiyet (1: Erkek, 0: Kadın) |
| `gogus_agrisi` | Göğüs ağrısı tipi (0–3) |
| `kan_basinci` | İstirahat kan basıncı (mmHg) |
| `kolesterol` | Serum kolesterol (mg/dl) |
| `kan_sekeri` | Açlık kan şekeri > 120 mg/dl (1/0) |
| `ekg` | İstirahat EKG sonuçları (0–2) |
| `max_kalp_hizi` | Maksimum kalp hızı |
| `egzersiz_angini` | Egzersize bağlı anjina (1/0) |
| `st_depresyonu` | ST depresyonu |
| `st_egrimi` | ST eğrimi eğimi (0–2) |
| `major_damar` | Floroskopide renklenmiş damar sayısı (0–3) |
| `talasemi` | Talasemi (0–3) |

---

## 🤖 Kullanılan Modeller

### Gaussian Naive Bayes (GNB)
- `sklearn.naive_bayes.GaussianNB` ile uygulandı
- Sürekli özellikler için Gaussian dağılım varsayımı
- %80/%20 eğitim/test ayrımı (`stratify=y`, `random_state=42`)
- 10-katlı Stratified K-Fold çapraz doğrulama uygulandı

### Bayes Belief Network (BBN)
- `pgmpy.models.NaiveBayes` ile uygulandı
- Sürekli özellikler 3 eşit aralığa ayrılarak ayrıklaştırıldı (`pd.cut`)
- Aynı train/test split üzerinde değerlendirildi
- Log-olasılık hesabı ile sınıf tahmini yapıldı

---

## 📈 Sonuçlar

### Test Seti Performansı

| Metrik | GNB | BBN |
|---|---|---|
| **Accuracy** | **0.8689** | 0.8525 |
| **Sensitivity** | **0.9643** | 0.8929 |
| Specificity | 0.7879 | **0.8182** |
| Precision | 0.7941 | **0.8065** |
| **F1-Score** | **0.8710** | 0.8475 |
| **AUC** | **0.9511** | 0.8437 |

### Karışıklık Matrisleri

| | GNB | BBN |
|---|---|---|
| TP | 27 | 25 |
| TN | 26 | 27 |
| FP | 7 | 6 |
| FN | 1 | 3 |

### 10-Katlı Çapraz Doğrulama (GNB)

```
Ortalama Accuracy: 0.8382 ± std
```

---

## 🔬 Literatür Karşılaştırması

Sonuçlarımız, aynı UCI Cleveland veri seti üzerinde çalışan **Sultana et al. (2016)**'nın bulguları ile karşılaştırılmıştır.

> M. Sultana, A. Haider and M. S. Uddin, *"Analysis of Data Mining Techniques for Heart Disease Prediction,"* iCEEiCT 2016, IEEE. DOI: 10.1109/CEEICT.2016.7873142

Sultana et al., KStar, J48, SMO, Bayes Net ve MLP sınıflandırıcılarını Weka ile 10-katlı çapraz doğrulama kullanarak değerlendirmiştir (270 kayıt, 13 özellik).

### Accuracy Karşılaştırması

| Yöntem | Kaynak | Accuracy | AUC |
|---|---|---|---|
| **GNB** (bu çalışma) | sklearn | **%86.89** | **0.951** |
| **BBN** (bu çalışma) | pgmpy | %85.25 | 0.844 |
| SMO | Sultana et al. | %84.07 | 0.839 |
| Bayes Net | Sultana et al. | %81.11 | 0.902 |
| MLP | Sultana et al. | %77.41 | 0.853 |
| J48 | Sultana et al. | %76.67 | 0.744 |
| KStar | Sultana et al. | %75.19 | 0.837 |

### Yorum

GNB modelimiz (%86.89 accuracy, AUC 0.951), Sultana et al.'ın test ettiği tüm beş sınıflandırıcıyı accuracy açısından geride bırakmaktadır. AUC değeri ise yalnızca Sultana et al.'ın Bayes Net modelinin (0.902) üzerindedir. BBN modelimiz de Sultana et al.'ın tüm modellerini accuracy açısından aşmaktadır. Bu farkların temel nedenleri arasında veri ön işleme farklılıkları (303 vs 270 kayıt), eksik değer doldurma stratejisi ve kullanılan yazılım/kütüphane farklılıkları (sklearn vs Weka) sayılabilir.

---

## 🖼️ Görseller

| | |
|---|---|
| ![Sınıf Dağılımı](gorsel_1_sinif_dagilimi.png) | ![Özellik Histogramları](gorsel_2_ozellik_histogramlari.png) |
| Sınıf Dağılımı | Sayısal Özellik Dağılımları |
| ![Korelasyon Matrisi](gorsel_3_korelasyon_matrisi.png) | ![Karışıklık Matrisleri](gorsel_4_karisiklik_matrisleri.png) |
| Korelasyon Matrisi | Karışıklık Matrisleri (GNB & BBN) |
| ![ROC Eğrileri](gorsel_5_roc_egrisi.png) | ![Performans Karşılaştırması](gorsel_6_karsilastirma.png) |
| ROC Eğrileri | Metrik Karşılaştırması |
| ![Çapraz Doğrulama](gorsel_7_capraz_dogrulama.png) | |
| 10-Kat Çapraz Doğrulama (GNB) | |

---

## ⚙️ Kurulum & Çalıştırma

### Gereksinimler

```bash
pip install pandas numpy matplotlib seaborn scikit-learn pgmpy
```

### Çalıştırma

```bash
# Veri dosyasının aynı dizinde olduğundan emin olun
python main.py
```

Çıktılar:
- Konsola metrik tablosu yazdırılır
- 7 adet görsel PNG dosyası olarak kaydedilir

---

## 📁 Dosya Yapısı

```
.
├── main.py                          # Ana uygulama kodu
├── processed.cleveland.data         # Cleveland veri seti
├── gorsel_1_sinif_dagilimi.png      # Sınıf dağılımı grafiği
├── gorsel_2_ozellik_histogramlari.png
├── gorsel_3_korelasyon_matrisi.png
├── gorsel_4_karisiklik_matrisleri.png
├── gorsel_5_roc_egrisi.png
├── gorsel_6_karsilastirma.png
└── gorsel_7_capraz_dogrulama.png
```

---

## 🛠️ Teknolojiler

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![pgmpy](https://img.shields.io/badge/pgmpy-0.1.x-green)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas)
![matplotlib](https://img.shields.io/badge/matplotlib-3.x-11557c)
