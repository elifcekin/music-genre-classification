# 🎵 Music Genre Classification
### Cross-Dataset Algorithm Comparison: FMA vs. Spotify · KNN, Random Forest, ANN

> **Örüntü Tanıma Dersi**  
> Ankara Üniversitesi, Mühendislik Fakültesi  
> Danışman: Öğr. Gör. Şifa Özsarı · 2025–2026

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)](https://scikit-learn.org)
[![Best F1](https://img.shields.io/badge/Best%20F1-0.88%20(RF%2FSpotify)-brightgreen)](.)

---

## 📌 Proje Özeti

**"Hangi algoritma, hangi veri yapısına daha iyi uyum sağlar?"** sorusuna yanıt arayan bu çalışmada, iki farklı kaynak ve yapıya sahip müzik veri seti üzerinde KNN, Random Forest ve ANN (MLP) modelleri karşılaştırmalı olarak değerlendirilmiştir.

- **FMA Small** → Ham ses sinyalleri (MFCC, ZCR, Spectral features) — gerçek dünya karmaşıklığı
- **Spotify Audio Features** → Yüksek seviyeli API öznitelikleri (Danceability, Energy, Tempo…) — standardize edilmiş yapı

---

## 📊 Sonuçlar

| Veri Seti | Model | Accuracy | F1-Score |
|-----------|-------|----------|----------|
| Spotify | **Random Forest** | **0.89** | **0.88** |
| Spotify | ANN (MLP) | 0.84 | 0.83 |
| Spotify | KNN (k=7) | 0.78 | 0.77 |
| FMA Small | ANN (MLP) | 0.72 | 0.71 |
| FMA Small | Random Forest | 0.67 | 0.66 |
| FMA Small | KNN (k=5) | 0.61 | 0.60 |

**Temel bulgu:** Spotify'ın yüksek seviyeli öznitelikleri tüm modellerde FMA ham sinyal özniteliklerine kıyasla belirgin üstünlük sağladı. Yüksek boyutlu MFCC uzayında KNN'in *curse of dimensionality* etkisine maruz kaldığı gözlemlendi.

---

## 🗂️ Veri Setleri

**FMA Small** — [github.com/mdeff/fma](https://github.com/mdeff/fma)

| Özellik | Değer |
|---------|-------|
| Örnek sayısı | 8.000 ses dosyası |
| Tür sayısı | 8 (Hip-Hop, Rock, Pop, …) |
| Süre | 30 saniye/dosya |
| Öznitelik | Ham PCM → MFCC, ZCR, Spectral |

**Spotify Audio Features** — [Kaggle](https://www.kaggle.com/datasets/tomigelo/spotify-audio-features)

| Özellik | Değer |
|---------|-------|
| Öznitelik sayısı | 13 akustik meta-veri |
| İçerik | Danceability, Energy, Tempo, Valence, Loudness… |
| Format | CSV (Pandas DataFrame) |

---

## 🏗️ Metodoloji

### Öznitelik Çıkarımı — FMA (librosa)
- **MFCC:** 20 katsayı (insan kulağı frekans algısını modelliyor)
- **Spectral Centroid, Rolloff, Bandwidth:** Frekans dağılımı
- **Zero Crossing Rate (ZCR):** Perküsif/ritmik tür ayrımı

### Öznitelik Seçimi — Spotify
- Korelasyon matrisi (Seaborn ısı haritası) → %90+ korelasyonlu değişkenler elendi
- Random Forest Gini önem analizi → en ayırt edici öznitelikler belirlendi

### Veri Ön İşleme
- **Min-Max normalizasyonu** (KNN için)
- **Z-Score standardizasyonu** (ANN hızlı yakınsama için)
- **Label Encoding** + **One-Hot Encoding** (ANN çıktı katmanı)
- **Stratified %80/%20** train/test split

### Modeller

| Model | Temel Yapılandırma |
|-------|-------------------|
| KNN | k ∈ {3,5,7,9,11}, distance-weighted, Öklid mesafesi |
| Random Forest | n_estimators: 100–500, Gini saflığı, Bagging |
| ANN (MLP) | 128→64 nöron, ReLU, Adam (lr=0.001), Early Stopping, Softmax çıktı |

---

## 🛠️ Teknolojiler

`Python 3.10+` · `scikit-learn` · `TensorFlow/Keras` · `librosa` · `Pandas` · `NumPy` · `Seaborn` · `Matplotlib`

---

## 👥 Ekip

| İsim | Numara |
|------|--------|
| Elif Meryem Çekin | 24290787 |

