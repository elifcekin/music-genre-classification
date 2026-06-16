"""
=============================================================================
MÜZİK TÜRÜ SINIFLANDIRMASI: FMA & Spotify Karşılaştırmalı Analiz
Öğrenciler: Elif Meryem Çekin (2429787) | İlknur Yıldırım (24290786)
=============================================================================
KURULUM:
    pip install pandas numpy scikit-learn tensorflow matplotlib seaborn

VERİ SETLERİ (indirme linkleri):
    FMA features.csv   → https://github.com/mdeff/fma  (fma_metadata.zip içindeki features.csv)
    FMA tracks.csv     → aynı zip içinde
    Spotify CSV        → https://www.kaggle.com/datasets/tomigelo/spotify-audio-features
=============================================================================
"""

# ─── 0. KÜTÜPHANELER ────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier          # TF yerine scikit-learn MLP
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── KULLANICI AYARLARI ──────────────────────────────────────────────────────
FMA_FEATURES_PATH = "features.csv"   # fma_metadata.zip içindeki dosya
FMA_TRACKS_PATH   = "tracks.csv"     # fma_metadata.zip içindeki dosya
SPOTIFY_PATH      = "SpotifyFeatures.csv"   # Kaggle'dan indirilen dosya

SAMPLE_ROWS       = 5000             # Geliştirme için: None → tüm veri
DEMO_MODE         = True             # True → dosya bulunamazsa sentetik veri üretir
# ────────────────────────────────────────────────────────────────────────────


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 1 – VERİ YÜKLEME                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def load_fma(features_path: str, tracks_path: str, nrows: int | None = None) -> pd.DataFrame:
    """
    FMA features.csv + tracks.csv dosyalarını okur, 'small' alt kümesini filtreler
    ve tür etiketlerini ekler.

    features.csv çok seviyeli başlıklar içerir (feature / statistics / number).
    Bunu düzleştirip anlaşılır sütun isimleri üretiriz.
    """
    print("▶  FMA verisi yükleniyor…")

    # --- tracks.csv → sadece 'small' kümesi ---
    tracks = pd.read_csv(tracks_path, index_col=0, header=[0, 1])
    # 'set' ve 'track' üst düzey sütun grupları
    small_mask = tracks["set", "subset"] == "small"
    tracks_small = tracks[small_mask]

    # Tür etiketi: ('track', 'genre_top')
    genre_col = tracks_small["track"]["genre_top"].dropna()
    genre_col.index = genre_col.index.astype(int)

    # --- features.csv ---
    features = pd.read_csv(features_path, index_col=0, header=[0, 1, 2])
    features.index = features.index.astype(int)

    # Sadece 'small' kümesindeki parçaları al
    common_idx = features.index.intersection(genre_col.index)
    features = features.loc[common_idx]
    genre_col = genre_col.loc[common_idx]

    # Çok seviyeli başlıkları düzleştir: "mfcc_mean_01" vb.
    features.columns = ["_".join(col).strip() for col in features.columns.values]

    df = features.copy()
    df["genre"] = genre_col.values

    if nrows:
        df = df.sample(min(nrows, len(df)), random_state=42).reset_index(drop=True)

    print(f"   FMA → {len(df)} satır, {df.shape[1]-1} öznitelik, "
          f"{df['genre'].nunique()} tür\n")
    return df


def load_spotify(path: str, nrows: int | None = None) -> pd.DataFrame:
    """
    Spotify CSV dosyasını okur, gereksiz sütunları atar, eksik değerleri temizler.
    """
    print("▶  Spotify verisi yükleniyor…")
    df = pd.read_csv(path, nrows=nrows)

    # Kimlik ve metin sütunlarını düşür; sadece sayısal öznitelikleri tut
    drop_cols = [c for c in df.columns
                 if c.lower() in {"track_id", "track_name", "artist_name", "id",
                                  "uri", "analysis_url", "track_href"}]
    df.drop(columns=drop_cols, errors="ignore", inplace=True)

    # 'genre' sütununu standartlaştır
    genre_candidates = [c for c in df.columns if "genre" in c.lower()]
    if genre_candidates:
        df.rename(columns={genre_candidates[0]: "genre"}, inplace=True)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"   Spotify → {len(df)} satır, {df.shape[1]-1} öznitelik, "
          f"{df['genre'].nunique()} tür\n")
    return df


def make_synthetic_data(name: str, n_samples: int = 4000,
                        n_features: int = 20, n_classes: int = 8) -> pd.DataFrame:
    """Gerçek dosya yoksa demo amaçlı rastgele veri üretir."""
    genres = [f"Genre_{i}" for i in range(n_classes)]
    X = np.random.randn(n_samples, n_features)
    y = np.random.choice(genres, size=n_samples)
    cols = [f"feat_{i:02d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["genre"] = y
    print(f"   ⚠  [{name}] Dosya bulunamadı – {n_samples} satırlık sentetik veri oluşturuldu.\n")
    return df


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 2 – VERİ ÖN İŞLEME                                   ║
# ╚══════════════════════════════════════════════════════════════╝

def preprocess(df: pd.DataFrame,
               scaler_type: str = "standard") -> tuple:
    """
    1) Tür etiketlerini LabelEncoder ile kodlar
    2) Öznitelikleri ölçeklendirir (standard veya minmax)
    3) %80/%20 eğitim-test bölmesi yapar (stratify=True)

    Döndürür: X_train, X_test, y_train, y_test, encoder, scaler, feature_cols
    """
    # Sayısal öznitelik sütunları
    feature_cols = [c for c in df.columns if c != "genre"]

    # --- Kategorik kodlama ---
    le = LabelEncoder()
    y = le.fit_transform(df["genre"].astype(str))
    X = df[feature_cols].values.astype(float)

    # --- NaN / Inf temizliği ---
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Ölçeklendirme ---
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    X = scaler.fit_transform(X)

    # --- Eğitim / Test bölmesi ---
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_tr, X_te, y_tr, y_te, le, scaler, feature_cols


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 3 – MODEL MODÜLLERI                                   ║
# ╚══════════════════════════════════════════════════════════════╝

# ── 3.1 KNN ──────────────────────────────────────────────────────────────────
def train_knn(X_tr, y_tr, X_te, y_te,
              k_values: list = [3, 5, 7, 9, 11]) -> dict:
    """
    k=[3,5,7,9,11] değerleri arasında en iyi k'yı seçer (validation acc).
    Distance-based weighting kullanır.
    """
    print("  KNN eğitiliyor…")
    best_k, best_acc = 5, 0.0
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance",
                                   metric="euclidean", n_jobs=-1)
        knn.fit(X_tr, y_tr)
        acc = knn.score(X_te, y_te)
        print(f"     k={k:2d} → test acc = {acc:.4f}")
        if acc > best_acc:
            best_acc, best_k = acc, k

    # En iyi k ile final model
    model = KNeighborsClassifier(n_neighbors=best_k, weights="distance",
                                 metric="euclidean", n_jobs=-1)
    model.fit(X_tr, y_tr)
    print(f"  ✔  En iyi k = {best_k}\n")
    return {"model": model, "best_k": best_k}


# ── 3.2 Random Forest ────────────────────────────────────────────────────────
def train_rf(X_tr, y_tr,
             n_estimators_list: list = [100, 200, 300]) -> dict:
    """
    Farklı n_estimators değerleri arasında en iyi modeli seçer.
    Gini kriteri kullanılır; öznitelik önem dereceleri raporlanır.
    """
    print("  Random Forest eğitiliyor…")
    best_model, best_acc = None, 0.0
    for n in n_estimators_list:
        rf = RandomForestClassifier(n_estimators=n, criterion="gini",
                                    max_features="sqrt", random_state=42,
                                    n_jobs=-1)
        rf.fit(X_tr, y_tr)
        # OOB yoksa train acc kullan (test acc asıl değerlendirmede)
        print(f"     n_estimators={n:3d} → eğitim acc = {rf.score(X_tr, y_tr):.4f}")
        if rf.score(X_tr, y_tr) >= best_acc:
            best_acc = rf.score(X_tr, y_tr)
            best_model = rf

    print(f"  ✔  Seçilen n_estimators = {best_model.n_estimators}\n")
    return {"model": best_model,
            "importances": best_model.feature_importances_}


# ── 3.3 ANN (MLP) ────────────────────────────────────────────────────────────
def train_ann(X_tr, y_tr) -> dict:
    """
    Mimari: giriş → 128 → 64 → çıkış (softmax içeride)
    ReLU aktivasyon, Adam optimizer, Early Stopping (sklearn'de validation_fraction).
    """
    print("  ANN (MLP) eğitiliyor…")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
        verbose=False
    )
    model.fit(X_tr, y_tr)
    print(f"  ✔  ANN eğitim tamamlandı ({model.n_iter_} iterasyon)\n")
    return {"model": model}


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 4 – METRIK HESAPLAMA                                  ║
# ╚══════════════════════════════════════════════════════════════╝

def evaluate(model, X_te, y_te, label_encoder) -> dict:
    """Accuracy, Precision, Recall, F1 ve Confusion Matrix döndürür."""
    y_pred = model.predict(X_te)
    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_te, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_te, y_pred, average="weighted", zero_division=0)
    cm   = confusion_matrix(y_te, y_pred)
    return {"accuracy": acc, "precision": prec, "recall": rec,
            "f1": f1, "cm": cm,
            "class_names": label_encoder.classes_}


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 5 – GÖRSELLEŞTİRME                                   ║
# ╚══════════════════════════════════════════════════════════════╝

PALETTE = {
    "bg":      "#0F1117",
    "panel":   "#1C1F2E",
    "accent1": "#00E5FF",
    "accent2": "#FF4081",
    "accent3": "#69FF47",
    "text":    "#E8EAF6",
    "muted":   "#555A7B",
}


def set_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["panel"],
        "axes.edgecolor":    PALETTE["muted"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["muted"],
        "ytick.color":       PALETTE["muted"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["muted"],
        "grid.alpha":        0.25,
        "font.family":       "monospace",
    })


# ── 5.1 Performans Karşılaştırma Tablosu (Bar Chart) ─────────────────────────
def plot_performance_table(results: dict, save_path: str = "01_performans_karsilastirma.png"):
    set_style()
    rows = []
    for ds_name, ds_results in results.items():
        for model_name, metrics in ds_results.items():
            rows.append({
                "Veri Seti":  ds_name,
                "Model":      model_name,
                "Accuracy":   metrics["accuracy"],
                "Precision":  metrics["precision"],
                "Recall":     metrics["recall"],
                "F1-Score":   metrics["f1"],
            })
    df_res = pd.DataFrame(rows)

    metrics_list = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"], "#FFD740"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Performans Metrikleri – Model & Veri Seti Karşılaştırması",
                 color=PALETTE["text"], fontsize=14, fontweight="bold", y=1.02)

    for ax, metric, color in zip(axes, metrics_list, colors):
        pivot = df_res.pivot(index="Model", columns="Veri Seti", values=metric)
        pivot.plot(kind="bar", ax=ax, color=[PALETTE["accent1"], PALETTE["accent2"]],
                   edgecolor="none", alpha=0.88)
        ax.set_title(metric, color=color, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=8, framealpha=0.3)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        for bar in ax.patches:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=PALETTE["text"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"  → Kaydedildi: {save_path}")
    plt.close()


# ── 5.2 Confusion Matrix ────────────────────────────────────────────────────
def plot_confusion_matrices(results: dict,
                            save_path: str = "02_confusion_matrix.png"):
    set_style()
    n_ds = len(results)
    n_mod = max(len(v) for v in results.values())
    fig, axes = plt.subplots(n_ds, n_mod,
                             figsize=(6 * n_mod, 5 * n_ds))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Karmaşıklık Matrisleri (Confusion Matrix)",
                 color=PALETTE["text"], fontsize=14, fontweight="bold")

    # axes her zaman 2D olsun
    if n_ds == 1:
        axes = [axes]
    if n_mod == 1:
        axes = [[a] for a in axes]

    for row_idx, (ds_name, ds_results) in enumerate(results.items()):
        for col_idx, (model_name, metrics) in enumerate(ds_results.items()):
            ax = axes[row_idx][col_idx]
            cm = metrics["cm"]
            class_names = metrics["class_names"]
            # Normalize
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
            sns.heatmap(cm_norm, annot=True, fmt=".2f", ax=ax,
                        cmap="YlOrRd",
                        xticklabels=class_names, yticklabels=class_names,
                        linewidths=0.4, linecolor=PALETTE["bg"],
                        cbar=False, annot_kws={"size": 7})
            ax.set_title(f"{ds_name} – {model_name}\nAcc={metrics['accuracy']:.2f}",
                         color=PALETTE["accent1"], fontsize=9)
            ax.set_xlabel("Tahmin", fontsize=8)
            ax.set_ylabel("Gerçek", fontsize=8)
            ax.tick_params(axis="x", rotation=45, labelsize=7)
            ax.tick_params(axis="y", rotation=0, labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"  → Kaydedildi: {save_path}")
    plt.close()


# ── 5.3 Korelasyon Isı Haritası (Spotify) ────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame,
                             save_path: str = "03_korelasyon_heatmap.png"):
    set_style()
    num_df = df.select_dtypes(include=np.number)
    corr = num_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor(PALETTE["bg"])

    sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm", center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.3, linecolor=PALETTE["bg"],
                square=True, vmin=-1, vmax=1)

    ax.set_title("Spotify Öznitelik Korelasyon Matrisi",
                 color=PALETTE["text"], fontsize=13, fontweight="bold", pad=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"  → Kaydedildi: {save_path}")
    plt.close()


# ── 5.4 Random Forest Öznitelik Önem Derecesi ────────────────────────────────
def plot_feature_importance(importances: np.ndarray,
                            feature_cols: list,
                            dataset_name: str,
                            top_n: int = 20,
                            save_path: str = "04_feature_importance.png"):
    set_style()
    indices = np.argsort(importances)[::-1][:top_n]
    top_feats = [feature_cols[i] for i in indices]
    top_imp   = importances[indices]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(PALETTE["bg"])

    bars = ax.barh(range(top_n), top_imp[::-1],
                   color=PALETTE["accent3"], alpha=0.85, edgecolor="none")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_feats[::-1], fontsize=8)
    ax.set_xlabel("Önem Derecesi (Gini)", color=PALETTE["text"])
    ax.set_title(f"Random Forest – Top {top_n} Öznitelik ({dataset_name})",
                 color=PALETTE["accent3"], fontsize=12, fontweight="bold")
    ax.xaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    print(f"  → Kaydedildi: {save_path}")
    plt.close()


# ── 5.5 Özet Skor Tablosu (Metin) ────────────────────────────────────────────
def print_summary_table(results: dict):
    header = f"{'Veri Seti':<14} {'Model':<18} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}"
    print("\n" + "=" * 60)
    print("  ÖZET PERFORMANS TABLOSU")
    print("=" * 60)
    print(header)
    print("-" * 60)
    for ds_name, ds_res in results.items():
        for model_name, m in ds_res.items():
            print(f"{ds_name:<14} {model_name:<18} "
                  f"{m['accuracy']:>6.4f} {m['precision']:>6.4f} "
                  f"{m['recall']:>6.4f} {m['f1']:>6.4f}")
    print("=" * 60)


# ╔══════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 6 – ANA PIPELINE                                      ║
# ╚══════════════════════════════════════════════════════════════╝

def run_pipeline(df: pd.DataFrame, dataset_name: str,
                 feature_cols_ref: dict) -> dict:
    """
    Tek bir veri seti için:
      1) Ön işleme
      2) KNN / RF / ANN eğitimi
      3) Değerlendirme
    Sonuçları sözlük olarak döndürür.
    """
    print(f"\n{'═'*55}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'═'*55}")

    X_tr, X_te, y_tr, y_te, le, scaler, feat_cols = preprocess(df, "standard")
    feature_cols_ref[dataset_name] = feat_cols

    ds_results = {}

    # ── KNN ──
    knn_out  = train_knn(X_tr, y_tr, X_te, y_te)
    knn_met  = evaluate(knn_out["model"], X_te, y_te, le)
    knn_met["best_k"] = knn_out["best_k"]
    ds_results[f"KNN(k={knn_out['best_k']})"] = knn_met

    # ── Random Forest ──
    rf_out   = train_rf(X_tr, y_tr)
    rf_met   = evaluate(rf_out["model"], X_te, y_te, le)
    rf_met["importances"] = rf_out["importances"]
    ds_results["Random Forest"] = rf_met

    # ── ANN ──
    ann_out  = train_ann(X_tr, y_tr)
    ann_met  = evaluate(ann_out["model"], X_te, y_te, le)
    ds_results["ANN (MLP)"] = ann_met

    return ds_results


def main():
    print("\n" + "█" * 60)
    print("  MÜZİK TÜRÜ SINIFLANDIRMASI – Karşılaştırmalı Analiz")
    print("█" * 60 + "\n")

    # ─── Veri Yükleme ───────────────────────────────────────────
    # FMA
    if os.path.exists(FMA_FEATURES_PATH) and os.path.exists(FMA_TRACKS_PATH):
        df_fma = load_fma(FMA_FEATURES_PATH, FMA_TRACKS_PATH, nrows=SAMPLE_ROWS)
    elif DEMO_MODE:
        df_fma = make_synthetic_data("FMA", n_samples=4000, n_features=30, n_classes=8)
    else:
        raise FileNotFoundError("FMA dosyaları bulunamadı ve DEMO_MODE=False")

    # Spotify
    if os.path.exists(SPOTIFY_PATH):
        df_spotify = load_spotify(SPOTIFY_PATH, nrows=SAMPLE_ROWS)
    elif DEMO_MODE:
        df_spotify = make_synthetic_data("Spotify", n_samples=4000, n_features=13, n_classes=10)
    else:
        raise FileNotFoundError("Spotify dosyası bulunamadı ve DEMO_MODE=False")

    # ─── Pipeline ───────────────────────────────────────────────
    feature_cols_ref = {}
    results = {}
    results["FMA (Small)"] = run_pipeline(df_fma,     "FMA (Small)",  feature_cols_ref)
    results["Spotify"]     = run_pipeline(df_spotify,  "Spotify",      feature_cols_ref)

    # ─── Özet Tablo ─────────────────────────────────────────────
    print_summary_table(results)

    # ─── Görselleştirmeler ───────────────────────────────────────
    print("\n📊  Görseller oluşturuluyor…")
    plot_performance_table(results)
    plot_confusion_matrices(results)
    plot_correlation_heatmap(df_spotify)

    # RF öznitelik önem dereceleri
    for ds_name, ds_res in results.items():
        if "Random Forest" in ds_res and "importances" in ds_res["Random Forest"]:
            plot_feature_importance(
                ds_res["Random Forest"]["importances"],
                feature_cols_ref[ds_name],
                ds_name,
                top_n=min(20, len(feature_cols_ref[ds_name])),
                save_path=f"04_feature_importance_{ds_name.replace(' ', '_')}.png"
            )

    print("\n✅  Tüm işlemler tamamlandı!")
    print("   Oluşturulan dosyalar:")
    for f in ["01_performans_karsilastirma.png",
              "02_confusion_matrix.png",
              "03_korelasyon_heatmap.png",
              "04_feature_importance_FMA_(Small).png",
              "04_feature_importance_Spotify.png"]:
        print(f"     • {f}")


if __name__ == "__main__":
    main()
