from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, Birch, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score

warnings.filterwarnings("ignore")


def load_aaai_2014(data_dir: Path):
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Не найдены .csv файлы в папке: {data_dir.resolve()}")

    csv_path = csv_files[0]
    print(f"Загружается файл: {csv_path.name}")

    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError("Не удалось прочитать CSV ни в одной из кодировок.")

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print(f"Строк: {len(df)}, столбцы: {list(df.columns)}")
    return df


def build_features(df: pd.DataFrame, max_features: int = 300):
    candidate_text_cols = [
        c for c in df.columns
        if any(k in c for k in ("title", "keyword", "topic", "abstract"))
        and "high_level" not in c
    ]
    if not candidate_text_cols:
        candidate_text_cols = df.select_dtypes(include="object").columns.tolist()

    combined_text = df[candidate_text_cols].fillna("").agg(" ".join, axis=1)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    X_tfidf = vectorizer.fit_transform(combined_text).toarray()

    # 1. Масштабирование признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_tfidf)

    # Если есть столбец с высокоуровневыми темами — используем его для внешней оценки (ARI)
    y_true = None
    target_cols = [c for c in df.columns if "high_level" in c or "group" in c]
    if target_cols:
        col = target_cols[0]
        valid_mask = df[col].notna()
        if valid_mask.sum() == len(df):
            y_true = LabelEncoder().fit_transform(df[col].astype(str))
            print(f"Найден целевой столбец '{col}', уникальных тем (классов): {len(np.unique(y_true))}")

    return X_scaled, y_true


def main():
    data_dir = Path("dataset")
    df = load_aaai_2014(data_dir)
    X_scaled, y_true = build_features(df, max_features=300)
    print(f"Размерность матрицы признаков после масштабирования: {X_scaled.shape}")

    # 2. Эксперимент по подбору числа кластеров k (для KMeans, Agglomerative, Birch)
    k_values = list(range(2, 13))
    kmeans_sil, agg_sil, birch_sil = [], [], []
    kmeans_inertia = []

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_km = km.fit_predict(X_scaled)
        kmeans_sil.append(silhouette_score(X_scaled, lbl_km))
        kmeans_inertia.append(km.inertia_)

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        lbl_agg = agg.fit_predict(X_scaled)
        agg_sil.append(silhouette_score(X_scaled, lbl_agg))

        br = Birch(n_clusters=k, threshold=1.5)
        lbl_br = br.fit_predict(X_scaled)
        birch_sil.append(silhouette_score(X_scaled, lbl_br))

    best_k_km = k_values[int(np.argmax(kmeans_sil))]
    best_k_agg = k_values[int(np.argmax(agg_sil))]
    best_k_birch = k_values[int(np.argmax(birch_sil))]

    # 3. Сравнение 4 алгоритмов при их лучших параметрах
    results = []

    models_best = {
        f"KMeans (k={best_k_km})": KMeans(n_clusters=best_k_km, random_state=42, n_init=10),
        f"Agglomerative (k={best_k_agg})": AgglomerativeClustering(n_clusters=best_k_agg, linkage="ward"),
        f"Birch (k={best_k_birch})": Birch(n_clusters=best_k_birch, threshold=1.5),
    }

    best_labels = None
    best_model_name = ""
    best_sil_overall = -1.0

    for name, model in models_best.items():
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        ch = calinski_harabasz_score(X_scaled, labels)
        ari = adjusted_rand_score(y_true, labels) if y_true is not None else np.nan
        results.append((name, len(np.unique(labels)), sil, ch, ari))
        if sil > best_sil_overall:
            best_sil_overall = sil
            best_labels = labels
            best_model_name = name

    # Дополнительно проверяем 4-й алгоритм — DBSCAN (подбор eps)
    best_dbscan_sil = -1.0
    best_dbscan_info = None
    for eps in [15.0, 20.0, 25.0, 30.0]:
        db = DBSCAN(eps=eps, min_samples=5)
        lbl_db = db.fit_predict(X_scaled)
        unique_lbls = set(lbl_db)
        n_clusters_db = len(unique_lbls - {-1})
        if n_clusters_db >= 2:
            sil_db = silhouette_score(X_scaled, lbl_db)
            ch_db = calinski_harabasz_score(X_scaled, lbl_db)
            ari_db = adjusted_rand_score(y_true, lbl_db) if y_true is not None else np.nan
            if sil_db > best_dbscan_sil:
                best_dbscan_sil = sil_db
                best_dbscan_info = (f"DBSCAN (eps={eps})", n_clusters_db, sil_db, ch_db, ari_db)

    if best_dbscan_info is not None:
        results.append(best_dbscan_info)
    else:
        results.append(("DBSCAN (не выделил >=2 кластеров)", 0, np.nan, np.nan, np.nan))

    print("\n--- Сравнительная таблица алгоритмов кластеризации ---")
    res_df = pd.DataFrame(
        results,
        columns=["Алгоритм", "Кластеров", "Silhouette", "Calinski-Harabasz", "ARI"],
    )
    print(res_df.to_string(index=False))
    print(f"\nНаилучший алгоритм по Silhouette Score: {best_model_name} (Silhouette = {best_sil_overall:.4f})")

    # 4. Визуализация результатов для отчёта
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # График 1: Зависимость Silhouette от числа кластеров k
    axes[0].plot(k_values, kmeans_sil, marker="o", label="KMeans")
    axes[0].plot(k_values, agg_sil, marker="s", label="Agglomerative")
    axes[0].plot(k_values, birch_sil, marker="^", label="Birch")
    axes[0].set_title("Silhouette Score от числа кластеров k")
    axes[0].set_xlabel("Число кластеров (k)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].grid(True)
    axes[0].legend()

    # График 2: Метод локтя для KMeans
    axes[1].plot(k_values, kmeans_inertia, marker="o", color="purple")
    axes[1].set_title("Метод локтя (Inertia для KMeans)")
    axes[1].set_xlabel("Число кластеров (k)")
    axes[1].set_ylabel("Inertia")
    axes[1].grid(True)

    # График 3: Визуализация кластеров лучшего алгоритма в 2D (PCA)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    scatter = axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=best_labels, cmap="tab10", s=22, alpha=0.8)
    axes[2].set_title(f"Кластеры в пространстве PCA ({best_model_name})")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].grid(True)
    fig.colorbar(scatter, ax=axes[2], label="Кластер")

    plt.tight_layout()
    plt.savefig("lab5_clustering.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()