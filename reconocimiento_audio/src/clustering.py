import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    adjusted_rand_score, normalized_mutual_info_score,
    silhouette_score, confusion_matrix,
)
from scipy.optimize import linear_sum_assignment
from .config import SPEAKERS, SPEAKER_LABELS, MODELS, RESULTS
from .dataset import load_arrays


def map_clusters_to_labels(y_true, y_pred, n_classes):
    """Asigna cada cluster a la clase real que mejor le corresponde (Hungarian method)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping.get(c, -1) for c in y_pred])


def run_clustering():
    print('Cargando datos...')
    X_train, y_train = load_arrays('train')
    X_test, y_test = load_arrays('test')

    n_classes = len(SPEAKERS)

    # Aplanar espectrogramas: (N, 128, 44, 1) → (N, 5632)
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    # PCA: reducir de 5632 a 50 componentes
    print('Aplicando PCA (50 componentes)...')
    pca = PCA(n_components=50, random_state=42)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_test_pca = pca.transform(X_test_flat)
    var_explicada = pca.explained_variance_ratio_.sum() * 100
    print(f'  Varianza explicada: {var_explicada:.1f}%')

    # K-Means con k=5
    print(f'Ejecutando K-Means (k={n_classes})...')
    kmeans = KMeans(n_clusters=n_classes, n_init=20, random_state=42)
    kmeans.fit(X_train_pca)

    # Predecir clusters en test
    clusters_test = kmeans.predict(X_test_pca)
    clusters_train = kmeans.labels_

    # Mapear clusters a etiquetas reales (Hungarian method)
    mapped_test = map_clusters_to_labels(y_test, clusters_test, n_classes)
    mapped_train = map_clusters_to_labels(y_train, clusters_train, n_classes)

    # Guardar modelos para predicción en la app
    cm = confusion_matrix(y_train, clusters_train, labels=range(n_classes))
    _, col_ind = linear_sum_assignment(-cm)
    cluster_to_label = {col: row for row, col in zip(range(n_classes), col_ind)}
    joblib.dump(pca, MODELS / 'kmeans_pca.pkl')
    joblib.dump(kmeans, MODELS / 'kmeans_model.pkl')
    joblib.dump(cluster_to_label, MODELS / 'kmeans_mapping.pkl')
    print(f'Modelos guardados en {MODELS}')

    # Métricas obligatorias
    acc_test = accuracy_score(y_test, mapped_test)
    sens = recall_score(y_test, mapped_test, average='weighted', zero_division=0)
    f1 = f1_score(y_test, mapped_test, average='weighted', zero_division=0)
    ari = adjusted_rand_score(y_test, clusters_test)
    nmi = normalized_mutual_info_score(y_test, clusters_test)
    sil = silhouette_score(X_test_pca, clusters_test)

    print(f'\n--- Resultados K-Means ---')
    print(f'Exactitud (Accuracy):     {acc_test:.4f}')
    print(f'Sensibilidad (Recall):    {sens:.4f}')
    print(f'F1-Score:                 {f1:.4f}')
    print(f'Adjusted Rand Index:      {ari:.4f}')
    print(f'Normalized Mutual Info:   {nmi:.4f}')
    print(f'Silhouette Score:         {sil:.4f}')

    import pandas as pd_
    metrics_df = pd_.DataFrame({
        'Métrica': ['Accuracy', 'Sensibilidad', 'F1-Score', 'ARI', 'NMI', 'Silhouette'],
        'Valor': [acc_test, sens, f1, ari, nmi, sil],
    }).set_index('Métrica')
    metrics_df.to_csv(RESULTS / 'kmeans_metricas.csv')

    # --- Figuras ---

    # 1. Scatter PCA 2D con clusters
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_test_flat)

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4', '#795548']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Real labels
    for i, label in enumerate(SPEAKER_LABELS):
        mask = y_test == i
        axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[i % len(colors)],
                        label=label, alpha=0.5, s=12)
    axes[0].set_title('Etiquetas reales')
    axes[0].set_xlabel('PC 1')
    axes[0].set_ylabel('PC 2')
    axes[0].legend(fontsize=8, markerscale=2)

    # Cluster labels (mapped)
    for i, label in enumerate(SPEAKER_LABELS):
        mask = mapped_test == i
        axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[i % len(colors)],
                        label=label, alpha=0.5, s=12)
    axes[1].set_title(f'Clusters K-Means (accuracy: {acc_test:.1%})')
    axes[1].set_xlabel('PC 1')
    axes[1].set_ylabel('PC 2')
    axes[1].legend(fontsize=8, markerscale=2)

    fig.suptitle('PCA 2D — Comparación etiquetas reales vs. clusters K-Means', fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / 'clustering_pca.png', dpi=150)
    plt.close(fig)
    print(f'\nGuardado: {RESULTS / "clustering_pca.png"}')

    # 2. Comparación CNN vs K-Means
    fig, ax = plt.subplots(figsize=(7, 4))
    modelos = ['CNN\n(supervisado)', 'K-Means\n(no supervisado)']
    accuracies = [0.983, acc_test]
    bar_colors = ['#2196F3', '#9C27B0']
    bars = ax.bar(modelos, [a * 100 for a in accuracies], color=bar_colors, width=0.5)
    for bar, a in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{a:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=13)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Comparación de modelos: CNN vs. K-Means')
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / 'comparacion_modelos.png', dpi=150)
    plt.close(fig)
    print(f'Guardado: {RESULTS / "comparacion_modelos.png"}')

    return {
        'acc_train': acc_train,
        'acc_test': acc_test,
        'ari': ari,
        'nmi': nmi,
        'silhouette': sil,
        'var_pca': var_explicada,
    }


if __name__ == '__main__':
    run_clustering()
