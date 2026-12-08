import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hdbscan import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    confusion_matrix, adjusted_rand_score,
    normalized_mutual_info_score, silhouette_score,
)
from scipy.optimize import linear_sum_assignment
from .config import SPEAKERS, SPEAKER_LABELS, MODELS, RESULTS
from .dataset import load_arrays


def map_clusters_to_labels(y_true, y_pred, n_classes):
    """Mapea clusters a etiquetas reales con el método húngaro."""
    valid = y_pred >= 0
    if valid.sum() == 0:
        return np.full_like(y_pred, -1)

    cm = confusion_matrix(y_true[valid], y_pred[valid],
                          labels=range(max(y_pred[valid].max() + 1, n_classes)))
    cm_square = cm[:n_classes, :cm.shape[1]]
    if cm_square.shape[1] < n_classes:
        cm_square = np.pad(cm_square, ((0, 0), (0, n_classes - cm_square.shape[1])))
    row_ind, col_ind = linear_sum_assignment(-cm_square)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}

    result = np.full_like(y_pred, -1)
    for i, c in enumerate(y_pred):
        if c >= 0:
            result[i] = mapping.get(c, -1)
    return result


def predict_hdbscan(x_pca, hdb_data, mapping, n_speakers):
    """Predice usando HDBSCAN con approximate_predict o distancia a centroides."""
    centroids = hdb_data['centroids']
    distances = np.linalg.norm(centroids - x_pca, axis=1)
    nearest_cluster = np.argmin(distances)
    pred_label = mapping.get(nearest_cluster, -1)

    similarities = 1 / (1 + distances)
    memberships = np.zeros(n_speakers)
    for ci, dist in enumerate(similarities):
        mapped = mapping.get(ci, -1)
        if 0 <= mapped < n_speakers:
            memberships[mapped] = dist
    if memberships.sum() > 0:
        memberships /= memberships.sum()

    return pred_label, memberships


def run_hdbscan():
    print('Cargando datos...')
    X_train, y_train = load_arrays('train')
    X_test, y_test = load_arrays('test')

    n_classes = len(SPEAKERS)

    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    print('Aplicando PCA (50 componentes)...')
    pca = PCA(n_components=50, random_state=42)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_test_pca = pca.transform(X_test_flat)
    var_explicada = pca.explained_variance_ratio_.sum() * 100
    print(f'  Varianza explicada: {var_explicada:.1f}%')

    print('Ejecutando HDBSCAN...')
    hdb = HDBSCAN(min_cluster_size=15, min_samples=5, metric='euclidean')
    train_labels = hdb.fit_predict(X_train_pca)

    n_clusters = len(set(train_labels)) - (1 if -1 in train_labels else 0)
    n_noise = (train_labels == -1).sum()
    print(f'  Clusters encontrados: {n_clusters}')
    print(f'  Puntos de ruido: {n_noise} ({n_noise/len(train_labels)*100:.1f}%)')

    # Centroides por cluster
    centroids = {}
    for c in set(train_labels):
        if c >= 0:
            centroids[c] = X_train_pca[train_labels == c].mean(axis=0)
    centroid_matrix = np.array([centroids.get(c, np.zeros(50)) for c in sorted(centroids.keys())])

    # Predecir test: asignar al centroide más cercano
    test_labels = np.full(len(X_test_pca), -1)
    for i, x in enumerate(X_test_pca):
        if len(centroid_matrix) > 0:
            dists = np.linalg.norm(centroid_matrix - x, axis=1)
            test_labels[i] = np.argmin(dists)

    # Mapear clusters a etiquetas
    mapped_train = map_clusters_to_labels(y_train, train_labels, n_classes)
    mapped_test = map_clusters_to_labels(y_test, test_labels, n_classes)

    # Métricas (solo puntos no-ruido)
    valid_test = mapped_test >= 0
    if valid_test.sum() > 0:
        acc = accuracy_score(y_test[valid_test], mapped_test[valid_test])
        f1 = f1_score(y_test[valid_test], mapped_test[valid_test], average='weighted', zero_division=0)
        sens = recall_score(y_test[valid_test], mapped_test[valid_test], average='weighted', zero_division=0)
    else:
        acc = f1 = sens = 0.0

    ari = adjusted_rand_score(y_test, test_labels)
    nmi = normalized_mutual_info_score(y_test, test_labels)
    sil = silhouette_score(X_test_pca, test_labels) if len(set(test_labels)) > 1 else 0.0

    print(f'\n--- Resultados HDBSCAN ---')
    print(f'Accuracy:            {acc:.4f}')
    print(f'Sensibilidad (Recall): {sens:.4f}')
    print(f'F1-Score:            {f1:.4f}')
    print(f'Adjusted Rand Index: {ari:.4f}')
    print(f'Normalized Mutual Info: {nmi:.4f}')
    print(f'Silhouette Score:    {sil:.4f}')
    print(f'Clusters: {n_clusters}, Ruido: {n_noise}/{len(train_labels)}')

    # Guardar modelos
    hdb_data = {'centroids': centroid_matrix, 'n_clusters': n_clusters}
    cluster_mapping = {}
    if valid_test.sum() > 0:
        cm = confusion_matrix(y_test, test_labels,
                              labels=range(max(test_labels.max() + 1, n_classes)))
        cm_sq = cm[:n_classes, :cm.shape[1]]
        if cm_sq.shape[1] < n_classes:
            cm_sq = np.pad(cm_sq, ((0, 0), (0, n_classes - cm_sq.shape[1])))
        row_ind, col_ind = linear_sum_assignment(-cm_sq)
        cluster_mapping = {col: row for row, col in zip(row_ind, col_ind)}

    joblib.dump(hdb_data, MODELS / 'hdbscan_model.pkl')
    joblib.dump(pca, MODELS / 'hdbscan_pca.pkl')
    joblib.dump(cluster_mapping, MODELS / 'hdbscan_mapping.pkl')
    print(f'\nModelos guardados en {MODELS}')

    # Guardar métricas CSV
    import pandas as pd
    metrics_df = pd.DataFrame({
        'Métrica': ['Accuracy', 'Sensibilidad', 'F1-Score', 'ARI', 'NMI', 'Silhouette'],
        'Valor': [acc, sens, f1, ari, nmi, sil],
    }).set_index('Métrica')
    metrics_df.to_csv(RESULTS / 'hdbscan_metricas.csv')

    # --- Figuras ---
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_test_flat)

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4', '#795548']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for i, label in enumerate(SPEAKER_LABELS):
        mask = y_test == i
        axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[i % len(colors)],
                        label=label, alpha=0.5, s=12)
    axes[0].set_title('Etiquetas reales')
    axes[0].set_xlabel('PC 1')
    axes[0].set_ylabel('PC 2')
    axes[0].legend(fontsize=7, markerscale=2)

    for i, label in enumerate(SPEAKER_LABELS):
        mask = mapped_test == i
        if mask.sum() > 0:
            axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[i % len(colors)],
                            label=label, alpha=0.5, s=12)
    noise_mask = mapped_test == -1
    if noise_mask.sum() > 0:
        axes[1].scatter(X_2d[noise_mask, 0], X_2d[noise_mask, 1], c='gray',
                        label='Ruido', alpha=0.3, s=8, marker='x')
    axes[1].set_title(f'HDBSCAN (accuracy: {acc:.1%})')
    axes[1].set_xlabel('PC 1')
    axes[1].set_ylabel('PC 2')
    axes[1].legend(fontsize=7, markerscale=2)

    fig.suptitle('PCA 2D — Comparación etiquetas reales vs. HDBSCAN', fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / 'hdbscan_pca.png', dpi=150)
    plt.close(fig)
    print(f'Guardado: {RESULTS / "hdbscan_pca.png"}')

    return {
        'acc': acc, 'sensitivity': sens, 'f1': f1,
        'ari': ari, 'nmi': nmi, 'silhouette': sil,
    }


if __name__ == '__main__':
    run_hdbscan()
