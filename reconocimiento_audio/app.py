import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import SPEAKERS, SPEAKER_LABELS, DATASET, MODELS, RESULTS
from src.preprocessing import features

st.set_page_config(page_title='Reconocimiento de Hablantes | Grupo 22', layout='wide')
st.title('Reconocimiento de Hablantes · Grupo 22')
st.caption('CNN + K-Means + HDBSCAN sobre espectrogramas Mel — Voces del Grupo 22')

page = st.sidebar.radio('Módulos', ['Dataset', 'Reconocimiento', 'Evaluación'])

# ─────────────────────────── DATASET ───────────────────────────
if page == 'Dataset':
    st.header('Dataset: Voces del Grupo 22')
    st.markdown("""
    Dataset propio con grabaciones de los **7 integrantes** del grupo.
    Cada integrante grabó ~1-2 minutos de audio que se cortaron en clips de **1 segundo**.
    El modelo los transforma en **espectrogramas Mel** para alimentar una CNN.
    """)

    data = []
    for speaker, label in zip(SPEAKERS, SPEAKER_LABELS):
        speaker_dir = DATASET / speaker
        count = len(list(speaker_dir.glob('*.wav'))) if speaker_dir.exists() else 0
        data.append({'Hablante': label, 'Carpeta': speaker, 'Muestras': count})
    df = pd.DataFrame(data)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with col2:
        st.metric('Total de grabaciones', df['Muestras'].sum())
        st.metric('Hablantes', len(SPEAKERS))
        st.metric('División', '70% / 15% / 15%')

    st.subheader('Espectrograma de ejemplo')
    c1, c2 = st.columns(2)
    speaker_idx = c1.selectbox(
        'Hablante', range(len(SPEAKERS)),
        format_func=lambda i: SPEAKER_LABELS[i],
    )
    sample_dir = DATASET / SPEAKERS[speaker_idx]
    samples = sorted(sample_dir.glob('*.wav'))[:20] if sample_dir.exists() else []

    if not samples:
        st.warning(f'No hay clips para {SPEAKER_LABELS[speaker_idx]}. '
                   'Ejecutá: python cortar_audio.py')
    else:
        sample_idx = c2.selectbox(
            'Muestra', range(len(samples)),
            format_func=lambda i: samples[i].name,
        )
        sample_path = samples[sample_idx]
        st.audio(str(sample_path))
        try:
            x = features(sample_path)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.imshow(x[:, :, 0], origin='lower', aspect='auto', cmap='magma')
            ax.set_xlabel('Tiempo (frames)')
            ax.set_ylabel('Bandas Mel')
            ax.set_title(f'Espectrograma Mel — {SPEAKER_LABELS[speaker_idx]}')
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.error(str(e))

# ─────────────────────── RECONOCIMIENTO ────────────────────────
elif page == 'Reconocimiento':
    st.header('Identificar hablante')
    st.info('Sube un archivo WAV o graba desde el micrófono. '
            'Los 3 modelos predicen a cuál de los 7 integrantes se parece más.')

    mode = st.radio('Entrada de audio', ['Archivo WAV', 'Micrófono'], horizontal=True)
    if mode == 'Micrófono':
        audio = st.audio_input('Graba un audio corto')
    else:
        audio = st.file_uploader('Sube un archivo WAV', type=['wav'])

    if audio and st.button('Analizar', type='primary'):
        cnn_path = MODELS / 'hablantes.keras'
        kmeans_path = MODELS / 'kmeans_model.pkl'
        hdbscan_path = MODELS / 'hdbscan_model.pkl'

        if not cnn_path.exists():
            st.warning('Primero entrena el modelo CNN:\n\n'
                       '```\npython -m src.train\n```')
        else:
            try:
                raw = audio.getvalue() if hasattr(audio, 'getvalue') else audio.read()
                x = features(io.BytesIO(raw))

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader('Audio')
                    st.audio(raw)
                with col2:
                    st.subheader('Espectrograma Mel')
                    fig, ax = plt.subplots(figsize=(6, 3))
                    ax.imshow(x[:, :, 0], origin='lower', aspect='auto', cmap='magma')
                    ax.set_xlabel('Tiempo')
                    ax.set_ylabel('Mel')
                    st.pyplot(fig)
                    plt.close(fig)

                st.divider()

                # --- CNN (supervisado) ---
                from src.predict import load_model, predict
                scores = predict(load_model(), x)

                col_cnn, col_km, col_hdb = st.columns(3)
                with col_cnn:
                    st.subheader('CNN')
                    st.caption('Supervisado')
                    st.metric('Hablante', scores[0][0])
                    st.metric('Confianza', f'{scores[0][1] * 100:.1f}%')
                    st.bar_chart(pd.Series(dict(scores)))

                # --- K-Means (no supervisado) ---
                with col_km:
                    st.subheader('K-Means')
                    st.caption('No supervisado')
                    if kmeans_path.exists():
                        import joblib
                        pca_model = joblib.load(MODELS / 'kmeans_pca.pkl')
                        km_model = joblib.load(MODELS / 'kmeans_model.pkl')
                        mapping = joblib.load(MODELS / 'kmeans_mapping.pkl')

                        x_flat = x.reshape(1, -1)
                        x_pca = pca_model.transform(x_flat)
                        cluster = km_model.predict(x_pca)[0]
                        label_idx = mapping.get(cluster, 0)
                        distances = km_model.transform(x_pca)[0]
                        similarities = 1 / (1 + distances)
                        sim_norm = similarities / similarities.sum()

                        km_scores = []
                        for ci in range(len(SPEAKER_LABELS)):
                            mapped_idx = mapping.get(ci, ci)
                            if mapped_idx < len(SPEAKER_LABELS):
                                km_scores.append((SPEAKER_LABELS[mapped_idx], float(sim_norm[ci])))
                        km_scores.sort(key=lambda s: s[1], reverse=True)

                        st.metric('Hablante', SPEAKER_LABELS[label_idx])
                        st.metric('Similitud', f'{sim_norm[cluster] * 100:.1f}%')
                        st.bar_chart(pd.Series(dict(km_scores)))
                    else:
                        st.warning('Ejecutá: python -m src.clustering')

                # --- HDBSCAN (no supervisado) ---
                with col_hdb:
                    st.subheader('HDBSCAN')
                    st.caption('No supervisado')
                    if hdbscan_path.exists():
                        import joblib
                        hdb_data = joblib.load(hdbscan_path)
                        pca_hdb = joblib.load(MODELS / 'hdbscan_pca.pkl')
                        hdb_mapping = joblib.load(MODELS / 'hdbscan_mapping.pkl')

                        x_flat = x.reshape(1, -1)
                        x_pca = pca_hdb.transform(x_flat)

                        from src.hdbscan_model import predict_hdbscan
                        pred_label, memberships = predict_hdbscan(
                            x_pca, hdb_data, hdb_mapping, len(SPEAKERS)
                        )

                        if pred_label >= 0 and pred_label < len(SPEAKER_LABELS):
                            st.metric('Hablante', SPEAKER_LABELS[pred_label])
                        else:
                            st.metric('Hablante', 'No identificado (ruido)')

                        hdb_scores = []
                        for i, lbl in enumerate(SPEAKER_LABELS):
                            hdb_scores.append((lbl, float(memberships[i]) if i < len(memberships) else 0.0))
                        hdb_scores.sort(key=lambda s: s[1], reverse=True)
                        st.bar_chart(pd.Series(dict(hdb_scores)))
                    else:
                        st.warning('Ejecutá: python -m src.hdbscan_model')

            except Exception as e:
                st.error(str(e))

# ──────────────────────── EVALUACIÓN ───────────────────────────
else:
    st.header('Resultados de evaluación')

    metrics_path = RESULTS / 'hablantes_metricas.csv'
    if not metrics_path.exists():
        st.info('Ejecuta primero el entrenamiento y la evaluación:\n\n'
                '```\npython -m src.train\npython -m src.evaluate\n```')
    else:
        st.subheader('Métricas de clasificación (CNN)')
        df = pd.read_csv(metrics_path, index_col=0)
        st.dataframe(df.style.format('{:.4f}', na_rep=''), use_container_width=True)

        col1, col2 = st.columns(2)

        confusion_path = RESULTS / 'hablantes_confusion.png'
        if confusion_path.exists():
            with col1:
                st.subheader('Matriz de confusión')
                st.image(str(confusion_path))

        curves_path = RESULTS / 'hablantes_curvas.png'
        if curves_path.exists():
            with col2:
                st.subheader('Curvas de entrenamiento')
                st.image(str(curves_path))

        # ── K-Means + PCA ──
        st.divider()
        st.subheader('Modelo no supervisado: K-Means + PCA')

        col3, col4 = st.columns(2)
        clustering_path = RESULTS / 'clustering_pca.png'
        if clustering_path.exists():
            with col3:
                st.image(str(clustering_path), caption='PCA 2D: etiquetas reales vs. clusters')

        comparacion_path = RESULTS / 'comparacion_modelos.png'
        if comparacion_path.exists():
            with col4:
                st.image(str(comparacion_path), caption='Comparación de modelos')

        # ── HDBSCAN ──
        st.divider()
        st.subheader('Modelo no supervisado: HDBSCAN + PCA')

        col5, col6 = st.columns(2)
        hdbscan_path = RESULTS / 'hdbscan_pca.png'
        if hdbscan_path.exists():
            with col5:
                st.image(str(hdbscan_path), caption='PCA 2D: clusters HDBSCAN')

        hdbscan_metrics_path = RESULTS / 'hdbscan_metricas.csv'
        if hdbscan_metrics_path.exists():
            with col6:
                st.subheader('Métricas HDBSCAN')
                df_hdb = pd.read_csv(hdbscan_metrics_path, index_col=0)
                st.dataframe(df_hdb.style.format('{:.4f}', na_rep=''), use_container_width=True)
