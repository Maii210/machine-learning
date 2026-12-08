import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import SPEAKERS, SPEAKER_LABELS, KAGGLE_DATA, MODELS, RESULTS
from src.preprocessing import features

st.set_page_config(page_title='Reconocimiento de Hablantes | Grupo 22', layout='wide')
st.title('Reconocimiento de Hablantes · Grupo 22')
st.caption('CNN sobre espectrogramas Mel — Dataset Kaggle Speaker Recognition')

page = st.sidebar.radio('Módulos', ['Dataset', 'Reconocimiento', 'Evaluación'])

# ─────────────────────────── DATASET ───────────────────────────
if page == 'Dataset':
    st.header('Dataset: Speaker Recognition (Kaggle)')
    st.markdown("""
    **Fuente:** [Speaker Recognition Dataset](https://www.kaggle.com/datasets/kongaevans/speaker-recognition-dataset)

    Clips de audio de **1 segundo**, 16 kHz, PCM-WAV, extraídos de discursos de 5 líderes mundiales.
    El modelo los transforma en **espectrogramas Mel** para alimentar una CNN.
    """)

    data = []
    for speaker, label in zip(SPEAKERS, SPEAKER_LABELS):
        count = len(list((KAGGLE_DATA / speaker).glob('*.wav')))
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
    sample_dir = KAGGLE_DATA / SPEAKERS[speaker_idx]
    samples = sorted(sample_dir.glob('*.wav'))[:20]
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
            'Ambos modelos (CNN y K-Means) predicen a cuál de los 5 hablantes se parece más.')

    mode = st.radio('Entrada de audio', ['Archivo WAV', 'Micrófono'], horizontal=True)
    if mode == 'Micrófono':
        audio = st.audio_input('Graba un audio corto')
    else:
        audio = st.file_uploader('Sube un archivo WAV', type=['wav'])

    if audio and st.button('Analizar', type='primary'):
        cnn_path = MODELS / 'hablantes.keras'
        kmeans_path = MODELS / 'kmeans_model.pkl'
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

                col_cnn, col_km = st.columns(2)
                with col_cnn:
                    st.subheader('CNN (supervisado)')
                    st.metric('Hablante', scores[0][0])
                    st.metric('Confianza', f'{scores[0][1] * 100:.1f}%')
                    st.bar_chart(pd.Series(dict(scores)))
                    st.caption('98.3% accuracy en test')

                # --- K-Means (no supervisado) ---
                with col_km:
                    st.subheader('K-Means (no supervisado)')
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
                            km_scores.append((SPEAKER_LABELS[mapped_idx], float(sim_norm[ci])))
                        km_scores.sort(key=lambda s: s[1], reverse=True)

                        st.metric('Hablante', SPEAKER_LABELS[label_idx])
                        st.metric('Similitud', f'{sim_norm[cluster] * 100:.1f}%')
                        st.bar_chart(pd.Series(dict(km_scores)))
                        st.caption('40.0% accuracy en test')
                    else:
                        st.warning('Entrena K-Means primero:\n\n'
                                   '```\npython -m src.clustering\n```')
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
        st.subheader('Métricas de clasificación')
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

        # ── K-Means + PCA (no supervisado) ──
        st.divider()
        st.subheader('Modelo no supervisado: K-Means + PCA')
        st.markdown("""
        Como comparación, se aplicó **K-Means** (k=5) sobre los espectrogramas
        reducidos con **PCA** (50 componentes, 84.9% varianza).
        Se usó el **método húngaro** para mapear clusters a etiquetas reales.
        """)

        col3, col4 = st.columns(2)
        clustering_path = RESULTS / 'clustering_pca.png'
        if clustering_path.exists():
            with col3:
                st.image(str(clustering_path), caption='PCA 2D: etiquetas reales vs. clusters')

        comparacion_path = RESULTS / 'comparacion_modelos.png'
        if comparacion_path.exists():
            with col4:
                st.image(str(comparacion_path), caption='CNN (98.3%) vs K-Means (40.0%)')

        st.markdown("""
        | Métrica | Valor |
        |---------|-------|
        | Accuracy (test) | 40.0% |
        | Adjusted Rand Index | 0.207 |
        | Normalized Mutual Info | 0.253 |
        | Silhouette Score | 0.285 |

        **Conclusión:** La CNN supervisada supera ampliamente al clustering
        no supervisado, demostrando que las etiquetas son esenciales para
        tareas de reconocimiento de hablantes.
        """)
