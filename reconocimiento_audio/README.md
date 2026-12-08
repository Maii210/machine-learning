# Reconocimiento de Hablantes — Grupo 22

Proyecto de Ciencia de Datos y Machine Learning, UMSS.

Identifica a los **7 integrantes del grupo** a partir de grabaciones de voz usando 3 modelos:
- **CNN** (supervisado): Red neuronal convolucional sobre espectrogramas Mel
- **K-Means + PCA** (no supervisado): Clustering con reducción de dimensionalidad
- **HDBSCAN + PCA** (no supervisado): Clustering basado en densidad

## Requisitos

```bash
pip install -r requirements.txt
```

Dependencias principales: TensorFlow, librosa, scikit-learn, hdbscan, streamlit, matplotlib, joblib.

## Preparar el dataset

1. Cada integrante graba 1-2 minutos de audio (WAV, MP3 o M4A).
2. Colocar los archivos en `audios_raw/` con el nombre del integrante:
   ```
   audios_raw/
   ├── Victor_Avalos.wav
   ├── Stefany_Espinoza.wav
   ├── Willian_Gonza.wav
   ├── Alexander_Oropeza.wav
   ├── Boris_Ramos.wav
   ├── Miguel_Rodriguez.wav
   └── Mariel_Terrazas.wav
   ```
3. Ejecutar el script de corte:
   ```bash
   python cortar_audio.py
   ```
   Genera clips de 1 segundo en `dataset/<nombre>/`.

## Entrenar los modelos

```bash
# 1. CNN (supervisado)
python -m src.train

# 2. Evaluar CNN
python -m src.evaluate

# 3. K-Means (no supervisado)
python -m src.clustering

# 4. HDBSCAN (no supervisado)
python -m src.hdbscan_model
```

## Ejecutar la aplicación web

```bash
streamlit run app.py
```

La app tiene 3 páginas:
- **Dataset**: Visualización del dataset y espectrogramas
- **Reconocimiento**: Subir audio o grabar para identificar hablante (3 modelos)
- **Evaluación**: Métricas, matrices de confusión y comparación de modelos

## Métricas

Cada modelo reporta como mínimo:
- **Exactitud (Accuracy)**
- **Sensibilidad (Recall)**
- **F1-Score**

## Estructura del proyecto

```
reconocimiento_audio/
├── app.py                 # Aplicación Streamlit
├── cortar_audio.py        # Script para cortar audios largos
├── requirements.txt       # Dependencias
├── src/
│   ├── config.py          # Configuración (hablantes, rutas)
│   ├── preprocessing.py   # Extracción de espectrogramas Mel
│   ├── dataset.py         # Carga y división del dataset
│   ├── modelo.py          # Arquitectura CNN
│   ├── train.py           # Entrenamiento CNN
│   ├── evaluate.py        # Evaluación y métricas CNN
│   ├── predict.py         # Predicción con modelo entrenado
│   ├── clustering.py      # K-Means + PCA
│   └── hdbscan_model.py   # HDBSCAN + PCA
├── dataset/               # Clips de audio por hablante
├── models/                # Modelos entrenados (no en git)
└── resultados/            # Figuras y métricas generadas
```

## Integrantes

| # | Nombre |
|---|--------|
| 1 | Avalos Serrano Victor Luis |
| 2 | Espinoza Usnaya Stefany |
| 3 | Gonza Rojas Willian D. |
| 4 | Oropeza Bañado Alexander |
| 5 | Ramos Gabriel Boris Javier |
| 6 | Rodríguez Peña Miguel |
| 7 | Terrazas Villarroel Mariel |
