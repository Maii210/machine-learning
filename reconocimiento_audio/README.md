# Audio CNN — Grupo 22
Prototipo académico local de clasificación de cinco sonidos e identificación cerrada de tres hablantes voluntarios. Dos CNN 2D independientes sobre espectrogramas log-Mel (128 × 130 × 1). No es un sistema de autenticación ni reconoce desconocidos de forma fiable.

## Instalación Windows / PowerShell
Instala Python 3.11 de 64 bits, abre esta carpeta en VS Code y ejecuta:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Recopilación
En Dataset selecciona participante, sonido, sesión y conjunto. Graba un clip individual de hasta 3 segundos o carga WAV. Obtén consentimiento. Usa por ejemplo diez sesiones independientes por participante, siete para train, una o dos para val y las restantes para test; con 20 sesiones usa 14/3/3. Cada sesión debe contener todas las categorías. Objetivo inicial: 100 clips por participante y categoría, 1500 en total, no un mínimo obligatorio. Varía frases, micrófonos y condiciones; todos deben decir algunas frases iguales. No copies clips ni dividas una grabación original entre conjuntos. Usa identificadores de sesión distintos para jornadas independientes. Guarda el dataset de forma privada.

## Entrenamiento
En otra terminal de la misma carpeta:

```powershell
.\.venv\Scripts\python.exe -m src.train --epochs 50
.\.venv\Scripts\python.exe -m src.evaluate
```

Para comprobar el flujo con un dataset pequeño puedes usar --epochs 2. No interpretes esa prueba como evaluación definitiva. El entrenamiento exige las cinco clases y los tres hablantes en train y val; la evaluación exige lo mismo en test. Los modelos quedan en models/ y las métricas reales en resultados/. No ajustes hiperparámetros usando test. Evalúa también el flujo completo con grabaciones nuevas, incluyendo ruido, silencio y sonidos desconocidos; registra errores y limitaciones.

## Uso
En Reconocimiento graba o carga WAV de hasta tres segundos, confirma si es un participante autorizado y presiona Analizar. La CNN de hablantes solo se ejecuta cuando la CNN de sonidos predice PALABRA. En Evaluación se muestran métricas y gráficas después de ejecutar evaluate. Los puntajes Softmax no son confianza calibrada. Los modelos se entrenan desde cero con datos del grupo; no se incluyen grabaciones ni pesos entrenados. Los resultados de las dos CNN se evalúan por separado, no equivalen a la exactitud del sistema combinado.

## Evidencias para el informe
Captura la tabla del dataset, espectrogramas reales, terminal de entrenamiento, curvas de accuracy/loss, matrices de confusión, reportes y predicciones sobre clips nuevos. No inventes cifras.

## Archivos
src/config.py: parámetros; dataset.py: metadatos y carga; preprocessing.py: señal y Mel; modelo.py: CNN; train.py: entrenamiento; evaluate.py: métricas; predict.py: inferencia; app.py: interfaz.
