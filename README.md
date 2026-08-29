# Predicción del Consumo Eléctrico por Subestación

**Proyecto 1 — MSI608 · Aprendizaje Automático (2026)**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)

Pronóstico del consumo eléctrico horario (carga neta) de **7 subestaciones**, con un horizonte de
**una semana (168 horas)**, mediante un **modelo global** de aprendizaje profundo que atiende todas
las series simultáneamente a través de un *embedding* de subestación.

---

## Resultado principal

> **Ninguna de las 8 arquitecturas profundas evaluadas supera de forma práctica a la línea base
> *seasonal-naïve*.** El mejor modelo (MLP) la iguala en MAE (**+0.02%**) y la mejora marginalmente
> en RMSE (**−0.6%**). Las siete restantes quedan por debajo de simplemente repetir la última semana.

Este resultado es **negativo pero riguroso**, y constituye la principal aportación del trabajo: con
las variables disponibles en el conjunto de datos (sin temperatura, feriados ni eventos), la carga
eléctrica agregada es tan regular que la repetición del ciclo semanal ya captura prácticamente toda
la varianza predecible (R² = 0.893). La sección [Discusión](#discusión-por-qué-la-línea-base-es-tan-difícil-de-superar)
desarrolla la explicación.

### Comparación de modelos (conjunto de prueba, 2022)

| # | Modelo | MAE ↓ | RMSE ↓ | R² ↑ | nRMSE ↓ | Params | Tiempo (s) | Mejora MAE vs. base |
|---|---|---|---|---|---|---|---|---|
| 1 | **MLP** | **37.267** | **76.741** | **0.894** | **0.325** | 743.492 | 16.4 | **+0.02%** |
| — | *Seasonal-naïve (base)* | *37.273* | *77.213* | *0.893* | *0.327* | 0 | 0.0 | — |
| 2 | BiLSTM | 37.832 | 76.755 | 0.894 | 0.326 | 139.972 | 333.0 | −1.5% |
| 3 | GRU | 38.037 | 77.469 | 0.892 | 0.329 | 44.740 | 34.1 | −2.1% |
| 4 | Transformer-tuned | 38.337 | 77.488 | 0.892 | 0.329 | 50.180 | 196.1 | −2.9% |
| 5 | CNN-LSTM | 39.012 | 77.582 | 0.892 | 0.329 | 65.156 | 24.1 | −4.7% |
| 6 | LSTM | 39.342 | 78.337 | 0.890 | 0.332 | 49.220 | 45.0 | −5.6% |
| 7 | Transformer | 39.503 | 78.254 | 0.890 | 0.332 | 119.556 | 580.2 | −6.0% |
| 8 | CNN 1D | 40.570 | 79.594 | 0.886 | 0.338 | 46.564 | 9.0 | −8.8% |

*Métricas en unidades físicas, sobre el conjunto de prueba (2022) nunca visto durante el
entrenamiento. Fuente: [`models/comparacion_modelos.csv`](models/comparacion_modelos.csv).*

![Comparación de modelos](reports/figures/10-comparacion-mae-r2.png)

La evidencia visual es inequívoca: el pronóstico del MLP (azul) se superpone casi exactamente con la
línea base (rojo punteado). La red aprende, correctamente, que **hay muy poco que corregir**.

![Pronóstico a 168 h](reports/figures/11-pronostico-168h-vs-real.png)

---

## Metodología

### Planteamiento

- **Salida (y):** vector de 168 valores — el consumo horario de la próxima semana (multi-paso **directo**).
- **Entradas (X):**
  - *Secuencia* de las últimas **336 h** (2 semanas) con 8 canales: consumo escalado + características
    **cíclicas** de calendario (hora, día de semana y mes codificados con seno/coseno) + indicador de
    fin de semana. La codificación cíclica evita discontinuidades artificiales (p. ej. la hora 23 → 0).
  - *Identidad de la subestación*, transformada por una capa **`Embedding`**, que permite a un modelo
    global aprender el comportamiento propio de cada subestación compartiendo el resto de parámetros.

### Aprendizaje de residuos

En pronóstico de carga la línea base *seasonal-naïve* (repetir la última semana) es muy fuerte. Por
ello las redes se entrenan para predecir el **residuo** sobre esa línea base:

```
pronóstico = última_semana_observada + red(·)
```

El modelo parte de un punto sólido y solo debe aprender las desviaciones. Es práctica estándar en la
literatura de *Short-Term Load Forecasting*.

### Decisiones de diseño y su justificación

| Decisión | Motivo |
|---|---|
| No truncar valores negativos | Son **carga neta** real (generación distribuida), no errores: BUIN es exportadora neta el 99.7% del tiempo |
| `StandardScaler` **por subestación**, ajustado solo con train | Las series difieren en escala y signo; evita fuga de información hacia validación/prueba |
| Partición **temporal** train/validación | Respeta el orden cronológico; el último 20% de ventanas de cada subestación va a validación |
| Pérdida de **Huber** | Robusta a los outliers detectados en el EDA (se comporta como MSE para errores pequeños y como MAE para los grandes) |
| **MAPE descartado** | El consumo puede ser negativo o cero; se reportan MAE, RMSE, R² y nRMSE |
| `LOOKBACK = 336 h` | La ACF muestra picos marcados en los rezagos 24 y 168; dos semanas cubren dos ciclos completos |

### Arquitecturas comparadas

Las ocho comparten la **misma interfaz** (dos entradas + `Dense(168)` de salida), de modo que las
diferencias observadas se deben exclusivamente a la arquitectura interna.

| Modelo | Idea principal | Capa distintiva |
|---|---|---|
| Seasonal-naïve | Repetir la última semana observada | *(sin entrenamiento)* |
| MLP | Aplanar la ventana y aprender relaciones no lineales | `Dense` |
| CNN 1D | Extraer patrones locales y estacionales | `Conv1D` |
| LSTM / GRU | Memoria de dependencias temporales largas | `LSTM` / `GRU` |
| CNN-LSTM | La CNN extrae rasgos, la LSTM modela su dinámica | `Conv1D` + `LSTM` |
| BiLSTM | Recurrente bidireccional apilada, mayor capacidad | `Bidirectional(LSTM)` ×2 |
| Transformer | Auto-atención multi-cabeza (el mecanismo de los LLM) | `MultiHeadAttention` |
| Transformer-tuned | El anterior, con hiperparámetros optimizados | **Keras Tuner** `GridSearch` (8 combinaciones) |

---

## Discusión: por qué la línea base es tan difícil de superar

1. **La periodicidad semanal domina la señal.** La ACF muestra picos altísimos en los rezagos 24 y
   168. Repetir la última semana ya explica un R² de 0.893.
2. **Las redes aprenden un residuo cercano a cero.** Es la solución que minimiza la pérdida en
   validación: no es un fallo de entrenamiento, sino la constatación de que no hay mucho más que
   corregir con la información disponible.
3. **Falta información exógena.** Las desviaciones del patrón semanal se explican por **temperatura,
   feriados y eventos**, ausentes en este conjunto de datos. Es la limitación más determinante.
4. **Relación inversa entre complejidad y desempeño.** El MLP (16.4 s de entrenamiento) gana; el
   Transformer sin ajustar (580 s, 35× más lento) queda penúltimo. Con ~1.500 ventanas de
   entrenamiento, las arquitecturas de alta capacidad no disponen de datos suficientes.

Este resultado es coherente con la literatura: Hong & Fan (2016) insisten en comparar contra líneas
base ingenuas bien construidas, y Makridakis et al. (2018) documentan que los métodos simples
superan a los de aprendizaje automático en una fracción sustancial de las series.

---

## Hallazgos del análisis exploratorio

**Las subestaciones se dividen en dos perfiles operacionales opuestos.** Cinco son consumidoras
netas (media 150–370, <0.2% de valores negativos); **BUIN** (99.7% negativos, media ≈ −1.4) y
**FLORIDA** (72.3% negativos) son **exportadoras netas**. Esta heterogeneidad de escala y signo es
la que justifica el modelo global con *embedding* y el escalado individual.

![Valores negativos y media por subestación](reports/figures/01-negativos-y-media-por-subestacion.png)

**Estacionalidad en tres escalas** — diaria (24 h), semanal (laboral vs. fin de semana) y anual:

![Perfiles temporales](reports/figures/04-perfiles-horario-semanal-mensual.png)

**Autocorrelación:** los picos en los rezagos 24 y 168 confirman los ciclos diario y semanal, y
motivan la ventana de 2 semanas.

![ACF y PACF](reports/figures/07-acf-pacf-elsalto.png)

Las 12 figuras completas están en [`reports/figures/`](reports/figures/).

---

## Estructura del repositorio

```
.
├── notebooks/
│   └── Prediccion_Consumo_Electrico.ipynb   # ★ Entrega principal: pipeline completo, ejecutado
├── src/                                     # Extracción reutilizable de la lógica del cuaderno
│   ├── config.py                            #   Constantes y rutas
│   ├── data.py                              #   Carga + características de calendario
│   ├── features.py                          #   Escalado por subestación + ventaneo
│   ├── models.py                            #   Las 7 arquitecturas neuronales
│   └── evaluate.py                          #   Métricas, línea base y reconstrucción
├── scripts/
│   └── predict.py                           # Pronóstico de 168 h con el modelo entrenado
├── data/
│   ├── dataset_consumo_electrico/           # train.csv (2018–2021) · test.csv (2022)
│   ├── serie_diaria/data_ys.csv             # Serie diaria agregada (auxiliar)
│   └── README.md                            # Esquema y notas sobre los datos
├── models/                                  # Artefactos generados por el cuaderno
│   ├── modelo_final.keras                   #   Mejor modelo entrenado (MLP)
│   ├── scalers_por_subestacion.pkl          #   Escaladores (uno por subestación)
│   ├── metadata.json                        #   Configuración + métricas + mapeo
│   └── comparacion_modelos.csv              #   Tabla comparativa
├── reports/figures/                         # 12 figuras exportadas del cuaderno
├── docs/                                    # Enunciado y presentación del curso
├── requirements.txt
└── LICENSE
```

> El cuaderno es **autocontenido** por decisión deliberada: es la entrega académica y debe poder
> leerse de principio a fin sin saltar a otros archivos. El paquete `src/` reproduce esa misma lógica
> en forma de módulos reutilizables para el uso desde scripts.

---

## Reproducir el entorno

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Aceleración GPU en Apple Silicon (opcional, solo macOS):
pip install tensorflow-metal==1.2.0
```

> **Importante:** no actualizar TensorFlow por encima de **2.19.1** en macOS. `tensorflow-metal 1.2.0`
> solo es compatible hasta TF 2.19.x.

## Ejecutar

### Cuaderno completo (EDA + entrenamiento + evaluación)

```bash
python -m ipykernel install --user --name python3 --display-name "Python 3 (.venv)"
jupyter lab notebooks/Prediccion_Consumo_Electrico.ipynb

# o de forma no interactiva:
jupyter nbconvert --to notebook --execute --inplace notebooks/Prediccion_Consumo_Electrico.ipynb
```

Al ejecutarse, el cuaderno regenera todos los análisis, entrena las 8 arquitecturas y exporta el
modelo final y sus artefactos en `models/`. Tiempo aproximado en un Apple M2: **~20 minutos**.

### Pronóstico con el modelo ya entrenado

```bash
python scripts/predict.py --listar
python scripts/predict.py --subestacion ELSALTO --grafico
python scripts/predict.py --subestacion BUIN --fecha-inicio 2022-06-01
```

Salida de ejemplo:

```
Modelo          : MLP
Subestación     : ELSALTO
Historia usada  : 2022-01-01 00:00:00 -> 2022-01-14 23:00:00
Horizonte (168h): 2022-01-15 00:00:00 -> 2022-01-21 23:00:00

MAE  modelo   40.723 | seasonal-naïve   43.099
RMSE modelo   51.944 | seasonal-naïve   53.533
```

---

## Limitaciones

- **No se incorporaron variables exógenas** (temperatura, feriados, festivos). Es, con diferencia, la
  limitación más determinante de los resultados.
- La partición train/validación **no incluye un *purge gap***: el objetivo de la última ventana de
  entrenamiento se solapa con el historial de las primeras ventanas de validación. El efecto es
  acotado (una ventana sobre ~1.500), pero es una imprecisión metodológica conocida.
- El horizonte de 168 h se predice de forma directa; **no se modeló la incertidumbre** (intervalos de
  predicción).
- Con `STRIDE = 24 h` se dispone de ~1.500 ventanas de entrenamiento, un volumen reducido para
  arquitecturas de alta capacidad.

## Trabajo futuro

1. **Añadir covariables meteorológicas y de calendario del horizonte** — la vía con mayor
   probabilidad de romper el techo impuesto por la línea base.
2. Reducir el `STRIDE` a 1 h para multiplicar por 24 el número de ventanas de entrenamiento.
3. Arquitecturas *seq2seq* con atención y modelos tipo *Temporal Fusion Transformer*.
4. Pronóstico **probabilístico** (cuantiles) y validación **walk-forward** con *purge gap*.

---

## Referencias

1. Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: A tutorial review.
   *International Journal of Forecasting*, 32(3), 914–938.
2. Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-Term Residential
   Load Forecasting Based on LSTM Recurrent Neural Network. *IEEE Transactions on Smart Grid*, 10(1), 841–851.
3. Lai, G., Chang, W.-C., Yang, Y., & Liu, H. (2018). Modeling Long- and Short-Term Temporal Patterns
   with Deep Neural Networks (LSTNet). *SIGIR '18*, 95–104.
4. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for
   interpretable multi-horizon time series forecasting. *IJF*, 37(4), 1748–1764.
5. Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and Machine Learning
   forecasting methods: Concerns and ways forward. *PLoS ONE*, 13(3), e0194889.
6. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 2017*.

---

## Autor

**José Rubio** — Magíster en Ciencia de Datos
Proyecto 1, MSI608 Aprendizaje Automático, 2026

## Licencia

[MIT](LICENSE)
