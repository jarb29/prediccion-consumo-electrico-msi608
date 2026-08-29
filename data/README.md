# Datos

## `dataset_consumo_electrico/`

Serie horaria de consumo (carga neta) de 7 subestaciones eléctricas.

| Archivo | Período | Registros |
|---|---|---|
| `train.csv` | 2018-01-01 → 2021-12-31 | 244.391 |
| `test.csv`  | 2022-01-01 → 2022-12-31 | 61.313 |

**Esquema**

| Columna | Tipo | Descripción |
|---|---|---|
| `subestacion` | texto | AJAHUEL, BUIN, CHENA, CNAVIA, ELSALTO, FLORIDA, LOSALME |
| `fecha` | datetime | Marca temporal horaria |
| `consumo` | float | Carga neta (demanda − generación distribuida local) |

**Nota importante sobre los valores negativos.** `consumo` es *carga neta* y puede ser negativo:
BUIN presenta valores negativos el 99.7% del tiempo y FLORIDA el 72.3%, porque su generación local
supera con frecuencia a la demanda. **No son errores** y no deben eliminarse ni truncarse. Esto
también invalida el uso de métricas porcentuales como el MAPE.

**Completitud.** ~150 horas faltantes por subestación sobre ~35.000 (<0.5%), tratadas por
interpolación temporal en el preprocesamiento.

## `serie_diaria/data_ys.csv`

Serie diaria agregada (`year`, `month`, `day`, `consumption`). Vista auxiliar de apoyo; el modelo
no la utiliza.
