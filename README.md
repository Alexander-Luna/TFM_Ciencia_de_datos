# Integración y consolidación territorial de datos abiertos gubernamentales del Ecuador

Trabajo Fin de Máster · Maestría en Ciencia de Datos · UIDE · Grupo 10, Tema 50.

## Requisitos
- Python 3.13 y `pip install -r requirements.txt` (versiones exactas usadas en el documento).
- El corte del portal datosabiertos.gob.ec del 20/08/2026 (`data-tfm.zip`, 511 MB). No se versiona por tamaño: se solicita al grupo. Verifique su SHA-256 con `MANIFIESTO_CORTE.txt` y descomprímalo en la raíz del repositorio, de modo que exista `./data-tfm/INDICE.csv` (sin la carpeta `__MACOSX`).

## Reproducir
```bash
bash reproducir.sh                              # todo (~75 min)
SALTAR_PIPELINE=salidas/lago_a bash reproducir.sh   # pasos 2 a 4 sobre un lago ya generado (~8 min)
```
`reproducir.sh` escribe todo en `./salidas/`. Tiempos aproximados: paso 1, 35 min por ejecución; paso 2, 1 min; paso 3, 6 min; paso 4, 3 min.
En el paso 1 es normal que 820 de los 1.246 archivos se registren con el error «sin columna canton»: publican a nivel nacional, provincial o de establecimiento y no entran a la consolidación cantonal.

## Dónde comparar cada salida
| Salida en `salidas/` | Referencia en `resultados/` | Usada en |
|---|---|---|
| `lago_a/calidad/calidad_por_archivo.csv`, `lago_a/consolidada/*`, `lago_a/cruda/_manifiesto_sha256.csv` | `pipeline/` | 4.1.1, Tablas 4, 22 y 23 |
| `lago_a/estandarizada/**` (huellas) | `pipeline/huellas_capa_estandarizada.csv` | Idempotencia |
| `resultados_pipeline.json` | `pipeline/resultados_pipeline.json` | H1, Tabla 13 |
| `r2_unicidad.json`, `salidas_h1/`, `salidas_mp/`, `perfil_221.xlsx` | `pipeline/` | 4.1.1, 4.2.5, Apéndice E |
| `modelo/salidas/` | `modelo/cap4/` | Tablas 6, 10–12, 16, 20, 21; Figuras 2, 3, 5 |
| `modelo/salidas_v5/` | `modelo/v5/` | Tablas 14 y 15, Figura 4 |
| `modelo/salidas_v6/` | `modelo/v6/` | Tabla 17, estabilidad por caso |
| `modelo/salidas_detectores/` | `detectores/` | Tabla 18 (sensibilidad posterior a la elección del detector; requiere pyod) |
| `modelo/salidas_parametros/` | `parametros/` | Columna Mahalanobis de la Tabla 17, Tabla 19 y visibilidad de los 30 casos (13 con \|z\| > 3) |
| `modelo/recuperacion_r5.json` | `modelo/recuperacion_r5.json` | Criterio (a), R5 |
| `modelo/sensibilidad_*.json`, `matriz_regla.csv`, `catalogo_indicadores.csv` | `sensibilidades/` | 4.2.7, Excel de auditoría |

Los .xlsx guardan su fecha de creación: compárelos por contenido, no por suma SHA-256. Todos los demás archivos deben coincidir byte a byte.

## Estructura
- `pipeline/`: capas cruda, estandarizada y consolidada (`pipeline_tfm.py`, `consolidar.py`), métricas de H1 (`resumen_pipeline.py`, `r2_unicidad.py`, `h1_complementos.py`), matriz de presencia (`analisis_mp.py`), perfil territorial (`perfil_territorial.py`) y regla reproducible de indicadores (`indicadores_regla.py`).
- `analisis/`: modelo (S_ens, baseline, S_res), inyección, estabilidad (`analisis_cap4.py`, `analisis_v5.py`, `analisis_v6.py`, `casos_sres.py`, `fig_v5.py`), recuperación de R5 (`recuperacion_r5.py`), matriz ampliada con el MDH (`matriz_32ind.py`) y sensibilidades.
- `referencias/`: DPA del INEC, población del Censo 2022, catálogo de los 28 indicadores, indicadores del MDH (`mdh_canton_anio.csv`) y violaciones de R5 (`r5_violaciones_filas.csv`, contadas con `analisis/contar_r5.py` sobre los 37 archivos mensuales del MDH publicados en el portal hasta la fecha del corte).
- `resultados/`: salidas usadas en el documento.
