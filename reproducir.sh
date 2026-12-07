#!/usr/bin/env bash
# Reproduce todas las cifras del TFM. Uso: bash reproducir.sh   (desde la raíz del repositorio)
# Requisitos: Python 3.13 y `pip install -r requirements.txt`; el corte descomprimido en ./data-tfm (ver MANIFIESTO_CORTE.txt).
# Variable opcional: SALTAR_PIPELINE=ruta/a/un/lago ya generado (omite el paso 1, que tarda unos 35 minutos).
set -euo pipefail
R=$(pwd); S=$R/salidas; mkdir -p "$S"
if [ -z "${SALTAR_PIPELINE:-}" ]; then
  echo "== 1. Data lake (dos ejecuciones, ~35 min cada una)"
  for L in lago_a lago_b; do
    python pipeline/pipeline_tfm.py data-tfm "$S/$L" referencias/dpa_cantones.csv
    python pipeline/consolidar.py "$S/$L" data-tfm
  done
  python pipeline/resumen_pipeline.py "$S/lago_a" "$S/lago_b" "$S/resultados_pipeline.json"
  LAGO=$S/lago_a
else
  LAGO=$SALTAR_PIPELINE
fi
echo "== 2. Calidad complementaria"
python pipeline/r2_unicidad.py "$LAGO" referencias/dpa_cantones.csv "$S/r2_unicidad.json"
python pipeline/h1_complementos.py "$LAGO" "$S/salidas_h1"
python pipeline/analisis_mp.py "$LAGO/consolidada/matriz_canton_anio_28ind.csv" referencias/poblacion_por_codigo.csv "$S/salidas_mp"
python pipeline/perfil_territorial.py "$LAGO" referencias/poblacion_por_codigo.csv "$S/perfil_221.xlsx"
echo "== 3. Modelo"
M=$S/modelo; mkdir -p "$M"
cp "$LAGO/consolidada/matriz_canton_anio_28ind.csv" referencias/dpa_cantones.csv referencias/poblacion_cantonal_censo2022.csv referencias/r5_violaciones_filas.csv "$M/"
python analisis/matriz_32ind.py "$M/matriz_canton_anio_28ind.csv" referencias/mdh_canton_anio.csv "$M/matriz_canton_anio_32ind.csv"
cp analisis/*.py "$M/"; cd "$M"
python analisis_cap4.py
python analisis_v5.py analisis_cap4.py
python recuperacion_r5.py analisis_cap4.py r5_violaciones_filas.csv
python analisis_v6.py analisis_cap4.py matriz_canton_anio_32ind.csv
python casos_sres.py
python fig_v5.py
echo "== 4. Sensibilidades"
python sensibilidad_tamano.py . analisis_cap4.py
python sensibilidad_maate.py . analisis_cap4.py
python comparar_detectores.py analisis_cap4.py r5_violaciones_filas.csv   # sensibilidad posterior a la elección del detector (Tabla 18)
python sensibilidad_parametros.py analisis_cap4.py analisis_v6.py matriz_canton_anio_32ind.csv r5_violaciones_filas.csv   # Mahalanobis en la Tabla 17 y Tabla 19
cd "$R"
python pipeline/indicadores_regla.py "$LAGO/consolidada/canton_anio.parquet" referencias/dpa_cantones.csv "$S/matriz_regla.csv" "$S/catalogo_indicadores.csv"
echo "Listo. Compare las salidas en $S con resultados/ (tabla del README)."
