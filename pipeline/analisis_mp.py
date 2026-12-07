"""Análisis de la matriz de presencia M_P (anomalías de publicación).
Uso: python analisis_mp.py MATRIZ_28IND_CSV POBLACION_CSV SALIDA_DIR"""
import sys, os, json, pandas as pd, numpy as np
M = pd.read_csv(sys.argv[1], dtype={'cod_canton': str}); pob = pd.read_csv(sys.argv[2], dtype={'cod_canton': str})
os.makedirs(sys.argv[3], exist_ok=True)
cols = [c for c in M.columns[2:] if 'precios' not in c and 'encuesta-familiar' not in c]
P = (M.set_index(['cod_canton', 'anio'])[cols] > 0).astype(int)
cov = P.groupby(level='anio').mean()                       # cobertura cantonal por indicador y año
# 1) años sin publicación: el indicador existe en otros años (cobertura > 50 %) y en este año no hay ningún cantón
huecos = []
for c in cols:
    s = cov[c]; activos = s[s > 0.5].index
    if len(activos) == 0: continue
    for a in range(int(min(activos)), int(max(activos)) + 1):
        if s.get(a, 0) == 0: huecos.append(dict(indicador=c.split('|')[1].strip(), anio=a))
# 2) ausencias selectivas: indicador-año con cobertura >= 90 % y cantones que no aparecen
aus = []
for c in cols:
    for a, v in cov[c].items():
        if v >= 0.90:
            falt = P.xs(a, level='anio')[c]; falt = falt[falt == 0].index.tolist()
            for k in falt: aus.append(dict(indicador=c.split('|')[1].strip(), anio=int(a), cod_canton=k))
A = pd.DataFrame(aus)
rep = A.groupby('cod_canton').size().rename('ausencias').reset_index().merge(pob, on='cod_canton', how='left') if len(A) else pd.DataFrame()
celdas_alta = int(sum((cov[c] >= 0.90).sum() for c in cols))
R = dict(indicadores=len(cols), celdas_indicador_anio_con_cobertura_90=celdas_alta, ausencias_selectivas=len(A),
         cantones_con_ausencias=int(A.cod_canton.nunique()) if len(A) else 0,
         cantones_con_5_o_mas=int((rep.ausencias >= 5).sum()) if len(rep) else 0,
         anios_sin_publicacion=huecos,
         rho_ausencias_poblacion=round(float(rep.ausencias.corr(np.log(rep.iloc[:, -1].astype(float)), method='spearman')), 3) if len(rep) else None)
rep.sort_values('ausencias', ascending=False).to_csv(os.path.join(sys.argv[3], 'mp_ausencias_por_canton.csv'), index=False)
A.to_csv(os.path.join(sys.argv[3], 'mp_ausencias_detalle.csv'), index=False)
cov.round(3).T.to_csv(os.path.join(sys.argv[3], 'mp_cobertura_indicador_anio.csv'))
json.dump(R, open(os.path.join(sys.argv[3], 'resultados_mp.json'), 'w'), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1)); print(rep.sort_values('ausencias', ascending=False).head(12).to_string())
