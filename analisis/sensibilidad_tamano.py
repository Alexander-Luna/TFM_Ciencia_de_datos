"""Sensibilidad del ranking al tamaño del cantón (cociente de localización en cantones pequeños)."""
import runpy, json, numpy as np, pandas as pd, os, sys
os.chdir(sys.argv[1])
G = runpy.run_path(sys.argv[2] if len(sys.argv) > 2 else 'analisis_cap4.py', run_name='x')
res, X, Xi, S, votos, B, R, jsub, ref = G['modelos']['elegida']
POB = G['POB']; elegibles = G['elegibles']; scores = G['scores']; top = G['top']; jac = G['jac']
pob = pd.Series(S.index.get_level_values(0).map(POB).astype(float), index=S.index)
el = elegibles(X, Xi)
out = {}
for u in (5000, 10000, 20000):
    out[f'filas_elegibles_<{u}'] = round(float((pob[el] < u).mean()) * 100, 1)
    out[f'top30_<{u}'] = int((pob.loc[ref] < u).sum())
# dispersión del log(CL) observado según tamaño: |log CL| vs log(población)
Xl = X.stack().rename('lcl').reset_index(); Xl['pob'] = Xl.cod_canton.map(POB).astype(float)
out['rho_abs_logCL_vs_logpob'] = round(float(Xl.lcl.abs().corr(np.log(Xl.pob), method='spearman')), 3)
q = pd.qcut(Xl.pob, 4, labels=['Q1 (más pequeños)', 'Q2', 'Q3', 'Q4 (más grandes)'])
out['sd_logCL_por_cuartil_poblacion'] = {str(k): round(float(v), 3) for k, v in Xl.groupby(q, observed=True).lcl.std().items()}
out['limites_cuartiles'] = [int(x) for x in Xl.pob.quantile([0, .25, .5, .75, 1]).values]
# re-estimar excluyendo cantones pequeños
for u in (5000, 10000):
    keep = pob >= u
    Xk, Xik = X[keep], Xi[keep]
    Sk = scores(Xik)[0]; elk = elegibles(Xk, Xik)
    refk = top(Sk[elk])
    ref_grandes = [i for i in ref if pob.loc[i] >= u]
    out[f'excluyendo_<{u}'] = dict(filas=int(keep.sum()), casos_originales_que_quedan=len(ref_grandes),
                                    de_ellos_en_nueva_lista=int(len(set(ref_grandes) & set(refk))),
                                    jaccard_lista_nueva_vs_original_restringida=round(jac(ref_grandes, refk[:len(ref_grandes)]), 3) if ref_grandes else None)
# votos de la lista
out['top30_votos'] = {int(k): int(v) for k, v in votos.loc[ref].value_counts().sort_index().items()}
t = pd.DataFrame({'S_ens': S.loc[ref], 'votos': votos.loc[ref], 'poblacion': pob.loc[ref]}).reset_index()
t['canton'] = t.cod_canton.map(G['NOMBRE']); t.to_csv('top30_poblacion.csv', index=False)
json.dump(out, open('sensibilidad_tamano.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
