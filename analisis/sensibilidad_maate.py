"""Sensibilidad de la lista a los indicadores del MAATE y casos visibles para el baseline univariado."""
import runpy, json, os, sys, pandas as pd
os.chdir(sys.argv[1])
src = open(sys.argv[2] if len(sys.argv) > 2 else 'analisis_cap4.py').read(); ns = {}
exec(compile(src[:src.index("modelos = {}")], "cap4", "exec"), ns)
an = ns['ventanas'][ns['elegida']['ventana']]; info = ns['info']
cols = [c for c in ns['CONTENIDO'] if ns['P'].loc[ns['P'].index.get_level_values(1).isin(an), c].mean() >= ns['elegida']['umbral_ind']]
uf = ns['elegida']['umbral_fila']
def lista(cs):
    X, Xi = ns['construir'](an, cs, uf, 'historia'); S, v, _ = ns['scores'](Xi); el = ns['elegibles'](X, Xi)
    return ns['top'](S[el]), S, v, X, Xi
ref, S, votos, X, Xi = lista(cols)
B = ns['baseline'](Xi); m5 = int(round(ns['CONT'] * len(Xi))); topB = set(ns['top'](B, m5))
maate = [c for c in cols if info.loc[c, 'inst'] == 'MAATE']
Z = Xi.sub(Xi.mean()).div(Xi.std()); dom = Z.abs().idxmax(axis=1)
casos_maate = [i for i in ref if info.loc[dom[i], 'inst'] == 'MAATE']
out = dict(m5_baseline=m5, top30_en_top5pct_baseline=int(sum(i in topB for i in ref)),
           top30_max_abs_z_mayor_3=int(sum(Z.loc[i].abs().max() > 3 for i in ref)),
           casos_dominados_por_maate=len(casos_maate))
for nombre, cs in (('sin_MAATE', [c for c in cols if c not in maate]),
                   ('solo_destino_final', [c for c in cols if c not in maate[1:]]),
                   ('solo_unidades_moviles', [c for c in cols if c not in maate[:1]])):
    r2, *_ = lista(cs)
    resto = [i for i in ref if i not in casos_maate]
    out[nombre] = dict(indicadores=len(cs), filas=int(ns['construir'](an, cs, uf, 'historia')[1].shape[0]),
                       casos_no_maate_originales=len(resto), siguen_en_lista=int(sum(i in set(r2) for i in resto)),
                       jaccard_con_lista_original=round(len(set(ref) & set(r2)) / len(set(ref) | set(r2)), 3))
json.dump(out, open('sensibilidad_maate.json', 'w'), indent=1); print(json.dumps(out, indent=1))
