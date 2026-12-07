"""H1: muestra para auditar la homologación, completitud sin año inferido, unicidad por institución y nivel parroquial.
Uso: python h1_complementos.py LAGO SALIDA_DIR"""
import os, re, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, pyarrow.parquet as pq, pipeline_tfm as p
L, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
q = pd.read_csv(f'{L}/calidad/calidad_por_archivo.csv'); ok = q[q.error.isna()]
dup = set(pd.read_csv(f'{L}/consolidada/duplicados_de_formato.csv').archivo)
dpa = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'referencias', 'dpa_cantones.csv'), dtype=str).set_index('cod_canton')
valores = collections.Counter(); sin_inf = collections.Counter(); parr = collections.defaultdict(set); parr_inst = collections.defaultdict(set)
for r in ok.itertuples():
    t = pq.read_table(os.path.join(L, 'estandarizada', r.institucion, r.archivo.replace('.', '_') + '.parquet')).to_pandas()
    cols = [c for c in t.columns if not c.startswith('_')]; ic, ip, ipe = p.roles(cols)
    cc = cols[ic]
    g = t.groupby([t[cc].astype(str).str.strip(), t['_cod_provincia'].fillna(''), t['_cod_canton'].fillna(''), t['_paso_homologacion'].fillna('')]).size()
    for (v, pv, c, paso), n in g.items(): valores[(r.institucion, v, pv, c, paso)] += n
    # completitud sin año inferido: el año solo cuenta si viene de una columna del archivo
    if ipe >= 0:
        y = t[cols[ipe]].map(p.anio)
        okc = t['_cod_canton'].notna() & y.notna()
    else:
        okc = pd.Series(False, index=t.index)
    sin_inf[r.institucion] += int(okc.sum()); sin_inf['_filas_' + r.institucion] += len(t)
    # parroquia: nombres distintos publicados por año (cota superior, sin homologar)
    ipar = next((j for j, c in enumerate(cols) if re.search(r'\bPARROQUIA\b', p.U(c)) and not re.search(r'COD', p.U(c))), -1)
    if ipar >= 0:
        yy = t['_anio']
        for (a, cant, nom) in set(zip(yy, t['_cod_canton'], t[cols[ipar]].astype(str).map(p.U))):
            if pd.notna(a) and cant and nom: parr[(int(a), r.institucion)].add((cant, nom)); parr_inst[r.institucion].add((cant, nom))
V = pd.DataFrame([(*k, n) for k, n in valores.items()], columns=['institucion', 'valor_publicado', 'cod_provincia', 'cod_canton', 'paso', 'filas'])
V['canton_asignado'] = V.cod_canton.map(lambda c: dpa.canton.get(c, '') if c else '')
V['provincia_asignada'] = V.cod_canton.map(lambda c: dpa.provincia.get(c, '') if c else '')
rng = np.random.default_rng(2026); muestras = []
for paso, n in (('alias', 60), ('similitud', 60), ('cabecera', 60), ('nombre', 60), ('codigo', 40), ('sin_resolver', 40)):
    s = V[V.paso == paso]
    if len(s): muestras.append(s.sample(min(n, len(s)), random_state=2026, weights=None))
M = pd.concat(muestras)[['paso', 'institucion', 'valor_publicado', 'canton_asignado', 'provincia_asignada', 'filas']]
M['¿correcto? (sí/no)'] = ''; M['comentario'] = ''
M.to_excel(f'{OUT}/muestra_homologacion_para_revisar.xlsx', index=False)
dist = V.groupby('paso').agg(valores_distintos=('valor_publicado', 'size'), filas=('filas', 'sum')).reset_index()
# completitud sin inferencia
tot = ok.filas.sum(); sin = sum(v for k, v in sin_inf.items() if not k.startswith('_'))
# unicidad por institución
un = []
for inst, g in ok.groupby('institucion'):
    gd = g[g.archivo.isin(dup)]; gk = g[~g.archivo.isin(dup)]
    un.append(dict(institucion=inst, filas=int(g.filas.sum()), duplicacion_antes=round(100 * (g.dup.sum() + gd.filas.sum()) / g.filas.sum(), 1),
                   duplicacion_despues=round(100 * gk.dup.sum() / gk.filas.sum(), 1) if len(gk) else None))
pd.DataFrame(un).to_csv(f'{OUT}/unicidad_por_institucion.csv', index=False)
# parroquia: cota superior de la matriz parroquia-año
P = collections.Counter()
for (a, inst), s in parr.items():
    for x in s: P[(x, a)] += 1
inst_par = sorted(parr_inst)
celdas = pd.Series(P)
R = dict(valores_distintos_por_paso=dist.to_dict('records'),
         completitud_llave_sin_anio_inferido=round(100 * sin / tot, 1), completitud_llave_con_inferencia=round(100 * ok.keyD.sum() / tot, 1),
         completitud_antes=round(100 * ok.keyA.sum() / tot, 1),
         parroquia=dict(instituciones_con_columna=len(inst_par), lista=inst_par,
                        parroquias_publicadas_distintas=len({x for (x, a) in P}),
                        filas_parroquia_anio_con_2_o_mas_instituciones=int((celdas >= 2).sum()),
                        filas_parroquia_anio_con_4_o_mas_instituciones=int((celdas >= 4).sum())))
json.dump(R, open(f'{OUT}/h1_complementos.json', 'w'), ensure_ascii=False, indent=1, default=str); print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
