"""R2 (concordancia código–nombre del cantón) y unicidad, antes y después, sobre la capa estandarizada.
Uso: python r2_unicidad.py LAGO DPA_CSV SALIDA_JSON"""
import sys, os, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, pyarrow.parquet as pq, pipeline_tfm as p
L, dpa_csv, out = sys.argv[1:4]
D = p.DPA(dpa_csv)
COD = re.compile(r'^(COD(IGO)?|ID|DPA) (DPA )?CANT(ON)?$|^COD(IGO)? (DPA )?CANTON$|^CODIGO CANTON$')
NOM = re.compile(r'^(NOMBRE (DEL )?)?CANTON$|^DES CANTON$|^CANTON NOMBRE$|^NOM CANTON$|^DPA DESCAN$')
res = collections.Counter(); por = {}
for inst in sorted(os.listdir(os.path.join(L, 'estandarizada'))):
    for f in sorted(os.listdir(os.path.join(L, 'estandarizada', inst))):
        t = pq.read_table(os.path.join(L, 'estandarizada', inst, f)).to_pandas()
        cols = [c for c in t.columns if not c.startswith('_')]
        U = {c: p.U(c) for c in cols}
        cc = [c for c in cols if COD.search(U[c])]; cn = [c for c in cols if NOM.search(U[c]) and c not in cc]
        if not cc or not cn: continue
        cc, cn = cc[0], cn[0]
        prov = t['_cod_provincia']
        n = 0; a = 0; d = 0
        for codv, nomv, pv in zip(t[cc].astype(str), t[cn].astype(str), prov):
            if not codv.strip() or not nomv.strip(): continue
            n += 1
            ca = D.cant_antes(codv.strip(), pv); na = D.cant_antes(nomv.strip(), pv)      # exactos, sin tratamiento
            a += bool(ca and na and ca == na)
            cd, _ = D.cant_desp(codv, pv); nd, _ = D.cant_desp(nomv, pv)
            d += bool(cd and nd and cd == nd)
        res['n'] += n; res['antes'] += a; res['despues'] += d
        x = por.setdefault(inst, collections.Counter()); x['archivos'] += 1; x['n'] += n; x['antes'] += a; x['despues'] += d
q = pd.read_csv(os.path.join(L, 'calidad', 'calidad_por_archivo.csv')); ok = q[q.error.isna()]
dup = pd.read_csv(os.path.join(L, 'consolidada', 'duplicados_de_formato.csv'))
filas_dup_formato = int(ok[ok.archivo.isin(dup.archivo)].filas.sum())
R = dict(R2=dict(filas=res['n'], antes=round(100 * res['antes'] / res['n'], 1), despues=round(100 * res['despues'] / res['n'], 1),
                 archivos=sum(v['archivos'] for v in por.values()),
                 por_institucion={k: dict(archivos=v['archivos'], filas=v['n'], antes=round(100 * v['antes'] / v['n'], 1), despues=round(100 * v['despues'] / v['n'], 1)) for k, v in por.items() if v['n']}),
         unicidad=dict(filas=int(ok.filas.sum()), filas_identicas_en_archivo=int(ok.dup.sum()), pct_identicas=round(100 * ok.dup.sum() / ok.filas.sum(), 1),
                       archivos_duplicados_de_formato=len(dup), filas_duplicadas_entre_archivos=filas_dup_formato,
                       pct_duplicacion_antes=round(100 * (ok.dup.sum() + filas_dup_formato) / ok.filas.sum(), 1),
                       pct_duplicacion_despues=round(100 * ok[~ok.archivo.isin(dup.archivo)].dup.sum() / ok[~ok.archivo.isin(dup.archivo)].filas.sum(), 1)))
json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1); print(json.dumps(R, ensure_ascii=False, indent=1))
