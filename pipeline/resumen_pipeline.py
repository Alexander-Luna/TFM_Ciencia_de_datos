"""Resume las métricas de calidad del corte completo y verifica idempotencia.
Uso: python resumen_pipeline.py LAGO_A LAGO_B SALIDA_JSON
"""
import hashlib, json, os, sys
import pandas as pd

def pct(a, b): return round(100 * a / b, 1) if b else None

def metricas(d):
    f = d.filas.sum()
    return dict(
        archivos=int(len(d)), filas=int(f),
        homologacion=[pct(d.terrA.sum(), f), pct(d.terrD.sum(), f)],
        completitud_llave=[pct(d.keyA.sum(), f), pct(d.keyD.sum(), f)],
        periodo=[pct(d.perA.sum(), f), pct(d.perD.sum(), f)],
        R1=[pct(d.r1A.sum(), d.r1n.sum()), pct(d.r1D.sum(), d.r1n.sum())],
        R3=[pct(d.r3A.sum(), f), pct(d.r3D.sum(), f)],
        R4=[pct(d.r4A.sum(), d.r4n.sum()), pct(d.r4D.sum(), d.r4dn.sum())],
        consistencia=[round(sum(x for x in [pct(d.r1A.sum(), d.r1n.sum()), pct(d.r3A.sum(), f), pct(d.r4A.sum(), d.r4n.sum())] if x is not None) /
                            sum(1 for x in [d.r1n.sum(), f, d.r4n.sum()] if x), 1),
                      round(sum(x for x in [pct(d.r1D.sum(), d.r1n.sum()), pct(d.r3D.sum(), f), pct(d.r4D.sum(), d.r4dn.sum())] if x is not None) /
                            sum(1 for x in [d.r1n.sum(), f, d.r4dn.sum()] if x), 1)],
        filas_identicas=[int(d.dup.sum()), pct(d.dup.sum(), f)],
        marcadores_nulo=[int(d.nul.sum()), pct(d.nul.sum(), d['ne'].sum())])

def huellas(lago):
    h = {}
    for dp, _, fs in os.walk(lago):
        for f in fs:
            if f.endswith(('.parquet', '.csv')):
                p = os.path.join(dp, f); h[os.path.relpath(p, lago)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return h

def main(a, b, out):
    q = pd.read_csv(os.path.join(a, 'calidad', 'calidad_por_archivo.csv'))
    err = q[q['error'].notna()] if 'error' in q else q.iloc[0:0].assign(error='')
    ok = (q[q['error'].isna()] if 'error' in q else q).copy()
    for c in ['terrA','terrD','keyA','keyD','perA','perD','r1n','r1A','r1D','r3A','r3D','r4n','r4A','r4dn','r4D','dup','nul','ne']:
        ok[c] = ok[c].fillna(0) if c in ok else 0
    R = dict(total=metricas(ok), archivos_leidos=int(len(q)), archivos_con_error=int(len(err)),
             errores=err[['institucion', 'archivo', 'error']].to_dict('records'))
    por = []
    for inst, d in ok.groupby('institucion'):
        m = metricas(d); m['institucion'] = inst
        m['mejora_homologacion'] = int((d.terrD > d.terrA).sum()); m['igual_homologacion'] = int((d.terrD == d.terrA).sum())
        m['empeora_homologacion'] = int((d.terrD < d.terrA).sum()); por.append(m)
    R['por_institucion'] = por
    c = pd.read_parquet(os.path.join(a, 'consolidada', 'canton_anio.parquet'))
    R['consolidada'] = dict(filas=int(len(c)), instituciones=int(c.institucion.nunique()), conjuntos=int(c.conjunto.nunique()),
                           cantones=int(c.cod_canton.nunique()), llave_unica=bool(not c.duplicated(['institucion','conjunto','cod_canton','anio']).any()))
    ha, hb = huellas(a), huellas(b)
    dif = sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))
    R['idempotencia'] = dict(archivos_comparados=len(ha), diferentes=len(dif), ejemplos=dif[:10], idempotente=not dif)
    json.dump(R, open(out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in R.items() if k not in ('por_institucion', 'errores')}, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main(*sys.argv[1:4])
