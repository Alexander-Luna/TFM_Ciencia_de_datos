"""Capa consolidada (paso 2 del pipeline TFM Tema 50), construida desde la capa estandarizada.

Uso: python consolidar.py LAGO CORTE

Lee LAGO/estandarizada/*/*.parquet y el manifiesto LAGO/cruda/_manifiesto_sha256.csv, y escribe:
  LAGO/consolidada/canton_anio.parquet   registros por institución, conjunto (carpeta CKAN), cantón y año,
                                         solo años 2019-2026 (regla R3) y cantón homologado
  LAGO/consolidada/excluidas.csv         filas que no entran, por institución, conjunto y motivo
  LAGO/consolidada/matriz_canton_anio_28ind.csv  la matriz de 28 indicadores del capítulo 3 (1.768 filas)
"""
import os, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

ANIOS = range(2019, 2027)

def main(lago, corte):
    man = pd.read_csv(os.path.join(lago, 'cruda', '_manifiesto_sha256.csv'))
    man['nombre'] = man.archivo.map(os.path.basename)
    man['org'] = man.archivo.str.split('/').str[0]
    man['conjunto'] = man.archivo.str.split('/').str[1]
    ind = pd.read_csv(os.path.join(corte, 'INDICE.csv'))
    org_titulo = dict(zip(ind.carpeta, ind.org_titulo))
    clave = {(r.institucion, r.nombre): (r.org, r.conjunto) for r in man.itertuples()}
    partes, excl = [], []
    base = os.path.join(lago, 'estandarizada')
    # un mismo recurso publicado en dos formatos (CSV y XLSX/ODS con el mismo nombre) se cuenta una sola vez
    pref = {'.csv': 0, '.xlsx': 1, '.ods': 2, '.xls': 3}
    elegidos, duplicados = {}, []
    for inst in sorted(os.listdir(base)):
        for f in sorted(os.listdir(os.path.join(base, inst))):
            nombre = pq.read_table(os.path.join(base, inst, f), columns=['_archivo']).column(0)[0].as_py()
            org, conj = clave[(inst, nombre)]
            raiz, ext = os.path.splitext(nombre.lower())
            raiz = raiz[:-4] if raiz.endswith('.csv') else raiz
            k = (inst, conj, raiz)
            if k in elegidos:
                viejo = elegidos[k]
                if pref.get(ext, 9) < pref.get(viejo[2], 9): duplicados.append(viejo[1]); elegidos[k] = (f, nombre, ext)
                else: duplicados.append(nombre)
            else: elegidos[k] = (f, nombre, ext)
    for (inst, conj, raiz), (f, nombre, ext) in sorted(elegidos.items()):
            t = pq.read_table(os.path.join(base, inst, f), columns=['_cod_canton', '_anio', '_archivo']).to_pandas()
            org, conj = clave[(inst, t._archivo.iloc[0])]
            t['institucion'], t['org'], t['conjunto'] = inst, org, conj
            motivo = pd.Series('', index=t.index)
            motivo[t._anio.isna()] = 'sin año'
            motivo[t._anio.notna() & ~t._anio.isin(list(ANIOS))] = 'año fuera de 2019-2026'
            motivo[t._cod_canton.isna()] = 'cantón no homologado'
            e = t[motivo != ''].assign(motivo=motivo[motivo != ''])
            if len(e): excl.append(e.groupby(['institucion', 'conjunto', 'motivo']).size().rename('filas').reset_index())
            partes.append(t[motivo == ''].groupby(['institucion', 'org', 'conjunto', '_cod_canton', '_anio']).size().rename('registros').reset_index())
    c = pd.concat(partes).groupby(['institucion', 'org', 'conjunto', '_cod_canton', '_anio'])['registros'].sum().reset_index()
    c = c.rename(columns={'_cod_canton': 'cod_canton', '_anio': 'anio'}).sort_values(['institucion', 'conjunto', 'cod_canton', 'anio'])
    c['anio'] = c.anio.astype('int64')
    os.makedirs(os.path.join(lago, 'consolidada'), exist_ok=True)
    pq.write_table(pa.Table.from_pandas(c.reset_index(drop=True), preserve_index=False),
                   os.path.join(lago, 'consolidada', 'canton_anio.parquet'), compression='zstd')
    x = pd.concat(excl).groupby(['institucion', 'conjunto', 'motivo'])['filas'].sum().reset_index()
    x.to_csv(os.path.join(lago, 'consolidada', 'excluidas.csv'), index=False)
    pd.Series(sorted(duplicados), name='archivo').to_csv(os.path.join(lago, 'consolidada', 'duplicados_de_formato.csv'), index=False)
    # Matriz de 28 indicadores con el mismo formato que la del capítulo 3
    viejo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'referencias', 'indicadores_28.csv')
    cols = pd.read_csv(viejo).columna.tolist()
    dpa = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'referencias', 'dpa_cantones.csv'), dtype=str)
    idx = pd.MultiIndex.from_product([sorted(dpa.cod_canton), list(range(2019, 2027))], names=['cod_canton', 'anio'])
    M = pd.DataFrame(index=idx)
    for col in cols:
        slug = col.split('|')[1].strip()
        s = c[c.conjunto == slug].groupby(['cod_canton', 'anio']).registros.sum()
        M[col] = s.reindex(idx).fillna(0.0)
    M.reset_index().to_csv(os.path.join(lago, 'consolidada', 'matriz_canton_anio_28ind.csv'), index=False)
    print('duplicados de formato', len(duplicados), 'filas', len(c), 'excluidas', int(x.filas.sum()), 'conjuntos', c.conjunto.nunique(), 'instituciones', c.institucion.nunique())

if __name__ == '__main__':
    main(*sys.argv[1:3])
