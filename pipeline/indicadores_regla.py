"""Regla reproducible de indicadores candidatos desde la capa consolidada.
Uso: python indicadores_regla.py CANTON_ANIO_PARQUET DPA_CSV SALIDA_MATRIZ_CSV SALIDA_CATALOGO_CSV
Regla: (1) un indicador es una serie = conjuntos de una institución que solo difieren en el período del nombre
(p. ej. los 14 conjuntos trimestrales del MDH o los 8 anuales del SRI); (2) su valor es el número de registros
por cantón y año; (3) se excluyen precios (MAG) y mediciones de calidad del aire (MAATE), que no son conteos;
(4) entra como candidato si en al menos un año cubre el 25 % de los cantones (56 de 221)."""
import re, sys, pandas as pd
C = pd.read_parquet(sys.argv[1]); dpa = pd.read_csv(sys.argv[2], dtype=str)
def serie(s):
    s = re.sub(r'(primer|segundo|tercer|cuarto)-trimestre-?', '', s)
    s = re.sub(r'-?(19|20)\d\d(may|[a-z]+)?', '', s)
    s = re.sub(r'mies-datos-abiertos-|mdh-datos-abiertos-|-del-sii(mies)?|-del-si$|-siimies', '', s)
    s = re.sub(r'usuarios-de-unidad(es)?-de-atencion.*', 'usuarios-de-unidades-de-atencion', s)
    return re.sub(r'-abril$', '', s).strip('-')
C['serie'] = C.conjunto.map(serie)
C['tipo'] = 'conteo'
C.loc[C.institucion == 'MAG', 'tipo'] = 'precio'
C.loc[(C.institucion == 'MAATE') & C.serie.str.startswith('concentracion'), 'tipo'] = 'medicion'
cov = C.groupby(['institucion', 'serie', 'anio']).cod_canton.nunique().groupby(['institucion', 'serie']).max().rename('max_cantones')
cat = C.groupby(['institucion', 'serie', 'tipo']).agg(conjuntos=('conjunto', 'nunique'), anios=('anio', 'nunique'), registros=('registros', 'sum')).reset_index().merge(cov.reset_index())
cat['candidato'] = (cat.tipo == 'conteo') & (cat.max_cantones >= 56)
cat['motivo'] = cat.apply(lambda r: 'candidato' if r.candidato else ('no es conteo (' + r.tipo + ')' if r.tipo != 'conteo' else 'cubre menos del 25 % de los cantones'), axis=1)
cat.to_csv(sys.argv[4], index=False)
ok = cat[cat.candidato]
idx = pd.MultiIndex.from_product([sorted(dpa.cod_canton), range(2019, 2027)], names=['cod_canton', 'anio'])
M = pd.DataFrame(index=idx)
for r in ok.itertuples():
    s = C[(C.institucion == r.institucion) & (C.serie == r.serie)].groupby(['cod_canton', 'anio']).registros.sum()
    M[f'{r.institucion} | {r.serie}'] = s.reindex(idx).fillna(0.0)
M.reset_index().to_csv(sys.argv[3], index=False)
print(cat.motivo.value_counts().to_dict(), M.shape)
