"""Matriz ampliada: añade a la matriz de 28 indicadores los 4 indicadores del MDH (promedio mensual de usuarios por cantón y año, 2023-2025).
Uso: python matriz_32ind.py MATRIZ_28IND_CSV MDH_CANTON_ANIO_CSV SALIDA_CSV"""
import sys, pandas as pd
M = pd.read_csv(sys.argv[1], dtype={'cod_canton': str}); D = pd.read_csv(sys.argv[2], dtype={'cod_canton': str})
col = {'gest': 'mdh-gestantes-dii', 'd24': 'mdh-menores-24m-dii', 'pam': 'mdh-adultos-mayores', 'pcd': 'mdh-personas-discapacidad'}
D = D.set_index(['cod_canton', 'anio'])
for k, v in col.items():
    M[f'Ministerio de Desarrollo Humano | {v}'] = D[k].reindex(pd.MultiIndex.from_frame(M[['cod_canton', 'anio']])).fillna(0.0).values
M.to_csv(sys.argv[3], index=False)
