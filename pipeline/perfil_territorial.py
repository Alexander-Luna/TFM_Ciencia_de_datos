"""Perfil territorial consolidado de servicios sociales para los 221 cantones (objetivo 6), desde la capa consolidada.
Uso: python perfil_territorial.py LAGO POBLACION_POR_CODIGO_CSV SALIDA_XLSX"""
import sys, pandas as pd, numpy as np
L, POBF, OUT = sys.argv[1:4]
C = pd.read_parquet(f'{L}/consolidada/canton_anio.parquet')
pob = pd.read_csv(POBF, dtype={'cod_canton': str}).set_index('cod_canton')
IND = [  # (clave, institución, conjunto o prefijo, etiqueta)
 ('conadis', 'CONADIS', 'registro-nacional-de-discapacidades', 'Personas con discapacidad registradas (CONADIS)'),
 ('mdh', 'MDH', None, 'Registros de usuarios de unidades de atención (MDH)'),
 ('mdt', 'MDT', 'socio-empleo-registrados-colocados-y-capacitados', 'Registros en Socio Empleo (MDT)'),
 ('ecu911', 'ECU911', 'base-de-emergencias', 'Emergencias atendidas (ECU 911)'),
 ('stecsdi_g', 'STECSDI', 'mujeres-gestantes-pobres-reciben-programas-del-mies-datos-prueba-piloto-infancia', 'Gestantes en programas MIES (STECSDI, piloto)'),
 ('stecsdi_m', 'STECSDI', 'ninas-ninos-menores-24-meses-que-tuvieron-alguna-alerta-ministerios-msp-mies-niv', 'Menores de 24 meses con alerta (STECSDI, piloto)'),
 ('mremh', 'MREMH', 'registro-movilidad-humana-vulnerabilidades', 'Movilidad humana: vulnerabilidades (MREMH)'),
 ('sdh', 'SDH', 'matriz-integral-de-registros-de-atencion', 'Atenciones de la Secretaría de Derechos Humanos (SDH)'),
 ('presidencia', 'PRESIDENCIA', 'reporte-atencion-ciudadana-julio-agosto-2021', 'Atención ciudadana (Presidencia)'),
 ('acess', 'ACESS', 'permisos-de-funcionamiento', 'Permisos de funcionamiento de salud (ACESS)'),
]
filas, meta = {}, []
for k, inst, conj, etq in IND:
    s = C[(C.institucion == inst) & ((C.conjunto == conj) if conj else True)]
    anios = sorted(s.anio.unique()); a = max(x for x in anios if x <= 2025) if any(x <= 2025 for x in anios) else max(anios)
    v = s[s.anio == a].groupby('cod_canton').registros.sum()
    if inst == 'MDH':   # varios archivos trimestrales por año: promedio por archivo
        n = s[s.anio == a].conjunto.nunique(); v = v / n
    tasa = (v / pob.poblacion.reindex(v.index) * 1000)
    nac = v.sum() / pob.poblacion.sum() * 1000
    filas[k] = tasa; filas[k + '_cl'] = tasa / nac
    meta.append(dict(clave=k, indicador=etq, anio=int(a), cantones_con_dato=int(v.size), tasa_nacional_por_mil=round(nac, 2)))
P = pd.DataFrame(filas).reindex(pob.index)
out = pob[['nombre', 'poblacion']].copy()
for k, inst, conj, etq in IND:
    out[f'{etq} — por mil hab.'] = P[k].round(2)
    out[f'{etq} — cociente de localización'] = P[k + '_cl'].round(2)
out['Indicadores con dato (de 10)'] = P[[k for k, *_ in IND]].notna().sum(axis=1)
cl = P[[k + '_cl' for k, *_ in IND]]
out['Indicadores con CL > 2 (muy por encima del país)'] = (cl > 2).sum(axis=1)
out['Indicadores con CL < 0,5 (muy por debajo del país)'] = (cl < 0.5).sum(axis=1)
out = out.reset_index().rename(columns={'cod_canton': 'Código DPA', 'nombre': 'Cantón (provincia)', 'poblacion': 'Población 2022'})
M = pd.DataFrame(meta)
# consulta cruzada de ejemplo: MDH, CONADIS, MDT y ECU 911 en los cantones de una provincia (Chimborazo)
ej = out[out['Código DPA'].str.startswith('06')][['Código DPA', 'Cantón (provincia)', 'Población 2022'] + [c for c in out.columns if 'cociente' in c and any(x in c for x in ('MDH', 'CONADIS', 'MDT', 'ECU 911'))]]
with pd.ExcelWriter(OUT) as w:
    out.to_excel(w, 'Perfil 221 cantones', index=False)
    M.to_excel(w, 'Indicadores', index=False)
    ej.to_excel(w, 'Consulta cruzada (ejemplo)', index=False)
print(M.to_string()); print(out['Indicadores con dato (de 10)'].value_counts().sort_index().to_dict()); print(ej.to_string())
