"""Pipeline del data lake TFM Tema 50 sobre el corte completo.

Uso: python pipeline_tfm.py CORTE SALIDA DPA_CANTONES_CSV

CORTE: carpeta con una subcarpeta por institución y los archivos de datos (.csv, .xlsx, .xls, .ods).
Capas que escribe en SALIDA:
  cruda/_manifiesto_sha256.csv          huella SHA-256 de cada archivo de entrada
  estandarizada/<inst>/<archivo>.parquet  filas con _cod_provincia, _cod_canton, _paso, _anio
  consolidada/canton_anio.parquet         registros por institución, conjunto, cantón y año
  calidad/calidad_por_archivo.csv         métricas antes/después por archivo
«Antes» y «después» siguen la definición de la muestra (calidad_navegador.js):
  antes  = archivo tal como se publica, unido a la DPA por código exacto o nombre oficial exacto;
  después = lectura robusta + cascada (código con ceros, nombre normalizado, alias, cabecera,
            similitud >= 0,85), período de la columna o del nombre del archivo, limpieza de números.
"""
import csv, hashlib, io, json, os, re, sys, unicodedata, difflib
from collections import Counter, defaultdict
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

def U(s):
    s = unicodedata.normalize('NFKD', str('' if s is None else s))
    s = ''.join(c for c in s if not unicodedata.combining(c)).upper()
    return re.sub(r'[^A-Z0-9]+', ' ', s).strip()

NULO = re.compile(r'^(S/D|SD|N/A|NA|NULL|NONE|SIN DATO|SIN DATOS|NO APLICA|NO REGISTRA|-+|0{3,}|ND|N/D|S/N|NAN|SIN REGISTRO|\.)$', re.I)
ALIAS = {"QUITO":"DISTRITO METROPOLITANO DE QUITO","DM QUITO":"DISTRITO METROPOLITANO DE QUITO","RIO VERDE":"RIOVERDE","PUEBLO VIEJO":"PUEBLOVIEJO","SANTIAGO DE MENDEZ":"SANTIAGO","URCUQUI":"SAN MIGUEL DE URCUQUI","PELILEO":"SAN PEDRO DE PELILEO","PILLARO":"SANTIAGO DE PILLARO","BANOS":"BANOS DE AGUA SANTA","YAGUACHI":"SAN JACINTO DE YAGUACHI","EL COCA":"FRANCISCO DE ORELLANA","ORELLANA":"FRANCISCO DE ORELLANA","HUACA":"SAN PEDRO DE HUACA","MARCELINO MARIDUENA":"CORONEL MARCELINO MARIDUENA","SANTO DOMINGO DE LOS COLORADOS":"SANTO DOMINGO","SANTO DOMINGO DE LOS TSACHILAS":"SANTO DOMINGO","ALFREDO BAQUERIZO MORENO JUJAN":"ALFREDO BAQUERIZO MORENO","JUJAN":"ALFREDO BAQUERIZO MORENO","GENERAL VILLAMIL":"PLAYAS","LIMON":"LIMON INDANZA","SAN JOSE DE CHIMBO":"CHIMBO"}
PROV_OFF = {'01':'AZUAY','02':'BOLÍVAR','03':'CAÑAR','04':'CARCHI','05':'COTOPAXI','06':'CHIMBORAZO','07':'EL ORO','08':'ESMERALDAS','09':'GUAYAS','10':'IMBABURA','11':'LOJA','12':'LOS RÍOS','13':'MANABÍ','14':'MORONA SANTIAGO','15':'NAPO','16':'PASTAZA','17':'PICHINCHA','18':'TUNGURAHUA','19':'ZAMORA CHINCHIPE','20':'GALÁPAGOS','21':'SUCUMBÍOS','22':'ORELLANA','23':'SANTO DOMINGO DE LOS TSÁCHILAS','24':'SANTA ELENA'}
SIGLA = [('Fito y Zoosanitario','ARCFIZ'),('Portuaria de Guayaquil','APG'),('Portuaria de Manta','APM'),('Banco Central','BCE'),('Finanzas Populares','CONAFIPS'),('Coordinadora de Empresas','EMCOEP'),('CNEL','CNEL'),('Empresa Pública del Agua','EPA'),('Evaluación Educativa','INEVAL'),('Investigaciones Agropecuarias','INIAP'),('INAMHI','INAMHI'),('Oceanográfico','INOCAR'),('IIGE','IIGE'),('Economía y Finanzas','MEF'),('Planificación','SNP'),('Intercultural Bilingüe','SEIBE'),('SENESCYT','SENESCYT'),('Pueblos y Nacionalidades','SGDPN'),('Capacitación Profesional','SECAP'),('Aseguramiento de la Calidad','ACESS'),('Judicatura','CJ'),('Discapacidades','CONADIS'),('Santo Domingo','GADPSDT'),('Creatividad','IFCI'),('Seguridad Social','IESS'),('Estadística','INEC'),('Patrimonio Cultural','INPC'),('Agricultura','MAG'),('Cultura y Patrimonio','MCYP'),('Defensa','MIDENA'),('Desarrollo Humano','MDH'),('MPCEIP','MPCEIP'),('Relaciones Exteriores','MREMH'),('Turismo','MINTUR'),('Ambiente','MAATE'),('Trabajo','MDT'),('Presidencia','PRESIDENCIA'),('Registro Civil','DIGERCIC'),('Derechos Humanos','SDH'),('Desnutrición','STECSDI'),('ECU 911','ECU911'),('Accidentes de Tránsito','SPPAT'),('Rentas Internas','SRI')]

def sigla(carpeta):
    for k, s in SIGLA:
        if k.lower() in carpeta.lower(): return s
    return U(carpeta)[:12]

class DPA:
    def __init__(self, ruta):
        d = pd.read_csv(ruta, dtype=str)
        self.byCode = dict(zip(d.cod_canton, d.cod_prov))
        self.byName, self.byCab, self.off = defaultdict(list), defaultdict(list), defaultdict(list)
        self.provByName = {}
        for r in d.itertuples():
            self.byName[r.canton_norm].append(r.cod_canton); self.byCab[r.cabecera_norm].append(r.cod_canton)
            self.off[r.canton].append(r.cod_canton); self.provByName[r.provincia_norm] = r.cod_prov
        self.provCodes = set(d.cod_prov)
        self.cache = {}
    def prov_antes(self, v):
        s = str(v).strip()
        if s in self.provCodes: return s
        for c, n in PROV_OFF.items():
            if s == n: return c
        return None
    def prov_desp(self, v):
        s = str(v).strip()
        if re.fullmatch(r'\d{1,2}', s):
            c = s.zfill(2); return c if c in self.provCodes else None
        n = re.sub(r'^PROVINCIA (DE )?', '', U(s))
        if n in self.provByName: return self.provByName[n]
        if n in ('SANTO DOMINGO', 'SANTO DOMINGO DE LOS TSACHILAS'): return '23'
        if n == 'GALAPAGOS': return '20'
        return None
    def cant_antes(self, v, p):
        s = str(v).strip()
        if s in self.byCode: return s
        l = self.off.get(s)
        if l:
            if len(l) == 1: return l[0]
            return next((c for c in l if c[:2] == p), None)
        return None
    def cant_desp(self, v, p):
        k = (v, p)
        if k in self.cache: return self.cache[k]
        r = self._cant_desp(v, p); self.cache[k] = r; return r
    def _cant_desp(self, v, p):
        s = str(v).strip()
        if not s or NULO.match(s): return (None, 'nulo')
        if re.fullmatch(r'\d{3,6}', s):
            c = s[:4] if len(s) == 6 else s.zfill(4)
            if len(s) == 5: c = s.zfill(6)[:4]
            if c in self.byCode: return (c, 'codigo')
        u = U(s)
        def pick0(l):
            if not l: return None
            if len(l) == 1: return l[0]
            return next((c for c in l if c[:2] == p), None)
        c = pick0(self.byName.get(u))
        if c: return (c, 'nombre')
        n0 = re.sub(r'^(CANTON|DM|DISTRITO METROPOLITANO DE) ', '', u); n = ALIAS.get(n0, n0)
        def pick(l):
            if not l: return None
            if len(l) == 1: return l[0]
            return next((c for c in l if c[:2] == p), None)
        c = pick(self.byName.get(n))
        if c: return (c, 'nombre' if n == n0 else 'alias')
        c = pick(self.byCab.get(n))
        if c: return (c, 'cabecera')
        best, bs = None, 0
        for cn, l in self.byName.items():
            for cc in l:
                if p and cc[:2] != p: continue
                r = difflib.SequenceMatcher(None, n, cn).ratio()
                if r > bs: bs, best = r, cc
        if bs >= 0.85: return (best, 'similitud')
        return (None, 'sin_resolver')

def anio(v):
    m = re.search(r'(19|20)\d\d', str(v)); return int(m.group(0)) if m else None

def leer(ruta):
    """Devuelve (DataFrame de texto, codificación, separador, fila de encabezado)."""
    ext = os.path.splitext(ruta)[1].lower()
    if ext == '.csv':
        b = open(ruta, 'rb').read()
        try: t = b.decode('utf-8-sig'); enc = 'utf-8'
        except UnicodeDecodeError: t = b.decode('cp1252', errors='replace'); enc = 'cp1252'
        if t.count('\ufffd') > 5: t = b.decode('cp1252', errors='replace'); enc = 'cp1252'
        t = t.replace('\r\n', '\n').replace('\r', '\n')
        lineas = t.splitlines()[:30]
        # separador: el que aparece un número constante (> 0) de veces en más líneas de la muestra
        def consistencia(sp):
            c = Counter(l.count(sp) for l in lineas if l.strip())
            k, n = max(((k, n) for k, n in c.items() if k > 0), key=lambda x: x[1], default=(0, 0))
            return (n, k)
        sep = max([';', ',', '\t', '|'], key=consistencia)
        csv.field_size_limit(10**8)
        filas = [r for r in csv.reader(io.StringIO(t), delimiter=sep) if any(x.strip() for x in r)]
        w = max((len(r) for r in filas[:200]), default=1)
        raw = pd.DataFrame([(r + [''] * w)[:w] for r in filas], dtype=str)
    else:
        enc, sep = 'binario', ''
        raw = pd.read_excel(ruta, header=None, dtype=str, engine='calamine').fillna('')
    # fila de encabezado: la primera de las 30 primeras con más celdas no vacías y alguna palabra clave
    KW = re.compile(r'\b(CANTON|PROVINCIA|FECHA|ANO|ANIO|MES|PERIODO)\b')
    puntajes = []
    for i in range(min(30, len(raw))):
        fila = [U(x) for x in raw.iloc[i]]
        puntajes.append((sum(1 for x in fila if x), sum(1 for x in fila if KW.search(x))))
    # regla: la primera fila con >= 2 celdas-encabezado reconocibles; si no hay, la de mayor puntaje
    bi = next((i for i, (n, k) in enumerate(puntajes) if k >= 2 and n >= 2), None)
    if bi is None:
        sc = [n + 5 * k for n, k in puntajes] or [0]
        bi = sc.index(max(sc))
    H, vistos = [], Counter()
    for j, x in enumerate(raw.iloc[bi]):
        h = str(x).strip() or f'col_{j}'; vistos[h] += 1
        H.append(h if vistos[h] == 1 else f'{h}_{vistos[h]}')
    df = raw.iloc[bi + 1:].copy(); df.columns = H
    return df.reset_index(drop=True), enc, sep, bi

def roles(H):
    UH = [U(h) for h in H]
    def find(pats, excl=None):
        for p in pats:
            for j, h in enumerate(UH):
                if re.search(p, h) and not (excl and re.search(excl, h)): return j
        return -1
    ic = find([r'^(COD(IGO)?|ID) (DPA )?CANT(ON)?$', r'^CANT$', r'^COD(IGO)? (DPA )?CANTON$', r'^(DPA )?CANTON$', r'^NOMBRE (DEL )?CANTON$', r'^CANTON\b', r'\bCANTON\b'], r'PARROQUIA')
    ip = find([r'^(COD(IGO)?|ID) (DPA )?PROV(INCIA)?$', r'^PROV$', r'^COD(IGO)? (DPA )?PROVINCIA$', r'^(DPA )?PROVINCIA$', r'^NOMBRE (DE LA )?PROVINCIA$', r'^PROVINCIA\b', r'\bPROVINCIA\b'])
    ipe = find([r'^FECHA', r'^ANIO\b', r'^ANO\b', r'PERIODO', r'^MES', r'CORTE', r'REPORT', r'CERTIFIC', r'FECHA'])
    return ic, ip, ipe

def limpio(v):
    s = str(v).strip()
    if s == '' or NULO.match(s): return None
    s = re.sub(r'\s', '', s)
    if re.fullmatch(r'-?\d{1,3}(\.\d{3})+(,\d+)?', s): s = s.replace('.', '').replace(',', '.')
    else: s = s.replace(',', '.')
    try: return float(s)
    except ValueError: return float('nan')

EXCL_NUM = re.compile(r'COD|CODIGO|ID|RUC|CEDULA|TELEF|ANIO|ANO|MES|DPA|LAT|LON|COORD|ESTE|NORTE|UTM|^X$|^Y$')

def procesar(ruta, inst, dpa, dir_est):
    nombre = os.path.basename(ruta)
    df, enc, sep, hdr = leer(ruta)
    df = df.astype(str).replace({'nan': ''})
    df = df[df.apply(lambda r: any(x.strip() != '' for x in r), axis=1)]
    H = list(df.columns); ic, ip, ipe = roles(H)
    base = dict(institucion=inst, archivo=nombre, codificacion=enc, separador=sep, fila_encabezado=hdr, filas=len(df), columnas=len(H))
    if ic < 0:
        base['error'] = 'sin columna canton'; return base, None
    anio_arch = anio(nombre.replace('_', ' '))
    V = df.values.tolist(); n = len(V)
    smp = V[:2000]; num = []
    for j, h in enumerate(H):
        if j in (ic, ip, ipe): continue
        ne = ok = 0
        for r in smp:
            v = r[j]
            if v.strip() == '': continue
            ne += 1; x = limpio(v)
            if x is not None and x == x: ok += 1
        if ne > 20 and ok / ne >= 0.8 and not EXCL_NUM.search(U(h)): num.append(j)
    m = Counter(); pasos = Counter(); seen = set()
    cp, cc, pa_, an = [], [], [], []
    for r in V:
        k = '\x01'.join(r)
        if k in seen: m['dup'] += 1
        else: seen.add(k)
        for v in r:
            m['cells'] += 1; s = v.strip()
            if s:
                m['ne'] += 1
                if NULO.match(s): m['nul'] += 1
        pA = dpa.prov_antes(r[ip]) if ip >= 0 else None
        pD = dpa.prov_desp(r[ip]) if ip >= 0 else None
        cA = dpa.cant_antes(r[ic], pA); cD, paso = dpa.cant_desp(r[ic], pD); pasos[paso] += 1
        m['terrA'] += bool(cA); m['terrD'] += bool(cD)
        yA = anio(r[ipe]) if ipe >= 0 else None; yD = yA or anio_arch
        okA = bool(yA and 2019 <= yA <= 2026); okD = bool(yD and 2019 <= yD <= 2026)
        m['perA'] += bool(yA); m['perD'] += bool(yD); m['r3A'] += okA; m['r3D'] += okD
        m['keyA'] += bool(cA and yA); m['keyD'] += bool(cD and yD)
        if ip >= 0 and r[ip].strip() and r[ic].strip():
            m['r1n'] += 1; m['r1A'] += bool(cA and pA and cA[:2] == pA); m['r1D'] += bool(cD and pD and cD[:2] == pD)
        for j in num:
            s = r[j].strip()
            if not s: continue
            m['r4n'] += 1
            try:
                x = float(s); m['r4A'] += (x == x and x >= 0 and abs(x) != float('inf'))
            except ValueError: pass
            y = limpio(s)
            if y is None: continue
            m['r4dn'] += 1; m['r4D'] += (y == y and y >= 0)
        cp.append(pD or (cD[:2] if cD else None)); cc.append(cD); pa_.append(paso); an.append(yD)
    out = df.copy()
    out['_cod_provincia'] = cp; out['_cod_canton'] = cc; out['_paso_homologacion'] = pa_
    out['_anio'] = pd.array(an, dtype='Int64'); out['_archivo'] = nombre; out['_institucion'] = inst
    os.makedirs(os.path.join(dir_est, inst), exist_ok=True)
    tabla = pa.Table.from_pandas(out, preserve_index=False)
    pq.write_table(tabla, os.path.join(dir_est, inst, nombre.replace('.', '_') + '.parquet'), compression='zstd')
    base.update(m); base['columnas_numericas'] = len(num); base['pasos'] = json.dumps(dict(pasos), sort_keys=True)
    base['tiene_provincia'] = ip >= 0; base['col_periodo'] = H[ipe] if ipe >= 0 else ''; base['anio_archivo'] = anio_arch or ''
    agg = out.dropna(subset=['_cod_canton']).groupby(['_cod_canton', '_anio'], dropna=False).size().reset_index(name='registros')
    agg['institucion'] = inst; agg['conjunto'] = re.sub(r'[_-]?(19|20)\d\d.*$', '', os.path.splitext(nombre)[0])
    return base, agg

def sha(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def main(corte, salida, dpa_csv):
    dpa = DPA(dpa_csv)
    META = re.compile(r'([_-](dd|pm|md|mtd)([_.-]|\d)|diccionario|metadat|formato-portafolio)', re.I)
    archivos = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(corte) for f in fs
                      if os.path.splitext(f)[1].lower() in ('.csv', '.xlsx', '.xls', '.ods')
                      and not f.startswith(('_', '.')) and f != 'INDICE.csv' and not META.search(f))
    org = {}
    ind = os.path.join(corte, 'INDICE.csv')
    if os.path.exists(ind):
        for r in pd.read_csv(ind).itertuples(): org[r.carpeta] = r.org_titulo
    def inst_de(a):
        top = os.path.relpath(a, corte).split(os.sep)[0]
        return sigla(org.get(top, top))
    os.makedirs(os.path.join(salida, 'cruda'), exist_ok=True)
    with open(os.path.join(salida, 'cruda', '_manifiesto_sha256.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['institucion', 'archivo', 'bytes', 'sha256'])
        for a in archivos: w.writerow([inst_de(a), os.path.relpath(a, corte), os.path.getsize(a), sha(a)])
    filas, aggs = [], []
    for i, a in enumerate(archivos, 1):
        inst = inst_de(a)
        try:
            b, g = procesar(a, inst, dpa, os.path.join(salida, 'estandarizada'))
        except Exception as e:
            b, g = dict(institucion=inst, archivo=os.path.basename(a), error=f'{type(e).__name__}: {e}'[:200]), None
        filas.append(b)
        if g is not None: aggs.append(g)
        if i % 25 == 0: print(f'{i}/{len(archivos)}', flush=True)
    os.makedirs(os.path.join(salida, 'calidad'), exist_ok=True)
    pd.DataFrame(filas).sort_values(['institucion', 'archivo']).to_csv(os.path.join(salida, 'calidad', 'calidad_por_archivo.csv'), index=False)
    os.makedirs(os.path.join(salida, 'consolidada'), exist_ok=True)
    cons = pd.concat(aggs).groupby(['institucion', 'conjunto', '_cod_canton', '_anio'], dropna=False)['registros'].sum().reset_index()
    cons = cons.rename(columns={'_cod_canton': 'cod_canton', '_anio': 'anio'}).sort_values(['institucion', 'conjunto', 'cod_canton', 'anio'])
    pq.write_table(pa.Table.from_pandas(cons, preserve_index=False), os.path.join(salida, 'consolidada', 'canton_anio.parquet'), compression='zstd')
    print('archivos', len(archivos), 'con error', sum(1 for f in filas if f.get('error')))

if __name__ == '__main__':
    main(*sys.argv[1:4])
