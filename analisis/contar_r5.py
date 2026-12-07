"""TFM Tema 50 · Conteo de violaciones de la regla R5 (parte no mayor que el todo) en los archivos crudos.

Uso (en la carpeta donde está el corte del portal del 20/08/2026):
    python contar_r5.py RUTA_DEL_CORTE  [--salida r5_conteo]

Pares evaluados (columnas identificadas en el catálogo de columnas del EDA, columns.parquet):
  Ministerio de Desarrollo Humano (ex MIES) · «usuarios de unidad de atención», 14 conjuntos 2023–2026, una fila por unidad:
    R5-a  Con discapacidad Total                <= Total general (incluye mujeres gestantes)
    R5-b  Con discapacidad Hombre + Mujer       == Con discapacidad Total
    R5-c  Total (excluye mujeres gestantes)     <= Total general (incluye mujeres gestantes)
    R5-d  Hombre + Mujer (excluye gestantes)    == Total (excluye mujeres gestantes)
  CONADIS, entre conjuntos, por provincia y año (2021):
    R5-e  beneficiarios del bono Joaquín Gallegos Lara (RECUENTO) <= personas registradas con discapacidad (Recuento, archivo rnd_01102021.csv)
Una fila viola la regla si la parte supera al todo (o, en las igualdades, si difieren en más de 0,5).
Salida: r5_conteo/r5_resumen.json, r5_violaciones_filas.csv, r5_violaciones_canton_periodo.csv
"""
import sys, re, json, unicodedata, pathlib, argparse
import pandas as pd

def nrm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def leer(p):
    p = pathlib.Path(p)
    try:
        if p.suffix.lower() == ".csv":
            mejor = None
            for enc in ("utf-8-sig", "latin-1"):
                for sep in (",", ";", "|", "\t"):
                    try:
                        d = pd.read_csv(p, sep=sep, encoding=enc, low_memory=False)
                        if mejor is None or d.shape[1] > mejor.shape[1]: mejor = d
                    except Exception: pass
                if mejor is not None and mejor.shape[1] > 1: return mejor
            return mejor
        elif p.suffix.lower() in (".xlsx", ".xls"): return pd.read_excel(p)
        elif p.suffix.lower() == ".ods": return pd.read_excel(p, engine="odf")
    except Exception as e:
        print("  no se pudo leer", p.name, e)
    return None

def buscar_encabezado(d):
    """Algunos archivos traen filas de título antes del encabezado: se busca la fila que contiene 'total general'."""
    if d is None: return None
    if any("total general" in nrm(c) for c in d.columns): return d
    for i in range(min(15, len(d))):
        fila = [nrm(x) for x in d.iloc[i].values]
        if any("total general" in f for f in fila):
            d2 = d.iloc[i + 1:].copy(); d2.columns = d.iloc[i].values; return d2
    return None

def col(d, *nombres):
    m = {nrm(c): c for c in d.columns}
    for n in nombres:
        if nrm(n) in m: return m[nrm(n)]
    return None

def num(s): return pd.to_numeric(s, errors="coerce")

def periodo(nombre):
    n = nrm(nombre); a = re.search(r"(20[12]\d)", n); a = a.group(1) if a else "sin_anio"
    t = re.search(r"(primer|segundo|tercer|cuarto) trimestre", n)
    mes = re.search(r"(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)", n)
    return a, (t.group(0) if t else (mes.group(1) if mes else ""))

REGLAS = {"R5-a": ("Con discapacidad Total <= Total general", ["Con discapacidad Total"], "Total general (incluye mujeres gestantes)", "<="),
          "R5-b": ("Con discapacidad Hombre + Mujer == Con discapacidad Total", ["Con discapacidad Hombre", "Con discapacidad Mujer"], "Con discapacidad Total", "=="),
          "R5-c": ("Total (excluye gestantes) <= Total general", ["Total (excluye mujeres gestantes)"], "Total general (incluye mujeres gestantes)", "<="),
          "R5-d": ("Hombre + Mujer (excluye gestantes) == Total (excluye gestantes)", ["Hombre", "Mujer (excluye mujeres gestantes)"], "Total (excluye mujeres gestantes)", "==")}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("corte"); ap.add_argument("--salida", default="r5_conteo"); a = ap.parse_args()
    raiz = pathlib.Path(a.corte); out = pathlib.Path(a.salida); out.mkdir(exist_ok=True)
    arch = [p for p in raiz.rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls", ".ods")
            and ("usuario" in nrm(p.name)) and ("atencion" in nrm(p.name) or "unidad" in nrm(p.name)) and not any(k in nrm(p.name) for k in ("diccionario", "metadato", " dd ", "_dd_", " pm "))]
    print(f"archivos de usuarios de unidad de atención encontrados: {len(arch)}")
    filas, resumen = [], {k: dict(descripcion=v[0], filas_evaluables=0, violaciones=0) for k, v in REGLAS.items()}
    for p in sorted(arch):
        d = buscar_encabezado(leer(p))
        if d is None: print("  sin encabezado reconocible:", p.name); continue
        cc = col(d, "id_canton", "Canton", "Cantón"); anio, sub = periodo(p.name)
        for k, (desc, partes, todo, op) in REGLAS.items():
            cp = [col(d, x) for x in partes]; ct = col(d, todo)
            if ct is None or any(c is None for c in cp): continue
            P = sum(num(d[c]).fillna(0) for c in cp); T = num(d[ct])
            ok = T.notna() & (sum(num(d[c]).notna() for c in cp) > 0)
            v = (P > T + 0.5) if op == "<=" else ((P - T).abs() > 0.5)
            v = v & ok; resumen[k]["filas_evaluables"] += int(ok.sum()); resumen[k]["violaciones"] += int(v.sum())
            for i in d.index[v]:
                filas.append(dict(regla=k, archivo=p.name, anio=anio, subperiodo=sub, canton=d.at[i, cc] if cc else None, parte=float(P[i]), todo=float(T[i])))
    V = pd.DataFrame(filas)
    V.to_csv(out / "r5_violaciones_filas.csv", index=False, encoding="utf-8-sig")
    if len(V):
        cp = V.groupby(["regla", "canton", "anio"]).size().rename("filas_con_violacion").reset_index()
        cp.to_csv(out / "r5_violaciones_canton_periodo.csv", index=False, encoding="utf-8-sig")
        for k in resumen: resumen[k]["canton_anio_con_violacion"] = int((cp.regla == k).sum())
    # R5-e: bono JGL <= registro CONADIS por provincia (2021)
    bono = [p for p in raiz.rglob("*") if "joaquin" in nrm(p.name) and "2021" in p.name and p.suffix.lower() in (".csv", ".xlsx", ".ods") and " dd " not in nrm(p.name) and " pm " not in nrm(p.name)]
    reg = [p for p in raiz.rglob("*") if ("registronacionaldiscapacidades" in nrm(p.name).replace(" ", "") or p.name.lower().startswith("rnd_")) and "2021" in p.name and " dd " not in nrm(p.name) and " pm " not in nrm(p.name)]
    if bono and reg:
        b = leer(bono[0]); r = leer(reg[0])
        if b is None or r is None: b = r = pd.DataFrame()
        cb, nb = col(b, "PROVINCIA"), col(b, "RECUENTO"); cr, nr = col(r, "PROVINCIA"), col(r, "NÚMERO DE PERSONAS", "NUMERO DE PERSONAS", "Recuento")
        if all([cb, nb, cr, nr]):
            gb = num(b[nb]).groupby(b[cb].map(nrm)).sum(); gr = num(r[nr]).groupby(r[cr].map(nrm)).sum()
            j = pd.concat([gb.rename("bono"), gr.rename("registro")], axis=1).dropna()
            resumen["R5-e"] = dict(descripcion="Bono JGL <= personas registradas (provincia, 2021)", provincias_evaluables=int(len(j)),
                                   violaciones=int((j.bono > j.registro).sum()), provincias_con_violacion=j.index[j.bono > j.registro].tolist())
    json.dump(dict(archivos=len(arch), reglas=resumen), open(out / "r5_resumen.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(resumen, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
