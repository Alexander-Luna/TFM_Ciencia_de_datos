"""TFM Tema 50 · Mejoras posteriores a la v5.
  S5  estabilidad por caso: frecuencia con que cada caso de la lista de 30 reaparece en 100 submuestras del 80 %
  S6  detector relacional S_res (residuo de predecir cada indicador con los demás, Ridge con validación cruzada)
  S7  matriz ampliada con 4 indicadores del MDH (usuarios de unidades de atención, 2023-2025) e inyección tipo B
      en un par de instituciones distintas que sí deberían moverse juntas
Uso: python analisis_v6.py analisis_cap4.py matriz_canton_anio_32ind.csv
"""
import json, sys, pathlib, numpy as np, pandas as pd
from collections import Counter
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold

CAP4, MATRIZ2 = sys.argv[1], sys.argv[2]
OUT = pathlib.Path("salidas_v6"); OUT.mkdir(exist_ok=True)
src = open(CAP4).read(); corte = src.index("modelos = {}")
NUEVOS = {"mdh-gestantes-dii": ("MDH", "Gestantes en desarrollo infantil", "personas"),
          "mdh-menores-24m-dii": ("MDH", "Menores de 24 meses en desarrollo infantil", "personas"),
          "mdh-adultos-mayores": ("MDH", "Adultos mayores atendidos", "personas"),
          "mdh-personas-discapacidad": ("MDH", "Personas con discapacidad atendidas", "personas")}
ext = src.replace('matriz_canton_anio_28ind.csv', MATRIZ2).replace(
    ' "base-de-emergencias": ("ECU911", "Emergencias", "personas_no"),\n}',
    ' "base-de-emergencias": ("ECU911", "Emergencias", "personas_no"),\n' + "".join(f' "{k}": {v!r},\n' for k, v in NUEVOS.items()) + '}')
assert ext != src
ns1, ns2 = {}, {}
exec(compile(src[:corte], "cap4", "exec"), ns1)
exec(compile(ext[:ext.index("modelos = {}")].replace('OUT = pathlib.Path("salidas")', 'OUT = pathlib.Path("salidas_v6/cap4_ext"); OUT.mkdir(parents=True, exist_ok=True)'), "cap4ext", "exec"), ns2)
SEED, K, CONT = ns1["SEED"], ns1["K"], ns1["CONT"]
R = {}

def s_res(Xi):
    Z = pd.DataFrame(RobustScaler().fit_transform(Xi), index=Xi.index, columns=Xi.columns); E = {}
    for c in Z:
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z.drop(columns=c), Z[c], cv=KFold(5, shuffle=True, random_state=SEED))
        r = Z[c] - pred
        E[c] = np.abs((r - r.mean()) / r.std())
    return pd.DataFrame(E, index=Xi.index).max(axis=1).rename("S_res")

def preparar(ns, extra=()):
    cfg = ns1["elegida"]; an = ns["ventanas"][cfg["ventana"]]
    P = ns["P"]; base = [c for c in ns["CONTENIDO"] if P.loc[P.index.get_level_values(1).isin(an), c].mean() >= cfg["umbral_ind"]]
    cols = [c for c in base if not ns["info"].loc[c, "inst"] == "MDH"] + [c for c in extra if c in base]
    X, Xi = ns["construir"](an, cols, cfg["umbral_fila"], "historia")
    lab = {c: f'{ns["info"].loc[c, "inst"]} · {ns["info"].loc[c, "nombre"]}' for c in cols}
    return X, Xi, lab

# ------------------------------------------------ matriz base (807 x 10)
X, Xi, lab = preparar(ns1)
print("matriz base", Xi.shape)
scores, baseline, top, jac, elegibles = ns1["scores"], ns1["baseline"], ns1["top"], ns1["jac"], ns1["elegibles"]
S = scores(Xi)[0]; el = elegibles(X, Xi)
tf = lambda s, e: top(s[e.reindex(s.index).fillna(False).astype(bool)])
ref = tf(S, el)

# S5: estabilidad por caso
rng = np.random.default_rng(SEED); pres, dentro = Counter(), Counter()
for _ in range(100):
    ii = rng.choice(len(Xi), int(0.8 * len(Xi)), replace=False); Xs = Xi.iloc[ii]
    t = set(tf(scores(Xs)[0], elegibles(X.loc[Xs.index], Xs)))
    for c in ref:
        if c in Xs.index: pres[c] += 1; dentro[c] += c in t
freq = pd.Series({c: dentro[c] / pres[c] for c in ref})
NOMBRE = ns1["NOMBRE"]
tab5 = pd.DataFrame({"puesto": range(1, 31), "canton": [NOMBRE[c] for c, _ in ref], "anio": [a for _, a in ref],
                     "frecuencia": [round(freq[c], 2) for c in ref]})
tab5["grupo"] = np.where(tab5.frecuencia >= 0.8, "núcleo estable", np.where(tab5.frecuencia >= 0.5, "intermedio", "periferia"))
tab5.to_csv(OUT / "estabilidad_por_caso.csv", index=False, encoding="utf-8-sig")
R["S5"] = dict(submuestras=100, nucleo=int((tab5.grupo == "núcleo estable").sum()), intermedio=int((tab5.grupo == "intermedio").sum()),
               periferia=int((tab5.grupo == "periferia").sum()),
               nucleo_en_top10=int((tab5.head(10).grupo == "núcleo estable").sum()), tabla=tab5.to_dict("records"))
print("S5", {k: v for k, v in R["S5"].items() if k != "tabla"})

# ------------------------------------------------ inyección genérica
def inyectar(X, Xi, par_rel, norel, tipo, n=30, reps=20, metodos=("S_ens", "Baseline", "S_res")):
    rng = np.random.default_rng(42); sd = Xi.std(); m5 = int(round(CONT * len(Xi))); out = {m: [] for m in metodos}
    a, b = par_rel
    ambos = np.where(X[a].notna().values & X[b].notna().values)[0]
    for _ in range(reps):
        Xj = Xi.copy()
        if tipo == "A":
            ii = rng.choice(len(Xj), n, replace=False)
            for r in ii: c = rng.choice(Xj.columns); Xj.iloc[r, Xj.columns.get_loc(c)] += 4 * sd[c]
        elif tipo == "B_relacionado":
            ii = rng.choice(ambos, n, replace=False)
            for r in ii:
                s = rng.choice([1, -1]); Xj.iloc[r, Xj.columns.get_loc(a)] += 2 * s * sd[a]; Xj.iloc[r, Xj.columns.get_loc(b)] -= 2 * s * sd[b]
        else:
            ii = rng.choice(len(Xj), n, replace=False)
            for r in ii:
                p = norel[rng.integers(len(norel))]; s = rng.choice([1, -1])
                Xj.iloc[r, Xj.columns.get_loc(p[0])] += 2 * s * sd[p[0]]; Xj.iloc[r, Xj.columns.get_loc(p[1])] -= 2 * s * sd[p[1]]
        pos = set(Xj.index[ii]); sc = {}
        if "S_ens" in metodos: sc["S_ens"] = scores(Xj)[0]
        if "Baseline" in metodos: sc["Baseline"] = baseline(Xj)
        if "S_res" in metodos: sc["S_res"] = s_res(Xj)
        for m in metodos: out[m].append(len(pos & set(top(sc[m], m5))) / n)
    res = {m: dict(recall5=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for m, v in out.items()}
    for m in metodos:
        if m == "Baseline": continue
        d = np.array(out[m]) - np.array(out["Baseline"]); bs = np.random.default_rng(0)
        b_ = [bs.choice(d, len(d)).mean() for _ in range(5000)]
        res[f"dif_{m}_menos_base"] = [round(float(d.mean()), 3), round(float(np.percentile(b_, 2.5)), 3), round(float(np.percentile(b_, 97.5)), 3)]
    return res, int(len(ambos))

def pares(X, cols, info):
    corr = X.corr(method="spearman", min_periods=100)
    pp = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if pd.notna(corr.loc[a, b])]
    return pp, [p for p in pp if abs(p[2]) < 0.10]

# S6: detector relacional en la matriz base
pp, norel = pares(X, list(Xi.columns), ns1["info"]); rel = max(pp, key=lambda t: abs(t[2]))
R["S6"] = {"par_relacionado": [lab[rel[0]], lab[rel[1]], round(float(rel[2]), 3)], "inyeccion": {}}
for t in ("A", "B_relacionado", "B_no_relacionado"):
    R["S6"]["inyeccion"][t] = inyectar(X, Xi, rel[:2], norel, t)[0]
Sr = s_res(Xi); R["S6"]["jaccard_top30_S_res_vs_S_ens"] = round(jac(top(Sr), top(S)), 3)
R["S6"]["corr_S_res_cobertura"] = round(float(Sr.corr(X.notna().sum(axis=1))), 3)
print("S6", json.dumps(R["S6"], ensure_ascii=False))

# ------------------------------------------------ S7: matriz ampliada con el MDH
info2 = ns2["info"]; nuevos = [i for i in info2.index if info2.loc[i, "inst"] == "MDH"]
X2, Xi2, lab2 = preparar(ns2, extra=nuevos)
pp2, norel2 = pares(X2, list(Xi2.columns), info2)
cruz = [p for p in pp2 if info2.loc[p[0], "inst"] != info2.loc[p[1], "inst"]]
gid = {info2.loc[c, "nombre"]: c for c in Xi2.columns}
a2, b2 = gid["Gestantes en programas MIES"], gid["Gestantes en desarrollo infantil"]     # par fijado por concepto: misma población
rel2 = [p for p in pp2 if {p[0], p[1]} == {a2, b2}][0]
S2s, vot2, _ = scores(Xi2); el2 = elegibles(X2, Xi2); ref2 = tf(S2s, el2)
an = ns2["ventanas"][ns1["elegida"]["ventana"]]
R["S7"] = dict(matriz=list(Xi2.shape), indicadores=[lab2[c] for c in Xi2.columns],
               densidad=round(float(X2.notna().values.mean()) * 100, 1),
               cobertura_mdh={lab2[c]: round(float(ns2["P"].loc[ns2["P"].index.get_level_values(1).isin(an), c].mean()), 3) for c in nuevos},
               pares_entre_instituciones_rho_mayor_04=[[lab2[a], lab2[b], round(float(r), 2)] for a, b, r in sorted(cruz, key=lambda t: -abs(t[2])) if abs(r) >= 0.4],
               par_relacionado=[lab2[rel2[0]], lab2[rel2[1]], round(float(rel2[2]), 3)],
               corr_S_cobertura=round(float(S2s.corr(X2.notna().sum(axis=1))), 3),
               jaccard_top30_vs_matriz_base=round(jac([c for c in ref2], ref), 3), inyeccion={})
for t in ("A", "B_relacionado", "B_no_relacionado"):
    R["S7"]["inyeccion"][t], R["S7"]["filas_con_ambos"] = inyectar(X2, Xi2, rel2[:2], norel2, t)
t30 = pd.DataFrame({"canton": [NOMBRE[c] for c, _ in ref2], "anio": [a for _, a in ref2], "S_ens": [round(S2s[k], 3) for k in ref2],
                    "en_lista_base": [k in set(ref) for k in ref2]})
t30.to_csv(OUT / "lista_top30_matriz_ampliada.csv", index=False, encoding="utf-8-sig")
print("S7", json.dumps(R["S7"], ensure_ascii=False))
json.dump(R, open(OUT / "resultados_v6.json", "w"), ensure_ascii=False, indent=1, default=float)
print("listo")
