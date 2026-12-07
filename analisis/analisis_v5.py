"""TFM Tema 50 · Análisis para la versión 5 del anteproyecto (sugerencias 2, 3 y 4 de la revisión de la v4).
Reutiliza las funciones de analisis_cap4.py (misma matriz efectiva 807 x 10, log del cociente de localización).
  S2  anomalías tipo B inyectadas en pares RELACIONADOS frente a pares no relacionados
  S3  lista ciega para la revisión experta: top-30 de S_ens ∪ top-30 del baseline, mezclados
  S4  imputador y generalización del modelo sustituto repetidos con la matriz actual
Salida: salidas_v5/resultados_v5.json, tablas CSV, hoja de revisión ciega y su clave.
"""
import json, pathlib, sys, numpy as np, pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ShuffleSplit, GroupShuffleSplit
from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

CAP4 = sys.argv[1] if len(sys.argv) > 1 else "analisis_cap4.py"
src = open(CAP4).read(); ns = {}
exec(compile(src[:src.index("modelos = {}")], "cap4", "exec"), ns)          # datos, población, matriz y funciones
OUT = pathlib.Path("salidas_v5"); OUT.mkdir(exist_ok=True)
info, construir, scores, baseline, top, jac, elegibles = ns["info"], ns["construir"], ns["scores"], ns["baseline"], ns["top"], ns["jac"], ns["elegibles"]
an = ns["ventanas"][ns["elegida"]["ventana"]]
cols = [c for c in ns["CONTENIDO"] if ns["P"].loc[ns["P"].index.get_level_values(1).isin(an), c].mean() >= ns["elegida"]["umbral_ind"]]
X, Xi = construir(an, cols, ns["elegida"]["umbral_fila"], "historia")
lab = {c: f"{info.loc[c, 'inst']} · {info.loc[c, 'nombre']}" for c in cols}
R = {"matriz": list(Xi.shape)}
SEMILLA, K, CONT = 42, 30, 0.05

# ---------------------------------------------------------------- S2: tipo B en pares relacionados
corr = X.corr(method="spearman", min_periods=100)
pares = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if pd.notna(corr.loc[a, b])]
rel = max(pares, key=lambda t: abs(t[2]))                                  # par más relacionado
norel = [p for p in pares if abs(p[2]) < 0.10]                             # pares prácticamente independientes
def inyectar(tipo, n=30, reps=20):
    rng = np.random.default_rng(SEMILLA); sd = Xi.std(); out = {"S_ens": [], "Baseline": []}; out30 = {"S_ens": [], "Baseline": []}
    a, b = rel[0], rel[1]
    ambos = np.where(X[a].notna().values & X[b].notna().values)[0]          # filas con los dos valores observados
    m5 = int(round(CONT * len(Xi)))
    for _ in range(reps):
        Xj = Xi.copy()
        if tipo == "A":
            ii = rng.choice(len(Xj), n, replace=False)
            for r in ii: c = rng.choice(Xj.columns); Xj.iloc[r, Xj.columns.get_loc(c)] += 4 * sd[c]
        elif tipo == "B_relacionado":
            ii = rng.choice(ambos, n, replace=False)
            for r in ii:
                s = rng.choice([1, -1]); Xj.iloc[r, Xj.columns.get_loc(a)] += 2 * s * sd[a]; Xj.iloc[r, Xj.columns.get_loc(b)] -= 2 * s * sd[b]
        else:                                                                # B en un par no relacionado (como en la v4)
            ii = rng.choice(len(Xj), n, replace=False)
            for r in ii:
                p = norel[rng.integers(len(norel))]; s = rng.choice([1, -1])
                Xj.iloc[r, Xj.columns.get_loc(p[0])] += 2 * s * sd[p[0]]; Xj.iloc[r, Xj.columns.get_loc(p[1])] -= 2 * s * sd[p[1]]
        pos = set(Xj.index[ii])
        for nm, s_ in (("S_ens", scores(Xj)[0]), ("Baseline", baseline(Xj))):
            out[nm].append(len(pos & set(top(s_, m5))) / n); out30[nm].append(len(pos & set(top(s_))) / K)
    d = np.array(out["S_ens"]) - np.array(out["Baseline"]); bs = np.random.default_rng(0)
    b = [bs.choice(d, len(d)).mean() for _ in range(5000)]
    res = {nm: dict(recall5=round(float(np.mean(out[nm])), 3), sd=round(float(np.std(out[nm])), 3), p30=round(float(np.mean(out30[nm])), 3)) for nm in out}
    res["dif_S_ens_menos_base"] = [round(float(d.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
    return res, int(len(ambos))
iny = {}
for t in ("A", "B_relacionado", "B_no_relacionado"):
    iny[t], n_ambos = inyectar(t)
R["S2"] = dict(par_relacionado=[lab[rel[0]], lab[rel[1]], round(float(rel[2]), 3)], filas_con_ambos=n_ambos,
               pares_no_relacionados=len(norel), mediana_abs_rho=round(float(np.median([abs(p[2]) for p in pares])), 3),
               pares_rho_mayor_04=[[lab[a], lab[b], round(float(r), 2)] for a, b, r in pares if abs(r) >= 0.4], inyeccion=iny)
print("S2", json.dumps(R["S2"], ensure_ascii=False))
if "--solo-s2" in sys.argv:
    prev = json.load(open(OUT / "resultados_v5.json")); prev["S2"] = R["S2"]; json.dump(prev, open(OUT / "resultados_v5.json", "w"), ensure_ascii=False, indent=1, default=float); sys.exit(0)

# ---------------------------------------------------------------- S3: lista ciega para revisión experta
S, votos, Rk = scores(Xi); B = baseline(Xi); el = elegibles(X, Xi)
tf = lambda s: top(s[el.reindex(s.index).fillna(False).astype(bool)])
L_ens, L_base = tf(S), tf(B)
union = list(dict.fromkeys(L_ens + L_base))
rng = np.random.default_rng(2026); orden = rng.permutation(len(union))
Z = Xi.sub(Xi.mean()).div(Xi.std())
dpa = ns["dpa"].set_index("cod_canton"); POB = ns["POB"]
filas, clave = [], []
for k, j in enumerate(orden, 1):
    c, a = union[j]; cid = f"C{k:02d}"
    fila = {"caso": cid, "cantón": dpa.loc[c, "canton"].title(), "provincia": dpa.loc[c, "provincia"].title(), "año": int(a),
            "población 2022": int(POB[c])}
    for col in cols:
        v = X.loc[(c, a), col]
        fila[f"{lab[col]} · CL"] = "sin dato" if pd.isna(v) else round(float(np.exp(v)), 2)
    obs = X.loc[(c, a)].notna(); zo = Z.loc[(c, a)][obs]; jm = zo.abs().idxmax()
    fila["indicador que más se aparta (dato observado)"] = f"{lab[jm]} ({'alto' if zo[jm] > 0 else 'bajo'}: {np.exp(X.loc[(c, a), jm]):.2f} veces la tasa nacional)"
    fila["indicadores con dato"] = f"{int(obs.sum())} de {len(cols)}"
    filas.append(fila)
    clave.append(dict(caso=cid, cod_canton=c, anio=int(a), en_lista_S_ens=(c, a) in L_ens, en_lista_baseline=(c, a) in L_base,
                      rango_S_ens=int(S.rank(ascending=False)[(c, a)]), rango_baseline=int(B.rank(ascending=False)[(c, a)])))
H = pd.DataFrame(filas); Kv = pd.DataFrame(clave)
Kv.to_csv(OUT / "CLAVE_revision_ciega_NO_ENTREGAR_A_REVISORES.csv", index=False, encoding="utf-8-sig")
R["S3"] = dict(top_S_ens=len(L_ens), top_baseline=len(L_base), en_ambas=len(set(L_ens) & set(L_base)), casos_distintos=len(union),
               jaccard=round(jac(L_ens, L_base), 3), filas_elegibles=int(el.sum()))
print("S3", R["S3"])
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
wb = Workbook(); ins = wb.active; ins.title = "Instrucciones"
for i, t in enumerate([
    "REVISIÓN EXPERTA CIEGA · TFM Tema 50 · Casos cantón-año priorizados",
    f"Se presentan {len(union)} casos en orden aleatorio. Provienen de dos métodos distintos de priorización; no se indica cuál propuso cada caso y no debe intentar deducirlo.",
    "Cada indicador se muestra como cociente de localización (CL): la tasa por mil habitantes del cantón dividida por la tasa nacional del año. CL = 1 es el promedio nacional; CL = 3, el triple; CL = 0,2, la quinta parte.",
    "Para cada caso, complete las celdas amarillas: qué es, si es accionable (alguien debería corregir el dato o revisar el territorio), su confianza y un comentario.",
    "Revise de forma independiente: no comparta sus respuestas con el otro revisor hasta entregar la hoja.",
    "Revisor (nombre, cargo e institución): ________________________________   Fecha: ____________",
]): ins.cell(row=i + 1, column=1, value=t).alignment = Alignment(wrap_text=True)
ins.column_dimensions["A"].width = 140
w = wb.create_sheet("Casos", 0)
cab = list(H.columns) + ["¿Qué es? (REVISOR)", "¿Es accionable? (REVISOR)", "Confianza (REVISOR)", "Comentario (REVISOR)"]
w.append(cab)
for c in w[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1C3D6B"); c.alignment = Alignment(wrap_text=True, vertical="center")
for _, r in H.iterrows(): w.append(list(r.values) + [None] * 4)
n = len(H) + 1; amar = PatternFill("solid", fgColor="FFF2CC"); c0 = len(H.columns) + 1
for row in w.iter_rows(min_row=2, min_col=c0, max_col=c0 + 3):
    for c in row: c.fill = amar
dvs = [DataValidation(type="list", formula1='"Error o vacío de publicación,Cobertura parcial del conjunto de datos,Situación territorial real que merece revisión,Comportamiento esperable,Otro,No sé"', allow_blank=True),
       DataValidation(type="list", formula1='"Sí,No"', allow_blank=True), DataValidation(type="list", formula1='"Alta,Media,Baja"', allow_blank=True)]
for k, dv in enumerate(dvs): w.add_data_validation(dv); L = get_column_letter(c0 + k); dv.add(f"{L}2:{L}{n}")
for i in range(1, len(cab) + 1): w.column_dimensions[get_column_letter(i)].width = 14 if i < c0 else 26
w.column_dimensions["B"].width = 20; w.column_dimensions[get_column_letter(c0 - 2)].width = 46; w.freeze_panes = "C2"; w.row_dimensions[1].height = 75
for nombre in ("Revisor_1", "Revisor_2"): wb.save(OUT / f"revision_ciega_{nombre}.xlsx")

# ---------------------------------------------------------------- S4a: imputador con la matriz actual
Xr = X.values.astype(float); canton = X.index.get_level_values(0).values; prov = np.array([c[:2] for c in canton])
class ImputadorHistoria:
    def fit(self, A): self.media_ = np.nanmean(A, axis=0); return self
    def transform(self, A, g):
        med = pd.DataFrame(A).groupby(np.asarray(g)).transform("median").values
        return np.where(np.isnan(A), np.where(np.isnan(med), self.media_, med), A)
obs = np.argwhere(~np.isnan(Xr)); rg = np.random.RandomState(0)
met = {"Media de la columna": lambda A: SimpleImputer().fit_transform(A), "Mediana de la columna": lambda A: SimpleImputer(strategy="median").fit_transform(A),
       "Valor nacional (log CL = 0)": lambda A: np.where(np.isnan(A), 0.0, A)}
for k in (1, 5, 20, 100): met[f"KNN k={k}"] = (lambda A, k=k: KNNImputer(n_neighbors=k).fit_transform(A))
met["Historia del cantón (mediana otros años)"] = lambda A: ImputadorHistoria().fit(A).transform(A, canton)
err = {m: [] for m in met}
for _ in range(10):
    sel = obs[rg.choice(len(obs), int(0.1 * len(obs)), replace=False)]
    Am = Xr.copy(); real = Xr[sel[:, 0], sel[:, 1]]; Am[sel[:, 0], sel[:, 1]] = np.nan
    for m, f in met.items():
        Ai = f(Am); err[m].append(float(np.sqrt(np.mean((Ai[sel[:, 0], sel[:, 1]] - real) ** 2))))
R["S4_imputacion"] = {m: dict(rmse=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for m, v in err.items()}
print("S4a", R["S4_imputacion"])

# ---------------------------------------------------------------- S4b: generalización del modelo sustituto con la matriz actual
def detectores(Xtr, s):
    iso = IsolationForest(n_estimators=300, contamination=CONT, random_state=s).fit(Xtr)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=CONT); v = (iso.predict(Xtr) == -1).astype(int) + (lof.fit_predict(Xtr) == -1)
    lof_nv = LocalOutlierFactor(n_neighbors=20, contamination=CONT, novelty=True).fit(Xtr)
    sc = StandardScaler().fit(Xtr); svm = OneClassSVM(kernel="rbf", nu=CONT, gamma="scale").fit(sc.transform(Xtr))
    v = v + (svm.predict(sc.transform(Xtr)) == -1)
    return v, lambda A: (iso.predict(A) == -1).astype(int) + (lof_nv.predict(A) == -1) + (svm.predict(sc.transform(A)) == -1)
def division(esq, s):
    i = np.arange(len(Xr))
    if esq == "Filas al azar": return next(ShuffleSplit(1, test_size=0.2, random_state=s).split(i))
    return next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(i, groups=canton if esq == "Cantones nuevos" else prov))
filas = []
for esq in ("Filas al azar", "Cantones nuevos", "Provincias nuevas"):
    for s in range(20):
        tr, te = division(esq, s); imp = ImputadorHistoria().fit(Xr[tr])
        Xtr, Xte = imp.transform(Xr[tr], canton[tr]), imp.transform(Xr[te], canton[te])
        v, f = detectores(Xtr, s); ytr, yte = (v >= 2).astype(int), (f(Xte) >= 2).astype(int)
        if ytr.sum() < 3 or yte.sum() == 0: continue
        sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        rgs = np.random.RandomState(s); pos = np.where(ytr == 1)[0]; extra = rgs.choice(pos, (ytr == 0).sum() - len(pos))
        for nombre, mdl in (("MLP", MLPClassifier(hidden_layer_sizes=(16, 8), learning_rate_init=1e-3, batch_size=64, max_iter=150, n_iter_no_change=150, random_state=s)),
                            ("MLP + L2 (α=0,1)", MLPClassifier(hidden_layer_sizes=(16, 8), alpha=0.1, learning_rate_init=1e-3, batch_size=64, max_iter=150, n_iter_no_change=150, random_state=s)),
                            ("Regresión logística", LogisticRegression(class_weight="balanced", max_iter=1000))):
            if nombre.startswith("MLP"): mdl.fit(np.vstack([Ztr, Ztr[extra]]), np.r_[ytr, ytr[extra]])
            else: mdl.fit(Ztr, ytr)
            p = mdl.predict_proba(Zte)[:, 1]; yp = (p >= 0.5).astype(int)
            filas.append(dict(esquema=esq, modelo=nombre, rep=s, pos_test=int(yte.sum()), f1=f1_score(yte, yp, zero_division=0), pr_auc=average_precision_score(yte, p)))
G = pd.DataFrame(filas)
R["S4_generalizacion"] = {f"{e} | {m}": dict(f1=[round(float(g.f1.mean()), 3), round(float(g.f1.std()), 3)], pr_auc=[round(float(g.pr_auc.mean()), 3), round(float(g.pr_auc.std()), 3)],
                                               pos_test=round(float(g.pos_test.mean()), 1), folds=int(len(g))) for (e, m), g in G.groupby(["esquema", "modelo"], sort=False)}
print("S4b", json.dumps(R["S4_generalizacion"], ensure_ascii=False)[:1200])
json.dump(R, open(OUT / "resultados_v5.json", "w"), ensure_ascii=False, indent=1, default=float); print("listo")
