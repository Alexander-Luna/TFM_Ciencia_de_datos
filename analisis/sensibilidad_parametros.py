"""TFM Tema 50 · Respuestas a la revisión previa a la defensa.
  V  visibilidad: cuántos de los 30 casos de S_ens ya se ven en una sola fuente (|z| > 3) o en el 5 % del baseline
  P  sensibilidad a parámetros fijados: proporción de atípicos (3, 5, 10 %), k (20, 30, 50), vecinos de LOF (10, 20, 40), votos
  M  Mahalanobis robusta (MCD) como segundo baseline, multivariado, en las dos matrices de la Tabla 17
Uso: python sensibilidad_parametros.py analisis_cap4.py analisis_v6.py matriz_canton_anio_32ind.csv r5_violaciones_filas.csv
"""
import sys, json, pathlib, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import MinCovDet

CAP4, V6, MATRIZ2, R5F = sys.argv[1:5]
v6 = open(V6).read()
pre = v6[:v6.index("# ------------------------------------------------ matriz base")]
pre = pre.replace("CAP4, MATRIZ2 = sys.argv[1], sys.argv[2]", f"CAP4, MATRIZ2 = {CAP4!r}, {MATRIZ2!r}")
G = {}; exec(compile(pre, "v6pre", "exec"), G)
ns1, ns2, preparar, s_res, pares = G["ns1"], G["ns2"], G["preparar"], G["s_res"], None
SEED, K, CONT = ns1["SEED"], ns1["K"], ns1["CONT"]
top, jac, elegibles, baseline = ns1["top"], ns1["jac"], ns1["elegibles"], ns1["baseline"]
OUT = pathlib.Path("salidas_parametros"); OUT.mkdir(exist_ok=True); R = {}

def scores(Xi, seed=SEED, cont=CONT, nn=20):
    Z = RobustScaler().fit_transform(Xi)
    s_if = -IsolationForest(n_estimators=300, contamination=cont, random_state=seed).fit(Z).score_samples(Z)
    s_lof = -LocalOutlierFactor(n_neighbors=nn, contamination=cont).fit(Z).negative_outlier_factor_
    s_svm = -OneClassSVM(kernel="rbf", nu=cont, gamma="scale").fit(Z).score_samples(Z)
    Rk = pd.DataFrame({"IF": s_if, "LOF": s_lof, "OCSVM": s_svm}, index=Xi.index).rank(pct=True)
    return Rk.mean(axis=1), (Rk >= 1 - cont).sum(axis=1)
def mcd(Xi, seed=SEED):
    Z = RobustScaler().fit_transform(Xi); return pd.Series(MinCovDet(random_state=seed).fit(Z).mahalanobis(Z), index=Xi.index)

X, Xi, lab = preparar(ns1); print("matriz", Xi.shape)
assert abs(scores(Xi)[0] - ns1["scores"](Xi)[0]).max() < 1e-12
el = elegibles(X, Xi); tf = lambda s, e, k=K: top(s[e.reindex(s.index).fillna(False).astype(bool)], k)
S, vot = scores(Xi); B = baseline(Xi); ref = tf(S, el); m5 = int(round(CONT * len(Xi)))

# ---------------- V. visibilidad en una sola fuente ----------------
Z = Xi.sub(Xi.mean()).div(Xi.std()).abs()
zobs = Z.where(X.notna())
R["V"] = dict(casos=len(ref), max_z_mayor_3=int((B.loc[ref] > 3).sum()), max_z_obs_mayor_3=int((zobs.loc[ref].max(axis=1) > 3).sum()),
              en_5pct_baseline=int(sum(k in set(top(B, m5)) for k in ref)), en_top30_baseline=int(sum(k in set(top(B)) for k in ref)),
              filas_con_max_z_mayor_3_en_matriz=int((B > 3).sum()))
R["V"]["no_visibles_z3"] = R["V"]["casos"] - R["V"]["max_z_mayor_3"]
print("V", R["V"])

# ---------------- inyección (misma generación que analisis_v6) ----------------
def gen(X, Xi, par, norel, tipo, n=30, reps=20):
    rng = np.random.default_rng(42); sd = Xi.std(); a, b = par; out = []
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
        out.append((Xj, set(Xj.index[ii])))
    return out
def pares_de(X, cols):
    corr = X.corr(method="spearman", min_periods=100)
    pp = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:] if pd.notna(corr.loc[a, b])]
    return pp, [p for p in pp if abs(p[2]) < 0.10]
pp, norel = pares_de(X, list(Xi.columns)); rel = max(pp, key=lambda t: abs(t[2]))
ESC = {t: gen(X, Xi, rel[:2], norel, t) for t in ("A", "B_relacionado", "B_no_relacionado")}
def ic(x, y):
    d = np.array(x) - np.array(y); bs = np.random.default_rng(0); mm = [bs.choice(d, len(d)).mean() for _ in range(5000)]
    return [round(float(d.mean()), 3), round(float(np.percentile(mm, 2.5)), 3), round(float(np.percentile(mm, 97.5)), 3)]

# ---------------- P. sensibilidad a parámetros ----------------
V = pd.read_csv(R5F, dtype={"id_canton": str}); idx = set(Xi.index)
r5 = [k for k in sorted({(c.zfill(4), 2024) for c in V.id_canton}) if k in idx]
filas = []
for cont in (0.03, 0.05, 0.10):
    m = int(round(cont * len(Xi))); Sc, vc = scores(Xi, cont=cont)
    r = dict(parametro="proporcion_atipicos", valor=cont, marcadas=m, consenso_2de3=int((vc >= 2).sum()),
             jaccard_top30_vs_ref=round(jac(tf(Sc, el), ref), 3))
    for t, esc in ESC.items():
        vs = [len(pos & set(top(scores(Xj, cont=cont)[0], m))) / 30 for Xj, pos in esc]
        vb = [len(pos & set(top(baseline(Xj), m))) / 30 for Xj, pos in esc]
        r[f"S_{t}"], r[f"base_{t}"] = round(float(np.mean(vs)), 3), round(float(np.mean(vb)), 3)
        if t == "B_relacionado": r["dif_B_rel_IC"] = ic(vs, vb)
    r["R5_S"] = round(sum(k in set(top(Sc, m)) for k in r5) / len(r5), 3); r["R5_base"] = round(sum(k in set(top(B, m)) for k in r5) / len(r5), 3)
    r["azar"] = round(m / len(Xi), 3); r["corr_cobertura"] = round(float(Sc.corr(X.notna().sum(axis=1))), 3)
    filas.append(r); print(r, flush=True)
for nn in (10, 20, 40):
    Sc, vc = scores(Xi, nn=nn)
    r = dict(parametro="vecinos_LOF", valor=nn, marcadas=m5, consenso_2de3=int((vc >= 2).sum()), jaccard_top30_vs_ref=round(jac(tf(Sc, el), ref), 3))
    for t, esc in ESC.items():
        vs = [len(pos & set(top(scores(Xj, nn=nn)[0], m5))) / 30 for Xj, pos in esc]; r[f"S_{t}"] = round(float(np.mean(vs)), 3)
    r["R5_S"] = round(sum(k in set(top(Sc, m5)) for k in r5) / len(r5), 3); r["corr_cobertura"] = round(float(Sc.corr(X.notna().sum(axis=1))), 3)
    filas.append(r); print(r, flush=True)
# k: estabilidad de la lista de tamaño k
sem = {s: scores(Xi, seed=s)[0] for s in range(30)}
rng = np.random.default_rng(SEED); subs = []
for _ in range(30):
    ii = rng.choice(len(Xi), int(0.8 * len(Xi)), replace=False); Xs = Xi.iloc[ii]; subs.append((Xs.index, scores(Xs)[0], elegibles(X.loc[Xs.index], Xs)))
for k in (20, 30, 50):
    rk = tf(S, el, k)
    js = [jac(rk, tf(sem[s], el, k)) for s in range(30)]
    jsub = [jac(tf(S.loc[ix], el, k), tf(Ss, es, k)) for ix, Ss, es in subs]
    r = dict(parametro="k", valor=k, jaccard_semillas=[round(float(np.mean(js)), 3), round(float(np.min(js)), 3)],
             jaccard_submuestras=[round(float(np.mean(jsub)), 3), round(float(np.min(jsub)), 3)],
             cumple_070=bool(np.mean(js) >= 0.7 and np.mean(jsub) >= 0.7),
             jaccard_vs_baseline=round(jac(rk, top(B, k)), 3), consenso_en_lista=int(sum(vot[c] >= 2 for c in rk)),
             contiene_top30=round(len(set(rk) & set(ref)) / min(k, 30), 3))
    filas.append(r); print(r, flush=True)
for v in (1, 2, 3):
    filas.append(dict(parametro="votos_minimos", valor=v, consenso=int((vot >= v).sum()), en_lista_30=int(sum(vot[c] >= v for c in ref))))
R["P"] = filas

# ---------------- M. Mahalanobis robusta en la Tabla 17 ----------------
def evalua(X, Xi, par, norel, metodos):
    res = {}
    for t in ("A", "B_relacionado", "B_no_relacionado"):
        esc = gen(X, Xi, par, norel, t); m = int(round(CONT * len(Xi))); v = {}
        for nm, f in metodos.items(): v[nm] = [len(pos & set(top(f(Xj), m))) / 30 for Xj, pos in esc]
        res[t] = {nm: round(float(np.mean(x)), 3) for nm, x in v.items()}
        res[t]["dif_MCD_menos_base"] = ic(v["MCD"], v["Baseline"]); res[t]["dif_Sens_menos_MCD"] = ic(v["S_ens"], v["MCD"])
    return res
MET = {"S_ens": lambda x: scores(x)[0], "Baseline": baseline, "S_res": s_res, "MCD": mcd}
R["M_efectiva"] = evalua(X, Xi, rel[:2], norel, MET); print("M efectiva", R["M_efectiva"], flush=True)
info2 = ns2["info"]; nuevos = [i for i in info2.index if info2.loc[i, "inst"] == "MDH"]
X2, Xi2, lab2 = preparar(ns2, extra=nuevos); print("ampliada", Xi2.shape)
pp2, norel2 = pares_de(X2, list(Xi2.columns)); gid = {info2.loc[c, "nombre"]: c for c in Xi2.columns}
par2 = (gid["Gestantes en programas MIES"], gid["Gestantes en desarrollo infantil"])
R["M_ampliada"] = evalua(X2, Xi2, par2, norel2, MET); print("M ampliada", R["M_ampliada"], flush=True)
Mm = mcd(Xi); R["M_lista"] = dict(jaccard_top30_vs_S_ens=round(jac(tf(Mm, el), ref), 3), corr_cobertura=round(float(Mm.corr(X.notna().sum(axis=1))), 3),
                                   R5=round(sum(k in set(top(Mm, m5)) for k in r5) / len(r5), 3))
json.dump(R, open(OUT / "resultados_parametros.json", "w"), ensure_ascii=False, indent=1, default=float)
pd.DataFrame([f for f in filas]).to_csv(OUT / "sensibilidad_parametros.csv", index=False, encoding="utf-8-sig")
print("listo")
