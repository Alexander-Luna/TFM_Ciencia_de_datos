"""TFM Tema 50 · Análisis de sensibilidad posterior (no fijado a priori): otros detectores no supervisados
evaluados con las mismas pruebas que S_ens sobre la matriz efectiva (784 x 9).
Uso: python comparar_detectores.py analisis_cap4.py r5_violaciones_filas.csv
"""
import sys, json, pathlib, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold
from pyod.models.hbos import HBOS
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD

src = open(sys.argv[1]).read(); ns = {}
exec(compile(src[:src.index("modelos = {}")], "cap4", "exec"), ns)
SEED, K, CONT = ns["SEED"], ns["K"], ns["CONT"]
cfg = ns["elegida"]; an = ns["ventanas"][cfg["ventana"]]; P = ns["P"]
cols = [c for c in ns["CONTENIDO"] if P.loc[P.index.get_level_values(1).isin(an), c].mean() >= cfg["umbral_ind"]]
cols = [c for c in cols if ns["info"].loc[c, "inst"] != "MDH"]
X, Xi = ns["construir"](an, cols, cfg["umbral_fila"], "historia")
print("matriz", Xi.shape)
OUT = pathlib.Path("salidas_detectores"); OUT.mkdir(exist_ok=True)
top, jac, elegibles, baseline = ns["top"], ns["jac"], ns["elegibles"], ns["baseline"]
rk = lambda a, idx: pd.Series(a, index=idx).rank(pct=True)

# ---------------- detectores: devuelven puntaje (mayor = más raro) ----------------
def Z(Xi): return RobustScaler().fit_transform(Xi)
def d_if(Xi, s=SEED): return -IsolationForest(n_estimators=300, contamination=CONT, random_state=s).fit(Z(Xi)).score_samples(Z(Xi))
def d_lof(Xi, s=SEED): return -LocalOutlierFactor(n_neighbors=20).fit(Z(Xi)).negative_outlier_factor_
def d_svm(Xi, s=SEED): return -OneClassSVM(kernel="rbf", nu=CONT, gamma="scale").fit(Z(Xi)).score_samples(Z(Xi))
def d_knn(Xi, s=SEED):
    z = Z(Xi); d, _ = NearestNeighbors(n_neighbors=21).fit(z).kneighbors(z); return d[:, 1:].mean(axis=1)
def d_hbos(Xi, s=SEED): return HBOS(contamination=CONT).fit(Z(Xi)).decision_scores_
def d_ecod(Xi, s=SEED): return ECOD(contamination=CONT).fit(Z(Xi)).decision_scores_
def d_copod(Xi, s=SEED): return COPOD(contamination=CONT).fit(Z(Xi)).decision_scores_
def d_mcd(Xi, s=SEED):
    z = Z(Xi); return MinCovDet(random_state=s).fit(z).mahalanobis(z)
def d_pca(Xi, s=SEED):
    z = StandardScaler().fit_transform(Z(Xi)); p = PCA(n_components=0.8, random_state=s).fit(z)
    return ((z - p.inverse_transform(p.transform(z))) ** 2).sum(axis=1)
def d_gmm(Xi, s=SEED):
    z = Z(Xi); g = min((GaussianMixture(k, covariance_type="full", random_state=s, reg_covar=1e-3).fit(z) for k in (1, 2, 3, 4)), key=lambda m: m.bic(z))
    return -g.score_samples(z)
def d_ae(Xi, s=SEED):
    z = StandardScaler().fit_transform(Z(Xi))
    m = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", max_iter=2000, alpha=1e-3, random_state=s).fit(z, z)
    return ((z - m.predict(z)) ** 2).sum(axis=1)
def d_res(Xi, s=SEED):
    z = pd.DataFrame(Z(Xi), index=Xi.index, columns=Xi.columns); E = {}
    for c in z:
        r = z[c] - cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), z.drop(columns=c), z[c], cv=KFold(5, shuffle=True, random_state=s))
        E[c] = np.abs((r - r.mean()) / r.std())
    return pd.DataFrame(E).max(axis=1).values
def d_base(Xi, s=SEED): return baseline(Xi).values

DET = {"Isolation Forest": d_if, "LOF": d_lof, "One-Class SVM": d_svm, "KNN (distancia media, k=20)": d_knn,
       "HBOS": d_hbos, "ECOD": d_ecod, "COPOD": d_copod, "Mahalanobis robusta (MCD)": d_mcd,
       "PCA (error de reconstrucción)": d_pca, "Mezcla gaussiana (GMM)": d_gmm, "Autoencoder (MLP 6-3-6)": d_ae,
       "S_res (Ridge)": d_res, "Baseline max|z|": d_base}
def s_ens(Xi, s=SEED): return ((rk(d_if(Xi, s), Xi.index) + rk(d_lof(Xi, s), Xi.index) + rk(d_svm(Xi, s), Xi.index)) / 3).values
def s_ens_res(Xi, s=SEED): return ((rk(s_ens(Xi, s), Xi.index) + rk(d_res(Xi, s), Xi.index)) / 2).values
def s_ens_ecod(Xi, s=SEED): return ((rk(d_if(Xi, s), Xi.index) + rk(d_lof(Xi, s), Xi.index) + rk(d_svm(Xi, s), Xi.index) + rk(d_ecod(Xi, s), Xi.index)) / 4).values
METODOS = {"S_ens (IF+LOF+OCSVM)": s_ens, **DET, "S_ens + S_res": s_ens_res, "S_ens + ECOD": s_ens_ecod}
ESTOC = {"S_ens (IF+LOF+OCSVM)", "Isolation Forest", "Mahalanobis robusta (MCD)", "Mezcla gaussiana (GMM)", "Autoencoder (MLP 6-3-6)",
         "S_res (Ridge)", "S_ens + S_res", "S_ens + ECOD"}
sc = lambda f, Xi, s=SEED: pd.Series(f(Xi, s), index=Xi.index)

# ---------------- pares para inyección (igual que analisis_v6) ----------------
corr = X.corr(method="spearman", min_periods=100); cl = list(Xi.columns)
pp = [(a, b, corr.loc[a, b]) for i, a in enumerate(cl) for b in cl[i + 1:] if pd.notna(corr.loc[a, b])]
rel = max(pp, key=lambda t: abs(t[2])); norel = [p for p in pp if abs(p[2]) < 0.10]
m5 = int(round(CONT * len(Xi))); sd = Xi.std(); a, b = rel[:2]
ambos = np.where(X[a].notna().values & X[b].notna().values)[0]

def escenarios(tipo, reps=20, n=30):
    rng = np.random.default_rng(42); out = []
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
ESC = {t: escenarios(t) for t in ("A", "B_relacionado", "B_no_relacionado")}

V = pd.read_csv(sys.argv[2], dtype={"id_canton": str})
r5 = [k for k in sorted({(c.zfill(4), 2024) for c in V.id_canton}) if k in set(Xi.index)]
el = elegibles(X, Xi); tf = lambda s, e: top(s[e.reindex(s.index).fillna(False).astype(bool)])
cob = X.notna().sum(axis=1); POB = ns["POB"]
pob = pd.Series(Xi.index.get_level_values(0).map(POB).astype(float), index=Xi.index)
S_ref = sc(s_ens, Xi); ref_ens = tf(S_ref, el)

filas, base_iny = [], {}
for nm, f in METODOS.items():
    S = sc(f, Xi); ref = tf(S, el); r = {"metodo": nm}
    for t, esc in ESC.items():
        v = [len(pos & set(top(sc(f, Xj), m5))) / 30 for Xj, pos in esc]
        r[f"iny_{t}"] = round(float(np.mean(v)), 3); r[f"iny_{t}_v"] = v
    r["R5_recall_5pct"] = round(sum(k in set(top(S, m5)) for k in r5) / len(r5), 3)
    r["jaccard_semillas"] = round(float(np.mean([jac(ref, tf(sc(f, Xi, s), el)) for s in range(30)])), 3) if nm in ESTOC else 1.0
    rng = np.random.default_rng(SEED); js = []
    for _ in range(30):
        ii = rng.choice(len(Xi), int(0.8 * len(Xi)), replace=False); Xs = Xi.iloc[ii]
        js.append(jac(tf(S.loc[Xs.index], el), tf(sc(f, Xs), elegibles(X.loc[Xs.index], Xs))))
    r["jaccard_submuestras"] = round(float(np.mean(js)), 3); r["jaccard_sub_min"] = round(float(np.min(js)), 3)
    r["corr_cobertura"] = round(float(S.corr(cob)), 3); r["corr_poblacion"] = round(float(S.corr(pob, method="spearman")), 3)
    r["jaccard_top30_vs_S_ens"] = round(jac(ref, ref_ens), 3)
    filas.append(r); print(nm, {k: v for k, v in r.items() if not k.endswith("_v")}, flush=True)

# IC 95 % de la diferencia frente al baseline y frente a S_ens en el par relacionado y tipo A
B = next(r for r in filas if r["metodo"] == "Baseline max|z|"); E = next(r for r in filas if r["metodo"].startswith("S_ens (IF"))
def ic(x, y):
    d = np.array(x) - np.array(y); bs = np.random.default_rng(0); m = [bs.choice(d, len(d)).mean() for _ in range(5000)]
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]
for r in filas:
    for t in ("A", "B_relacionado"):
        r[f"dif_base_{t}"] = ic(r[f"iny_{t}_v"], B[f"iny_{t}_v"]); r[f"dif_Sens_{t}"] = ic(r[f"iny_{t}_v"], E[f"iny_{t}_v"])
T = pd.DataFrame([{k: v for k, v in r.items() if not k.endswith("_v")} for r in filas])
T.to_csv(OUT / "comparacion_detectores.csv", index=False, encoding="utf-8-sig")
json.dump(dict(matriz=list(Xi.shape), par_relacionado=[a, b, round(float(rel[2]), 3)], pares_no_rel=len(norel), r5_en_matriz=len(r5), m5=m5,
               azar=round(m5 / len(Xi), 3), tabla=T.to_dict("records")), open(OUT / "comparacion_detectores.json", "w"), ensure_ascii=False, indent=1, default=float)
print("listo")
