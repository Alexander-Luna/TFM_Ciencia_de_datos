"""
TFM Tema 50 - Capitulo 4. Analisis de resultados (v1)
Corre sobre matriz_canton_anio_28ind.csv (salida del notebook del Cap. 3 v2),
dpa_cantones.csv y poblacion_cantonal_censo2022.csv. Escribe resultados_cap4.json,
tablas CSV y figuras PNG en ./salidas/.
"""
import json, unicodedata, itertools, pathlib, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler
warnings.filterwarnings("ignore")

OUT = pathlib.Path("salidas"); OUT.mkdir(exist_ok=True)
SEED, K, CONT = 42, 30, 0.05
INK, INK2, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#1baf7a"
from matplotlib.ticker import FuncFormatter
COMA = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------- nombres cortos de los 28 indicadores ----------------
CORTO = {
 "permisos-de-funcionamiento": ("ACESS", "Permisos de funcionamiento", "personas_no"),
 "registro-nacional-de-discapacidades": ("CONADIS", "Registro nacional de discapacidades", "personas"),
 "encuesta-familiar-del-seguro-social-campesino": ("IESS", "Encuesta Seguro Social Campesino", "control"),
 "anuario-estadisticas-transporte-siniestros-2019": ("INEC", "Siniestros de tránsito 2019", "personas_no"),
 "patrimonio-cultural-inmaterial": ("INPC", "Patrimonio cultural inmaterial", "personas_no"),
 "registro-unico-de-artistas-y-gestores-culturales-ruac": ("MCYP", "RUAC artistas y gestores", "personas"),
 "detalle-de-personas-que-se-encuentran-en-el-servicio-civico-militar-en-el-period": ("MIDENA", "Servicio cívico militar", "personas"),
 "registro-tecnico-de-inspeccion-de-control-posterior": ("MPCEIP", "Inspección de control posterior", "personas_no"),
 "registro-movilidad-humana-vulnerabilidades": ("MREMH", "Movilidad humana: vulnerabilidades", "personas"),
 "focos-de-calor": ("MAATE", "Focos de calor", "personas_no"),
 "superficie-de-territorio-nacional-bajo-conservacion-o-manejo-ambiental": ("MAATE", "Superficie bajo conservación", "personas_no"),
 "volumen-revisado-retenido-destino-final": ("MAATE", "Volumen forestal destino final", "personas_no"),
 "volumen-revisado-y-retenido-de-producto-forestal-del-componente-unidades-moviles": ("MAATE", "Volumen forestal unidades móviles", "personas_no"),
 "reporte-atencion-ciudadana-julio-agosto-2021": ("PRESIDENCIA", "Atención ciudadana", "personas"),
 "base_transaccional_sir": ("RC", "Base transaccional SIR", "personas_no"),
 "certificado-digital-de-firma-electronica-direccion-general-de-registro-civil": ("RC", "Firma electrónica", "personas"),
 "certificados-en-agencias-de-la-direccion-general-de-registro-civil": ("RC", "Certificados en agencias", "personas_no"),
 "mujeres-gestantes-pobres-reciben-programas-del-mies-datos-prueba-piloto-infancia": ("STECSDI", "Gestantes en programas MIES", "personas"),
 "ninas-ninos-menores-24-meses-que-tuvieron-alguna-alerta-ministerios-msp-mies-niv": ("STECSDI", "Menores de 24 meses con alerta", "personas"),
 "matriz-integral-de-registros-de-atencion": ("SDH", "Registros de atención", "personas"),
 "base-de-emergencias": ("ECU911", "Emergencias", "personas_no"),
}
def corto(col):
    slug = col.split("|")[1].strip()
    if slug.startswith("precios"):
        nombres = {"2022may": "mercados mayoristas", "acei": "extractoras de aceite", "granos": "acopio de granos",
                   "cacao": "acopio de cacao", "empresariales": "molinos empresariales", "piladoras": "piladoras", "cafe": "acopio de café"}
        return ("MAG", "Precios, " + nombres[slug.split("-")[-1]], "precio")
    return CORTO[slug]

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.upper().replace("-", " ").split())

# ---------------- 1. Poblacion ----------------
dpa = pd.read_csv("dpa_cantones.csv", dtype=str)
pob = pd.read_csv("poblacion_cantonal_censo2022.csv", sep=";")
alias = {("ESMERALDAS", "RIO VERDE"): "RIOVERDE", ("LOS RIOS", "PUEBLO VIEJO"): "PUEBLOVIEJO",
         ("MORONA SANTIAGO", "SANTIAGO DE MENDEZ"): "SANTIAGO", ("PICHINCHA", "QUITO"): "DISTRITO METROPOLITANO DE QUITO"}
pob["kp"], pob["kc"] = pob.provincia.map(norm), pob.canton.map(norm)
pob["kc"] = [alias.get((p, c), c) for p, c in zip(pob.kp, pob.kc)]
pob.loc[(pob.kc == "LA CONCORDIA"), "kp"] = "SANTO DOMINGO DE LOS TSACHILAS"   # DPA vigente
pob.loc[(pob.kc == "SANTO DOMINGO"), "kp"] = "SANTO DOMINGO DE LOS TSACHILAS"
dpa["kp"], dpa["kc"] = dpa.provincia_norm.map(norm), dpa.canton_norm.map(norm)
dpa = dpa.merge(pob[["kp", "kc", "poblacion_2022"]], on=["kp", "kc"], how="left")
assert dpa.poblacion_2022.notna().all(), dpa[dpa.poblacion_2022.isna()]
assert int(dpa.poblacion_2022.sum()) == 16938986
POB = dpa.set_index("cod_canton").poblacion_2022
NOMBRE = (dpa.set_index("cod_canton").canton + " (" + dpa.set_index("cod_canton").provincia.str.title() + ")")

# ---------------- 2. Matriz y formato largo ----------------
M = pd.read_csv("matriz_canton_anio_28ind.csv", dtype={"cod_canton": str})
M = M.set_index(["cod_canton", "anio"])
info = pd.DataFrame([dict(col=c, inst=corto(c)[0], nombre=corto(c)[1], tipo=corto(c)[2]) for c in M.columns])
info["id"] = [f"i{n:02d}" for n in range(1, len(info) + 1)]
ID = dict(zip(info.col, info.id)); M.columns = [ID[c] for c in M.columns]
info = info.set_index("id")
pobv = M.index.get_level_values(0).map(POB).values.astype(float)

L = M.stack().rename("conteo").reset_index().rename(columns={"level_2": "ind"})
L = L[L.conteo > 0].copy()
L["pob"] = L.cod_canton.map(POB).astype(float)
L["tasa_mil"] = L.conteo / L.pob * 1000
nac = L.groupby(["ind", "anio"]).apply(lambda g: g.conteo.sum() / POB.loc[g.cod_canton.unique()].sum() * 1000)
L["tasa_nac"] = [nac.loc[(i, a)] for i, a in zip(L.ind, L.anio)]
L["cl"] = L.tasa_mil / L.tasa_nac          # cociente de localizacion = tasa cantonal / tasa nacional del anio
L.to_csv(OUT / "conteos_tasas_largo.csv", index=False)

# ---------------- 3. Diagnostico por indicador ----------------
diag = []
for i, g in L.groupby("ind"):
    modal = g.groupby("anio").conteo.apply(lambda s: s.value_counts(normalize=True).iloc[0])
    diag.append(dict(id=i, inst=info.loc[i, "inst"], nombre=info.loc[i, "nombre"], tipo=info.loc[i, "tipo"],
                     anios=int(g.anio.nunique()), filas=len(g),
                     rho_conteo_pob=g.conteo.corr(g.pob, method="spearman"),
                     rho_tasa_pob=g.tasa_mil.corr(g.pob, method="spearman"),
                     pct_valor_modal=float(modal.median()) * 100))
diag = pd.DataFrame(diag).set_index("id")
diag["control_publicacion"] = diag.pct_valor_modal >= 80
diag.round(3).to_csv(OUT / "diagnostico_indicadores.csv")
CONTENIDO = [i for i in diag.index if not diag.loc[i, "control_publicacion"] and info.loc[i, "tipo"] != "precio"]

# ---------------- 4. Reproduccion v2 / v3 y rejilla con ventana temporal ----------------
P = (M > 0)
def efectiva(anios, u_ind, u_fila, cols=None, fila_abs=None):
    sub = P.loc[P.index.get_level_values(1).isin(anios)]
    cols = cols if cols is not None else list(sub.columns)
    keep = [c for c in cols if sub[c].mean() >= u_ind]
    s = sub[keep]
    s = s[s.sum(axis=1) >= fila_abs] if fila_abs else s[s.mean(axis=1) >= u_fila]
    return s
v2 = efectiva(range(2019, 2027), 0.25, None, fila_abs=5)
v3 = efectiva(range(2019, 2027), 0.40, 0.30)
rep = dict(v2=[len(v2), v2.shape[1], round(float(v2.values.mean()) * 100, 1)],
           v3=[len(v3), v3.shape[1], round(float(v3.values.mean()) * 100, 1)])
print("reproduccion v2, v3 (filas, ind, densidad %):", rep)

ventanas = {"2019-2026": range(2019, 2027), "2021-2025": range(2021, 2026), "2022-2025": range(2022, 2026),
            "2023-2025": range(2023, 2026), "2024-2025": range(2024, 2026)}
grid = []
for (vn, an), ui, uf in itertools.product(ventanas.items(), (0.25, 0.30, 0.40, 0.50), (0.20, 0.30, 0.40, 0.50)):
    s = efectiva(an, ui, uf, cols=CONTENIDO)
    inst = info.loc[list(s.columns), "inst"].nunique() if s.shape[1] else 0
    dens = float(s.values.mean()) if s.size else 0.0
    grid.append(dict(ventana=vn, umbral_ind=ui, umbral_fila=uf, filas=len(s), indicadores=s.shape[1],
                     instituciones=int(inst), densidad=round(dens * 100, 1), celdas_obs=int(s.values.sum()),
                     cumple=(s.shape[1] >= 5 and inst >= 4 and len(s) >= 600 and dens >= 0.60)))
grid = pd.DataFrame(grid); grid.to_csv(OUT / "sensibilidad_umbrales.csv", index=False)
ok = grid[grid.cumple].sort_values(["celdas_obs", "indicadores"], ascending=False)
elegida = ok.iloc[0].to_dict() if len(ok) else None
print("configuracion elegida:", elegida)

# ---------------- 5. Modelo sobre una matriz ----------------
IMPUTACION = "historia"
def construir(anios, cols, u_fila, imput=None):
    imput = imput or IMPUTACION
    Lw = L[L.anio.isin(anios) & L.ind.isin(cols)]
    V = Lw.pivot_table(index=["cod_canton", "anio"], columns="ind", values="cl")
    idx = P.loc[P.index.get_level_values(1).isin(anios), cols]
    idx = idx[idx.mean(axis=1) >= u_fila].index
    V = V.reindex(idx)[cols]
    X = np.log(V)                                           # log del cociente de localizacion
    if imput == "neutra":
        Xi = X.fillna(0.0)                                   # log(CL) = 0: nivel nacional
    else:
        hist = X.groupby(level="cod_canton").transform("median")
        Xi = X.fillna(hist).fillna(X.mean())
    return X, Xi

def scores(Xi, seed=SEED):
    Z = RobustScaler().fit_transform(Xi)
    s_if = -IsolationForest(n_estimators=300, contamination=CONT, random_state=seed).fit(Z).score_samples(Z)
    s_lof = -LocalOutlierFactor(n_neighbors=20, contamination=CONT).fit(Z).negative_outlier_factor_
    s_svm = -OneClassSVM(kernel="rbf", nu=CONT, gamma="scale").fit(Z).score_samples(Z)
    R = pd.DataFrame({"IF": s_if, "LOF": s_lof, "OCSVM": s_svm}, index=Xi.index).rank(pct=True)
    return R.mean(axis=1).rename("S_ens"), (R >= 1 - CONT).sum(axis=1).rename("votos"), R

def baseline(Xi):
    return Xi.sub(Xi.mean()).div(Xi.std()).abs().max(axis=1).rename("S_base")

jac = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))
top = lambda s, k=K: list(s.nlargest(k).index)

def elegibles(X, Xi):
    """filas cuya mayor desviacion (|z|) esta en una celda observada, no imputada"""
    Zs = Xi.sub(Xi.mean()).div(Xi.std()).abs()
    j = Zs.idxmax(axis=1)
    return pd.Series([bool(X.at[i, c] == X.at[i, c]) for i, c in j.items()], index=Xi.index)

def evaluar(nombre, anios, cols, u_fila, imput=None, filtro=False):
    X, Xi = construir(anios, cols, u_fila, imput)
    S, votos, R = scores(Xi); B = baseline(Xi)
    cob = X.notna().sum(axis=1)
    el = elegibles(X, Xi) if filtro else pd.Series(True, index=Xi.index)
    tf = lambda s, e: top(s[e.reindex(s.index).fillna(False).astype(bool)])
    ref = tf(S, el)
    js = [jac(ref, tf(scores(Xi, seed=s)[0], el)) for s in range(30)]
    rng = np.random.default_rng(SEED); jsub = []
    for _ in range(30):
        ii = rng.choice(len(Xi), int(0.8 * len(Xi)), replace=False)
        Xs = Xi.iloc[ii]; Ss = scores(Xs)[0]
        els = elegibles(X.loc[Xs.index], Xs) if filtro else pd.Series(True, index=Xs.index)
        jsub.append(jac(tf(S.loc[Xs.index], el), tf(Ss, els)))
    grandes = {"0901", "1701", "0101"}
    t30 = pd.DataFrame({"S_ens": S, "votos": votos, "S_base": B}).loc[ref]
    res = dict(matriz=[int(Xi.shape[0]), int(Xi.shape[1])], cantones=int(Xi.index.get_level_values(0).nunique()),
               densidad=round(float(X.notna().values.mean()) * 100, 1),
               consenso_2de3=int((votos >= 2).sum()),
               corr_S_cobertura=round(float(S.corr(cob)), 3),
               corr_S_poblacion=round(float(pd.Series(S.index.get_level_values(0).map(POB).astype(float), index=S.index).corr(S, method="spearman")), 3),
               jaccard_semillas=[round(float(np.mean(js)), 3), round(float(np.min(js)), 3)],
               jaccard_submuestras=[round(float(np.mean(jsub)), 3), round(float(np.min(jsub)), 3)],
               jaccard_top30_vs_baseline=round(jac(ref, top(B)), 3), filas_elegibles=int(el.sum()),
               top30_quito_gye_cuenca=int(sum(c in grandes for c, _ in ref)),
               top30_cantones_distintos=int(len({c for c, _ in ref})))
    return res, X, Xi, S, votos, B, R, jsub, ref

modelos = {}
# (a) v3 con tasas: los 4 indicadores de 2019-2026 con el nuevo valor (log CL), sin IESS
cols_v3 = [c for c in v3.columns if c in CONTENIDO]
modelos["v3_tasas"] = evaluar("v3_tasas", range(2019, 2027), cols_v3, 0.30)
# (b) configuracion elegida
an_e = ventanas[elegida["ventana"]]
cols_e = [c for c in CONTENIDO if P.loc[P.index.get_level_values(1).isin(an_e), c].mean() >= elegida["umbral_ind"]]
modelos["elegida_historia"] = evaluar("elegida_historia", an_e, cols_e, elegida["umbral_fila"], "historia")
modelos["elegida_neutra"] = evaluar("elegida_neutra", an_e, cols_e, elegida["umbral_fila"], "neutra")
modelos["elegida"] = evaluar("elegida", an_e, cols_e, elegida["umbral_fila"], "historia", filtro=True)
def dom_imputado(mod):
    _, X, Xi, S, *_, ref = mod; Zs = Xi.sub(Xi.mean()).div(Xi.std())
    return int(sum(not X.loc[i].notna()[Zs.loc[i].abs().idxmax()] for i in ref))
for k in ("elegida_historia", "elegida_neutra", "elegida"): modelos[k][0]["top30_dominante_imputado"] = dom_imputado(modelos[k])
for k in ("elegida_neutra", "elegida"): modelos[k][0]["jaccard_top30_vs_historia"] = round(jac(modelos[k][8], modelos["elegida_historia"][8]), 3)
for k, v in modelos.items(): print(k, json.dumps(v[0], ensure_ascii=False))

# ---------------- 6. Inyeccion de anomalias (matriz elegida) ----------------
res_e, X_e, Xi_e, S_e, vot_e, B_e, R_e, jsub_e, ref_e = modelos["elegida"]
def inyectar(Xi, tipo, n=30, reps=20):
    out = {"S_ens": [], "Baseline": []}; outp = {"S_ens": [], "Baseline": []}
    rng = np.random.default_rng(SEED); sd = Xi.std()
    for _ in range(reps):
        Xj = Xi.copy(); ii = rng.choice(len(Xj), n, replace=False)
        for r in ii:
            if tipo == "A":
                c = rng.choice(Xj.columns); Xj.iloc[r, Xj.columns.get_loc(c)] += 4 * sd[c]
            else:
                c1, c2 = rng.choice(Xj.columns, 2, replace=False)
                Xj.iloc[r, Xj.columns.get_loc(c1)] += 2 * sd[c1]; Xj.iloc[r, Xj.columns.get_loc(c2)] -= 2 * sd[c2]
        pos = set(Xj.index[ii]); m5 = int(round(CONT * len(Xj)))
        for nm, s in (("S_ens", scores(Xj)[0]), ("Baseline", baseline(Xj))):
            out[nm].append(len(pos & set(top(s, m5))) / n); outp[nm].append(len(pos & set(top(s))) / K)
    return {nm: dict(recall5=round(float(np.mean(out[nm])), 3), sd=round(float(np.std(out[nm])), 3),
                     p30=round(float(np.mean(outp[nm])), 3)) for nm in out}
iny = {"A": inyectar(Xi_e, "A"), "B": inyectar(Xi_e, "B")}
print("inyeccion", iny)

# ---------------- 7. R5: personas registradas no pueden superar la poblacion ----------------
pers = [i for i in info.index if info.loc[i, "tipo"] == "personas"]
r5 = L[L.ind.isin(pers)].copy(); r5["viola"] = r5.conteo > r5.pob
r5_res = r5.groupby("ind").agg(filas=("viola", "size"), violaciones=("viola", "sum"),
                               max_razon=("tasa_mil", lambda s: round(float(s.max()) / 1000, 2)))
r5_res["indicador"] = [f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in r5_res.index]
r5_res.to_csv(OUT / "r5_personas_vs_poblacion.csv")
V = r5[r5.viola][["cod_canton", "anio", "ind", "conteo", "pob"]]
V["canton"] = V.cod_canton.map(NOMBRE); V.to_csv(OUT / "r5_violaciones.csv", index=False)
viol_idx = set(zip(V.cod_canton, V.anio))
en_matriz = viol_idx & set(Xi_e.index)
m5 = int(round(CONT * len(Xi_e)))
cons = set(vot_e[vot_e >= 2].index)
r5_eval = dict(violaciones_total=int(len(V)), filas_canton_anio=int(len(viol_idx)),
               en_matriz_elegida=int(len(en_matriz)), capacidad_umbral=int(m5 / 0.8),
               recall_consenso=round(len(en_matriz & cons) / len(en_matriz), 3) if en_matriz else None,
               recall_top5pct_S=round(len(en_matriz & set(top(S_e, m5))) / len(en_matriz), 3) if en_matriz else None,
               recall_top5pct_base=round(len(en_matriz & set(top(B_e, m5))) / len(en_matriz), 3) if en_matriz else None)
print("R5", r5_res.to_dict("records"), r5_eval)

# ---------------- 8. Consulta cruzada: correlacion entre instituciones (tasas, ventana elegida) ----------------
W = L[L.anio.isin(an_e) & L.ind.isin(cols_e)].pivot_table(index=["cod_canton", "anio"], columns="ind", values="tasa_mil")
cc = W.corr(method="spearman", min_periods=100).round(2)
cc.index = cc.columns = [f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in cc.columns]
cc.to_csv(OUT / "correlacion_entre_instituciones.csv")

# ---------------- 9. Lista top-30 (matriz elegida) ----------------
t = pd.DataFrame({"S_ens": S_e, "votos": vot_e, "S_base": B_e}).loc[ref_e].sort_values("S_ens", ascending=False).reset_index()
t["canton"] = t.cod_canton.map(NOMBRE)
Z = Xi_e.sub(Xi_e.mean()).div(Xi_e.std())
def motivo(r):
    z = Z.loc[(r.cod_canton, r.anio)]; o = X_e.loc[(r.cod_canton, r.anio)].notna()
    j_all = z.abs().idxmax(); zo = z[o]; j = zo.abs().idxmax()
    txt = f"{info.loc[j,'inst']} {info.loc[j,'nombre'].lower()} ({'alto' if z[j] > 0 else 'bajo'}, z = {z[j]:.1f}); {int(o.sum())} de {X_e.shape[1]} con dato"
    return pd.Series({"motivo": txt.replace('.', ','), "inst_obs": info.loc[j, 'inst'], "max_imputado": not o[j_all],
                      "inst_imp": info.loc[j_all, 'inst'] if not o[j_all] else ""})
t = pd.concat([t, t.apply(motivo, axis=1)], axis=1)
t.to_csv(OUT / "lista_top30_cap4.csv", index=False)

# ---------------- 10. Figuras ----------------
# Fig A: cobertura por indicador y anio (por que el umbral sobre 8 anios deja 4 indicadores)
cov = (M > 0).groupby(level=1).mean().T
cov.index = [f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in cov.index]
cov = cov.loc[cov.sum(axis=1).sort_values(ascending=True).index]
fig, ax = plt.subplots(figsize=(6.4, 7.8))
im = ax.imshow(cov.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(cov.shape[1]), cov.columns); ax.set_yticks(range(len(cov)), cov.index, fontsize=9)
for (r, c), v in np.ndenumerate(cov.values):
    if v > 0: ax.text(c, r, f"{v*100:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
ax.set_xlabel("Año"); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, format=FuncFormatter(lambda v, p: f"{v*100:.0f} %")); cb.set_label("Cantones con dato", color=INK2); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig4_1_cobertura.png", dpi=200); plt.close(fig)

# Fig B: efecto de tamano antes y despues de normalizar (rho con la poblacion)
dd = diag.loc[[c for c in cols_e]].copy(); dd["lab"] = [f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in dd.index]
dd = dd.sort_values("rho_conteo_pob")
fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(dd) + 1.2)); y = np.arange(len(dd))
ax.hlines(y, dd.rho_tasa_pob, dd.rho_conteo_pob, color=GRID, lw=2)
ax.scatter(dd.rho_conteo_pob, y, s=46, color=ORANGE, zorder=3, label="Conteo publicado", edgecolor="white", lw=1.5)
ax.scatter(dd.rho_tasa_pob, y, s=46, color=BLUE, zorder=3, label="Tasa por mil habitantes", edgecolor="white", lw=1.5)
ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, dd.lab); ax.set_xlim(-1, 1)
ax.set_xlabel("Correlación de Spearman con la población del cantón"); ax.grid(axis="x", color=GRID, lw=0.6)
ax.legend(frameon=False, loc="lower right", fontsize=8); ax.tick_params(length=0); ax.xaxis.set_major_formatter(COMA)
fig.tight_layout(); fig.savefig(OUT / "fig4_2_tamano.png", dpi=200); plt.close(fig)

# Fig C: estabilidad (submuestras) en la matriz elegida
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.hist(jsub_e, bins=np.arange(0.3, 1.025, 0.025), color=BLUE, edgecolor="white", lw=1)
ax.axvline(0.70, color=INK, ls=(0, (4, 3)), lw=1); ax.text(0.705, ax.get_ylim()[1] * 0.92, "Umbral 0,70", fontsize=8, color=INK)
ax.set_xlabel("Índice de Jaccard del top-30 (30 submuestras del 80 %)"); ax.set_ylabel("Submuestras"); ax.grid(axis="y", color=GRID, lw=0.6); ax.xaxis.set_major_formatter(COMA)
fig.tight_layout(); fig.savefig(OUT / "fig4_3_estabilidad.png", dpi=200); plt.close(fig)

# Fig D: inyeccion
fig, ax = plt.subplots(figsize=(6.4, 2.8)); x = np.arange(2); w = 0.34
for k, (nm, col) in enumerate((("S_ens", BLUE), ("Baseline", ORANGE))):
    vals = [iny["A"][nm]["recall5"], iny["B"][nm]["recall5"]]
    bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=col, label="Ensamble S_ens" if nm == "S_ens" else "Baseline máx|z|")
    for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8, color=INK)
ax.set_xticks(x, ["A · valor extremo", "B · contradicción entre indicadores"]); ax.set_ylim(0, 1.05)
ax.set_ylabel("Recuperación en el 5 % marcado"); ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(axis="y", color=GRID, lw=0.6); ax.yaxis.set_major_formatter(COMA)
fig.tight_layout(); fig.savefig(OUT / "fig4_4_inyeccion.png", dpi=200); plt.close(fig)

# ---------------- 11. JSON ----------------
res = dict(top30_max_imputado=int(t.max_imputado.sum()), top30_inst_imputado=t[t.max_imputado].inst_imp.value_counts().to_dict(),
           top30_inst_obs=t.inst_obs.value_counts().to_dict(), reproduccion=rep, configuracion_elegida=elegida, n_configuraciones_que_cumplen=int(grid.cumple.sum()),
           indicadores_contenido=len(CONTENIDO), indicadores_control=[f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in diag.index if diag.loc[i, 'control_publicacion']],
           indicadores_elegida=[f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in cols_e],
           indicadores_v3_tasas=[f"{info.loc[i,'inst']} · {info.loc[i,'nombre']}" for i in cols_v3],
           modelos={k: v[0] for k, v in modelos.items()}, inyeccion=iny, r5=r5_eval,
           r5_por_indicador=r5_res.reset_index().to_dict("records"),
           diagnostico=diag.reset_index().round(3).to_dict("records"))
json.dump(res, open(OUT / "resultados_cap4.json", "w"), indent=2, ensure_ascii=False, default=str)
print("listo")
