import sys, json, numpy as np, pandas as pd
import os; AQUI = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(AQUI, "analisis_v6.py")).read().split("# S5: estabilidad por caso")[0].replace("CAP4, MATRIZ2 = sys.argv[1], sys.argv[2]", "CAP4, MATRIZ2 = os.path.join(AQUI, 'analisis_cap4.py'), 'matriz_canton_anio_32ind.csv'"))
Z = pd.DataFrame(RobustScaler().fit_transform(Xi), index=Xi.index, columns=Xi.columns); E = {}
for c in Z:
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Z.drop(columns=c), Z[c], cv=KFold(5, shuffle=True, random_state=SEED))
    r = Z[c] - pred; E[c] = (r - r.mean()) / r.std()
E = pd.DataFrame(E); Sr = E.abs().max(axis=1); col = E.abs().idxmax(axis=1)
el = elegibles(X, Xi); obs = pd.Series([X.at[i, c] == X.at[i, c] for i, c in col.items()], index=X.index)
t = Sr[obs].nlargest(30)
out = pd.DataFrame({"canton": [ns1["NOMBRE"][c] for c, _ in t.index], "anio": [a for _, a in t.index], "S_res": t.round(2).values,
                    "indicador": [lab[col[i]] for i in t.index], "residuo_z": [round(E.at[i, col[i]], 2) for i in t.index],
                    "en_lista_S_ens": [i in set(ref) for i in t.index]})
print(out.head(12).to_string()); print("por indicador:", out.indicador.value_counts().to_dict()); print("en lista S_ens:", out.en_lista_S_ens.sum())
out.to_csv("salidas_v6/lista_top30_S_res.csv", index=False, encoding="utf-8-sig")
