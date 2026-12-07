"""Recuperación de las violaciones de R5 (criterio (a) original) por S_ens y el baseline en la matriz efectiva."""
import sys, json, pandas as pd
src = open(sys.argv[1]).read(); ns = {}
exec(compile(src[:src.index("modelos = {}")], "cap4", "exec"), ns)
an = ns["ventanas"][ns["elegida"]["ventana"]]
cols = [c for c in ns["CONTENIDO"] if ns["P"].loc[ns["P"].index.get_level_values(1).isin(an), c].mean() >= ns["elegida"]["umbral_ind"]]
X, Xi = ns["construir"](an, cols, ns["elegida"]["umbral_fila"], "historia")
S, votos, _ = ns["scores"](Xi); B = ns["baseline"](Xi); m5 = int(round(ns["CONT"] * len(Xi)))
V = pd.read_csv(sys.argv[2], dtype={"id_canton": str})
cp = sorted({(c.zfill(4), 2024) for c in V.id_canton})
print("ejemplo indice:", list(Xi.index[:3]))
idx = set(Xi.index); en = [k for k in cp if k in idx]
tS, tB, cons = set(ns["top"](S, m5)), set(ns["top"](B, m5)), set(votos[votos >= 2].index)
r = dict(canton_periodo=len(cp), en_matriz=len(en), m5=m5, filas=len(Xi),
         recall_S=round(sum(k in tS for k in en) / len(en), 3) if en else None,
         recall_base=round(sum(k in tB for k in en) / len(en), 3) if en else None,
         recall_consenso=round(sum(k in cons for k in en) / len(en), 3) if en else None,
         esperado_al_azar=round(m5 / len(Xi), 3), fuera=[k for k in cp if k not in idx])
print(json.dumps(r, ensure_ascii=False)); json.dump(r, open("recuperacion_r5.json", "w"), ensure_ascii=False, indent=1)
