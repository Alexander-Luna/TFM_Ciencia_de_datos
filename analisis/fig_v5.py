import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
INK, INK2, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
COMA = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
iny = json.load(open("salidas_v5/resultados_v5.json"))["S2"]["inyeccion"]
T = ["A", "B_relacionado", "B_no_relacionado"]; L = ["A · valor extremo\nen un indicador", "B · contradicción en un par\nrelacionado (STECSDI)", "B · contradicción en un par\nno relacionado (|ρ| < 0,10)"]
fig, ax = plt.subplots(figsize=(6.6, 2.9)); x = np.arange(3); w = 0.34
for k, (nm, col, lab) in enumerate((("S_ens", BLUE, "Ensamble S_ens"), ("Baseline", ORANGE, "Baseline máx|z|"))):
    v = [iny[t][nm]["recall5"] for t in T]; s = [iny[t][nm]["sd"] for t in T]
    b = ax.bar(x + (k - 0.5) * w, v, w * 0.92, color=col, label=lab, yerr=s, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    for bb, vv, ss in zip(b, v, s): ax.text(bb.get_x() + bb.get_width() / 2, vv + ss + 0.02, f"{vv:.2f}".replace(".", ","), ha="center", fontsize=8, color=INK)
ax.set_xticks(x, L, fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("Recuperación en el 5 % marcado")
ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.yaxis.set_major_formatter(COMA)
fig.tight_layout(); fig.savefig("salidas_v5/fig4_4_inyeccion_v5.png", dpi=200)
