"""Charts shared by the notebook and the report."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_curve

from .paths import INTERIM, PROCESSED

INK, SOFT, GRID, REST = "#191919", "#666666", "#e4e4e4", "#b9b9b9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YEARS = {2000: "#0e3d7e", 2010: "#2370cd", 2020: "#84b9f3"}  # one hue, oldest darkest
LAND, OUTSIDE = "#f3f3f3", "#ffffff"

plt.rcParams.update(
    {
        "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "axes.spines.right": False, "axes.spines.top": False,
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlesize": 11, "font.size": 9,
        "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "legend.frameon": False, "figure.dpi": 110,
    }
)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def _map(ax, classes, colors, title):
    ax.imshow(classes, cmap=ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5, interpolation="nearest")
    ax.set(xticks=[], yticks=[], title=title)
    for side in ax.spines.values():
        side.set_visible(False)


def _legend(ax, entries):
    handles = [Patch(facecolor=c, edgecolor=SOFT if c == LAND else c, linewidth=0.4, label=t) for t, c in entries]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncols=len(entries), fontsize=8)


def built_by_year(area, ax=None):
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    inside = read(INTERIM / area / "mascara.tif") == 1
    classes = np.where(inside, 1, 0)
    for code, year in zip((4, 3, 2), (2020, 2010, 2000)):
        classes[read(PROCESSED / area / f"construido_{year}.tif") == 1] = code
    _map(ax, classes, [OUTSIDE, LAND, YEARS[2000], YEARS[2010], YEARS[2020]], area)
    _legend(ax, [("Construido en 2000", YEARS[2000]), ("Nuevo en 2010", YEARS[2010]), ("Nuevo en 2020", YEARS[2020])])
    return ax


def scores_of(name, run):
    return pd.read_parquet(PROCESSED / name / f"puntaje_validacion_{run}.parquet")


def hits_map(area, name, run, threshold, ax=None):
    """Where the 2010-2020 growth was predicted, missed or invented."""
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    inside = read(INTERIM / area / "mascara.tif") == 1
    before, after = (read(PROCESSED / area / f"construido_{y}.tif") == 1 for y in (2010, 2020))
    table = scores_of(name, run)
    table = table[table["area"].astype(str).eq(area)]
    called = np.zeros(inside.shape, bool)
    called[table["fila"], table["columna"]] = table["puntaje"] >= threshold
    grown = after & ~before
    classes = np.where(inside, 1, 0)
    for code, where in ((2, before), (3, grown & called), (4, called & ~grown), (5, grown & ~called)):
        classes[where & inside] = code
    _map(ax, classes, [OUTSIDE, LAND, REST, BLUE, ORANGE, AQUA], f"{area}: {run}")
    _legend(ax, [("Construido en 2010", REST), ("Acierto", BLUE), ("Falsa alarma", ORANGE), ("Omitido", AQUA)])
    return ax


def precision_recall(y, scores, highlight, ax=None):
    """One curve per model; only the highlighted ones get a color."""
    ax = ax or plt.subplots(figsize=(6.5, 4.5))[1]
    colors = dict(zip(highlight, (BLUE, ORANGE, AQUA)))
    for run, s in sorted(scores.items(), key=lambda t: t[0] in colors):
        # The last point (recall 0, precision 1) is a convention, not data; with many ties it draws a false line
        precision, recall = (v[:-1] for v in precision_recall_curve(y, s)[:2])
        step = max(len(recall) // 2000, 1)
        style = {"color": colors[run], "lw": 2, "label": run} if run in colors else {"color": REST, "lw": 1}
        ax.plot(recall[::step], precision[::step], drawstyle="steps-post", **style)
    ax.axhline(np.mean(y), color=SOFT, lw=1, ls=":")
    ax.annotate("azar", (0.01, np.mean(y)), ha="left", va="bottom", color=SOFT, fontsize=8)
    ax.set(xlabel="Recall", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1), title="Curva Precision-Recall, 2010-2020")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(loc="upper right")
    return ax


def against_distance(table, ax=None):
    """Gain in PR-AUC over ranking by distance alone, with its 95% interval."""
    table = table.dropna(subset=["vs_distancia_inf"]).sort_values("pr_auc")
    ax = ax or plt.subplots(figsize=(6.5, 0.45 * len(table) + 1))[1]
    middle = table["pr_auc"] - table["pr_auc_distancia"]
    for i, (low, high, m) in enumerate(zip(table["vs_distancia_inf"], table["vs_distancia_sup"], middle)):
        color = BLUE if low > 0 else REST
        ax.plot([low, high], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", color=color, ms=8, mec="white", mew=1.5)
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(range(len(table)), table.index)
    ax.set(xlabel="Diferencia en PR-AUC", title="Mejora frente a usar solo la distancia (azul = mejora clara)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    return ax


def importance(values, ax=None, top=15, xlabel="Importancia SHAP promedio"):
    values = values.sort_values().tail(top)
    ax = ax or plt.subplots(figsize=(6.5, 0.28 * len(values) + 1))[1]
    ax.barh(values.index, values, color=BLUE, height=0.7)
    ax.set(xlabel=xlabel, title="Variables con mayor influencia")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    return ax


def search_history(searches, ax=None):
    """Best cross-validated PR-AUC so far, in the order combinations were tried."""
    ax = ax or plt.subplots(figsize=(6.5, 4))[1]
    ends = []
    for run, table in searches.items():
        best = table.sort_values("intento")["pr_auc"].cummax()
        ax.plot(range(1, len(best) + 1), best, color=REST, lw=1.5)
        ends.append((best.iloc[-1], len(best), run))
    last = -np.inf
    for value, x, run in sorted(ends):
        last = max(value, last + 0.018)
        ax.annotate(run, (x, value), (x + 0.4, last), color=SOFT, fontsize=8, va="center")
    ax.set(xlabel="Combinaciones probadas", ylabel="PR-AUC en 2000-2010", title="Avance de la búsqueda")
    ax.margins(x=0.25)
    ax.grid(axis="y", color=GRID, lw=0.6)
    return ax


def correlation(table, ax=None, font=7):
    """Correlation between variables. Blue = opposite, red = together, grey = unrelated. Columns go by number."""
    from matplotlib.colors import LinearSegmentedColormap

    corr = table.corr()
    ax = ax or plt.subplots(figsize=(8, 7))[1]
    ramp = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f2a3a3", "#c02f30"])
    image = ax.imshow(corr, cmap=ramp, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), range(1, len(corr) + 1), fontsize=font - 1)
    ax.set_yticks(range(len(corr)), [f"{name}  {i}" for i, name in enumerate(corr.columns, 1)], fontsize=font)
    ax.tick_params(length=2)
    bar = ax.figure.colorbar(image, ax=ax, shrink=0.7)
    bar.ax.tick_params(labelsize=font + 0.5)
    bar.outline.set_visible(False)
    return ax


def growth_map(area, year, ax=None):
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    start = {2030: 2020, 2035: 2025}[year]
    inside = read(INTERIM / area / "mascara.tif") == 1
    classes = np.where(inside, 1, 0)
    classes[(read(PROCESSED / area / f"construido_{start}.tif") == 1) & inside] = 2
    classes[read(PROCESSED / area / f"crecimiento_{year}.tif") == 1] = 3
    _map(ax, classes, [OUTSIDE, LAND, REST, BLUE], f"{area}, {year}")
    _legend(ax, [(f"Construido en {start}", REST), (f"Crecimiento a {year}", BLUE)])
    return ax
