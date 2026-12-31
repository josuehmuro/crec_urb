"""Write the LaTeX report from the results. Output: assets/reporte_<areas>/resultados.tex"""
import json
import subprocess
import sys
from datetime import date
from shutil import which

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb

from crec_urb.download import jobs_for
from crec_urb.features import SETS, VARIABLES
from crec_urb.models import data
from crec_urb.models.tasks import MAX_ROWS
from crec_urb.paths import CONFIG, MANIFEST, PROCESSED, ROOT, load_yaml, resolve_areas, run_name

matplotlib.use("Agg")
from crec_urb import plots  # noqa: E402

MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
MODELS = {"svm": "SVM", "xgboost": "XGBoost", "red": "MLP", "unet": "U-Net"}
CATEGORIES = {
    "Topografía": ["elevacion", "pendiente", "orientacion"],
    "Uso de suelo": ["uso_suelo", "dist_construido", "dist_vias", "dist_ferrocarril", "dist_centro"],
    "Ambientales": ["dist_area_verde"],
    "Socioeconómicas": ["dens_pob", "dens_ocupada", "dens_hog_jefa", "dens_hog_jefe", "dens_viviendas"],
    "Culturales": ["dist_templo", "dist_cementerio", "dist_escuela", "dens_relig"],
    "Vecindario": ["frac_vecinos"],
}

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[spanish,es-tabla,es-nodecimaldot]{babel}
\usepackage[letterpaper,margin=2.5cm]{geometry}
\usepackage{amsmath,array,booktabs,caption,float,graphicx}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\usepackage[hidelinks]{hyperref}
\captionsetup[table]{position=top,skip=6pt}
\raggedbottom
\emergencystretch=3em
\widowpenalty=10000
\clubpenalty=10000
\makeatletter
\@beginparpenalty=10000 %% a list never starts on a new page, away from its first line
\makeatother
\title{\textsc{Resumen de resultados\\ Predicción de crecimiento urbano}}
\author{Josue Hazael Muro Díaz}
\date{%s}
\begin{document}
\maketitle
"""


def tt(text):
    return r"\texttt{" + str(text).replace("_", r"\_") + "}"


def label(run):
    kind, variable_set = run.rsplit("_", 1)
    return f"{MODELS[kind]} ({tt(variable_set)})"


def plain(run):
    """The same name for the charts, without LaTeX."""
    kind, _, variable_set = run.rpartition("_")
    return f"{MODELS[kind]} ({variable_set})" if kind in MODELS else run.replace("_", " ").capitalize()


def number(x, digits=0):
    return "--" if pd.isna(x) else f"{x:,.{digits}f}".replace(",", r"\,")


def table(rows, header, caption, key, align=None):
    align = align or "l" + "c" * (len(header) - 1)
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    return "\n".join(
        [
            r"\begin{table}[H]\centering\small", rf"\caption{{{caption}}}\label{{tab:{key}}}",
            rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule",
            body, r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
        ]
    )


def side_by_side(tables):
    """Two narrow tables per row, each with its own caption."""
    start, end = r"\begin{table}[H]\centering\small" + "\n", r"\end{table}" + "\n"
    boxes = [r"\begin{minipage}[t]{0.49\textwidth}\centering" + "\n" + t.removeprefix(start).removesuffix(end)
             + r"\end{minipage}" for t in tables]
    return "\n".join(start + "\\hfill\n".join(boxes[i:i + 2]) + "\n" + end for i in range(0, len(boxes), 2))


def tight(kind, items, gap=2):
    return "\n".join([rf"\begin{{{kind}}}\setlength{{\itemsep}}{{{gap}pt}}\setlength{{\parskip}}{{0pt}}",
                      *(rf"\item {i}" for i in items), rf"\end{{{kind}}}"])


def figure(name, caption, width=0.8):
    return "\n".join(
        [
            r"\begin{figure}[H]\centering", rf"\includegraphics[width={width}\textwidth]{{{name}.png}}",
            rf"\caption{{{caption}}}\label{{fig:{name}}}", r"\end{figure}", "",
        ]
    )


def flat(params):
    """Settings that depend on another one (the kernel's) as rows of their own."""
    return {k: v for key, value in params.items() for k, v in (value if isinstance(value, dict) else {key: value}).items()}


def parameter(value):
    if isinstance(value, list):
        return "--".join(parameter(v) for v in value)
    return f"{value:.4g}" if isinstance(value, float) else tt(value) if isinstance(value, str) else str(value)


def main(names):
    areas = resolve_areas(names)
    name = run_name(areas)
    folder, out = ROOT / "models" / name, ROOT / "assets" / f"reporte_{name}"
    out.mkdir(parents=True, exist_ok=True)

    def save(ax, key):
        ax.figure.savefig(out / f"{key}.png", dpi=170, bbox_inches="tight")
        plots.plt.close(ax.figure)

    ranking = pd.read_csv(folder / "comparacion.csv", index_col="modelo")
    models = ranking.drop(index=["sin_cambio", "solo_distancia"])
    best, chance = models.index[0], ranking.loc["sin_cambio", "pr_auc"]
    summary = pd.concat([pd.read_csv(PROCESSED / a / "resumen.csv") for a in areas])
    totals = summary.groupby("periodo")[["candidatos", "crecen", "sin_fecha"]].sum(min_count=1)
    described = pd.read_csv(CONFIG / "training_variables.csv").set_index("variable")["descripcion"].str.replace("_", r"\_")
    raw = pd.read_csv(MANIFEST)
    known = load_yaml("areas.yaml")
    raw = raw[raw["path"].isin({j["path"] for a in areas for j in jobs_for(known[a])})]
    raw["title"] = raw["source"].map({k: v["title"] for k, v in load_yaml("sources.yaml")["sources"].items()})
    test = data.load_period(areas, data.TEST, limit=MAX_ROWS)
    y, grown = data.outcome(test), totals.loc[data.TEST, "crecen"]
    today = date.today()
    text = [PREAMBLE % f"{today.day} de {MONTHS[today.month - 1]} de {today.year}"]
    add = text.append

    add(r"\section{Introducción}")
    scope = "las 145 localidades del país con 100 mil habitantes o más" if name == "nacional" else (
        f"{len(areas)} de las áreas de estudio ({', '.join(tt(a) for a in areas)})" if len(areas) > 1 else tt(name))
    add(f"El presente proyecto estudia dónde crecerán las ciudades de México, a partir de {scope}. La idea del "
        "problema es la siguiente: dada la información de un año $t$, ¿un píxel de 30\\,m $\\times$ 30\\,m que no está "
        "construido lo estará en $t+10$? En caso afirmativo, la variable a predecir (\\texttt{crece}) es 1; en caso "
        "contrario, es 0. Este fue el conjunto de variables:\n")
    add(tight("itemize", (rf"\textbf{{{category}}}" + "\n" + tight("itemize", (f"{described[v]} ({tt(v)})" for v in items), 0)
                          for category, items in CATEGORIES.items()), 1) + "\n")
    add("Se usaron dos conjuntos de variables. La diferencia entre ellos es el tratamiento de las densidades:\n")
    add(tight("enumerate", (
        rf"\texttt{{articulo}}: las {len(SETS['articulo'])} variables de la lista anterior.",
        rf"\texttt{{ampliado}}: además, las densidades del AGEB habitado más cercano ({len(VARIABLES)} variables), "
        "pues casi todos los píxeles sin construir están fuera de los AGEB y su densidad es cero.")) + "\n")
    add("El ingreso no se incluyó: no existe una medida comparable entre 2000, 2010 y 2020.\n")

    add(r"\subsection{Base de datos}")
    add(f"La base tiene {number(totals['candidatos'].sum())} registros, uno por píxel sin construir y periodo "
        f"(tabla \\ref{{tab:periodos}}). Se construyó con {len(raw)} archivos originales "
        f"({number(raw['bytes'].sum() / 1e9, 1)}\\,GB, tabla \\ref{{tab:fuentes}}); la dirección, fecha y suma SHA-256 de cada uno "
        "están en \\texttt{config/raw\\_manifest.csv}. Un píxel se considera construido si lo indica el satélite "
        "(GLC\\_FCS30D) o si está dentro de una manzana del INEGI.\n")
    add(table(
        [[p.replace("-", "--"), number(r.candidatos), number(r.crecen), number(100 * r.crecen / r.candidatos, 2),
          number(r.sin_fecha)]
         for p, r in totals.iterrows()],
        ["Periodo", "Registros", "Crecen", r"\% que crece", "Sin fecha"],
        "Tamaño de la base por periodo. Sin fecha: píxeles excluidos por no saberse cuándo se construyeron.", "periodos"))
    sources = raw.groupby(["title", "publisher"]).agg(n=("path", "size"), mb=("bytes", "sum")).reset_index()
    add(table(
        [[r.title.replace("_", r"\_"), r.publisher.split(",")[0], r.n, number(r.mb / 1e6)] for r in sources.itertuples()],
        ["Fuente", "Origen", "Archivos", "MB"], "Fuentes de información.", "fuentes", "P{8.6cm}P{3.4cm}cc"))

    add(r"\section{Resultados}")
    add("Se compararon cuatro modelos: SVM (máquina de vectores de soporte), XGBoost (árboles de decisión), MLP (perceptrón "
        "multicapa, una red neuronal de dos o tres capas ocultas) y U-Net (red neuronal convolucional). Los tres primeros "
        "ven cada píxel por separado; la U-Net ve el mapa, de modo que también toma en cuenta lo que rodea a cada píxel.\n")
    held = "ciudades completas" if len(areas) >= data.MANY_AREAS else "bloques de 3\\,km"
    metrics = {m: json.loads((folder / m / "metricas.json").read_text(encoding="utf-8")) for m in models.index}
    repeated = [label(m) for m, r in metrics.items() if r.get("ajustes", 1) > 1]
    used = "se usó una sola vez, para las métricas finales." if not repeated else (
        "solo se usó para las métricas finales. Se ajustaron de nuevo, tras conocer sus primeras métricas: "
        f"{', '.join(repeated)}; se reporta el último ajuste.")
    add(f"El ajuste de hiperparámetros se llevó a cabo solo con el periodo 2000--2010, separando {held} para que "
        "píxeles vecinos no estuvieran a la vez en entrenamiento y evaluación. El periodo 2010--2020 "
        f"{used}\n")
    add(f"El conjunto de datos es altamente desbalanceado ({number(y.sum())} positivos contra {number((~y).sum())} "
        "negativos en 2010--2020), de ahí que la métrica de mayor relevancia sea PR-AUC. Una predicción aleatoria "
        f"tendría un valor de {chance:.3f}; el PR-AUC del mejor modelo, {label(best)}, fue "
        f"{models.loc[best, 'pr_auc'] / chance:.1f} veces mejor que aleatoria (tabla \\ref{{tab:modelos}}).\n")
    order = [*models.index, "solo_distancia", "sin_cambio"]
    titles = {"solo_distancia": "Solo distancia a lo construido", "sin_cambio": "Sin cambio"}
    add(table(
        [[titles.get(m) or label(m), f"{ranking.loc[m, 'pr_auc']:.4f}", number(ranking.loc[m, "acierto_k"], 4),
          f"{ranking.loc[m, 'f1']:.4f}", f"{ranking.loc[m, 'figura_merito']:.4f}", f"{ranking.loc[m, 'exactitud']:.4f}"]
         for m in sorted(order, key=lambda m: -ranking.loc[m, "pr_auc"])],
        ["Modelo", "PR-AUC", "Acierto@k", "F1", "Figura de mérito", "Exactitud"],
        "Resultados en 2010--2020. $k$ es el número de píxeles que crecieron.", "modelos"))
    winners = [label(m) for m in models.index if models.loc[m, "supera_distancia"]]
    verdict = "Todos los modelos la superan claramente." if len(winners) == len(models) else (
        f"Superan claramente a esa regla: {', '.join(winners)}." if winners else "Ningún modelo la supera claramente.")
    add("Se destaca la comparación con la regla más simple, que ordena los píxeles solo por su distancia a lo "
        f"construido (figura \\ref{{fig:mejora}}). {verdict}\n")
    size = (6.5, 0.32 * len(models) + 1)
    save(plots.against_distance(ranking.rename(index=plain), plots.plt.subplots(figsize=size)[1]), "mejora")
    add(figure("mejora", "Mejora en PR-AUC frente a usar solo la distancia, con intervalos del 95\\%."))
    effect = pd.read_csv(folder / "efecto_densidad_cercana.csv")
    helped = effect[effect["inf"].gt(0)]["modelo"].map(MODELS).tolist()
    hurt = effect[effect["sup"].lt(0)]["modelo"].map(MODELS).tolist()
    verdict = f"mejoró de forma medible a: {', '.join(helped)}" if helped else "no mejoró de forma medible a ningún modelo"
    verdict += f", y empeoró a: {', '.join(hurt)}" if hurt else ""
    add(f"Agregar las densidades del AGEB más cercano {verdict}.\n")
    tables, kinds = [], list(dict.fromkeys(m.rsplit("_", 1)[0] for m in models.index))
    for kind in kinds:
        found = {s: flat(json.loads((folder / f"{kind}_{s}" / "parametros.json").read_text(encoding="utf-8")))
                 for s in SETS if f"{kind}_{s}" in models.index}
        keys = list(dict.fromkeys(k for p in found.values() for k in p))
        tables.append(table([[tt(k), *(parameter(p[k]) if k in p else "--" for p in found.values())] for k in keys],
                            ["Hiperparámetro", *map(tt, found)], f"Hiperparámetros de {MODELS[kind]}.", kind))
    refs = [f"\\ref{{tab:{k}}}" for k in kinds]
    which_ones = f"Las tablas {refs[0]} a {refs[-1]} muestran" if len(refs) > 1 else f"La tabla {refs[0]} muestra"
    add(f"{which_ones} los hiperparámetros elegidos en la búsqueda.\n")
    add(side_by_side(tables))

    add(r"\section{Evaluando el mejor modelo}")
    scores = {best: plots.scores_of(name, best)["puntaje"].to_numpy(), "solo_distancia": -test["dist_construido"].to_numpy()}
    scores = {plain(run): s for run, s in scores.items()}
    save(plots.precision_recall(y, scores, list(scores)), "curva_pr")
    predicted, real = ranking.loc[best, "crecen_predichos"], ranking.loc[best, "crecen_reales"]
    add(f"Con el umbral elegido en 2000--2010, el modelo marca {number(predicted)} píxeles como crecimiento, "
        f"{predicted / real:.1f} veces los {number(real)} que crecieron en realidad "
        "(figura \\ref{fig:curva_pr})." + (" La tabla \\ref{tab:areas} separa los resultados por área.\n" if len(areas) > 1 else "\n"))
    add(figure("curva_pr", "Curva Precision-Recall del mejor modelo.", 0.7))
    per_area = pd.read_csv(folder / "por_area.csv").sort_values(best, ascending=False)
    shown = per_area if len(per_area) <= 20 else pd.concat([per_area.head(10), per_area.tail(10)])
    note = "" if len(per_area) <= 20 else " Se muestran las diez mejores y las diez peores."
    add(table([[tt(r["area"]), number(100 * r["tasa_crecimiento"], 1), f"{r[best]:.3f}", f"{r['solo_distancia']:.3f}"]
               for _, r in shown.iterrows()],
              ["Área", r"\% que creció", "PR-AUC del modelo", "PR-AUC de la distancia"],
              f"Resultados por área en 2010--2020.{note}", "areas"))
    boosted = next((m for m in models.index if m.startswith("xgboost")), None)
    if boosted:
        encoder = data.Encoder(boosted.rsplit("_", 1)[1]).fit(data.load_period(areas, data.TRAIN, limit=MAX_ROWS))
        booster = xgb.Booster(model_file=folder / boosted / "modelo.json")
        inputs = xgb.DMatrix(encoder.transform(test.sample(min(len(test), 50_000), random_state=0)))
        shap = np.abs(booster.predict(inputs, pred_contribs=True)[:, :-1]).mean(axis=0)
        values = pd.Series(shap, index=encoder.names)
        save(plots.importance(values), "shap")
        leaders = ", ".join(tt(v) for v in values.sort_values(ascending=False).index[:5])
        add("También se presentan los mayores valores absolutos de las SHapley Additive exPlanations (SHAP) de "
            f"{label(boosted)} (figura \\ref{{fig:shap}}). Las variables con mayor importancia fueron {leaders}.\n")
        add(figure("shap", "Top 15 de variables según su valor SHAP.", 0.75))
    add("Por último, la figura \\ref{fig:correlacion} es un mapa de calor de la correlación entre las variables.\n")
    sample = test[VARIABLES].drop(columns="uso_suelo").sample(min(len(test), 200_000), random_state=0)
    save(plots.correlation(sample, plots.plt.subplots(figsize=(5.2, 3.4))[1], font=5.5), "correlacion")
    add(figure("correlacion", "Mapa de calor por correlación entre variables, 2010.", 0.65))

    path = folder / "predicciones.csv"
    if path.exists():
        future = pd.read_csv(path)
        add(r"\section{Predicciones}")
        add("Se hicieron dos predicciones con el mejor modelo, entrenado de nuevo con ambos periodos: a 2030, con "
            "información de 2020 únicamente, y a 2035, con información de 2025 imputada. La imputación multiplica el "
            "valor de cada AGEB en 2020 por el cambio de su localidad entre el Censo 2020 y la Encuesta Intercensal "
            "2025. El modelo decide dónde se crece; cuánto se crece es un supuesto: cada área repite su crecimiento "
            "de 2010--2020. La figura \\ref{fig:mapa_2030} y la tabla \\ref{tab:futuro} muestran los resultados.\n")
        largest = future.groupby("area")["km2_nuevos"].sum().idxmax()
        save(plots.growth_map(largest, 2030), "mapa_2030")
        add(figure("mapa_2030", f"Crecimiento predicho a 2030 en {tt(largest)}.", 0.6))
        wide = future.pivot_table(index=["nom_loc", "nom_ent"], columns="hasta", values=["km2_inicio", "km2_nuevos"])
        wide = wide.sort_values(("km2_nuevos", 2030), ascending=False).head(20)
        columns = [(value, year) for year in (2030, 2035) for value in ("km2_inicio", "km2_nuevos")]
        add(table([[*city, *(number(r[c], 1) for c in columns)] for city, r in wide.iterrows()],
                  ["Localidad", "Entidad", "2020", "Nuevos a 2030", "2025", "Nuevos a 2035"],
                  f"Superficie construida y crecimiento predicho (km$^2$) en las {len(wide)} localidades que más crecen.",
                  "futuro", "llcccc"))

    add(r"\begin{samepage}")
    add(r"\section{Advertencias}")
    add(tight("itemize", (
        "Los mapas son un escenario, no un pronóstico de cuánto crecerá cada ciudad: la cantidad es un supuesto.",
        "La información de 2025 es una imputación. La Encuesta Intercensal tiene error de muestreo y no distingue "
        "AGEB, por lo que las diferencias dentro de cada ciudad provienen de 2020.",
        "En 2000, la población ocupada, la jefatura, las viviendas y la religión solo existen por localidad; se "
        "repartieron entre los AGEB según su población.",
        "Las carreteras y vías férreas de 2000 se conservan en los años posteriores, pues las ediciones recientes "
        "casi no las incluyen fuera de las ciudades. Las construidas después pueden faltar.",
        "Un píxel construido no vuelve a ser no construido; la pérdida de superficie urbana no se mide.",
        "La exactitud es engañosa en este problema: suponer que nada cambia ya obtiene "
        f"{100 * ranking.loc['sin_cambio', 'exactitud']:.1f}\\%.",
    )))
    add("\\end{samepage}\n\\end{document}")

    tex = out / "resultados.tex"
    tex.write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(f"written {tex.relative_to(ROOT)} ({number(grown)} growth pixels)".replace("\\,", ","))
    if which("latexmk"):
        done = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet", tex.name], cwd=out, capture_output=True)
        subprocess.run(["latexmk", "-c", "-quiet", tex.name], cwd=out, capture_output=True)
        print("PDF ready" if done.returncode == 0 else "LaTeX reported errors; the .tex is ready to review")


if __name__ == "__main__":
    main(sys.argv[1:])
