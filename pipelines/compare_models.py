"""Every trained model against two references, overall and per area."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from crec_urb.models import data, metrics
from crec_urb.models.tasks import MAX_ROWS
from crec_urb.paths import PROCESSED, ROOT, resolve_areas, run_name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--name", help="folder for the results; default: the area, or nacional")
    args = p.parse_args()
    areas = resolve_areas(args.areas)
    name = args.name or run_name(areas)
    folder = ROOT / "models" / name
    train, test = (data.load_period(areas, p, ["dist_construido"], MAX_ROWS) for p in (data.TRAIN, data.TEST))
    y, blocks = data.outcome(test), data.groups(test)

    # References: nothing changes, and growth ranked only by distance to built-up land
    near = -test["dist_construido"].to_numpy()
    cut = metrics.best_threshold(data.outcome(train), -train["dist_construido"].to_numpy())
    still = {"pr_auc": y.mean(), "roc_auc": 0.5, "figura_merito": 0.0, "f1": 0.0, "exactitud": 1 - y.mean()}
    rows, scores = {"sin_cambio": still, "solo_distancia": metrics.evaluate(y, near, cut)}, {"solo_distancia": near}
    for path in sorted(folder.glob("*/metricas.json")):
        run = path.parent.name
        rows[run] = json.loads(path.read_text(encoding="utf-8"))["validacion_2010_2020"]
        scores[run] = pd.read_parquet(PROCESSED / name / f"puntaje_validacion_{run}.parquet")["puntaje"].to_numpy()

    per_area = []
    for area, idx in test.groupby("area", observed=True).indices.items():
        if y[idx].any():
            row = {"area": area, "pixeles": len(idx), "tasa_crecimiento": y[idx].mean()}
            per_area.append(row | {run: average_precision_score(y[idx], s[idx]) for run, s in scores.items()})
    per_area = pd.DataFrame(per_area).sort_values("pixeles", ascending=False)
    per_area.to_csv(folder / "por_area.csv", index=False)

    draws = metrics.bootstrap_pr_auc(y, scores, blocks)
    out = pd.DataFrame(rows).T
    best = out.drop(index=["sin_cambio", "solo_distancia"])["pr_auc"].astype(float).idxmax()
    for run, d in draws.items():
        out.loc[run, ["pr_auc_inf", "pr_auc_sup"]] = np.percentile(d, [2.5, 97.5])
        if run != "solo_distancia":
            # Same resampled blocks for both, so the interval is much tighter than comparing the two above
            gain = d - draws["solo_distancia"]
            out.loc[run, ["vs_distancia_inf", "vs_distancia_sup"]] = np.percentile(gain, [2.5, 97.5])
        if run != best:
            # Entirely below zero: clearly worse than the best model
            out.loc[run, ["vs_mejor_inf", "vs_mejor_sup"]] = np.percentile(d - draws[best], [2.5, 97.5])
    out["supera_distancia"] = out["vs_distancia_inf"].gt(0)
    out["pr_auc_distancia"] = out.loc["solo_distancia", "pr_auc"]
    out.index.name = "modelo"
    out = out.sort_values("pr_auc", ascending=False)
    out.to_csv(folder / "comparacion.csv")

    pairs = []
    for run in (r for r in draws if r.endswith("_ampliado") and r.replace("_ampliado", "_articulo") in draws):
        gain = draws[run] - draws[run.replace("_ampliado", "_articulo")]
        low, high = np.percentile(gain, [2.5, 97.5])
        pairs.append({"modelo": run.removesuffix("_ampliado"), "mejora": gain.mean(), "inf": low, "sup": high})
    effect = pd.DataFrame(pairs, columns=["modelo", "mejora", "inf", "sup"])
    effect.to_csv(folder / "efecto_densidad_cercana.csv", index=False)

    shown = ["pr_auc", "vs_distancia_inf", "vs_distancia_sup", "vs_mejor_inf", "vs_mejor_sup", "acierto_k", "f1"]
    shown += ["figura_merito", "exactitud"]
    print(out[shown].astype(float).round(4).join(out["supera_distancia"]).to_string())
    print(effect.round(4).to_string(index=False))
    for run in (r for r in out.index if r in draws and r != best):
        print(f"{best} beats {run} in {(per_area[best] > per_area[run]).sum()} of {len(per_area)} areas")


if __name__ == "__main__":
    main()
