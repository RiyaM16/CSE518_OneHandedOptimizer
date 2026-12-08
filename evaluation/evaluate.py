"""Benchmark: trains on the synthetic training set, evaluates on the 18 held-out app layouts.

Outputs (in evaluation/): results.csv, metrics.json, report.md, visualizations/*.png
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from src.dataset_builder import build_all, eval_item_to_labeled, load_json
from src.element_priority_predictor import ElementPriorityPredictor
from src.layout_optimizer import MOVABLE_TYPES, LayoutOptimizer, find_new_overlaps, is_movable
from src.paths import DATA_DIR, EVAL_DIR, EVALUATION_DATA, MODELS_DIR, TRAINING_DATA
from src.reachability import EASY_THRESHOLD, ReachabilityZone
from src.visualization import render_comparison_png, render_summary_chart


def _mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def _layout_metrics(res, truth, elements, W, H):
    """Metrics using ground-truth frequency labels (not the predicted priorities)."""
    sc, op = res["scored_elements"], res["optimized_elements"]
    mov = [i for i, e in enumerate(elements) if is_movable(e)]
    fq = [i for i in mov if truth[i] == 1]
    rr = [i for i in mov if truth[i] == 0]

    def mean_reachability(indices, source):
        return _mean([source[i]["reachability_score"] for i in indices])

    def easy_percentage(indices, source):
        scores = [source[i]["reachability_score"] for i in indices]
        return 100.0 * _mean([score >= EASY_THRESHOLD for score in scores])

    return {
        "all_before": mean_reachability(mov, sc), "all_after": mean_reachability(mov, op),
        "freq_before": mean_reachability(fq, sc), "freq_after": mean_reachability(fq, op),
        "rare_before": mean_reachability(rr, sc), "rare_after": mean_reachability(rr, op),
        "freq_easy_before": easy_percentage(fq, sc), "freq_easy_after": easy_percentage(fq, op),
        "n_moved": res["summary"]["n_moved"], "n_freq": len(fq),
        "new_overlaps": len(find_new_overlaps(sc, op)),
        "out_of_bounds": sum(1 for i in mov if op[i]["x"] < -1 or op[i]["y"] < -1 or
                             op[i]["x"] + op[i]["width"] > W + 1 or op[i]["y"] + op[i]["height"] > H + 1),
    }


def run(verbose: bool = True) -> dict:
    EVAL_DIR.mkdir(exist_ok=True)
    vis_dir = EVAL_DIR / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    if not (TRAINING_DATA.exists() and EVALUATION_DATA.exists()):
        build_all(DATA_DIR)
    train = load_json(TRAINING_DATA)
    apps = load_json(EVALUATION_DATA)
    test = [eval_item_to_labeled(a) for a in apps]

    # ---------------------------------------------------------------- ML model
    t0 = time.perf_counter()
    predictor = ElementPriorityPredictor().train(train)
    train_time = time.perf_counter() - t0
    predictor.save(MODELS_DIR)
    cv = ElementPriorityPredictor().cross_validate(train)
    held_all = predictor.evaluate(test)
    held_inter = predictor.evaluate(test, element_filter=lambda e: e.get("type") in MOVABLE_TYPES)
    y_test = np.array([l for t in test for l in t["labels"]])
    majority = int(round(y_test.mean()))
    heur_pred = np.array([1 if predictor.get_category_score(e["label"], t["app_category"]) >= 0.5 else 0
                          for t in test for e in t["elements"]])
    baselines = {"majority_class_accuracy": float((y_test == majority).mean()),
                 "keyword_heuristic_accuracy": float((heur_pred == y_test).mean())}
    importance = predictor.feature_importance()

    # ---------------------------------------------------------------- layout optimisation
    rows, oracle_rows, times = [], [], []
    for app in apps:
        d = app["device"]
        zone = ReachabilityZone(d["width"], d["height"], d["hand"])
        opt = LayoutOptimizer(zone)
        els = app["elements"]
        truth = [e["frequent"] for e in els]
        t1 = time.perf_counter()
        res = opt.optimize_layout(els, predictor, app["app_category"])
        times.append(time.perf_counter() - t1)
        m = _layout_metrics(res, truth, els, d["width"], d["height"])
        rows.append({"app": app["app"], "hand": d["hand"], "n_elements": len(els), **m})
        oracle = opt.optimize_layout(els, [float(t) for t in truth])
        oracle_rows.append({"app": app["app"], **_layout_metrics(oracle, truth, els, d["width"], d["height"])})
        png = render_comparison_png(res["scored_elements"], res["optimized_elements"], zone,
                                    res["recommendations"], title=f"{app['app']} ({app['screen']})")
        (vis_dir / f"{app['app']}.png").write_bytes(png)

    names = [r["app"] for r in rows]
    (vis_dir / "summary_frequent_reach.png").write_bytes(render_summary_chart(
        names, [r["freq_before"] for r in rows], [r["freq_after"] for r in rows],
        "Mean reachability of frequent elements", "Frequent-element reachability per app (predicted priorities)"))

    def aggregate(rows, key):
        return _mean([row[key] for row in rows])

    summary = {
        "n_apps": len(rows), "n_elements": int(sum(r["n_elements"] for r in rows)),
        "mean_all_before": aggregate(rows, "all_before"), "mean_all_after": aggregate(rows, "all_after"),
        "mean_freq_before": aggregate(rows, "freq_before"), "mean_freq_after": aggregate(rows, "freq_after"),
        "mean_rare_before": aggregate(rows, "rare_before"), "mean_rare_after": aggregate(rows, "rare_after"),
        "mean_freq_easy_before": aggregate(rows, "freq_easy_before"),
        "mean_freq_easy_after": aggregate(rows, "freq_easy_after"),
        "apps_improved_freq": int(sum(1 for r in rows if r["freq_after"] > r["freq_before"] + 1e-9)),
        "total_moves": int(sum(r["n_moved"] for r in rows)),
        "new_overlaps_total": int(sum(r["new_overlaps"] for r in rows)),
        "out_of_bounds_total": int(sum(r["out_of_bounds"] for r in rows)),
        "mean_time_s": float(np.mean(times)), "max_time_s": float(np.max(times)),
        "oracle_mean_freq_before": aggregate(oracle_rows, "freq_before"),
        "oracle_mean_freq_after": aggregate(oracle_rows, "freq_after"),
        "oracle_mean_freq_easy_after": aggregate(oracle_rows, "freq_easy_after"),
    }
    summary["freq_gain"] = summary["mean_freq_after"] - summary["mean_freq_before"]
    summary["oracle_freq_gain"] = summary["oracle_mean_freq_after"] - summary["oracle_mean_freq_before"]
    metrics = {"ml": {"cross_validation_train": cv, "held_out_all_elements": held_all,
                      "held_out_interactive_elements": held_inter, "baselines": baselines,
                      "feature_importance": importance, "train_time_s": train_time,
                      "n_train_elements": int(sum(len(t["elements"]) for t in train))},
               "layout": summary}
    (EVAL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(EVAL_DIR / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (EVAL_DIR / "report.md").write_text(_report(rows, oracle_rows, metrics))
    if verbose:
        print(json.dumps({"ml": {k: metrics["ml"][k] for k in ("held_out_all_elements",)},
                          "layout": summary}, indent=2))
    return metrics


def _cm(m):
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    return f"| | pred rare | pred frequent |\n|---|---|---|\n| **true rare** | {tn} | {fp} |\n| **true frequent** | {fn} | {tp} |"


def _report(rows, oracle_rows, metrics) -> str:
    ml, ly = metrics["ml"], metrics["layout"]
    cv, ha, hi, bl = ml["cross_validation_train"], ml["held_out_all_elements"], ml["held_out_interactive_elements"], ml["baselines"]
    table = "\n".join(
        f"| {r['app']} | {r['hand'][0].upper()} | {r['n_elements']} | {r['all_before']:.1f} | {r['all_after']:.1f} | "
        f"{r['freq_before']:.1f} | {r['freq_after']:.1f} | {r['freq_easy_before']:.0f}% | {r['freq_easy_after']:.0f}% | "
        f"{r['n_moved']} |" for r in rows)
    imp = ", ".join(f"{k} ({v:.2f})" for k, v in sorted(ml["feature_importance"].items(), key=lambda kv: -kv[1])[:4])
    return f"""# Evaluation report

Generated by `python main.py evaluate`. All numbers below are produced by that script.

## 1. Reachability analysis (predicted priorities drive the optimizer)

Metrics use ground-truth frequency labels and cover movable elements only (buttons, icons, inputs, tabs).
Hand: R = right-handed, L = left-handed. Reachability is on a 0-100 scale; "easy" means >= {EASY_THRESHOLD:.0f}.

| App | Hand | Elements | Mean reach (all) before | after | Frequent before | after | Frequent in easy zone before | after | Moves |
|---|---|---|---|---|---|---|---|---|---|
{table}
| **Mean** | | {ly['n_elements']} total | **{ly['mean_all_before']:.1f}** | **{ly['mean_all_after']:.1f}** | **{ly['mean_freq_before']:.1f}** | **{ly['mean_freq_after']:.1f}** | **{ly['mean_freq_easy_before']:.0f}%** | **{ly['mean_freq_easy_after']:.0f}%** | {ly['total_moves']} |

* Frequent-element reachability improved in {ly['apps_improved_freq']} of {ly['n_apps']} apps (mean gain {ly['freq_gain']:+.1f} points).
* Rare elements: mean reachability {ly['mean_rare_before']:.1f} -> {ly['mean_rare_after']:.1f} (rare elements are not deliberately pushed away; they only give up spots through swaps).
* The optimizer redistributes the limited easy-to-reach space (via swaps and relocations) rather than creating more of it, so the
  mean over *all* elements ({ly['mean_all_before']:.1f} -> {ly['mean_all_after']:.1f}) rises less than the frequent-element mean. The frequent-element
  metrics are the meaningful ones; an "average element" target (as in the original plan's +15-20) understates what the optimizer does.
* Optimizer upper bound with perfect priorities (ground-truth labels instead of ML predictions): frequent-element reach
  {ly['oracle_mean_freq_before']:.1f} -> {ly['oracle_mean_freq_after']:.1f} ({ly['oracle_freq_gain']:+.1f}); frequent elements in easy zone after: {ly['oracle_mean_freq_easy_after']:.0f}%.
* New overlaps introduced between movable elements: {ly['new_overlaps_total']}; elements pushed off-screen: {ly['out_of_bounds_total']}. Mean analysis time {ly['mean_time_s']*1000:.0f} ms (max {ly['max_time_s']*1000:.0f} ms) per screen.

Before/after images for every app are in `evaluation/visualizations/`.

## 2. ML priority model

Gradient-boosted trees on {ml['n_train_elements']} synthetic training elements (trained in {ml['train_time_s']:.2f} s).

| Evaluation | n | Accuracy | Precision (frequent) | Recall (frequent) | F1 |
|---|---|---|---|---|---|
| 5-fold group CV on training set | {cv['n']} | {cv['accuracy']:.2f} | {cv['precision']:.2f} | {cv['recall']:.2f} | {cv['f1']:.2f} |
| Held-out 18 apps, all elements | {ha['n']} | {ha['accuracy']:.2f} | {ha['precision']:.2f} | {ha['recall']:.2f} | {ha['f1']:.2f} |
| Held-out 18 apps, interactive elements only | {hi['n']} | {hi['accuracy']:.2f} | {hi['precision']:.2f} | {hi['recall']:.2f} | {hi['f1']:.2f} |

Baselines on the held-out apps: always-majority-class accuracy {bl['majority_class_accuracy']:.2f}; keyword-only heuristic accuracy {bl['keyword_heuristic_accuracy']:.2f}.

Confusion matrix, held-out, all elements:

{_cm(ha)}

Most important features: {imp}.

Caveat: training labels were produced from the same kind of keyword/position knowledge that the model's features encode, so the model largely
re-learns those rules; the training set also contains 7% deliberate label noise, which caps cross-validated accuracy.
Real, independently annotated data is needed to say anything about generalisation.
"""


if __name__ == "__main__":
    run()
