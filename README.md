# One-Handed Optimizer with ML Priority Prediction
## CSE 518

Name - Riya Ramchandran menon

SBU ID - 117497168

This prototype analyzes annotated mobile UI layouts and recommends changes that make frequently used controls easier to reach with one thumb.

Given element positions and sizes, optionally with a screenshot, it:

1. scores reachability using thumb-zone geometry and a Fitts' Law target-size term;
2. predicts element priority with a gradient-boosted classifier trained on synthetic labels;
3. recommends layout changes that improve access while respecting screen bounds and overlap constraints; and
4. renders before/after heatmaps and exports a PDF report or JSON.

> **Scope:** The 18 evaluation app layouts are hand-authored approximations and the 60 training screens are synthetic. Frequency labels are author judgments, partly derived from the same kinds of layout and label features used by the model. Reachability constants are heuristics; no user study was run. Results demonstrate that the pipeline behaves as intended.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python main.py serve                                     # open http://127.0.0.1:5000
```

Python 3.10+ is required. The bundled synthetic model is in `models/`. If it is missing or incompatible, the app retrains it from `data/training_data.json`.

| Command | What it does |
|---|---|
| `python main.py serve [--port N]` | Web app: choose a sample or upload a screenshot, annotate boxes, analyze, download PDF/JSON |
| `python main.py analyze cfg.json -o out/ [--screenshot s.png] [--hand left]` | Analyze one screen from the CLI |
| `python main.py train` | Train and save the priority model |
| `python main.py evaluate` | Run the benchmark and write results under `evaluation/` |
| `python main.py build-data` | Regenerate the synthetic training and evaluation data |
| `python -m pytest` | Run the test suite |

## Input format

```json
{
  "app": "gmail",
  "app_category": "email",
  "device": {"width": 1080, "height": 2400, "hand": "right"},
  "elements": [
    {"id": "compose", "x": 770, "y": 1960, "width": 270, "height": 140, "type": "button", "label": "Compose"},
    {"id": "search", "x": 160, "y": 140, "width": 700, "height": 100, "type": "input", "label": "Search in mail"},
    {"id": "inbox", "x": 0, "y": 300, "width": 1080, "height": 1650, "type": "list", "label": "Inbox list"}
  ]
}
```

- `button`, `icon`, `input`, and `tab` elements can move. `list`, `image`, and `text` are background containers and stay fixed.
- Optional per element: `locked: true` prevents movement; `priority: 0.0–1.0` overrides the model prediction.
- `app_category` may be email, social, maps, music, video, banking, messaging, productivity, shopping, or transport.
- Training samples in `data/training_data.json` contain element geometry and synthetic frequent/rare labels. Evaluation samples in `data/evaluation_data.json` include a `frequent` flag for each element.
- Screenshot uploads provide a visual background only. They do not detect controls; add boxes in the browser annotator or provide them as JSON.

## How it works

**Reachability** (`src/reachability.py`) measures distance from an assumed thumb-rest point (85% across and 75% down for right-hand use, mirrored for left-hand use), blended with a target-size score based on Fitts' Law:

```text
zone_score  = 100 * (1 - distance / farthest_corner_distance)
fitts_score = clamp(100 - 15 * log2(distance / max(width, height) + 1))
reachability = 0.7 * zone_score + 0.3 * fitts_score
```

Scores are 0–100: at least 70 is easy, 40–70 moderate, and below 40 hard. These thresholds and constants are illustrative heuristics, not fitted to measured reach data.

**Priority model** (`src/element_priority_predictor.py`) is a `GradientBoostingClassifier` on nine features: normalized position and size, aspect ratio, position score, element-type score, size score, and label/category keyword score. It estimates P(frequent). The training set is small, so the implementation uses depth 3 and 0.8 subsampling.

**Optimizer** (`src/layout_optimizer.py`) greedily improves `sum(priority × reachability) - movement_cost`. It considers moving controls to free grid positions and swapping controls. It keeps elements inside screen bounds and safe margins, avoids overlaps, leaves containers and locked elements fixed, and only reorders tabs with other tabs. It applies at most ten moves and reports unresolved controls when no valid move is available.

## Evaluation results

The benchmark uses 18 held-out app-like layouts and 200 elements. The optimizer uses predicted priorities; metrics below use the synthetic ground-truth labels for movable elements.

| Metric | Before | After |
|---|---:|---:|
| Mean reachability of frequent elements | 57.9 | 75.1 (+17.2; improved in 17/18 layouts) |
| Frequent elements in the easy zone (≥70) | 33% | 67% |
| Mean reachability of all movable elements | 53.0 | 62.0 |

With perfect priorities, frequent-element reachability reaches 80.0 and 82% of frequent elements land in the easy zone. The priority model scores 0.84 accuracy and 0.85 F1 on held-out synthetic app layouts; grouped cross-validation on synthetic training data gives 0.73 accuracy. Because labels partly encode knowledge also present in model features, these are optimistic results. No new overlaps or off-screen elements were introduced; analysis takes about 5 ms per screen. See [`evaluation/report.md`](evaluation/report.md) for the full benchmark and caveats.

## Project layout

The code is organized around one analysis pipeline shared by the web app and command-line tools. `main.py` is the best place to start: it parses commands, then calls the analyzer or the data, training, and evaluation utilities. The browser sends annotated screen data to the Flask API; the analyzer validates it, predicts which controls are likely to be important, scores thumb reach, and asks the optimizer for layout suggestions. The results can then be viewed in the browser or exported as images, PDF, and JSON.

```text
main.py                         CLI entry point; routes commands to the project modules
src/
  ui_analyzer.py                 validates input and runs the analysis pipeline
  reachability.py                thumb-zone and target-size scoring
  element_priority_predictor.py  priority model training and inference
  layout_optimizer.py            constrained moves, swaps, and recommendations
  visualization.py               before/after images and PDF reports
  dataset_builder.py             generates the bundled synthetic datasets
  paths.py                       shared project paths
backend/                         Flask app setup and HTTP API routes
frontend/                        browser interface, annotation canvas, and styles
data/                            synthetic training and evaluation screen descriptions
models/                          saved priority model and feature scaler
evaluation/                      benchmark code, metrics, report, and visualizations
tests/                            unit tests and API tests
```

## Known limitations

Reachability constants have not been validated against measured thumb reach. Layouts and labels are synthetic approximations; the labels partly overlap with model features. Moving controls can conflict with platform conventions, so designers should review suggestions. The prototype does not detect elements automatically, support group moves, or include a user study.



