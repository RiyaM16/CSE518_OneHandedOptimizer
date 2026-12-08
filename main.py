"""Command-line entry point.

    python main.py build-data            # regenerate data/*.json
    python main.py train                 # train + save the priority model
    python main.py evaluate              # full benchmark -> evaluation/
    python main.py analyze cfg.json -o out/   # analyze one screen
    python main.py serve [--port 5000]   # web app
"""
import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_build_data(_a):
    from src.dataset_builder import build_all
    from src.paths import DATA_DIR
    build_all(DATA_DIR)
    print("wrote", DATA_DIR / "training_data.json", "and", DATA_DIR / "evaluation_data.json")


def cmd_train(_a):
    from src.dataset_builder import ensure_datasets, load_json
    from src.element_priority_predictor import ElementPriorityPredictor
    from src.paths import MODELS_DIR, TRAINING_DATA
    ensure_datasets()
    data = load_json(TRAINING_DATA)
    cv = ElementPriorityPredictor().cross_validate(data)
    p = ElementPriorityPredictor().train(data)
    p.save(MODELS_DIR)
    print(f"saved model to {MODELS_DIR}; 5-fold group-CV accuracy {cv['accuracy']:.3f}, F1 {cv['f1']:.3f}")


def cmd_evaluate(_a):
    from evaluation.evaluate import run
    run()


def cmd_analyze(a):
    from src.ui_analyzer import UIAnalyzer
    cfg = json.loads(Path(a.config).read_text())
    if a.hand:
        cfg.setdefault("device", {})["hand"] = a.hand
    shot = Path(a.screenshot).read_bytes() if a.screenshot else None
    res = UIAnalyzer().analyze(cfg, screenshot=shot)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, b64 in res.pop("images").items():
        (out / f"{name}.png").write_bytes(base64.b64decode(b64))
    (out / "result.json").write_text(json.dumps(res, indent=2))
    s = res["summary"]
    print(f"Frequent-element reachability {s['freq_mean_reach_before']:.1f} -> {s['freq_mean_reach_after']:.1f}; "
          f"{s['n_moved']} element(s) moved")
    for r in res["recommendations"]:
        print(" -", r["suggestion"])
    print("wrote", out)


def cmd_serve(a):
    from backend.app import create_app
    print(f"Open http://{a.host}:{a.port}")
    create_app().run(host=a.host, port=a.port, debug=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="One-Handed Optimizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data").set_defaults(fn=cmd_build_data)
    sub.add_parser("train").set_defaults(fn=cmd_train)
    sub.add_parser("evaluate").set_defaults(fn=cmd_evaluate)
    an = sub.add_parser("analyze")
    an.add_argument("config")
    an.add_argument("-o", "--out", default="analysis_out")
    an.add_argument("--screenshot")
    an.add_argument("--hand", choices=["left", "right"])
    an.set_defaults(fn=cmd_analyze)
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=5000)
    sv.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
