"""Main analysis pipeline: validate config -> predict priority -> optimise -> render."""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

from PIL import Image

from .dataset_builder import ensure_datasets, load_json
from .element_priority_predictor import ElementPriorityPredictor
from .layout_optimizer import LayoutOptimizer, find_new_overlaps
from .paths import MODELS_DIR, TRAINING_DATA
from .reachability import ReachabilityZone
from .visualization import build_pdf_report, render_layout_png

VALID_TYPES = {"button", "icon", "input", "tab", "list", "image", "text", "toggle"}
MAX_ELEMENTS = 200


def validate_config(config: dict):
    """Validate/normalise an input config. Returns (device, elements, app_category, warnings)."""
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    device = config.get("device") or {}
    try:
        W, H = float(device.get("width")), float(device.get("height"))
    except (TypeError, ValueError):
        raise ValueError("device.width and device.height are required numbers") from None
    if not (100 <= W <= 10000 and 100 <= H <= 10000):
        raise ValueError("device dimensions must be between 100 and 10000 px")
    hand = device.get("hand", "right")
    if hand not in ("left", "right"):
        raise ValueError("device.hand must be 'left' or 'right'")
    raw = config.get("elements")
    if not isinstance(raw, list) or not raw:
        raise ValueError("'elements' must be a non-empty list")
    if len(raw) > MAX_ELEMENTS:
        raise ValueError(f"too many elements (max {MAX_ELEMENTS})")
    warnings, elements = [], []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise ValueError(f"element {i} must be an object")
        try:
            el = dict(e)
            for k in ("x", "y", "width", "height"):
                el[k] = float(e[k])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"element {i} needs numeric x, y, width, height") from None
        if el["width"] <= 0 or el["height"] <= 0:
            raise ValueError(f"element {i} must have positive width and height")
        if el["x"] < 0 or el["y"] < 0 or el["x"] + el["width"] > W + 1 or el["y"] + el["height"] > H + 1:
            warnings.append(f"element '{e.get('label', i)}' extends outside the screen")
        el.setdefault("label", f"element {i}")
        el["label"] = str(el["label"])
        el["type"] = str(el.get("type", "button")).lower()
        if el["type"] not in VALID_TYPES:
            warnings.append(f"unknown type '{el['type']}' for '{el['label']}'; treated as non-movable")
        if el.get("priority") is not None:
            try:
                el["priority"] = min(1.0, max(0.0, float(el["priority"])))
            except (TypeError, ValueError):
                raise ValueError(f"element {i} has a non-numeric priority") from None
        elements.append(el)
    return {"width": W, "height": H, "hand": hand}, elements, config.get("app_category"), warnings


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


def load_screenshot(data) -> Image.Image | None:
    """Accepts bytes, a data URL string, or a PIL image."""
    if data is None:
        return None
    if isinstance(data, Image.Image):
        return data
    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    img = Image.open(io.BytesIO(data))
    img.load()
    img.thumbnail((1200, 2600))
    return img


class UIAnalyzer:
    def __init__(self, model_dir=None, predictor: ElementPriorityPredictor | None = None):
        if model_dir is not None:
            self.model_dir = Path(model_dir)
        else:
            self.model_dir = MODELS_DIR
        self.predictor = predictor or self._load_or_train()

    def _load_or_train(self) -> ElementPriorityPredictor:
        try:
            return ElementPriorityPredictor.load(self.model_dir)
        except Exception as exc:
            # Missing/incompatible synthetic pickle -> retrain from bundled data.
            ensure_datasets()
            predictor = ElementPriorityPredictor().train(load_json(TRAINING_DATA))
            predictor.save(self.model_dir)
            return predictor

    def analyze(self, config: dict, screenshot=None, render: bool = True) -> dict:
        t0 = time.perf_counter()
        device, elements, category, warnings = validate_config(config)
        zone = ReachabilityZone(device["width"], device["height"], device["hand"])
        result = LayoutOptimizer(zone).optimize_layout(elements, self.predictor, category, "frequently used")
        overlaps = find_new_overlaps(result["scored_elements"], result["optimized_elements"])
        if overlaps:  # should not happen; reported rather than hidden
            warnings.append(f"optimizer introduced overlaps: {overlaps}")
        out = {
            "app": config.get("app") or config.get("screenshot") or "custom",
            "device": device, "app_category": category,
            "elements": result["scored_elements"],
            "optimized_elements": result["optimized_elements"],
            "recommendations": result["recommendations"],
            "summary": result["summary"], "warnings": warnings,
        }
        if render:
            img = load_screenshot(screenshot)
            out["images"] = {
                "before": _b64(render_layout_png(result["scored_elements"], zone, "Original layout", img)),
                "after": _b64(render_layout_png(result["optimized_elements"], zone, "Optimized layout", img,
                                                result["recommendations"])),
            }
        out["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return out

    def report_pdf(self, config: dict, screenshot=None) -> bytes:
        result = self.analyze(config, screenshot=screenshot, render=False)
        d = result["device"]
        zone = ReachabilityZone(d["width"], d["height"], d["hand"])
        return build_pdf_report(result, zone, load_screenshot(screenshot), priority_label="predicted frequency")
