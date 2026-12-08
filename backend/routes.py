"""API endpoints."""
from __future__ import annotations

import binascii
import json

from flask import Blueprint, Response, current_app, jsonify, request
from PIL import UnidentifiedImageError

from src.dataset_builder import ensure_datasets, load_json
from src.paths import EVALUATION_DATA

bp = Blueprint("api", __name__, url_prefix="/api")


def _payload():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    screenshot = payload.pop("screenshot_data", None)
    return payload, screenshot


@bp.errorhandler(ValueError)
def _bad_request(err):
    return jsonify(error=str(err)), 400


@bp.errorhandler(UnidentifiedImageError)
@bp.errorhandler(binascii.Error)
def _bad_image(_err):
    return jsonify(error="screenshot_data is not a valid image"), 400


@bp.get("/health")
def health():
    return jsonify(status="ok")


@bp.get("/samples")
def samples():
    ensure_datasets()
    items = load_json(EVALUATION_DATA)
    return jsonify([{"app": s["app"], "screen": s["screen"], "category": s.get("app_category"),
                     "n_elements": len(s["elements"])}
                    for s in items])


@bp.get("/samples/<name>")
def sample(name):
    ensure_datasets()
    items = load_json(EVALUATION_DATA)
    for s in items:
        if s["app"] == name:
            return jsonify({"app": s["app"], "screenshot": s.get("screenshot"),
                            "app_category": s.get("app_category"), "device": s["device"]} |
                           {"elements": [{k: v for k, v in e.items() if k != "frequent"} for e in s["elements"]]})
    return jsonify(error=f"unknown sample '{name}'"), 404


@bp.post("/analyze")
def analyze():
    config, screenshot = _payload()
    return jsonify(current_app.extensions["analyzer"].analyze(config, screenshot=screenshot))


@bp.post("/report")
def report():
    config, screenshot = _payload()
    pdf = current_app.extensions["analyzer"].report_pdf(config, screenshot=screenshot)
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": "attachment; filename=one_handed_report.pdf"})


@bp.post("/export")
def export_json():
    config, screenshot = _payload()
    result = current_app.extensions["analyzer"].analyze(config, screenshot=screenshot, render=False)
    return Response(json.dumps(result, indent=2), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=one_handed_result.json"})
