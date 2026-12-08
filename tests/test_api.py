import base64
import io

import pytest
from PIL import Image

from backend.app import create_app


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


CFG = {"device": {"width": 1080, "height": 2400, "hand": "right"}, "app_category": "email",
       "elements": [
           {"id": "search", "x": 100, "y": 150, "width": 700, "height": 100, "type": "input", "label": "Search"},
           {"id": "compose", "x": 800, "y": 1990, "width": 230, "height": 140, "type": "button", "label": "Compose"},
           {"id": "list", "x": 0, "y": 300, "width": 1080, "height": 1500, "type": "list", "label": "Inbox list"}]}


def test_health_and_index(client):
    assert client.get("/api/health").json == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200 and b"One-Handed Optimizer" in r.data
    assert client.get("/app.js").status_code == 200
    assert client.get("/nope.txt").status_code == 404


def test_samples(client):
    names = client.get("/api/samples").json
    assert len(names) == 18
    s = client.get("/api/samples/gmail").json
    assert s["device"]["width"] == 1080 and all("frequent" not in e for e in s["elements"])
    assert client.get("/api/samples/unknown").status_code == 404


def test_analyze_returns_images_and_scores(client):
    r = client.post("/api/analyze", json=CFG)
    assert r.status_code == 200
    d = r.json
    assert base64.b64decode(d["images"]["before"])[:4] == b"\x89PNG"
    assert len(d["elements"]) == 3 and "summary" in d and d["elapsed_s"] < 5
    assert d["optimized_elements"][0]["reachability_score"] >= d["elements"][0]["reachability_score"]


def test_analyze_with_screenshot(client):
    buf = io.BytesIO()
    Image.new("RGB", (108, 240), "white").save(buf, format="PNG")
    payload = dict(CFG, screenshot_data="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    assert client.post("/api/analyze", json=payload).status_code == 200


@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("elements"),
    lambda c: c["device"].update(width="abc"),
    lambda c: c["device"].update(hand="both"),
    lambda c: c["elements"][0].update(width=-5),
    lambda c: c["elements"][0].pop("x"),
])
def test_analyze_rejects_bad_input(client, mutate):
    import copy
    cfg = copy.deepcopy(CFG)
    mutate(cfg)
    r = client.post("/api/analyze", json=cfg)
    assert r.status_code == 400 and "error" in r.json


def test_non_json_and_bad_image(client):
    assert client.post("/api/analyze", data="hello", content_type="text/plain").status_code == 400
    bad = dict(CFG, screenshot_data="data:image/png;base64," + base64.b64encode(b"not an image").decode())
    assert client.post("/api/analyze", json=bad).status_code == 400


def test_pdf_and_json_export(client):
    pdf = client.post("/api/report", json=CFG)
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF"
    ex = client.post("/api/export", json=CFG)
    assert ex.status_code == 200 and "recommendations" in ex.json


def test_out_of_bounds_element_warns(client):
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["elements"][1]["x"] = 1000
    assert any("outside" in w for w in client.post("/api/analyze", json=cfg).json["warnings"])
