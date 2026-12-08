import pytest

from src.dataset_builder import build_evaluation_data
from src.layout_optimizer import LayoutOptimizer, find_new_overlaps, is_movable
from src.reachability import ReachabilityZone


def _zone():
    return ReachabilityZone(1080, 2400, "right")


def _els():
    return [
        {"id": "search", "x": 100, "y": 150, "width": 700, "height": 100, "type": "input", "label": "Search"},
        {"id": "settings", "x": 800, "y": 1900, "width": 150, "height": 100, "type": "button", "label": "Settings"},
        {"id": "feed", "x": 0, "y": 300, "width": 1080, "height": 1500, "type": "list", "label": "Feed"},
    ]


def test_frequent_hard_element_moves_into_thumb_zone():
    res = LayoutOptimizer(_zone()).optimize_layout(_els(), [0.95, 0.05, 0.9])
    s = {e["id"]: e for e in res["optimized_elements"]}
    b = {e["id"]: e for e in res["scored_elements"]}
    assert s["search"]["reachability_score"] > b["search"]["reachability_score"] + 20
    assert res["summary"]["objective_after"] > res["summary"]["objective_before"]


def test_containers_never_move():
    res = LayoutOptimizer(_zone()).optimize_layout(_els(), [0.95, 0.05, 0.9])
    feed = [e for e in res["optimized_elements"] if e["id"] == "feed"][0]
    assert (feed["x"], feed["y"]) == (0, 300) and not is_movable(feed)


def test_locked_elements_stay():
    els = _els()
    els[0]["locked"] = True
    res = LayoutOptimizer(_zone()).optimize_layout(els, [0.95, 0.05, 0.9])
    s = [e for e in res["optimized_elements"] if e["id"] == "search"][0]
    assert (s["x"], s["y"]) == (100, 150) and s["status"] == "locked"


def test_manual_priority_override_wins():
    els = _els()
    els[0]["priority"] = 0.0  # user says: never used
    res = LayoutOptimizer(_zone()).optimize_layout(els, [0.95, 0.05, 0.9])
    s = [e for e in res["optimized_elements"] if e["id"] == "search"][0]
    assert (s["x"], s["y"]) == (100, 150)


def test_rare_elements_are_not_promoted():
    res = LayoutOptimizer(_zone()).optimize_layout(_els(), [0.05, 0.05, 0.9])
    assert res["summary"]["n_moved"] == 0 and res["recommendations"] == []


def test_input_not_mutated():
    els = _els()
    snapshot = [dict(e) for e in els]
    LayoutOptimizer(_zone()).optimize_layout(els, [0.95, 0.05, 0.9])
    assert els == snapshot


def test_priority_length_mismatch():
    with pytest.raises(ValueError):
        LayoutOptimizer(_zone()).optimize_layout(_els(), [0.5])


def test_result_order_matches_input():
    res = LayoutOptimizer(_zone()).optimize_layout(_els(), [0.95, 0.05, 0.9])
    assert [e["id"] for e in res["optimized_elements"]] == ["search", "settings", "feed"]


@pytest.mark.parametrize("app", build_evaluation_data(), ids=lambda a: a["app"])
def test_layouts_stay_valid_on_all_sample_apps(app):
    d = app["device"]
    zone = ReachabilityZone(d["width"], d["height"], d["hand"])
    truth = [float(e["frequent"]) for e in app["elements"]]
    res = LayoutOptimizer(zone).optimize_layout(app["elements"], truth)
    opt = res["optimized_elements"]
    assert find_new_overlaps(res["scored_elements"], opt) == []
    for e in opt:
        assert -1 <= e["x"] and e["x"] + e["width"] <= d["width"] + 1
        assert -1 <= e["y"] and e["y"] + e["height"] <= d["height"] + 1
    s = res["summary"]
    assert s["objective_after"] >= s["objective_before"] - 1e-6  # never worse
    assert s["n_moved"] <= 10 + 1
