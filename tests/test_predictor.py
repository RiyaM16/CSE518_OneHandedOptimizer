import numpy as np
import pytest

from src.dataset_builder import build_evaluation_data, build_training_data, eval_item_to_labeled
from src.element_priority_predictor import FEATURE_NAMES, ElementPriorityPredictor


@pytest.fixture(scope="module")
def trained():
    data = build_training_data()
    return ElementPriorityPredictor().train(data), data


def test_datasets_are_well_formed():
    train = build_training_data()
    assert len(train) == 60
    for item in train:
        assert len(item["elements"]) == len(item["labels"])
        assert set(item["labels"]) <= {0, 1}
    ev = build_evaluation_data()
    assert len(ev) == 18
    for app in ev:
        ids = [e["id"] for e in app["elements"]]
        assert len(ids) == len(set(ids))
        W, H = app["device"]["width"], app["device"]["height"]
        for e in app["elements"]:
            assert 0 <= e["x"] and e["x"] + e["width"] <= W + 1 and 0 <= e["y"] and e["y"] + e["height"] <= H + 1


def test_dataset_is_deterministic():
    assert build_training_data() == build_training_data()


def test_features(trained):
    p, _ = trained
    f = p.extract_features({"x": 900, "y": 2200, "width": 150, "height": 100, "type": "button", "label": "Compose"},
                           2400, 1080, "email")
    assert f.shape == (len(FEATURE_NAMES),)
    assert f[FEATURE_NAMES.index("category_score")] == 0.9
    assert f[FEATURE_NAMES.index("position_score")] < 0.1  # bottom of screen


def test_keyword_scores():
    p = ElementPriorityPredictor()
    assert p.get_category_score("Settings") == 0.1
    assert p.get_category_score("Compose") == 0.9
    assert p.get_category_score("Zzz") == 0.5


def test_probabilities_in_range_and_sensible(trained):
    p, _ = trained
    compose = p.predict_priority({"x": 800, "y": 1990, "width": 230, "height": 140, "type": "button", "label": "New post"}, 2400, 1080, "social")
    settings = p.predict_priority({"x": 920, "y": 150, "width": 100, "height": 100, "type": "icon", "label": "Settings"}, 2400, 1080, "social")
    assert 0 <= settings <= 1 and 0 <= compose <= 1
    assert compose > settings


def test_held_out_accuracy_beats_majority(trained):
    p, _ = trained
    test = [eval_item_to_labeled(a) for a in build_evaluation_data()]
    m = p.evaluate(test)
    y = np.array([l for t in test for l in t["labels"]])
    assert m["accuracy"] > max(y.mean(), 1 - y.mean()) + 0.1


def test_cross_validate_keys(trained):
    p, data = trained
    cv = p.cross_validate(data, n_splits=3)
    assert cv["n_splits"] == 3 and 0.5 < cv["accuracy"] <= 1


def test_save_load_roundtrip(trained, tmp_path):
    p, _ = trained
    p.save(tmp_path)
    q = ElementPriorityPredictor.load(tmp_path)
    el = [{"x": 10, "y": 100, "width": 200, "height": 80, "type": "input", "label": "Search"}]
    assert q.predict_batch(el, 2400, 1080)[0] == pytest.approx(p.predict_batch(el, 2400, 1080)[0])


def test_untrained_and_bad_data_raise():
    with pytest.raises(RuntimeError):
        ElementPriorityPredictor().predict_priority({"x": 0, "y": 0, "width": 1, "height": 1}, 100, 100)
    bad = [{"elements": [{"x": 0, "y": 0, "width": 10, "height": 10}], "labels": [1], "screenshot_height": 100, "screenshot_width": 100}]
    with pytest.raises(ValueError):
        ElementPriorityPredictor().train(bad)
