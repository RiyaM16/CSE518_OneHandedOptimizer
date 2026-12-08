import math

import numpy as np
import pytest

from src.reachability import EASY_THRESHOLD, ReachabilityZone, fitts_index, fitts_movement_time, zone_label


def test_scores_in_range():
    z = ReachabilityZone(1080, 2400)
    for x, y in [(0, 0), (1000, 0), (0, 2300), (900, 2200), (500, 1200)]:
        assert 0 <= z.calculate_reachability_score(x, y, 100, 60) <= 100


def test_bottom_right_easier_than_top_left_for_right_hand():
    z = ReachabilityZone(1080, 2400, "right")
    assert z.calculate_reachability_score(850, 1900, 150, 100) > z.calculate_reachability_score(20, 100, 150, 100)


def test_left_hand_mirrors_right_hand():
    r = ReachabilityZone(1080, 2400, "right")
    l = ReachabilityZone(1080, 2400, "left")
    a = r.calculate_reachability_score(800, 1900, 200, 100)
    b = l.calculate_reachability_score(1080 - 800 - 200, 1900, 200, 100)
    assert a == pytest.approx(b)


def test_larger_target_is_easier_at_same_centre():
    z = ReachabilityZone(1080, 2400)
    small = z.calculate_reachability_score(500, 300, 60, 60)
    big = z.calculate_reachability_score(500 - 90, 300 - 90, 240, 240)
    assert big > small


def test_closer_is_easier():
    z = ReachabilityZone(1080, 2400)
    assert z.calculate_reachability_score(700, 1700, 100, 100) > z.calculate_reachability_score(700, 700, 100, 100)


def test_fitts_formula():
    assert fitts_index(0, 100) == 0
    assert fitts_index(300, 100) == pytest.approx(2.0)
    assert fitts_movement_time(300, 100, a=0.1, b=0.2) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fitts_index(10, 0)


def test_thumb_origin():
    assert ReachabilityZone(1000, 2000, "right").get_thumb_origin() == (850, 1500)
    assert ReachabilityZone(1000, 2000, "left").get_thumb_origin() == pytest.approx((150, 1500))


def test_heatmap_shape_and_peak_near_thumb():
    z = ReachabilityZone(1080, 2400)
    h = z.generate_heatmap(resolution=60)
    assert h.shape == (40, 18)
    peak = np.unravel_index(np.argmax(h), h.shape)
    px, py = z.get_thumb_origin()
    assert abs((peak[1] + .5) * 60 - px) <= 60 and abs((peak[0] + .5) * 60 - py) <= 60
    assert h.min() >= 0 and h.max() <= 100


def test_score_grid_matches_scalar():
    z = ReachabilityZone(1080, 2400)
    g = z.score_grid([100, 700], [300, 1800], 200, 80)
    assert g.shape == (2, 2)
    assert g[1, 1] == pytest.approx(z.calculate_reachability_score(700, 1800, 200, 80))


def test_zone_labels_and_validation():
    assert zone_label(EASY_THRESHOLD) == "easy" and zone_label(50) == "moderate" and zone_label(5) == "hard"
    with pytest.raises(ValueError):
        ReachabilityZone(1080, 2400, "both")
    with pytest.raises(ValueError):
        ReachabilityZone(0, 2400)
