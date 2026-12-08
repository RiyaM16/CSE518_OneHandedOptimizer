"""Layout optimizer: moves frequently used, hard-to-reach elements into the thumb zone.

Objective (maximised greedily, one move at a time):

    J = sum_i priority_i * reachability_i  -  move_cost * (distance moved / screen height)

Two kinds of moves are considered each round:
  * relocate : move one element to a free, non-overlapping spot (grid search);
  * swap     : exchange a high-priority element with a lower-priority one that sits in a
               better spot (this is how crowded areas such as the bottom bar get resolved).
A move is applied only when it raises J by at least `min_gain`. Containers (lists, images,
text blocks) are treated as background and never moved.
"""
from __future__ import annotations

import math

import numpy as np

from .reachability import EASY_THRESHOLD, ReachabilityZone, zone_label

MOVABLE_TYPES = {"button", "icon", "input", "tab"}


def is_movable(element: dict) -> bool:
    return element.get("type") in MOVABLE_TYPES


def _rects_overlap(a, b, gap: float) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw + gap <= bx or bx + bw + gap <= ax or ay + ah + gap <= by or by + bh + gap <= ay)


def find_new_overlaps(before: list[dict], after: list[dict], gap: float = 0.0) -> list[tuple[str, str]]:
    """Pairs of movable elements that overlap after optimisation but did not before."""
    idx = [i for i, e in enumerate(after) if is_movable(e)]
    bad = []
    for a_pos, i in enumerate(idx):
        for j in idx[a_pos + 1:]:
            ra = (after[i]["x"], after[i]["y"], after[i]["width"], after[i]["height"])
            rb = (after[j]["x"], after[j]["y"], after[j]["width"], after[j]["height"])
            oa = (before[i]["x"], before[i]["y"], before[i]["width"], before[i]["height"])
            ob = (before[j]["x"], before[j]["y"], before[j]["width"], before[j]["height"])
            if _rects_overlap(ra, rb, gap) and not _rects_overlap(oa, ob, gap):
                bad.append((after[i]["id"], after[j]["id"]))
    return bad


class LayoutOptimizer:
    """Recommends layout changes that improve one-handed reachability."""

    def __init__(self, zone: ReachabilityZone, *, min_gain: float = 8.0, move_cost: float = 10.0,
                 max_moves: int = 10, mismatch_threshold: float = 20.0, min_move_priority: float = 0.5,
                 gap_frac: float = 0.008, margin_frac: float = 0.03, top_safe_frac: float = 0.045,
                 bottom_safe_frac: float = 0.01):
        self.zone = zone
        self.min_gain = min_gain
        self.move_cost = move_cost
        self.max_moves = max_moves
        self.mismatch_threshold = mismatch_threshold
        self.min_move_priority = min_move_priority
        self.W = zone.device_width
        self.H = zone.device_height
        self.gap = gap_frac * self.W
        self.margin = margin_frac * self.W
        self.top_safe = top_safe_frac * self.H
        self.bottom_safe = bottom_safe_frac * self.H

    # ------------------------------------------------------------------ helpers
    def _reach(self, e, x=None, y=None) -> float:
        return self.zone.calculate_reachability_score(e["x"] if x is None else x,
                                                      e["y"] if y is None else y,
                                                      e["width"], e["height"])

    def _resolve_priorities(self, elements, priorities, app_category):
        if hasattr(priorities, "predict_batch"):
            pri = priorities.predict_batch(elements, self.H, self.W, app_category)
        else:
            pri = priorities
        pri = [float(p) for p in pri]
        if len(pri) != len(elements):
            raise ValueError("priorities must have one value per element")
        # optional manual override per element
        for i, e in enumerate(elements):
            if e.get("priority") is not None:
                pri[i] = float(e["priority"])
        return pri

    @staticmethod
    def _ensure_ids(elements):
        seen = set()
        for i, e in enumerate(elements):
            eid = str(e.get("id") or f"el_{i}")
            while eid in seen:
                eid += "_x"
            e["id"] = eid
            seen.add(eid)

    def _candidate_axes(self, w, h):
        usable_w = self.W - 2 * self.margin
        if w >= usable_w:
            xs = np.array([max(0.0, (self.W - w) / 2.0)])
        else:
            xs = np.unique(np.concatenate([np.linspace(self.margin, self.W - w - self.margin, 13),
                                           [(self.W - w) / 2.0]]))
        y_max = self.H - self.bottom_safe - h
        ys = np.arange(self.top_safe, y_max + 1e-6, self.H / 80.0) if y_max >= self.top_safe else np.array([])
        return xs, ys

    def _free_of_others(self, rect, pos, els, movable, skip) -> bool:
        for j in movable:
            if j in skip:
                continue
            e = els[j]
            if _rects_overlap(rect, (pos[j][0], pos[j][1], e["width"], e["height"]), self.gap):
                return False
        return True

    def _clamp(self, e, cx, cy):
        x = min(max(cx - e["width"] / 2.0, 0.0), self.W - e["width"])
        y = min(max(cy - e["height"] / 2.0, self.top_safe), max(self.top_safe, self.H - self.bottom_safe - e["height"]))
        return x, y

    # ------------------------------------------------------------------ search
    def _best_move(self, els, pri, pos, movable, free, moved):
        best = None  # (delta, kind, payload)
        # --- relocations
        for i in free:
            if i in moved or pri[i] < self.min_move_priority or els[i].get("type") == "tab":
                continue  # tabs belong to a bar: they may be re-ordered (swap) but not scattered
            e = els[i]
            xs, ys = self._candidate_axes(e["width"], e["height"])
            if len(ys) == 0:
                continue
            cur = self._reach(e, *pos[i])
            grid = self.zone.score_grid(xs, ys, e["width"], e["height"])
            dist = np.hypot(xs[None, :] - pos[i][0], ys[:, None] - pos[i][1])
            delta = pri[i] * (grid - cur) - self.move_cost * dist / self.H
            order = np.argsort(-delta, axis=None)[:300]
            for flat in order:
                r, c = np.unravel_index(flat, delta.shape)
                d = float(delta[r, c])
                if d < self.min_gain or (best is not None and d <= best[0]):
                    break
                rect = (xs[c], ys[r], e["width"], e["height"])
                if self._free_of_others(rect, pos, els, movable, {i}):
                    best = (d, "move", (i, float(xs[c]), float(ys[r])))
                    break
        # --- swaps
        for a in free:
            if a in moved or pri[a] < self.min_move_priority:
                continue
            ra = self._reach(els[a], *pos[a])
            for b in free:
                if b == a or b in moved or pri[a] - pri[b] < 0.25:
                    continue
                if (els[a].get("type") == "tab") != (els[b].get("type") == "tab"):
                    continue  # tabs only swap with other tabs (re-ordering a bar)
                rb = self._reach(els[b], *pos[b])
                if rb <= ra:
                    continue
                ea, eb = els[a], els[b]
                acx, acy = pos[a][0] + ea["width"] / 2, pos[a][1] + ea["height"] / 2
                bcx, bcy = pos[b][0] + eb["width"] / 2, pos[b][1] + eb["height"] / 2
                nax, nay = self._clamp(ea, bcx, bcy)
                nbx, nby = self._clamp(eb, acx, acy)
                ra2 = self._reach(ea, nax, nay)
                rb2 = self._reach(eb, nbx, nby)
                cost = self.move_cost * (math.hypot(nax - pos[a][0], nay - pos[a][1]) +
                                         math.hypot(nbx - pos[b][0], nby - pos[b][1])) / self.H
                d = pri[a] * (ra2 - ra) + pri[b] * (rb2 - rb) - cost
                if d < self.min_gain or (best is not None and d <= best[0]):
                    continue
                rect_a = (nax, nay, ea["width"], ea["height"])
                rect_b = (nbx, nby, eb["width"], eb["height"])
                if _rects_overlap(rect_a, rect_b, self.gap):
                    continue
                if (self._free_of_others(rect_a, pos, els, movable, {a, b}) and
                        self._free_of_others(rect_b, pos, els, movable, {a, b})):
                    best = (d, "swap", (a, nax, nay, b, nbx, nby))
        return best

    # ------------------------------------------------------------------ public API
    def score_elements(self, elements, priorities, app_category=None) -> list[dict]:
        els = [dict(e) for e in elements]
        self._ensure_ids(els)
        pri = self._resolve_priorities(els, priorities, app_category)
        out = []
        for e, p in zip(els, pri):
            r = self._reach(e)
            out.append({**e, "priority_score": p, "reachability_score": r, "zone": zone_label(r),
                        "mismatch_score": p * (100.0 - r), "movable": is_movable(e)})
        return out

    def optimize_layout(self, elements, priorities, app_category=None,
                        priority_label: str = "frequently used") -> dict:
        """Score every element and recommend moves.

        priorities: a fitted ElementPriorityPredictor (anything with predict_batch) or a list
        of probabilities, one per element. Elements may carry 'locked': True (never moved) or
        'priority': float (manual override).
        """
        els = [dict(e) for e in elements]
        self._ensure_ids(els)
        pri = self._resolve_priorities(els, priorities, app_category)
        n = len(els)
        orig = [(float(e["x"]), float(e["y"])) for e in els]
        pos = [list(p) for p in orig]
        movable = [i for i in range(n) if is_movable(els[i])]
        free = [i for i in movable if not els[i].get("locked")]
        reach_before = [self._reach(els[i], *orig[i]) for i in range(n)]

        moved: dict[int, dict] = {}
        for _ in range(self.max_moves):
            best = self._best_move(els, pri, pos, movable, free, moved)
            if best is None:
                break
            delta, kind, payload = best
            if kind == "move":
                i, x, y = payload
                pos[i] = [x, y]
                moved[i] = {"action": "move", "partner": None}
            else:
                a, ax, ay, b, bx, by = payload
                pos[a] = [ax, ay]
                pos[b] = [bx, by]
                moved[a] = {"action": "swap", "partner": b}
                moved[b] = {"action": "swap", "partner": a}

        optimized, scored = [], []
        for i, e in enumerate(els):
            r_after = self._reach(e, *pos[i])
            base = {**e, "priority_score": pri[i], "movable": i in movable}
            status = ("moved" if i in moved else "fixed" if i not in movable else
                      "locked" if e.get("locked") else
                      "unresolved" if (pri[i] >= self.min_move_priority and
                                       pri[i] * (100 - reach_before[i]) > self.mismatch_threshold) else "ok")
            scored.append({**base, "reachability_score": reach_before[i], "zone": zone_label(reach_before[i]),
                           "mismatch_score": pri[i] * (100.0 - reach_before[i]), "status": status})
            optimized.append({**base, "x": int(round(pos[i][0])), "y": int(round(pos[i][1])),
                              "orig_x": int(round(orig[i][0])), "orig_y": int(round(orig[i][1])),
                              "reachability_score": r_after, "zone": zone_label(r_after),
                              "mismatch_score": pri[i] * (100.0 - r_after), "status": status})

        recs = self._recommendations(els, scored, optimized, moved, priority_label)
        return {"scored_elements": scored, "optimized_elements": optimized,
                "recommendations": recs, "summary": self._summary(scored, optimized, movable)}

    # ------------------------------------------------------------------ reporting
    def _recommendations(self, els, scored, optimized, moved,
                         priority_label: str = "frequently used") -> list[dict]:
        recs = []
        for i, e in enumerate(els):
            s, o = scored[i], optimized[i]
            if i in moved:
                info = moved[i]
                dy = o["y"] - o["orig_y"]
                dx = o["x"] - o["orig_x"]
                where = ("down" if dy > 0 else "up") if abs(dy) >= abs(dx) else ("right" if dx > 0 else "left")
                text = (f"Move '{e['label']}' {where} ({dx:+d}px, {dy:+d}px): reachability "
                        f"{s['reachability_score']:.0f} -> {o['reachability_score']:.0f} "
                        f"({s['zone']} -> {o['zone']} zone)")
                if info["action"] == "swap":
                    text += f"; swaps places with '{els[info['partner']]['label']}'"
                recs.append({"element_id": e["id"], "label": e["label"], "action": info["action"],
                             "suggestion": text, "from": {"x": o["orig_x"], "y": o["orig_y"]},
                             "to": {"x": o["x"], "y": o["y"]},
                             "reach_before": s["reachability_score"], "reach_after": o["reachability_score"],
                             "priority": s["priority_score"],
                             "partner": els[info["partner"]]["label"] if info["partner"] is not None else None})
            elif s["status"] == "unresolved":
                recs.append({"element_id": e["id"], "label": e["label"], "action": "unresolved",
                             "suggestion": (f"'{e['label']}' ranks as {priority_label} "
                                            f"({s['priority_score'] * 100:.0f}%) but sits in the {s['zone']} zone "
                                            f"({s['reachability_score']:.0f}/100) and no better spot was found; "
                                            "consider a bottom sheet, gesture, or moving its whole bar."),
                             "from": {"x": o["orig_x"], "y": o["orig_y"]}, "to": None,
                             "reach_before": s["reachability_score"], "reach_after": s["reachability_score"],
                             "priority": s["priority_score"], "partner": None})
        recs.sort(key=lambda r: r["priority"] * (100 - r["reach_before"]), reverse=True)
        return recs

    @staticmethod
    def _summary(scored, optimized, movable) -> dict:
        def mean(vals):
            return float(np.mean(vals)) if vals else 0.0

        mov = movable
        freq = [i for i in mov if scored[i]["priority_score"] >= 0.5]
        rare = [i for i in mov if scored[i]["priority_score"] < 0.5]
        b = [scored[i]["reachability_score"] for i in mov]
        a = [optimized[i]["reachability_score"] for i in mov]

        def easy(lst, which):
            return 100.0 * mean([1.0 if which[i]["reachability_score"] >= EASY_THRESHOLD else 0.0 for i in lst])

        return {
            "n_elements": len(scored), "n_movable": len(mov), "n_moved": sum(1 for s in scored if s["status"] == "moved"),
            "n_unresolved": sum(1 for s in scored if s["status"] == "unresolved"),
            "mean_reach_before": mean(b), "mean_reach_after": mean(a),
            "freq_mean_reach_before": mean([scored[i]["reachability_score"] for i in freq]),
            "freq_mean_reach_after": mean([optimized[i]["reachability_score"] for i in freq]),
            "rare_mean_reach_before": mean([scored[i]["reachability_score"] for i in rare]),
            "rare_mean_reach_after": mean([optimized[i]["reachability_score"] for i in rare]),
            "freq_pct_easy_before": easy(freq, scored), "freq_pct_easy_after": easy(freq, optimized),
            "objective_before": float(sum(scored[i]["priority_score"] * scored[i]["reachability_score"] for i in mov)),
            "objective_after": float(sum(optimized[i]["priority_score"] * optimized[i]["reachability_score"] for i in mov)),
        }
