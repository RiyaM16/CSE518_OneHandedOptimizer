"""ML model that predicts whether a UI element is 'frequently' or 'rarely' used."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

FEATURE_NAMES = [
    "x", "y", "width", "height", "aspect_ratio",
    "position_score", "type_score", "size_score", "category_score",
]

TYPE_SCORES = {"button": 0.8, "input": 0.6, "text": 0.3, "icon": 0.7,
               "tab": 0.85, "list": 0.5, "image": 0.3, "toggle": 0.5}

FREQUENT_KEYWORDS = ["compose", "send", "post", "like", "comment", "search", "home",
                     "inbox", "chat", "cart", "play", "add to cart", "buy"]
RARE_KEYWORDS = ["settings", "help", "about", "archive", "trash", "logout", "log out",
                 "cast", "menu", "more", "support"]

# Category-specific keyword overrides (checked before the global lists)
CATEGORY_KEYWORDS = {
    "email": {"frequent": ["compose", "reply", "inbox", "mail"], "rare": ["spam", "label", "archive"]},
    "social": {"frequent": ["like", "comment", "for you", "following", "upvote", "feed"],
               "rare": ["share", "save", "downvote", "communities"]},
    "maps": {"frequent": ["search", "directions", "my location", "explore"],
             "rare": ["layers", "map options", "contribute"]},
    "banking": {"frequent": ["pay", "transfer", "accounts"], "rare": ["benefits", "plan", "deposit"]},
    "messaging": {"frequent": ["chats", "new chat", "compose", "all chats"], "rare": ["calls", "updates"]},
}


class ElementPriorityPredictor:
    """Gradient-boosted classifier; output is P(element is frequently used)."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1,
                 random_state: int = 42):
        self._params = dict(n_estimators=n_estimators, max_depth=max_depth,
                            learning_rate=learning_rate, subsample=0.8, random_state=random_state)
        self.model = GradientBoostingClassifier(**self._params)
        self.scaler = StandardScaler()
        self.is_trained = False

    # ------------------------------------------------------------------ features
    def get_category_score(self, label: str, app_category: str | None = None) -> float:
        """Heuristic keyword score: 0.9 frequent, 0.1 rare, 0.5 unknown."""
        label_lower = (label or "").lower()
        cat = CATEGORY_KEYWORDS.get((app_category or "").lower())
        if cat:
            if any(kw in label_lower for kw in cat["frequent"]):
                return 0.9
            if any(kw in label_lower for kw in cat["rare"]):
                return 0.1
        if any(kw in label_lower for kw in FREQUENT_KEYWORDS):
            return 0.9
        if any(kw in label_lower for kw in RARE_KEYWORDS):
            return 0.1
        return 0.5

    def extract_features(self, element: dict, screenshot_height: float, screenshot_width: float,
                         app_category: str | None = None) -> np.ndarray:
        x = element["x"] / screenshot_width
        y = element["y"] / screenshot_height
        w = element["width"] / screenshot_width
        h = element["height"] / screenshot_height
        position_score = float(np.clip(1.0 - (y + h / 2.0), 0.0, 1.0))  # bottom = 1, top = 0
        type_score = TYPE_SCORES.get(element.get("type", "text"), 0.5)
        size_score = min(w * h * 100.0, 1.0)
        category_score = self.get_category_score(element.get("label", ""), app_category)
        aspect_ratio = w * screenshot_width / (h * screenshot_height + 1e-3)  # true pixel aspect
        return np.array([x, y, w, h, aspect_ratio, position_score, type_score, size_score,
                         category_score], dtype=float)

    def _build_xy(self, labeled_data):
        X, y, groups = [], [], []
        for gi, item in enumerate(labeled_data):
            if len(item["elements"]) != len(item["labels"]):
                raise ValueError(f"elements/labels length mismatch in item {item.get('app', gi)}")
            for element, label in zip(item["elements"], item["labels"]):
                X.append(self.extract_features(element, item["screenshot_height"],
                                               item["screenshot_width"], item.get("app_category")))
                y.append(int(label))
                groups.append(item.get("group", gi))
        return np.array(X), np.array(y), np.asarray(groups)

    # ------------------------------------------------------------------ training
    def train(self, labeled_data, balance_classes: bool = False) -> "ElementPriorityPredictor":
        """labeled_data: list of {elements, labels(0/1), screenshot_height, screenshot_width, app_category}."""
        X, y, _ = self._build_xy(labeled_data)
        if len(set(y.tolist())) < 2:
            raise ValueError("training data must contain both frequent and rare examples")
        self.model = GradientBoostingClassifier(**self._params)
        weights = compute_sample_weight("balanced", y) if balance_classes else None
        self.model.fit(self.scaler.fit_transform(X), y, sample_weight=weights)
        self.is_trained = True
        return self

    @staticmethod
    def _metrics(y_true, y_pred) -> dict:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                     pos_label=1, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p),
                "recall": float(r), "f1": float(f), "confusion_matrix": cm.tolist(),
                "n": int(len(y_true))}

    def evaluate(self, labeled_data, element_filter=None) -> dict:
        """Metrics on labeled data. element_filter(element)->bool restricts which elements count."""
        self._require_trained()
        X, y, _ = self._build_xy(labeled_data)
        if element_filter is not None:
            keep = np.array([element_filter(e) for it in labeled_data for e in it["elements"]])
            X, y = X[keep], y[keep]
        pred = self.model.predict(self.scaler.transform(X))
        return self._metrics(y, pred)

    def cross_validate(self, labeled_data, n_splits: int = 5, balance_classes: bool = False) -> dict:
        """Group-wise CV (all elements of one screenshot stay in the same fold)."""
        X, y, groups = self._build_xy(labeled_data)
        n_splits = min(n_splits, len(set(groups.tolist())))
        preds = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            scaler = StandardScaler().fit(X[tr])
            weights = compute_sample_weight("balanced", y[tr]) if balance_classes else None
            model = GradientBoostingClassifier(**self._params).fit(
                scaler.transform(X[tr]), y[tr], sample_weight=weights)
            preds[te] = model.predict(scaler.transform(X[te]))
        out = self._metrics(y, preds)
        out["n_splits"] = n_splits
        return out

    def feature_importance(self) -> dict:
        self._require_trained()
        return dict(zip(FEATURE_NAMES, [float(v) for v in self.model.feature_importances_]))

    # ------------------------------------------------------------------ inference
    def _require_trained(self):
        if not self.is_trained:
            raise RuntimeError("predictor is not trained; call train() or load() first")

    def predict_priority(self, element, screenshot_height, screenshot_width, app_category=None) -> float:
        """Probability (0-1) that the element is frequently used."""
        return float(self.predict_batch([element], screenshot_height, screenshot_width, app_category)[0])

    def predict_batch(self, elements, screenshot_height, screenshot_width, app_category=None) -> np.ndarray:
        self._require_trained()
        if not elements:
            return np.array([])
        X = np.array([self.extract_features(e, screenshot_height, screenshot_width, app_category)
                      for e in elements])
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]

    # ------------------------------------------------------------------ persistence
    def save(self, model_dir) -> None:
        self._require_trained()
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_dir / "priority_predictor.pkl")
        joblib.dump(self.scaler, model_dir / "scaler.pkl")

    @classmethod
    def load(cls, model_dir) -> "ElementPriorityPredictor":
        model_dir = Path(model_dir)
        obj = cls()
        obj.model = joblib.load(model_dir / "priority_predictor.pkl")
        obj.scaler = joblib.load(model_dir / "scaler.pkl")
        obj.is_trained = True
        return obj
