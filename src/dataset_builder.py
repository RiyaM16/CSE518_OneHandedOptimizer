"""Builds the datasets shipped with the project."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .paths import DATA_DIR, EVALUATION_DATA, TRAINING_DATA

BASE_W, BASE_H = 1080, 2400
DEVICES = {"pixel": (1080, 2400), "iphone": (1179, 2556), "compact": (720, 1600)}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "el"


def E(label, typ, x, y, w, h, freq):
    """Element authored on the 1080x2400 reference screen."""
    return dict(label=label, type=typ, x=x, y=y, width=w, height=h, frequent=int(freq))


def nav(items, y=2230, h=130):
    """Bottom navigation bar: items = [(label, frequent), ...]."""
    n = len(items)
    w = BASE_W / n
    return [E(lbl, "tab", round(i * w + w * 0.1), y, round(w * 0.8), h, f) for i, (lbl, f) in enumerate(items)]


def tabs_row(items, y, h=110):
    n = len(items)
    w = BASE_W / n
    return [E(lbl, "tab", round(i * w + 10), y, round(w - 20), h, f) for i, (lbl, f) in enumerate(items)]


# --------------------------------------------------------------------------- evaluation apps
def _eval_specs():
    return [
        dict(app="gmail", screen="inbox", category="email", device="pixel", hand="right", elements=[
            E("Navigation menu", "icon", 50, 150, 90, 80, 0),
            E("Search in mail", "input", 160, 140, 700, 100, 1),
            E("Account", "icon", 900, 140, 110, 110, 0),
            E("Inbox list", "list", 0, 300, 1080, 1650, 1),
            E("Compose", "button", 770, 1960, 270, 140, 1),
            *nav([("Mail", 1), ("Meet", 0)]),
        ]),
        dict(app="twitter_x", screen="home", category="social", device="pixel", hand="right", elements=[
            E("Profile", "icon", 40, 140, 100, 100, 0),
            E("For you", "tab", 180, 270, 330, 90, 1),
            E("Following", "tab", 570, 270, 330, 90, 1),
            E("Feed", "list", 0, 380, 1080, 1750, 1),
            E("Reply", "icon", 50, 1700, 160, 90, 0),
            E("Repost", "icon", 300, 1700, 160, 90, 0),
            E("Like", "icon", 550, 1700, 160, 90, 1),
            E("Share", "icon", 850, 1700, 160, 90, 0),
            E("New post", "button", 800, 1990, 230, 140, 1),
            *nav([("Home", 1), ("Search", 1), ("Notifications", 1), ("Messages", 0)]),
        ]),
        dict(app="instagram", screen="feed", category="social", device="iphone", hand="right", elements=[
            E("Create", "icon", 40, 140, 100, 100, 0),
            E("Notifications", "icon", 780, 140, 110, 110, 1),
            E("Messages", "icon", 910, 140, 110, 110, 1),
            E("Stories", "list", 0, 270, 1080, 250, 1),
            E("Feed", "list", 0, 540, 1080, 1600, 1),
            E("Like", "icon", 40, 1700, 110, 100, 1),
            E("Comment", "icon", 170, 1700, 110, 100, 1),
            E("Share", "icon", 300, 1700, 110, 100, 0),
            E("Save", "icon", 930, 1700, 110, 100, 0),
            *nav([("Home", 1), ("Search", 1), ("Reels", 1), ("Shop", 0), ("Profile", 0)]),
        ]),
        dict(app="facebook", screen="home", category="social", device="compact", hand="right", elements=[
            E("Facebook logo", "text", 40, 140, 420, 100, 0),
            E("Search", "icon", 780, 140, 100, 100, 1),
            E("Messenger", "icon", 910, 140, 110, 110, 1),
            *tabs_row([("Home", 1), ("Friends", 0), ("Video", 1), ("Notifications", 1), ("Menu", 0)], 290),
            E("What's on your mind", "input", 40, 430, 1000, 120, 1),
            E("Feed", "list", 0, 570, 1080, 1550, 1),
            E("Like", "button", 40, 1850, 300, 100, 1),
            E("Comment", "button", 390, 1850, 300, 100, 1),
            E("Share", "button", 740, 1850, 300, 100, 0),
        ]),
        dict(app="uber", screen="home", category="transport", device="pixel", hand="right", elements=[
            E("Menu", "icon", 40, 150, 100, 100, 0),
            E("Map", "image", 0, 0, 1080, 1500, 1),
            E("Where to?", "input", 40, 1560, 1000, 140, 1),
            E("Home shortcut", "button", 40, 1740, 480, 130, 1),
            E("Work shortcut", "button", 560, 1740, 480, 130, 0),
            E("Ride options", "list", 0, 1900, 1080, 280, 1),
            *nav([("Home", 1), ("Services", 0), ("Activity", 0), ("Account", 0)]),
        ]),
        dict(app="google_maps", screen="explore", category="maps", device="pixel", hand="right", elements=[
            E("Map", "image", 0, 0, 1080, 2200, 1),
            E("Search here", "input", 40, 150, 1000, 130, 1),
            E("Restaurants", "button", 40, 310, 320, 90, 1),
            E("Gas", "button", 390, 310, 200, 90, 0),
            E("Groceries", "button", 620, 310, 260, 90, 0),
            E("Layers", "icon", 910, 430, 120, 120, 0),
            E("Directions", "button", 870, 1650, 160, 160, 1),
            E("My location", "icon", 870, 1850, 160, 160, 1),
            *nav([("Explore", 1), ("Go", 1), ("Saved", 0), ("Contribute", 0), ("Updates", 0)]),
        ]),
        dict(app="apple_maps", screen="home", category="maps", device="iphone", hand="left", elements=[
            E("Map", "image", 0, 0, 1080, 2400, 1),
            E("Map options", "icon", 910, 150, 120, 120, 0),
            E("My location", "icon", 910, 300, 120, 120, 1),
            E("Search Maps", "input", 40, 1650, 1000, 140, 1),
            E("Home", "button", 40, 1830, 300, 130, 1),
            E("Work", "button", 380, 1830, 300, 130, 0),
            E("Add favorite", "button", 720, 1830, 300, 130, 0),
            E("Recents", "list", 0, 2000, 1080, 300, 1),
        ]),
        dict(app="spotify", screen="home", category="music", device="pixel", hand="right", elements=[
            E("Profile", "icon", 40, 150, 100, 100, 0),
            E("Music filter", "button", 170, 150, 200, 100, 0),
            E("Podcasts filter", "button", 390, 150, 260, 100, 0),
            E("Settings", "icon", 920, 150, 100, 100, 0),
            E("Home content", "list", 0, 300, 1080, 1600, 1),
            E("Now playing", "button", 24, 1980, 820, 170, 1),
            E("Play", "icon", 880, 2005, 120, 120, 1),
            *nav([("Home", 1), ("Search", 1), ("Your Library", 1)]),
        ]),
        dict(app="youtube", screen="home", category="video", device="pixel", hand="right", elements=[
            E("YouTube logo", "text", 40, 150, 300, 100, 0),
            E("Cast", "icon", 600, 150, 100, 100, 0),
            E("Notifications", "icon", 730, 150, 100, 100, 0),
            E("Search", "icon", 880, 150, 100, 100, 1),
            E("All", "button", 40, 290, 140, 90, 1),
            E("Music", "button", 200, 290, 200, 90, 0),
            E("Gaming", "button", 420, 290, 220, 90, 0),
            E("Live", "button", 660, 290, 160, 90, 0),
            E("Feed", "list", 0, 420, 1080, 1700, 1),
            *nav([("Home", 1), ("Shorts", 1), ("Create", 0), ("Subscriptions", 1), ("Library", 0)]),
        ]),
        dict(app="reddit", screen="home", category="social", device="pixel", hand="right", elements=[
            E("Menu", "icon", 40, 150, 100, 100, 0),
            E("Home feed", "button", 180, 150, 500, 100, 1),
            E("Search", "icon", 780, 150, 100, 100, 1),
            E("Profile", "icon", 920, 150, 100, 100, 0),
            E("Posts", "list", 0, 300, 1080, 1650, 1),
            E("Upvote", "icon", 60, 1800, 130, 100, 1),
            E("Downvote", "icon", 230, 1800, 130, 100, 0),
            E("Comment", "icon", 420, 1800, 200, 100, 1),
            E("Share", "icon", 800, 1800, 200, 100, 0),
            *nav([("Home", 1), ("Communities", 0), ("Create", 0), ("Chat", 0), ("Inbox", 1)]),
        ]),
        dict(app="chase", screen="accounts", category="banking", device="pixel", hand="right", elements=[
            E("Help", "icon", 770, 150, 120, 120, 0),
            E("Settings", "icon", 920, 150, 120, 120, 0),
            E("Greeting", "text", 40, 300, 700, 120, 0),
            E("Pay bills", "button", 40, 650, 480, 140, 1),
            E("Deposit", "button", 560, 650, 480, 140, 0),
            E("Transfer", "button", 40, 820, 480, 140, 1),
            E("Zelle", "button", 560, 820, 480, 140, 0),
            E("Accounts list", "list", 0, 1000, 1080, 1100, 1),
            *nav([("Accounts", 1), ("Pay & transfer", 1), ("Plan & track", 0), ("Benefits & perks", 0), ("More", 0)]),
        ]),
        dict(app="paypal", screen="home", category="banking", device="iphone", hand="right", elements=[
            E("Profile", "icon", 40, 150, 100, 100, 0),
            E("Notifications", "icon", 920, 150, 100, 100, 0),
            E("Balance", "text", 40, 300, 1000, 260, 0),
            E("Send", "button", 40, 700, 480, 150, 1),
            E("Request", "button", 560, 700, 480, 150, 0),
            E("Add money", "button", 40, 880, 480, 150, 0),
            E("Withdraw", "button", 560, 880, 480, 150, 0),
            E("Activity list", "list", 0, 1080, 1080, 1050, 1),
            *nav([("Home", 1), ("Activity", 1), ("Wallet", 0), ("Settings", 0)]),
        ]),
        dict(app="whatsapp", screen="chats", category="messaging", device="pixel", hand="right", elements=[
            E("WhatsApp title", "text", 40, 150, 500, 100, 0),
            E("Camera", "icon", 700, 150, 100, 100, 0),
            E("Search", "icon", 820, 150, 100, 100, 1),
            E("Menu", "icon", 940, 150, 100, 100, 0),
            E("Chats", "tab", 40, 290, 320, 100, 1),
            E("Updates", "tab", 380, 290, 320, 100, 0),
            E("Calls", "tab", 720, 290, 320, 100, 0),
            E("Chat list", "list", 0, 420, 1080, 1700, 1),
            E("New chat", "button", 790, 1980, 250, 150, 1),
        ]),
        dict(app="telegram", screen="chats", category="messaging", device="compact", hand="left", elements=[
            E("Menu", "icon", 40, 150, 100, 100, 0),
            E("Telegram title", "text", 170, 150, 500, 100, 0),
            E("Search", "icon", 900, 150, 100, 100, 1),
            E("All chats", "tab", 40, 290, 300, 90, 1),
            E("Unread", "tab", 360, 290, 300, 90, 0),
            E("Work folder", "tab", 680, 290, 300, 90, 0),
            E("Chat list", "list", 0, 420, 1080, 1700, 1),
            E("Compose", "button", 830, 1990, 200, 200, 1),
        ]),
        dict(app="todoist", screen="today", category="productivity", device="pixel", hand="right", elements=[
            E("Menu", "icon", 40, 150, 100, 100, 0),
            E("Today title", "text", 170, 150, 400, 100, 0),
            E("More options", "icon", 920, 150, 100, 100, 0),
            E("Task list", "list", 0, 300, 1080, 1650, 1),
            E("Add task", "button", 830, 1980, 210, 210, 1),
            *nav([("Today", 1), ("Upcoming", 0), ("Search", 1), ("Browse", 0)]),
        ]),
        dict(app="notion", screen="page", category="productivity", device="iphone", hand="left", elements=[
            E("Sidebar", "icon", 40, 150, 100, 100, 0),
            E("Share", "button", 730, 150, 150, 100, 0),
            E("Updates", "icon", 910, 150, 100, 100, 0),
            E("Page content", "list", 0, 300, 1080, 1650, 1),
            E("New page", "button", 840, 1990, 200, 200, 1),
            *nav([("Home", 1), ("Search", 1), ("Inbox", 0), ("Create", 1)]),
        ]),
        dict(app="amazon", screen="product", category="shopping", device="pixel", hand="right", elements=[
            E("Back", "icon", 30, 150, 100, 100, 0),
            E("Search", "input", 150, 140, 600, 110, 1),
            E("Cart", "icon", 790, 150, 110, 110, 1),
            E("Share", "icon", 920, 150, 100, 100, 0),
            E("Product image", "image", 0, 300, 1080, 900, 1),
            E("Product title", "text", 40, 1250, 860, 200, 0),
            E("Wishlist", "icon", 940, 1250, 100, 100, 0),
            E("Add to Cart", "button", 40, 1700, 1000, 140, 1),
            E("Buy now", "button", 40, 1870, 1000, 140, 1),
            E("Reviews", "tab", 40, 2060, 480, 100, 0),
            E("Questions", "tab", 560, 2060, 480, 100, 0),
        ]),
        dict(app="netflix", screen="home", category="video", device="iphone", hand="right", elements=[
            E("Cast", "icon", 660, 150, 100, 100, 0),
            E("Search", "icon", 780, 150, 100, 100, 1),
            E("Profile", "icon", 920, 150, 100, 100, 0),
            E("TV Shows", "button", 40, 290, 260, 90, 0),
            E("Movies", "button", 320, 290, 220, 90, 0),
            E("Categories", "button", 560, 290, 280, 90, 0),
            E("Hero banner", "image", 0, 420, 1080, 950, 1),
            E("Play", "button", 40, 1280, 480, 130, 1),
            E("My List", "button", 560, 1280, 480, 130, 0),
            E("Content rows", "list", 0, 1450, 1080, 700, 1),
            *nav([("Home", 1), ("New & Hot", 0), ("My Netflix", 0)]),
        ]),
    ]


def _scale(el, sx, sy):
    out = dict(el)
    out["x"] = int(round(el["x"] * sx))
    out["y"] = int(round(el["y"] * sy))
    out["width"] = max(1, int(round(el["width"] * sx)))
    out["height"] = max(1, int(round(el["height"] * sy)))
    return out


def _unique_ids(elements):
    seen = {}
    for e in elements:
        base = _slug(e["label"])
        n = seen.get(base, 0)
        seen[base] = n + 1
        e["id"] = base if n == 0 else f"{base}_{n + 1}"
    return elements


def build_evaluation_data():
    items = []
    for spec in _eval_specs():
        W, H = DEVICES[spec["device"]]
        els = _unique_ids([_scale(e, W / BASE_W, H / BASE_H) for e in spec["elements"]])
        items.append({
            "app": spec["app"],
            "screen": spec["screen"],
            "screenshot": None,
            "app_category": spec["category"],
            "device": {"width": W, "height": H, "hand": spec["hand"]},
            "elements": els,
        })
    return items


# --------------------------------------------------------------------------- training data
BOTTOM_NAV = {"Home": .95, "Search": .85, "Inbox": .7, "Feed": .8, "Messages": .55, "Notifications": .55,
              "Profile": .2, "Library": .5, "Settings": .05, "More": .1, "Account": .15, "Activity": .35,
              "Explore": .8, "Saved": .25, "Updates": .2, "Orders": .4, "Wallet": .3}
FAB = {"Compose": .9, "New post": .9, "Add task": .9, "New chat": .9, "Create": .8, "New page": .85, "Add": .8}
TOP_ICON = {"Search": .85, "Menu": .2, "Notifications": .5, "Settings": .07, "Profile": .15, "Cart": .6,
            "Cast": .1, "Help": .05, "Share": .25, "Filter": .4, "Messages": .6, "More options": .1}
ACTION = {"Like": .92, "Comment": .8, "Reply": .85, "Share": .3, "Save": .25, "Send": .9, "Upvote": .9,
          "Downvote": .35, "Bookmark": .2}
TOP_TAB = {"For you": .9, "Following": .75, "Chats": .9, "Updates": .2, "Calls": .15, "Friends": .3,
           "Video": .55, "All": .85, "Archived": .1, "Starred": .15}
CTA = {"Pay": .9, "Send money": .9, "Book": .9, "Add to cart": .92, "Buy now": .9, "Play": .9, "Continue": .85}
SECONDARY = {"Request": .3, "Schedule": .3, "Deposit": .35, "Add money": .3, "Details": .2, "Learn more": .1,
             "Withdraw": .2, "Redeem": .15}
CATEGORIES = ["email", "social", "maps", "music", "video", "banking", "messaging", "productivity",
              "shopping", "transport"]
LABEL_NOISE = 0.07


def _truth(rng, p):
    label = 1 if p > 0.5 else 0
    if rng.random() < LABEL_NOISE:
        label = 1 - label
    return label


def _gen_screen(rng, idx):
    W, H = rng.choice(list(DEVICES.values()))
    cat = rng.choice(CATEGORIES)
    items = []  # (label, type, xf, yf, wf, hf, p)

    def add(label, typ, xf, yf, wf, hf, p):
        items.append((label, typ, xf, yf, wf, hf, p))

    add("Content", "list", 0.0, 0.14 + rng.uniform(-.02, .02), 1.0, 0.68, 0.9)

    if rng.random() < 0.8:  # bottom navigation
        labels = rng.sample(list(BOTTOM_NAV), rng.randint(3, 5))
        n = len(labels)
        for i, lb in enumerate(labels):
            add(lb, "tab", i / n + 0.01, 0.93 + rng.uniform(-.008, .004), 1 / n - 0.02, 0.055, BOTTOM_NAV[lb])
    if rng.random() < 0.45:  # floating action button
        lb = rng.choice(list(FAB))
        r = rng.random()
        if r < 0.7:
            add(lb, "button", 0.76 + rng.uniform(-.03, .03), 0.82 + rng.uniform(-.03, .04), 0.2, 0.06, FAB[lb])
        elif r < 0.85:
            add(lb, "button", 0.82, 0.045 + rng.uniform(0, .02), 0.15, 0.04, FAB[lb] - .1)
        else:
            add(lb, "button", 0.04, 0.82 + rng.uniform(-.02, .03), 0.2, 0.06, FAB[lb] - .1)
    if rng.random() < 0.85:  # top bar icons
        labels = rng.sample(list(TOP_ICON), rng.randint(2, 4))
        for i, lb in enumerate(labels):
            add(lb, "icon", 0.97 - (i + 1) * 0.11, 0.045 + rng.uniform(-.005, .01), 0.09, 0.04, TOP_ICON[lb])
    if rng.random() < 0.5:  # search input top (70%) or bottom (30%)
        top = rng.random() < 0.7
        add("Search", "input", 0.04, 0.06 if top else 0.74 + rng.uniform(-.02, .02), 0.7 if top else 0.92,
            0.04, 0.85 if top else 0.8)
    if rng.random() < 0.3:  # top tabs
        labels = rng.sample(list(TOP_TAB), rng.randint(2, 4))
        n = len(labels)
        for i, lb in enumerate(labels):
            add(lb, "tab", i / n + 0.01, 0.105 + rng.uniform(-.01, .01), 1 / n - 0.02, 0.04, TOP_TAB[lb])
    if rng.random() < 0.45:  # action row
        labels = rng.sample(list(ACTION), rng.randint(2, 4))
        y = rng.uniform(0.5, 0.78)
        for i, lb in enumerate(labels):
            add(lb, "icon", 0.05 + i * 0.2, y, 0.15, 0.04, ACTION[lb])
    if rng.random() < 0.35:  # primary CTA + optional secondary
        lb = rng.choice(list(CTA))
        y = rng.uniform(0.6, 0.85)
        add(lb, "button", 0.04, y, 0.92, 0.055, CTA[lb])
        if rng.random() < 0.5:
            sb = rng.choice(list(SECONDARY))
            add(sb, "button", 0.04, y - 0.075, 0.45, 0.05, SECONDARY[sb])

    elements, labels = [], []
    seen = {}
    for lb, typ, xf, yf, wf, hf, p in items:
        base = _slug(lb)
        seen[base] = seen.get(base, 0) + 1
        el = {
            "id": base if seen[base] == 1 else f"{base}_{seen[base]}",
            "label": lb, "type": typ,
            "x": int(max(0, xf) * W), "y": int(max(0, yf) * H),
            "width": int(min(wf, 1.0) * W), "height": int(hf * H),
        }
        el["x"] = min(el["x"], W - el["width"])
        el["y"] = min(el["y"], H - el["height"])
        elements.append(el)
        labels.append(_truth(rng, p))
    return {"app": f"synthetic_{idx:02d}", "screenshot_height": H, "screenshot_width": W,
            "app_category": cat, "elements": elements, "labels": labels}


def build_training_data(n_screens: int = 60, seed: int = 7):
    rng = random.Random(seed)
    return [_gen_screen(rng, i) for i in range(n_screens)]


# --------------------------------------------------------------------------- helpers
def eval_item_to_labeled(item: dict) -> dict:
    """Convert an evaluation_data item into the predictor's labeled format."""
    return {
        "app": item["app"],
        "screenshot_height": item["device"]["height"],
        "screenshot_width": item["device"]["width"],
        "app_category": item.get("app_category"),
        "elements": item["elements"],
        "labels": [int(e["frequent"]) for e in item["elements"]],
    }


def build_all(data_dir: Path | str = DATA_DIR) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "training_data.json").write_text(json.dumps(build_training_data(), indent=1))
    (data_dir / "evaluation_data.json").write_text(json.dumps(build_evaluation_data(), indent=1))


def load_json(path):
    return json.loads(Path(path).read_text())


def ensure_datasets() -> None:
    if not (TRAINING_DATA.exists() and EVALUATION_DATA.exists()):
        build_all(DATA_DIR)


if __name__ == "__main__":
    build_all()
    print("datasets written to", DATA_DIR)
