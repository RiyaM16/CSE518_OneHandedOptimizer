"""Backend configuration."""
from src.paths import FRONTEND_DIR

MAX_CONTENT_LENGTH = 12 * 1024 * 1024  # 12 MB request bodies (screenshots arrive as data URLs)
HOST = "127.0.0.1"
PORT = 5000
