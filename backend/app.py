"""Flask server: `python main.py serve`"""
from __future__ import annotations

from flask import Flask, send_from_directory

from src.ui_analyzer import UIAnalyzer

from . import config
from .routes import bp


def create_app(analyzer: UIAnalyzer | None = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.extensions["analyzer"] = analyzer or UIAnalyzer()
    app.register_blueprint(bp)

    @app.get("/")
    def index():
        return send_from_directory(config.FRONTEND_DIR, "index.html")

    @app.get("/<path:filename>")
    def static_files(filename):
        return send_from_directory(config.FRONTEND_DIR, filename)

    @app.errorhandler(413)
    def too_large(_e):
        return {"error": "request too large (max 12 MB)"}, 413

    return app


if __name__ == "__main__":
    create_app().run(host=config.HOST, port=config.PORT, debug=False)
