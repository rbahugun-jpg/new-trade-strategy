"""
Flask server: runs the screener in a background thread and serves JSON to the dashboard.
"""

import json
import logging
import os
import threading
import time
from datetime import datetime

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

from screener import load_config, run_screen

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("server")

app = Flask(__name__, static_folder=".")
CORS(app)

_config = load_config()

_state = {
    "stocks": [],
    "last_run": None,
    "running": False,
    "error": None,
    "run_count": 0,
}
_lock = threading.Lock()


def _screening_loop():
    interval = _config["screening"]["refresh_interval_seconds"]
    while True:
        with _lock:
            _state["running"] = True
            _state["error"] = None

        start = time.time()
        try:
            stocks = run_screen(_config)
            elapsed = round(time.time() - start, 1)
            with _lock:
                _state["stocks"] = stocks
                _state["last_run"] = datetime.now().isoformat()
                _state["running"] = False
                _state["run_count"] += 1
                _state["last_elapsed"] = elapsed
            logger.info(f"Screen #{_state['run_count']} done in {elapsed}s — {len(stocks)} picks")
        except Exception as e:
            logger.error(f"Screener error: {e}", exc_info=True)
            with _lock:
                _state["error"] = str(e)
                _state["running"] = False

        sleep_remaining = max(0, interval - (time.time() - start))
        time.sleep(sleep_remaining)


@app.route("/api/stocks")
def api_stocks():
    with _lock:
        return jsonify({
            "stocks": _state["stocks"],
            "last_run": _state["last_run"],
            "running": _state["running"],
            "error": _state["error"],
            "count": len(_state["stocks"]),
            "run_count": _state["run_count"],
        })


@app.route("/api/config")
def api_config():
    return jsonify(_config)


@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(".", filename)


if __name__ == "__main__":
    bg = threading.Thread(target=_screening_loop, daemon=True, name="screener")
    bg.start()

    host = _config.get("server", {}).get("host", "0.0.0.0")
    port = _config.get("server", {}).get("port", 5000)
    logger.info(f"Dashboard: http://localhost:{port}")
    logger.info("First screen may take 2-5 minutes. Dashboard will update when ready.")
    app.run(host=host, port=port, debug=False, threaded=True)
