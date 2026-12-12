#!/usr/bin/env python3
"""MiniMax-H3 Studio — Flask web interface for local FL2VA generation."""
from __future__ import annotations

import logging
import os
import threading
import time
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from management.settings import OUTPUT_DIR
from studio.turbo_lora_runtime import generate_video_with_turbo_lora as generate_video
from studio.memory import host_memory_snapshot

HOST = os.getenv("H3_HOST", "127.0.0.1")
PORT = int(os.getenv("H3_PORT", "7862"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256_000


class GenerationManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.worker = None
        self.state = {
            "state": "idle", "message": "Engine standing by", "percent": 0,
            "elapsed": 0, "result": None, "error": None,
        }
        self.started = 0.0
        self.telemetry_stop = threading.Event()
        self.telemetry_thread = None

    def snapshot(self):
        with self.lock:
            result = dict(self.state)
            if result["state"] == "running":
                result["elapsed"] = time.perf_counter() - self.started
            return result

    def update(self, event):
        with self.lock:
            self.state.update(event)
            if event.get("stage") == "complete":
                self.state["state"] = "complete"
                self.state["result"] = event.get("result")
            elif event.get("stage") == "memory":
                self.state["memory"] = event.get("memory")
                self.state["cuda"] = event.get("cuda")
            elif event.get("step") is not None:
                self.state["step"] = event["step"]
                self.state["steps"] = event.get("steps")

    def start(self, payload):
        with self.lock:
            if self.state["state"] == "running":
                raise RuntimeError("A generation is already running.")
            self.cancel_event = threading.Event()
            self.telemetry_stop = threading.Event()
            self.telemetry_thread = threading.Thread(
                target=self._sample_telemetry, daemon=True, name="H3-Telemetry"
            )
            self.telemetry_thread.start()
            self.started = time.perf_counter()
            steps = payload.get("steps", 8)
            self.state = {
                "state": "running", "message": "Starting local generation",
                "percent": 0, "elapsed": 0, "result": None, "error": None,
                "step": 1, "steps": steps,
                "block": 0, "blocks": 50,
                "completed_blocks": 0,
                "total_blocks": int(steps) * 50,
                "eta_seconds": None,
            }
            self.worker = threading.Thread(
                target=self._run, args=(dict(payload),), daemon=True,
                name="H3-Generation",
            )
            self.worker.start()

    def _run(self, payload):
        try:
            result = generate_video(payload, self.cancel_event, self.update)
            with self.lock:
                self.state.update({
                    "state": "complete",
                    "message": "Generation complete — MP4 includes stereo audio",
                    "percent": 100, "result": result,
                    "elapsed": time.perf_counter() - self.started,
                })
        except InterruptedError as exc:
            with self.lock:
                self.state.update({
                    "state": "cancelled", "message": str(exc), "percent": 0,
                    "elapsed": time.perf_counter() - self.started,
                })
        except Exception as exc:
            with self.lock:
                self.state.update({
                    "state": "error", "message": "Generation failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed": time.perf_counter() - self.started,
                })
        finally:
            self.telemetry_stop.set()

    def _sample_telemetry(self):
        """Sample host and device memory independently of model progress."""
        while not self.telemetry_stop.is_set():
            sample = {"sampled_at": time.time(), "host": host_memory_snapshot()}
            try:
                import torch
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    mib = 1024 * 1024
                    sample["gpu"] = {
                        "available": True,
                        "used_mib": round((total_bytes - free_bytes) / mib, 1),
                        "free_mib": round(free_bytes / mib, 1),
                        "total_mib": round(total_bytes / mib, 1),
                        "allocated_mib": round(torch.cuda.memory_allocated() / mib, 1),
                        "reserved_mib": round(torch.cuda.memory_reserved() / mib, 1),
                    }
                else:
                    sample["gpu"] = {"available": False}
            except Exception as exc:
                sample["gpu"] = {"available": False, "error": type(exc).__name__}
            with self.lock:
                self.state["telemetry"] = sample
            self.telemetry_stop.wait(0.75)

    def cancel(self):
        with self.lock:
            if self.state["state"] != "running":
                return False
            self.cancel_event.set()
            self.state["message"] = "Cancellation requested — stopping safely"
            return True


MANAGER = GenerationManager()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return jsonify(MANAGER.snapshot())


@app.post("/api/generate")
def api_generate():
    if request.content_length is not None and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        return jsonify({"error": "Request body is too large."}), 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Expected a JSON object."}), 400
    try:
        MANAGER.start(payload)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"started": True}), 202


@app.post("/api/cancel")
def api_cancel():
    return jsonify({"cancelled": MANAGER.cancel()})


@app.get("/outputs/<path:filename>")
def output_file(filename):
    # Reject nested paths and hidden files; Werkzeug handles HTTP byte ranges.
    if not filename or Path(filename).name != filename or filename.startswith("."):
        return jsonify({"error": "File not found."}), 404
    target = (OUTPUT_DIR / filename).resolve()
    try:
        target.relative_to(OUTPUT_DIR.resolve())
    except ValueError:
        return jsonify({"error": "File not found."}), 404
    if not target.is_file() or target.suffix.lower() != ".mp4":
        return jsonify({"error": "File not found."}), 404
    return send_from_directory(
        OUTPUT_DIR, filename, mimetype="video/mp4",
        as_attachment=False, conditional=True, max_age=0,
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request body is too large."}), 413


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"[H3 STUDIO] http://{HOST}:{PORT}", flush=True)
    print("[H3 STUDIO] Flask · local FL2VA generation · MP4 includes stereo audio", flush=True)
    try:
        # webbrowser.open(f"http://{HOST}:{PORT}")  # STUPID CHATGPT 
        app.run(host=HOST, port=PORT, debug=False, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\n[H3 STUDIO] Stopped.", flush=True)
    finally:
        MANAGER.cancel()
        MANAGER.telemetry_stop.set()
