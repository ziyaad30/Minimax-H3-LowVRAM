#!/usr/bin/env python3
"""MiniMax-H3 Studio — local FL2VA text-to-video + stereo audio application."""
from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from management.settings import OUTPUT_DIR
from studio.generation import generate_video
from studio.memory import host_memory_snapshot

HOST = os.getenv("H3_HOST", "127.0.0.1")
PORT = int(os.getenv("H3_PORT", "7862"))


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

    def start(self, request):
        with self.lock:
            if self.state["state"] == "running":
                raise RuntimeError("A generation is already running.")
            self.cancel_event = threading.Event()
            self.telemetry_stop = threading.Event()
            self.telemetry_thread = threading.Thread(target=self._sample_telemetry, daemon=True, name="H3-Telemetry")
            self.telemetry_thread.start()
            self.started = time.perf_counter()
            self.state = {
                "state": "running", "message": "Starting local generation",
                "percent": 0, "elapsed": 0, "result": None, "error": None,
                "step": 1, "steps": request.get("steps", 8),
                "block": 0, "blocks": 50,
                "completed_blocks": 0,
                "total_blocks": int(request.get("steps", 8)) * 50,
                "eta_seconds": None,
            }
            self.worker = threading.Thread(
                target=self._run, args=(dict(request),), daemon=True,
                name="H3-Generation",
            )
            self.worker.start()

    def _run(self, request):
        try:
            result = generate_video(request, self.cancel_event, self.update)
            with self.lock:
                self.state.update({
                    "state": "complete", "message": "Generation complete — MP4 includes stereo audio",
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


PAGE = PAGE = "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n<title>H3 Studio — Local Generation</title>\n<style>\n@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');\n:root{--bg:#111014;--rail:#151319;--panel:#1b1920;--panel2:#211e27;--field:#151319;--line:#302b36;--text:#f1edf3;--muted:#8e8795;--dim:#625c68;--pink:#ff3d9a;--pink2:#ff70b5;--pinkwash:#351b2b;--green:#a6e5b5;--mono:\"DM Mono\",Consolas,monospace;--sans:Manrope,Segoe UI,sans-serif}\n*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:13px var(--sans);min-height:100vh}button,input,textarea,select{font:inherit}button{cursor:pointer}\n.shell{min-height:100vh;display:grid;grid-template-columns:148px minmax(0,1fr)}\n.rail{background:var(--rail);border-right:1px solid var(--line);display:flex;align-items:center;flex-direction:column;padding:22px 13px;position:relative}\n.logo{width:100%;min-height:58px;border:1px solid #574050;border-radius:11px;display:flex;align-items:center;justify-content:center;gap:10px;font-weight:800;font-size:27px;letter-spacing:-2px;background:linear-gradient(145deg,#2a202b,#17151c);color:#fff;margin-bottom:0}.logo span{color:var(--pink)}.logo small{font:700 11px var(--mono);letter-spacing:1.8px;color:#c9bdcc}\n.rail-bottom{position:absolute;left:13px;right:13px;bottom:22px;display:flex;flex-direction:row;align-items:center;gap:9px;color:var(--dim);font:8px var(--mono);letter-spacing:.8px}.rail-bottom .dot{flex:none}\n.dot{width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 10px #a6e5b555}\nmain{min-width:0;padding:0 clamp(18px,2.6vw,42px);max-width:1900px;width:100%;margin:auto}\n.topbar{height:62px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:20px}\n.crumb{font:9px var(--mono);letter-spacing:1.25px;color:#b5aebb}.crumb span{color:#554d5a;padding:0 8px}.top-right{display:flex;align-items:center;gap:18px}.chip{display:flex;align-items:center;gap:8px;color:var(--muted);font:9px var(--mono);letter-spacing:.5px}.chip b{font-weight:500;color:#e9e2ec}.chip .dot{width:5px;height:5px}.divider-v{height:20px;border-left:1px solid var(--line)}\n.hero{display:flex;align-items:end;justify-content:space-between;padding:28px 0 22px}.eyebrow{font:9px var(--mono);letter-spacing:1.7px;color:var(--pink);text-transform:uppercase}.hero h1{font-size:clamp(27px,3vw,39px);letter-spacing:-1.8px;line-height:1.08;margin:9px 0 0;font-weight:650}.hero h1 em{font-style:normal;color:var(--pink2)}.hero-note{text-align:right;color:var(--muted);font:9px/1.9 var(--mono);letter-spacing:.9px}.hero-note strong{color:#e7dce8;font-weight:500}\n.workspace{display:grid;grid-template-columns:minmax(285px, .86fr) minmax(420px,1.42fr) minmax(250px,.78fr);gap:13px;align-items:start}\n.panel{background:var(--panel);border:1px solid var(--line);border-radius:11px;min-width:0;box-shadow:0 8px 28px #00000012}\n.panel-pad{padding:17px}\n.panel-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}\n.panel-title{display:flex;align-items:center;gap:9px}.index{font:9px var(--mono);color:var(--pink)}h2{font-size:13px;font-weight:700;letter-spacing:-.2px;margin:0}.tag{font:8px var(--mono);letter-spacing:1px;color:#8e8492;border:1px solid #3a3340;border-radius:5px;padding:5px 7px}\n.label{display:block;font:8px var(--mono);letter-spacing:1.15px;color:#aaa1af;margin:14px 0 7px}\ntextarea,.field,input[type=number],select{width:100%;background:var(--field);border:1px solid #39323e;border-radius:6px;color:var(--text);outline:none}\ntextarea{height:112px;resize:vertical;padding:11px 12px;line-height:1.65;font:12px var(--sans)}textarea::placeholder{color:#6e6673}textarea:focus,.field:focus,select:focus{border-color:#a84479;box-shadow:0 0 0 2px #ff3d9a12}\n.prompt-meta{display:flex;justify-content:space-between;color:var(--dim);font:8px var(--mono);margin-top:7px}\n.rule{height:1px;background:var(--line);margin:17px 0}\n.two{display:grid;grid-template-columns:1fr 1fr;gap:9px}.field{height:36px;padding:0 10px;font:11px var(--mono)}\n.select{height:36px;padding:0 9px;font:10px var(--mono)}\n.presets{display:flex;flex-wrap:wrap;gap:5px;margin-top:9px}.preset{background:#19161e;border:1px solid #39323e;border-radius:5px;color:#aaa1af;padding:6px 8px;font:8px var(--mono);letter-spacing:.3px}.preset.active,.preset:hover{color:var(--pink2);border-color:#98446e;background:#2b1b29}.preset.portrait{border-color:#c6538d;color:#ffacd2;background:#301a29;font-weight:700;flex:1 1 100%;min-height:34px}.preset.portrait::before{content:"↕ ";font-size:12px}\n.range-line{display:flex;align-items:center;justify-content:space-between;margin:12px 0 7px}.range-line .label{margin:0}.range-line b{font:10px var(--mono);color:#f0e8f1}.stepper{display:flex;align-items:center;background:var(--field);border:1px solid #39323e;border-radius:6px;overflow:hidden}.stepper button{width:29px;height:32px;border:0;background:transparent;color:var(--pink2);font-size:17px}.stepper input{width:39px;border:0;border-radius:0;text-align:center;padding:0;font:11px var(--mono)}\n.settings-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.setting{min-width:0}.setting .label{margin-top:0}.setting select,.setting input{height:35px}\n.switch-row{display:flex;align-items:center;justify-content:space-between;margin-top:13px;color:#c8bfcc;font-size:10px}.switch{appearance:none;width:31px;height:17px;background:#49424d;border-radius:20px;position:relative;cursor:pointer;transition:.2s}.switch:before{content:\"\";position:absolute;width:11px;height:11px;top:3px;left:3px;background:#ddd4df;border-radius:50%;transition:.2s}.switch:checked{background:#92365f}.switch:checked:before{left:17px;background:white}\n.generate-row{display:flex;gap:7px;margin-top:17px}.generate{flex:1;height:43px;border:0;border-radius:6px;background:linear-gradient(100deg,#ff3d9a,#ee5aa6);color:#210f1a;font:700 9px var(--mono);letter-spacing:1px;box-shadow:0 5px 18px #ff3d9a26}.generate:hover{filter:brightness(1.08)}.cancel{height:43px;padding:0 12px;border:1px solid #794052;background:#2b1b25;color:#ff9ac8;border-radius:6px;font:9px var(--mono);letter-spacing:.8px}.privacy{font:8px var(--mono);color:var(--dim);text-align:center;margin-top:11px}\n.center-col{display:flex;flex-direction:column;gap:12px}\n.activity{padding:14px 16px}.activity-top{display:flex;align-items:center;justify-content:space-between}.activity-title{display:flex;align-items:center;gap:9px}.live{display:flex;align-items:center;gap:6px;color:var(--pink2);font:8px var(--mono);letter-spacing:1px}.live .dot{background:var(--pink);box-shadow:0 0 9px #ff3d9a66;width:5px;height:5px}\n.activity-status{display:flex;align-items:center;justify-content:space-between;margin:13px 0 8px;font-size:10px;color:#d4cbd8}.activity-status b{font:10px var(--mono);font-weight:500;color:var(--pink2)}\n.progress{height:4px;background:#38313c;border-radius:10px;overflow:hidden}.progress>div{height:100%;width:0;background:linear-gradient(90deg,#d92b81,#ff72b5);box-shadow:0 0 12px #ff3d9a77;transition:width .4s}\n.activity-foot{display:flex;justify-content:space-between;gap:8px;margin-top:9px;color:var(--dim);font:8px var(--mono);letter-spacing:.6px}.activity-foot strong{color:#c4b8c8;font-weight:400}\n.preview{padding:14px 15px}.preview-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}\n.stage{aspect-ratio:16/9;min-height:260px;max-height:570px;background:radial-gradient(ellipse at 50% 44%,#322533 0%,#201b27 35%,#151319 78%);border:1px solid #3b303e;border-radius:7px;position:relative;overflow:hidden;display:grid;place-items:center}\n.stage:before,.stage:after{content:\"\";position:absolute;border:1px solid #8c477533;border-radius:50%;width:52%;aspect-ratio:1;transform:scaleX(1.65) rotate(-22deg)}.stage:after{width:37%;transform:scaleX(1.6) rotate(28deg);border-style:dashed;opacity:.6}\n.stage-mark{position:relative;z-index:1;text-align:center}.stage-glyph{font-size:34px;color:#ff65ad;text-shadow:0 0 30px #ff3d9a66}.stage-copy{font:8px/1.9 var(--mono);letter-spacing:1.6px;color:#c6b9c9;margin-top:9px}.stage-copy span{color:#716776}\n.stage-overlay{position:absolute;inset:0;display:none;align-items:center;justify-content:center;flex-direction:column;gap:10px;background:#100e14d9;z-index:2;color:var(--pink2);font:9px var(--mono);letter-spacing:1px}.stage-overlay.show{display:flex}.spinner{width:25px;height:25px;border:2px solid #63334e;border-top-color:var(--pink);border-radius:50%;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}\n.preview-foot{display:flex;align-items:center;justify-content:space-between;color:var(--dim);font:8px var(--mono);margin-top:10px}.preview-foot strong{color:#cfc3d2;font-weight:400}\n\n.right-col{display:flex;flex-direction:column;gap:12px}.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.metric{background:#17151b;border:1px solid #332d38;border-radius:7px;padding:10px}.metric small{display:block;color:var(--dim);font:8px var(--mono);letter-spacing:.8px}.metric b{display:block;margin-top:6px;color:#e9e0eb;font:13px var(--mono);font-weight:500}.metric b.pink{color:var(--pink2)}\n.meter{margin-top:12px}.meter-head{display:flex;justify-content:space-between;color:#a69ba9;font:8px var(--mono);margin-bottom:6px}.meter-head b{color:#e7dce8;font-weight:400}.meter-track{height:4px;background:#38313c;border-radius:8px;overflow:hidden}.meter-track i{display:block;height:100%;width:34%;background:var(--pink);border-radius:8px}\n.pipeline{display:flex;flex-direction:column;gap:12px}.pipe-item{display:flex;align-items:center;gap:10px}.pipe-icon{width:26px;height:26px;border:1px solid #403744;border-radius:7px;display:grid;place-items:center;color:#d6c8d9;font-size:11px}.pipe-text{flex:1;min-width:0}.pipe-text b{display:block;font-size:9px;font-weight:600}.pipe-text small{display:block;color:var(--dim);font:8px var(--mono);margin-top:3px}.pipe-state{font:8px var(--mono);color:var(--green)}\n.note{font:8px/1.6 var(--mono);color:var(--dim);margin-top:13px}\nfooter{display:flex;justify-content:space-between;padding:19px 0 15px;color:#655e69;font:8px var(--mono);letter-spacing:.7px}footer b{color:#b9aebb;font-weight:400}footer span:last-child{color:#514b56}\n@media(max-width:1250px){.workspace{grid-template-columns:minmax(270px,.9fr) minmax(400px,1.35fr)}.right-col{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr}.right-col .panel{height:100%}}\n@media(max-width:850px){.shell{grid-template-columns:64px minmax(0,1fr)}.rail{padding:14px 8px}.logo{width:46px;min-height:46px;height:46px;margin:0 auto;font-size:21px}.logo small{display:none}.rail-bottom{left:0;right:0;justify-content:center;bottom:14px}.rail-bottom .status-text{display:none}main{padding:0 14px}.workspace{grid-template-columns:1fr}.right-col{grid-column:auto;display:flex}.hero{padding:22px 0}.hero-note{display:none}.top-right .chip:nth-of-type(n+2),.top-right .divider-v{display:none}.stage{min-height:210px}.controls{order:2}.center-col{order:1}.right-col{order:3}}\n@media(max-width:440px){.crumb{font-size:8px}.topbar{height:53px}.hero h1{font-size:28px}.panel-pad{padding:14px}.stage{min-height:175px}.activity-foot span:nth-child(3){display:none}}\n</style>\n</head>\n<body>\n<div class=\"shell\">\n<aside class=\"rail\">\n <div class=\"logo\">H<span>3</span><small>STUDIO</small></div>\n <div class=\"rail-bottom\"><i class=\"dot\"></i><span class=\"status-text\">LOCAL ENGINE</span></div>\n</aside>\n<main>\n<header class=\"topbar\">\n <div class=\"crumb\">MINIMAX <span>/</span> H3 STUDIO <span>/</span> TEXT TO VIDEO</div>\n <div class=\"top-right\"><div class=\"chip\"><i class=\"dot\"></i> LOCAL ENGINE</div><div class=\"divider-v\"></div><div class=\"chip\">GPU <b>GTX 1650 · 4 GB</b></div><div class=\"divider-v\"></div><div class=\"chip\">SYSTEM RAM <b>16 GB</b></div></div>\n</header>\n<section class=\"hero\"><div><div class=\"eyebrow\">LOCAL VIDEO + AUDIO GENERATION&nbsp; / &nbsp;01</div><h1>Bring ideas <em>to motion.</em></h1></div><div class=\"hero-note\"><strong>MINIMAX H3</strong><br>JOINT VIDEO + AUDIO · LOCAL INFERENCE</div></section>\n<section class=\"workspace\">\n <section class=\"panel panel-pad\">\n  <div class=\"panel-head\"><div class=\"panel-title\"><span class=\"index\">01</span><h2>Create</h2></div><span class=\"tag\">PROMPT</span></div>\n  <label class=\"label\" for=\"prompt\">DESCRIBE YOUR SCENE</label>\n  <textarea id=\"prompt\" placeholder=\"A cinematic tracking shot through a rain-soaked neon street at night...\"></textarea>\n  <div class=\"prompt-meta\"><span>Describe motion, camera and atmosphere.</span><span id=\"chars\">0</span></div>\n  <div class=\"rule\"></div>\n  <div class=\"panel-head\"><div class=\"panel-title\"><span class=\"index\">02</span><h2>Video format</h2></div><span class=\"tag\">OUTPUT</span></div>\n  <div class=\"two\">\n   <div><label class=\"label\">WIDTH</label><input class=\"field\" id=\"width\" type=\"number\" value=\"512\" step=\"32\"></div>\n   <div><label class=\"label\">HEIGHT</label><input class=\"field\" id=\"height\" type=\"number\" value=\"288\" step=\"32\"></div>\n  </div>\n  <div class=\"presets\"><button class=\"preset active\" data-w=\"512\" data-h=\"288\">16:9 LANDSCAPE</button><button class=\"preset portrait\" data-w=\"288\" data-h=\"512\">9:16 VERTICAL · SHORTS / REELS</button><button class=\"preset\" data-w=\"512\" data-h=\"512\">1:1 SQUARE</button></div>\n  <div class=\"two\" style=\"margin-top:13px\">\n   <div class=\"setting\"><label class=\"label\" for=\"duration\">DURATION · SECONDS</label><input class=\"field\" id=\"duration\" type=\"number\" value=\"5\" min=\"1\" max=\"20\" step=\"1\"></div>\n   <div class=\"setting\"><label class=\"label\">FRAME RATE</label><select class=\"select\"><option>24 FPS</option></select></div>\n  </div>\n  <div class=\"rule\"></div>\n  <div class=\"panel-head\"><div class=\"panel-title\"><span class=\"index\">03</span><h2>Generation</h2></div><span class=\"tag\">FL2VA</span></div>\n  <div class=\"range-line\"><label class=\"label\">DENOISING STEPS</label><div class=\"stepper\"><button id=\"minus\">−</button><input id=\"steps\" type=\"number\" value=\"8\" min=\"1\" max=\"20\"><button id=\"plus\">+</button></div></div>\n  <div class=\"settings-grid\">\n   <div class=\"setting\"><label class=\"label\">SAMPLER</label><select class=\"select\" id=\"sampler\"><option value=\"res_multistep\">RES MULTISTEP</option><option value=\"euler\">EULER</option></select></div>\n   <div class=\"setting\"><label class=\"label\">SEED</label><input class=\"field\" type=\"number\" value=\"-1\" id=\"seed\"></div>\n  </div>\n  <div class=\"switch-row\"><span>Joint stereo audio generation</span><input class=\"switch\" type=\"checkbox\" checked></div>\n  <div class=\"generate-row\"><button class=\"generate\" id=\"generate\">✳ &nbsp; GENERATE VIDEO</button><button class=\"cancel\" id=\"cancel\">CANCEL</button></div>\n  <div class=\"privacy\">LOCAL INFERENCE &nbsp;·&nbsp; PROMPTS STAY ON YOUR MACHINE</div>\n </section>\n\n <section class=\"center-col\">\n  <div class=\"panel activity\">\n   <div class=\"activity-top\"><div class=\"activity-title\"><span class=\"index\">04</span><h2>Live activity</h2></div><div class=\"live\"><i class=\"dot\"></i><span id=\"live-label\">ENGINE READY</span></div></div>\n   <div class=\"activity-status\"><span id=\"status\">Engine standing by</span><b id=\"progress-label\">0%</b></div>\n   <div class=\"progress\"><div id=\"bar\"></div></div>\n   <div class=\"activity-foot\"><span>ELAPSED <strong id=\"elapsed\">00:00:00</strong></span><span>STEP <strong id=\"step-readout\">1 / 8</strong></span><span>BLOCKS <strong id=\"block-readout\">0 / 400</strong></span><span>DENOISE ETA <strong id=\"eta\">—</strong></span></div>\n  </div>\n  <div class=\"panel preview\">\n   <div class=\"preview-head\"><div class=\"panel-title\"><span class=\"index\">05</span><h2>Video preview</h2></div><span class=\"tag\">VIDEO + AUDIO</span></div>\n   <div class=\"stage\"><div class=\"stage-mark\" id=\"empty-preview\"><div class=\"stage-glyph\">✳</div><div class=\"stage-copy\">YOUR VIDEO WILL APPEAR HERE<br><span>LOCAL GENERATION · MP4 WITH AUDIO</span></div></div><video id=\"video-output\" controls playsinline style=\"display:none;width:100%;height:100%;object-fit:contain;background:#08070a;position:absolute;inset:0;z-index:1\"></video><div class=\"stage-overlay\" id=\"overlay\"><div class=\"spinner\"></div><span id=\"overlay-text\">PREPARING GENERATION</span></div></div>\n   <div class=\"preview-foot\"><span id=\"dimensions\">512 × 288 PX</span><strong id=\"duration-readout\">124 FRAMES · ~5.2 SEC</strong><span>MP4 · WITH AUDIO</span></div>\n  </div>\n </section>\n\n <aside class=\"right-col\">\n  <section class=\"panel panel-pad\">\n   <div class=\"panel-head\"><div class=\"panel-title\"><span class=\"index\">07</span><h2>System monitor</h2></div><span class=\"tag\">LIVE</span></div>\n   <div class=\"metric-grid\"><div class=\"metric\"><small>GPU USED</small><b class=\"pink\" id=\"gpu-memory\">— MiB</b></div><div class=\"metric\"><small>SYSTEM RAM USED</small><b id=\"host-memory\">— MiB</b></div><div class=\"metric\"><small>SYSTEM AVAILABLE</small><b id=\"host-available\">— MiB</b></div><div class=\"metric\"><small>ENGINE</small><b class=\"pink\" id=\"engine-state\">READY</b></div></div>\n   <div class=\"meter\"><div class=\"meter-head\"><span>GPU MEMORY USED</span><b id=\"gpu-memory-detail\">WAITING FOR MODEL</b></div><div class=\"meter-track\"><i id=\"gpu-meter\" style=\"width:0%\"></i></div></div>\n   <div class=\"meter\"><div class=\"meter-head\"><span>SYSTEM RAM USAGE</span><b id=\"host-memory-detail\">WAITING FOR MODEL</b></div><div class=\"meter-track\"><i id=\"host-meter\" style=\"width:0%\"></i></div></div>\n   <div class=\"note\">Live memory telemetry is reported by the local generation engine.</div>\n  </section>\n  <section class=\"panel panel-pad\">\n   <div class=\"panel-head\"><div class=\"panel-title\"><span class=\"index\">08</span><h2>Pipeline</h2></div><span class=\"tag\">FL2VA</span></div>\n   <div class=\"pipeline\">\n    <div class=\"pipe-item\"><div class=\"pipe-icon\">⌕</div><div class=\"pipe-text\"><b>Qwen3-VL 4B</b><small>TEXT CONDITIONING</small></div><span class=\"pipe-state\">READY</span></div>\n    <div class=\"pipe-item\"><div class=\"pipe-icon\">◈</div><div class=\"pipe-text\"><b>H3 Transformer</b><small>50 JOINT BLOCKS</small></div><span class=\"pipe-state\">READY</span></div>\n    <div class=\"pipe-item\"><div class=\"pipe-icon\">▧</div><div class=\"pipe-text\"><b>Video VAE</b><small>INT8 CONVROT</small></div><span class=\"pipe-state\">READY</span></div>\n    <div class=\"pipe-item\"><div class=\"pipe-icon\">♫</div><div class=\"pipe-text\"><b>Audio VAE</b><small>STEREO · 32 KHZ</small></div><span class=\"pipe-state\">READY</span></div>\n   </div>\n  </section>\n </aside>\n</section>\n<footer><span><b>H3 STUDIO</b> &nbsp; LOCAL GENERATION · BETA</span><span>LOW-VRAM WORKSTATION &nbsp;·&nbsp; LOCAL-FIRST DESIGN</span></footer>\n</main>\n</div>\n<script>\nconst $=id=>document.getElementById(id);\nlet poller=null;\n$('prompt').addEventListener('input',()=> $('chars').textContent=$('prompt').value.length);\ndocument.querySelectorAll('.preset').forEach(b=>b.addEventListener('click',()=>{\n document.querySelectorAll('.preset').forEach(x=>x.classList.remove('active'));\n b.classList.add('active');$('width').value=b.dataset.w;$('height').value=b.dataset.h;updateFormat();\n}));\nfunction updatePreviewAspect(){const w=Math.max(1,+$('width').value||512),h=Math.max(1,+$('height').value||288);const stage=document.querySelector('.stage');stage.style.aspectRatio=w+'/'+h;stage.style.maxWidth=h>w?'min(100%, 390px)':'100%';stage.style.marginInline='auto'}\nfunction updateFormat(){const w=+$('width').value||512,h=+$('height').value||288;$('dimensions').textContent=w+' × '+h+' PX';updatePreviewAspect()}\n$('width').addEventListener('input',updateFormat);$('height').addEventListener('input',updateFormat);\nfunction calculateH3Frames(seconds,fps=24){\n const rawFrames=seconds*fps,kFloat=(rawFrames-5)/17,k=Math.max(0,Math.floor(kFloat+0.5));\n const frames=17*k+5;return {target_seconds:seconds,k,frames,actual_seconds:Number((frames/fps).toFixed(3))};\n}\nfunction updateDuration(){\n const seconds=Number($('duration').value),valid=Number.isInteger(seconds)&&seconds>=1&&seconds<=20;\n if(valid){const plan=calculateH3Frames(seconds);$('duration-readout').textContent=plan.frames+' FRAMES · '+plan.actual_seconds+' SEC ACTUAL';}\n else $('duration-readout').textContent='ENTER 1–20 SECONDS';\n $('duration').setCustomValidity(valid?'':'Choose a whole number from 1 to 20 seconds');\n}\n$('duration').addEventListener('input',updateDuration);\n$('minus').onclick=()=>{$('steps').value=Math.max(1,(+$('steps').value||1)-1)};\n$('plus').onclick=()=>{$('steps').value=Math.min(20,(+$('steps').value||8)+1)};\nfunction clock(s){s=Math.max(0,Math.floor(s||0));return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')}\nasync function poll(){try{const r=await fetch('/api/status',{cache:'no-store'}),data=await r.json();$('live-label').textContent=data.state==='running'?'RUNNING':data.state==='complete'?'COMPLETE':data.state==='cancelled'?'CANCELLED':data.state==='error'?'ERROR':'ENGINE READY';$('status').textContent=data.error||data.message||'Engine standing by';$('progress-label').textContent=(data.percent||0)+'%';$('bar').style.width=(data.percent||0)+'%';$('elapsed').textContent=clock(data.elapsed);$('step-readout').textContent=(data.state==='running'?Math.max(1,Number(data.step)||1):(Number(data.step)||0))+' / '+(data.steps||$('steps').value||8);$('block-readout').textContent=(data.completed_blocks||0)+' / '+(data.total_blocks||((data.steps||$('steps').value||8)*50));$('eta').textContent=data.state==='running'&&data.stage==='transformer'&&Number.isFinite(Number(data.eta_seconds))?clock(data.eta_seconds):'—';$('overlay').classList.toggle('show',data.state==='running');$('overlay-text').textContent=data.message||'GENERATING';\nif(data.telemetry){const t=data.telemetry,g=t.gpu||{},h=t.host||{};
if(g.available){const used=g.used_mib||0,total=g.total_mib||1;$('gpu-memory').textContent=Math.round(used)+' / '+Math.round(total)+' MiB';$('gpu-memory-detail').textContent='USED '+Math.round(used)+' · ALLOC '+Math.round(g.allocated_mib||0)+' MiB';$('gpu-meter').style.width=Math.min(100,used/total*100)+'%'}
if(h.available){const used=h.system_used_mib||0,total=h.system_total_mib||1,available=h.system_available_mib||0;$('host-memory').textContent=Math.round(used)+' / '+Math.round(total)+' MiB';$('host-available').textContent=Math.round(available)+' MiB';$('host-memory-detail').textContent='USED '+Math.round(used)+' · PROCESS '+Math.round(h.process_rss_mib||0)+' MiB';$('host-meter').style.width=Math.min(100,used/total*100)+'%'}
}
$('engine-state').textContent=data.state==='running'?'RUNNING':data.state==='error'?'ERROR':data.state==='complete'?'COMPLETE':'READY';\nif(data.result){const result=data.result,player=$('video-output');$('dimensions').textContent=result.width+' × '+result.height+' PX';$('duration-readout').textContent=result.decoded_frames+' DECODED FRAMES · '+result.decoded_seconds.toFixed(2)+' SEC ACTUAL';player.src=result.url+'?v='+Date.now();player.style.display='block';$('empty-preview').style.display='none'}\nif(data.state!=='running'&&poller){clearInterval(poller);poller=null}\n}catch(e){$('status').textContent='Connection to local engine lost'}}\n$('generate').onclick=async()=>{if(poller)return;const duration=Number($('duration').value),steps=Number($('steps').value),width=Number($('width').value),height=Number($('height').value),seed=Number($('seed').value);if(!Number.isInteger(duration)||duration<1||duration>20){$('duration').reportValidity();return}if(!Number.isInteger(steps)||steps<1||steps>20){$('steps').focus();return}if(!Number.isInteger(width)||!Number.isInteger(height)||width<64||height<64||width%32||height%32){$('width').focus();$('status').textContent='Width and height must be multiples of 32 (minimum 64).';return}const payload={prompt:$('prompt').value,width,height,duration,fps:24,steps,sampler:$('sampler').value,seed:Number.isFinite(seed)?seed:-1};$('video-output').pause();$('video-output').removeAttribute('src');$('video-output').style.display='none';$('empty-preview').style.display='block';$('bar').style.width='0%';$('progress-label').textContent='0%';$('live-label').textContent='STARTING';$('status').textContent='Submitting generation…';try{const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const data=await r.json();if(!r.ok)throw new Error(data.error||'Could not start generation');await poll();poller=setInterval(poll,1000)}catch(e){$('live-label').textContent='ERROR';$('status').textContent=e.message}};\n$('cancel').onclick=async()=>{try{await fetch('/api/cancel',{method:'POST'});$('status').textContent='Cancellation requested…'}catch(e){$('status').textContent='Could not send cancellation request'}};\nupdateDuration();updateFormat();poll();setInterval(()=>{if(!poller)poll()},5000);\n</script>\n</body></html>"


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload, content_type="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else (
            payload.encode("utf-8") if isinstance(payload, str)
            else json.dumps(payload).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._send(200, MANAGER.snapshot())
        if self.path.startswith("/outputs/"):
            name = unquote(self.path.split("?", 1)[0][len("/outputs/"):])
            if not name or Path(name).name != name or name.startswith("."):
                return self.send_error(404)
            target = (OUTPUT_DIR / name).resolve()
            try:
                target.relative_to(OUTPUT_DIR.resolve())
            except ValueError:
                return self.send_error(404)
            if not target.is_file() or target.suffix.lower() != ".mp4":
                return self.send_error(404)
            try:
                size = target.stat().st_size
                range_header = self.headers.get("Range", "")
                start, end, status = 0, size - 1, 200
                if range_header.startswith("bytes="):
                    spec = range_header[6:].split(",", 1)[0]
                    left, _, right = spec.partition("-")
                    if left:
                        start = int(left)
                        end = min(int(right), size - 1) if right else size - 1
                    elif right:
                        length = int(right)
                        start = max(0, size - length)
                    if start < 0 or start >= size or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    status = 206
                length = end - start + 1
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with target.open("rb") as stream:
                    stream.seek(start)
                    remaining = length
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ValueError):
                pass
            return
        return self.send_error(404)

    def do_POST(self):
        if self.path == "/api/cancel":
            cancelled = MANAGER.cancel()
            return self._send(200, {"cancelled": cancelled})
        if self.path != "/api/generate":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 256_000:
                return self._send(400, {"error": "Invalid request size."})
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(request, dict):
                return self._send(400, {"error": "Expected a JSON object."})
            MANAGER.start(request)
            return self._send(202, {"started": True})
        except (ValueError, json.JSONDecodeError) as exc:
            return self._send(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self._send(409, {"error": str(exc)})

    def log_message(self, *_):
        return


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[H3 STUDIO] http://{HOST}:{PORT}", flush=True)
    print("[H3 STUDIO] Local FL2VA generation · video output includes stereo audio", flush=True)
    try:
        webbrowser.open(f"http://{HOST}:{PORT}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[H3 STUDIO] Stopped.", flush=True)
    finally:
        MANAGER.cancel()
        server.server_close()
