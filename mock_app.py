#!/usr/bin/env python3
"""Standalone visual mockup for MiniMax-H3 Studio.

This is a UI-only preview. Generate/Cancel controls simulate activity locally;
they do not load models or invoke the generation engine.
Run: python mock_app.py
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

HOST = "127.0.0.1"
PORT = 7861

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Studio — Interface Preview</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#111014;--rail:#151319;--panel:#1b1920;--panel2:#211e27;--field:#151319;--line:#302b36;--text:#f1edf3;--muted:#8e8795;--dim:#625c68;--pink:#ff3d9a;--pink2:#ff70b5;--pinkwash:#351b2b;--green:#a6e5b5;--mono:"DM Mono",Consolas,monospace;--sans:Manrope,Segoe UI,sans-serif}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:13px var(--sans);min-height:100vh}button,input,textarea,select{font:inherit}button{cursor:pointer}
.shell{min-height:100vh;display:grid;grid-template-columns:72px minmax(0,1fr)}
.rail{background:var(--rail);border-right:1px solid var(--line);display:flex;align-items:center;flex-direction:column;padding:20px 0;position:relative}
.logo{width:37px;height:37px;border:1px solid #574050;border-radius:11px;display:grid;place-items:center;font-weight:800;font-size:19px;letter-spacing:-2px;background:linear-gradient(145deg,#2a202b,#17151c);color:#fff;margin-bottom:48px}.logo span{color:var(--pink)}
.rail-label{font:8px var(--mono);letter-spacing:1.5px;color:var(--dim);writing-mode:vertical-rl;margin-bottom:16px}
.rail-btn{width:48px;height:48px;border:1px solid transparent;border-radius:10px;background:transparent;color:var(--muted);font-size:18px;margin:4px 0}
.rail-btn.active{color:var(--pink);background:#2b1b29;border-color:#513044}
.rail-bottom{position:absolute;bottom:22px;display:flex;flex-direction:column;align-items:center;gap:8px;color:var(--dim);font:8px var(--mono);writing-mode:vertical-rl;letter-spacing:1px}
.dot{width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 10px #a6e5b555}
main{min-width:0;padding:0 clamp(18px,2.6vw,42px);max-width:1900px;width:100%;margin:auto}
.topbar{height:62px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:20px}
.crumb{font:9px var(--mono);letter-spacing:1.25px;color:#b5aebb}.crumb span{color:#554d5a;padding:0 8px}.top-right{display:flex;align-items:center;gap:18px}.chip{display:flex;align-items:center;gap:8px;color:var(--muted);font:9px var(--mono);letter-spacing:.5px}.chip b{font-weight:500;color:#e9e2ec}.chip .dot{width:5px;height:5px}.divider-v{height:20px;border-left:1px solid var(--line)}
.hero{display:flex;align-items:end;justify-content:space-between;padding:28px 0 22px}.eyebrow{font:9px var(--mono);letter-spacing:1.7px;color:var(--pink);text-transform:uppercase}.hero h1{font-size:clamp(27px,3vw,39px);letter-spacing:-1.8px;line-height:1.08;margin:9px 0 0;font-weight:650}.hero h1 em{font-style:normal;color:var(--pink2)}.hero-note{text-align:right;color:var(--muted);font:9px/1.9 var(--mono);letter-spacing:.9px}.hero-note strong{color:#e7dce8;font-weight:500}
.workspace{display:grid;grid-template-columns:minmax(285px, .86fr) minmax(420px,1.42fr) minmax(250px,.78fr);gap:13px;align-items:start}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:11px;min-width:0;box-shadow:0 8px 28px #00000012}
.panel-pad{padding:17px}
.panel-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}
.panel-title{display:flex;align-items:center;gap:9px}.index{font:9px var(--mono);color:var(--pink)}h2{font-size:13px;font-weight:700;letter-spacing:-.2px;margin:0}.tag{font:8px var(--mono);letter-spacing:1px;color:#8e8492;border:1px solid #3a3340;border-radius:5px;padding:5px 7px}
.label{display:block;font:8px var(--mono);letter-spacing:1.15px;color:#aaa1af;margin:14px 0 7px}
textarea,.field,input[type=number],select{width:100%;background:var(--field);border:1px solid #39323e;border-radius:6px;color:var(--text);outline:none}
textarea{height:112px;resize:vertical;padding:11px 12px;line-height:1.65;font:12px var(--sans)}textarea::placeholder{color:#6e6673}textarea:focus,.field:focus,select:focus{border-color:#a84479;box-shadow:0 0 0 2px #ff3d9a12}
.prompt-meta{display:flex;justify-content:space-between;color:var(--dim);font:8px var(--mono);margin-top:7px}
.rule{height:1px;background:var(--line);margin:17px 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:9px}.field{height:36px;padding:0 10px;font:11px var(--mono)}
.select{height:36px;padding:0 9px;font:10px var(--mono)}
.presets{display:flex;flex-wrap:wrap;gap:5px;margin-top:9px}.preset{background:#19161e;border:1px solid #39323e;border-radius:5px;color:#aaa1af;padding:6px 8px;font:8px var(--mono);letter-spacing:.3px}.preset.active,.preset:hover{color:var(--pink2);border-color:#98446e;background:#2b1b29}
.range-line{display:flex;align-items:center;justify-content:space-between;margin:12px 0 7px}.range-line .label{margin:0}.range-line b{font:10px var(--mono);color:#f0e8f1}.stepper{display:flex;align-items:center;background:var(--field);border:1px solid #39323e;border-radius:6px;overflow:hidden}.stepper button{width:29px;height:32px;border:0;background:transparent;color:var(--pink2);font-size:17px}.stepper input{width:39px;border:0;border-radius:0;text-align:center;padding:0;font:11px var(--mono)}
.settings-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.setting{min-width:0}.setting .label{margin-top:0}.setting select,.setting input{height:35px}
.switch-row{display:flex;align-items:center;justify-content:space-between;margin-top:13px;color:#c8bfcc;font-size:10px}.switch{appearance:none;width:31px;height:17px;background:#49424d;border-radius:20px;position:relative;cursor:pointer;transition:.2s}.switch:before{content:"";position:absolute;width:11px;height:11px;top:3px;left:3px;background:#ddd4df;border-radius:50%;transition:.2s}.switch:checked{background:#92365f}.switch:checked:before{left:17px;background:white}
.generate-row{display:flex;gap:7px;margin-top:17px}.generate{flex:1;height:43px;border:0;border-radius:6px;background:linear-gradient(100deg,#ff3d9a,#ee5aa6);color:#210f1a;font:700 9px var(--mono);letter-spacing:1px;box-shadow:0 5px 18px #ff3d9a26}.generate:hover{filter:brightness(1.08)}.cancel{height:43px;padding:0 12px;border:1px solid #794052;background:#2b1b25;color:#ff9ac8;border-radius:6px;font:9px var(--mono);letter-spacing:.8px}.privacy{font:8px var(--mono);color:var(--dim);text-align:center;margin-top:11px}
.center-col{display:flex;flex-direction:column;gap:12px}
.activity{padding:14px 16px}.activity-top{display:flex;align-items:center;justify-content:space-between}.activity-title{display:flex;align-items:center;gap:9px}.live{display:flex;align-items:center;gap:6px;color:var(--pink2);font:8px var(--mono);letter-spacing:1px}.live .dot{background:var(--pink);box-shadow:0 0 9px #ff3d9a66;width:5px;height:5px}
.activity-status{display:flex;align-items:center;justify-content:space-between;margin:13px 0 8px;font-size:10px;color:#d4cbd8}.activity-status b{font:10px var(--mono);font-weight:500;color:var(--pink2)}
.progress{height:4px;background:#38313c;border-radius:10px;overflow:hidden}.progress>div{height:100%;width:0;background:linear-gradient(90deg,#d92b81,#ff72b5);box-shadow:0 0 12px #ff3d9a77;transition:width .4s}
.activity-foot{display:flex;justify-content:space-between;gap:8px;margin-top:9px;color:var(--dim);font:8px var(--mono);letter-spacing:.6px}.activity-foot strong{color:#c4b8c8;font-weight:400}
.preview{padding:14px 15px}.preview-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.preview-actions{display:flex;gap:6px}.icon-btn{width:27px;height:26px;border:1px solid #39323e;background:#211e27;border-radius:5px;color:#a99eae}
.stage{aspect-ratio:16/9;min-height:260px;max-height:570px;background:radial-gradient(ellipse at 50% 44%,#322533 0%,#201b27 35%,#151319 78%);border:1px solid #3b303e;border-radius:7px;position:relative;overflow:hidden;display:grid;place-items:center}
.stage:before,.stage:after{content:"";position:absolute;border:1px solid #8c477533;border-radius:50%;width:52%;aspect-ratio:1;transform:scaleX(1.65) rotate(-22deg)}.stage:after{width:37%;transform:scaleX(1.6) rotate(28deg);border-style:dashed;opacity:.6}
.stage-mark{position:relative;z-index:1;text-align:center}.stage-glyph{font-size:34px;color:#ff65ad;text-shadow:0 0 30px #ff3d9a66}.stage-copy{font:8px/1.9 var(--mono);letter-spacing:1.6px;color:#c6b9c9;margin-top:9px}.stage-copy span{color:#716776}
.stage-overlay{position:absolute;inset:0;display:none;align-items:center;justify-content:center;flex-direction:column;gap:10px;background:#100e14d9;z-index:2;color:var(--pink2);font:9px var(--mono);letter-spacing:1px}.stage-overlay.show{display:flex}.spinner{width:25px;height:25px;border:2px solid #63334e;border-top-color:var(--pink);border-radius:50%;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
.preview-foot{display:flex;align-items:center;justify-content:space-between;color:var(--dim);font:8px var(--mono);margin-top:10px}.preview-foot strong{color:#cfc3d2;font-weight:400}
.audio-card{padding:13px 15px}.audio-top{display:flex;align-items:center;justify-content:space-between}.audio-title{display:flex;align-items:center;gap:9px}.audio-state{font:8px var(--mono);color:var(--muted)}.wave{height:31px;display:flex;align-items:center;gap:2px;margin-top:11px;opacity:.8}.wave i{display:block;flex:1;max-width:5px;border-radius:4px;background:linear-gradient(180deg,#ff76b8,#a72b69);height:var(--h)}
.right-col{display:flex;flex-direction:column;gap:12px}.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.metric{background:#17151b;border:1px solid #332d38;border-radius:7px;padding:10px}.metric small{display:block;color:var(--dim);font:8px var(--mono);letter-spacing:.8px}.metric b{display:block;margin-top:6px;color:#e9e0eb;font:13px var(--mono);font-weight:500}.metric b.pink{color:var(--pink2)}
.meter{margin-top:12px}.meter-head{display:flex;justify-content:space-between;color:#a69ba9;font:8px var(--mono);margin-bottom:6px}.meter-head b{color:#e7dce8;font-weight:400}.meter-track{height:4px;background:#38313c;border-radius:8px;overflow:hidden}.meter-track i{display:block;height:100%;width:34%;background:var(--pink);border-radius:8px}
.pipeline{display:flex;flex-direction:column;gap:12px}.pipe-item{display:flex;align-items:center;gap:10px}.pipe-icon{width:26px;height:26px;border:1px solid #403744;border-radius:7px;display:grid;place-items:center;color:#d6c8d9;font-size:11px}.pipe-text{flex:1;min-width:0}.pipe-text b{display:block;font-size:9px;font-weight:600}.pipe-text small{display:block;color:var(--dim);font:8px var(--mono);margin-top:3px}.pipe-state{font:8px var(--mono);color:var(--green)}
.note{font:8px/1.6 var(--mono);color:var(--dim);margin-top:13px}
footer{display:flex;justify-content:space-between;padding:19px 0 15px;color:#655e69;font:8px var(--mono);letter-spacing:.7px}footer b{color:#b9aebb;font-weight:400}footer span:last-child{color:#514b56}
@media(max-width:1250px){.workspace{grid-template-columns:minmax(270px,.9fr) minmax(400px,1.35fr)}.right-col{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr}.right-col .panel{height:100%}}
@media(max-width:850px){.shell{grid-template-columns:52px minmax(0,1fr)}main{padding:0 14px}.workspace{grid-template-columns:1fr}.right-col{grid-column:auto;display:flex}.hero{padding:22px 0}.hero-note{display:none}.top-right .chip:nth-of-type(n+2),.top-right .divider-v{display:none}.stage{min-height:210px}.controls{order:2}.center-col{order:1}.right-col{order:3}}
@media(max-width:440px){.crumb{font-size:8px}.topbar{height:53px}.hero h1{font-size:28px}.panel-pad{padding:14px}.stage{min-height:175px}.activity-foot span:last-child{display:none}}
</style>
</head>
<body>
<div class="shell">
<aside class="rail">
 <div class="logo">H<span>3</span></div><div class="rail-label">WORKSPACE</div>
 <button class="rail-btn active" title="Create">✳</button><button class="rail-btn" title="History">◷</button><button class="rail-btn" title="Settings">⚙</button>
 <div class="rail-bottom"><i class="dot"></i>LOCAL ENGINE</div>
</aside>
<main>
<header class="topbar">
 <div class="crumb">MINIMAX <span>/</span> H3 STUDIO <span>/</span> TEXT TO VIDEO</div>
 <div class="top-right"><div class="chip"><i class="dot"></i> ENGINE PREVIEW</div><div class="divider-v"></div><div class="chip">GPU <b>GTX 1650 · 4 GB</b></div><div class="divider-v"></div><div class="chip">SYSTEM RAM <b>16 GB</b></div></div>
</header>
<section class="hero"><div><div class="eyebrow">LOCAL VIDEO + AUDIO GENERATION&nbsp; / &nbsp;01</div><h1>Bring ideas <em>to motion.</em></h1></div><div class="hero-note"><strong>MINIMAX H3</strong><br>JOINT VIDEO + AUDIO · LOCAL INFERENCE</div></section>
<section class="workspace">
 <section class="panel panel-pad">
  <div class="panel-head"><div class="panel-title"><span class="index">01</span><h2>Create</h2></div><span class="tag">PROMPT</span></div>
  <label class="label" for="prompt">DESCRIBE YOUR SCENE</label>
  <textarea id="prompt" placeholder="A cinematic tracking shot through a rain-soaked neon street at night..."></textarea>
  <div class="prompt-meta"><span>Describe motion, camera and atmosphere.</span><span id="chars">0</span></div>
  <div class="rule"></div>
  <div class="panel-head"><div class="panel-title"><span class="index">02</span><h2>Video format</h2></div><span class="tag">OUTPUT</span></div>
  <div class="two">
   <div><label class="label">WIDTH</label><input class="field" id="width" type="number" value="512" step="32"></div>
   <div><label class="label">HEIGHT</label><input class="field" id="height" type="number" value="288" step="32"></div>
  </div>
  <div class="presets"><button class="preset active" data-w="512" data-h="288">16:9 LANDSCAPE</button><button class="preset" data-w="288" data-h="512">9:16 PORTRAIT</button><button class="preset" data-w="512" data-h="512">1:1 SQUARE</button></div>
  <div class="two" style="margin-top:13px">
   <div class="setting"><label class="label">DURATION</label><select class="select" id="duration"><option value="124">~5 SEC · 124 FRAMES</option><option value="192">8 SEC · 192 FRAMES</option><option value="243">10 SEC · 243 FRAMES</option><option value="362">15 SEC · 362 FRAMES</option><option value="481">20 SEC · EXPERIMENTAL</option></select></div>
   <div class="setting"><label class="label">FRAME RATE</label><select class="select"><option>24 FPS</option></select></div>
  </div>
  <div class="rule"></div>
  <div class="panel-head"><div class="panel-title"><span class="index">03</span><h2>Generation</h2></div><span class="tag">FL2VA</span></div>
  <div class="range-line"><label class="label">DENOISING STEPS</label><div class="stepper"><button id="minus">−</button><input id="steps" type="number" value="8" min="1" max="20"><button id="plus">+</button></div></div>
  <div class="settings-grid">
   <div class="setting"><label class="label">SAMPLER</label><select class="select" id="sampler"><option value="res_multistep">RES MULTISTEP</option><option value="euler">EULER</option></select></div>
   <div class="setting"><label class="label">SEED</label><input class="field" type="number" value="-1" id="seed"></div>
  </div>
  <div class="switch-row"><span>Joint stereo audio generation</span><input class="switch" type="checkbox" checked></div>
  <div class="generate-row"><button class="generate" id="generate">✳ &nbsp; GENERATE VIDEO</button><button class="cancel" id="cancel">CANCEL</button></div>
  <div class="privacy">LOCAL INFERENCE &nbsp;·&nbsp; PROMPTS STAY ON YOUR MACHINE</div>
 </section>

 <section class="center-col">
  <div class="panel activity">
   <div class="activity-top"><div class="activity-title"><span class="index">04</span><h2>Live activity</h2></div><div class="live"><i class="dot"></i><span id="live-label">READY</span></div></div>
   <div class="activity-status"><span id="status">Engine standing by</span><b id="progress-label">0%</b></div>
   <div class="progress"><div id="bar"></div></div>
   <div class="activity-foot"><span>ELAPSED <strong id="elapsed">00:00:00</strong></span><span>STEP <strong id="step-readout">— / 8</strong></span><span>ETA <strong id="eta">—</strong></span></div>
  </div>
  <div class="panel preview">
   <div class="preview-head"><div class="panel-title"><span class="index">05</span><h2>Video preview</h2></div><div class="preview-actions"><button class="icon-btn" title="Fit">⌗</button><button class="icon-btn" title="Fullscreen">⛶</button></div></div>
   <div class="stage"><div class="stage-mark"><div class="stage-glyph">✳</div><div class="stage-copy">YOUR VIDEO WILL APPEAR HERE<br><span>512 × 288 &nbsp;·&nbsp; 24 FPS</span></div></div><div class="stage-overlay" id="overlay"><div class="spinner"></div><span id="overlay-text">PREPARING GENERATION</span></div></div>
   <div class="preview-foot"><span id="dimensions">512 × 288 PX</span><strong id="duration-readout">124 FRAMES · ~5.2 SEC</strong><span>H.264 / MP4</span></div>
  </div>
  <div class="panel audio-card">
   <div class="audio-top"><div class="audio-title"><span class="index">06</span><h2>Generated audio</h2></div><span class="audio-state" id="audio-state">WAITING FOR OUTPUT</span></div>
   <div class="wave" id="wave"></div>
  </div>
 </section>

 <aside class="right-col">
  <section class="panel panel-pad">
   <div class="panel-head"><div class="panel-title"><span class="index">07</span><h2>System monitor</h2></div><span class="tag">LIVE</span></div>
   <div class="metric-grid"><div class="metric"><small>GPU MEMORY</small><b class="pink">— / 4 GB</b></div><div class="metric"><small>SYSTEM RAM</small><b>— / 16 GB</b></div><div class="metric"><small>GPU LOAD</small><b>— %</b></div><div class="metric"><small>ENGINE</small><b class="pink">STANDBY</b></div></div>
   <div class="meter"><div class="meter-head"><span>VRAM CAPACITY</span><b>TELEMETRY PENDING</b></div><div class="meter-track"><i style="width:0%"></i></div></div>
   <div class="meter"><div class="meter-head"><span>HOST MEMORY</span><b>TELEMETRY PENDING</b></div><div class="meter-track"><i style="width:0%"></i></div></div>
   <div class="note">Resource readings will be connected to the real engine in the production UI.</div>
  </section>
  <section class="panel panel-pad">
   <div class="panel-head"><div class="panel-title"><span class="index">08</span><h2>Pipeline</h2></div><span class="tag">FL2VA</span></div>
   <div class="pipeline">
    <div class="pipe-item"><div class="pipe-icon">⌕</div><div class="pipe-text"><b>Qwen3-VL 4B</b><small>TEXT CONDITIONING</small></div><span class="pipe-state">READY</span></div>
    <div class="pipe-item"><div class="pipe-icon">◈</div><div class="pipe-text"><b>H3 Transformer</b><small>50 JOINT BLOCKS</small></div><span class="pipe-state">READY</span></div>
    <div class="pipe-item"><div class="pipe-icon">▧</div><div class="pipe-text"><b>Video VAE</b><small>INT8 CONVROT</small></div><span class="pipe-state">READY</span></div>
    <div class="pipe-item"><div class="pipe-icon">♫</div><div class="pipe-text"><b>Audio VAE</b><small>STEREO · 32 KHZ</small></div><span class="pipe-state">READY</span></div>
   </div>
  </section>
 </aside>
</section>
<footer><span><b>H3 STUDIO</b> &nbsp; INTERFACE CONCEPT 0.1</span><span>LOW-VRAM WORKSTATION &nbsp;·&nbsp; LOCAL-FIRST DESIGN</span></footer>
</main>
</div>
<script>
const $=id=>document.getElementById(id);
const wave=$('wave');for(let i=0;i<72;i++){const e=document.createElement('i');e.style.setProperty('--h',(5+Math.abs(Math.sin(i*.63)*Math.cos(i*.17))*24)+'px');wave.appendChild(e)}
$('prompt').addEventListener('input',()=> $('chars').textContent=$('prompt').value.length);
document.querySelectorAll('.preset').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.preset').forEach(x=>x.classList.remove('active'));b.classList.add('active');$('width').value=b.dataset.w;$('height').value=b.dataset.h;$('dimensions').textContent=b.dataset.w+' × '+b.dataset.h+' PX'}));
function updateDuration(){const n=+$('duration').value;$('duration-readout').textContent=n+' FRAMES · '+(n/24).toFixed(1)+' SEC'}
$('duration').addEventListener('change',updateDuration);
$('minus').onclick=()=> $('steps').value=Math.max(1,(+$('steps').value||1)-1);
$('plus').onclick=()=> $('steps').value=Math.min(20,(+$('steps').value||1)+1);
$('cancel').onclick=()=>{running=false;clearInterval(timer);$('overlay').classList.remove('show');$('live-label').textContent='CANCELLED';$('status').textContent='Preview activity cancelled';$('audio-state').textContent='WAITING FOR OUTPUT'};
let running=false,timer=null,elapsed=0,step=0;
function clock(s){return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')}
$('generate').onclick=()=>{
 if(running)return;running=true;elapsed=0;step=0;const total=Math.max(1,+$('steps').value||8);
 $('overlay').classList.add('show');$('live-label').textContent='RUNNING';$('status').textContent='Preparing local generation…';$('audio-state').textContent='GENERATION IN PROGRESS';
 clearInterval(timer);timer=setInterval(()=>{if(!running)return;elapsed++;if(elapsed%3===0&&step<total)step++;const pct=Math.min(96,Math.round((step/total)*90+(elapsed%3)*2));$('bar').style.width=pct+'%';$('progress-label').textContent=pct+'%';$('elapsed').textContent=clock(elapsed);$('step-readout').textContent=step+' / '+total;$('eta').textContent='PREVIEW';$('status').textContent=step?('Denoising · transformer block '+(Math.min(50,step*6))+'/50'):'Loading models…';$('overlay-text').textContent=step?'DENOISING VIDEO + AUDIO':'PREPARING GENERATION';if(step>=total){running=false;clearInterval(timer);$('bar').style.width='100%';$('progress-label').textContent='100%';$('live-label').textContent='MOCK COMPLETE';$('status').textContent='Mock activity finished — no media was generated';$('overlay').classList.remove('show');$('audio-state').textContent='MOCK ONLY · NO AUDIO FILE';$('eta').textContent='—';}},1000);
};
$('cancel').onclick=()=>{if(running){running=false;clearInterval(timer);$('overlay').classList.remove('show');$('live-label').textContent='CANCELLED';$('status').textContent='Mock activity cancelled';$('audio-state').textContent='WAITING FOR OUTPUT'}};
updateDuration();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[H3 MOCK UI] http://{HOST}:{PORT}", flush=True)
    print("[H3 MOCK UI] Visual preview only — Generate does not run the model.", flush=True)
    try:
        webbrowser.open(f"http://{HOST}:{PORT}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[H3 MOCK UI] Stopped.", flush=True)
    finally:
        server.server_close()
