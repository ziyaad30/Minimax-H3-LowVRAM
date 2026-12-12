const $=id=>document.getElementById(id);
let poller=null,submitting=false;
$('prompt').addEventListener('input',()=> $('chars').textContent=$('prompt').value.length);
$('turbo-lora').addEventListener('change',()=>{$('turbo-strength').disabled=!$('turbo-lora').checked});
document.querySelectorAll('.preset').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll('.preset').forEach(x=>{x.classList.remove('active');x.setAttribute('aria-pressed','false')});
 b.classList.add('active');b.setAttribute('aria-pressed','true');$('width').value=b.dataset.w;$('height').value=b.dataset.h;updateFormat();
}));
function updatePreviewAspect(){const w=Math.max(1,+$('width').value||512),h=Math.max(1,+$('height').value||288);const stage=document.querySelector('.stage');stage.style.aspectRatio=w+'/'+h;stage.style.maxWidth=h>w?'min(100%, 390px)':'100%';stage.style.marginInline='auto'}
function updateFormat(){const w=+$('width').value||512,h=+$('height').value||288;$('dimensions').textContent=w+' × '+h+' PX';updatePreviewAspect()}
$('width').addEventListener('input',updateFormat);$('height').addEventListener('input',updateFormat);
function calculateH3Frames(seconds,fps=24){
 const rawFrames=seconds*fps,kFloat=(rawFrames-5)/17,k=Math.max(0,Math.floor(kFloat+0.5));
 const frames=17*k+5;return {target_seconds:seconds,k,frames,actual_seconds:Number((frames/fps).toFixed(3))};
}
function updateDuration(){
 const seconds=Number($('duration').value),valid=Number.isInteger(seconds)&&seconds>=1&&seconds<=20;
 if(valid){const plan=calculateH3Frames(seconds);$('duration-readout').textContent=plan.frames+' FRAMES · '+plan.actual_seconds+' SEC ACTUAL';}
 else $('duration-readout').textContent='ENTER 1–20 SECONDS';
 $('duration').setCustomValidity(valid?'':'Choose a whole number from 1 to 20 seconds');
}
$('duration').addEventListener('input',updateDuration);
$('minus').onclick=()=>{$('steps').value=Math.max(1,(+$('steps').value||1)-1)};
$('plus').onclick=()=>{$('steps').value=Math.min(20,(+$('steps').value||8)+1)};
function clock(s){s=Math.max(0,Math.floor(s||0));return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')}
async function poll(){try{const r=await fetch('/api/status',{cache:'no-store'}),data=await r.json();$('live-label').textContent=data.state==='running'?'RUNNING':data.state==='complete'?'COMPLETE':data.state==='cancelled'?'CANCELLED':data.state==='error'?'ERROR':'ENGINE READY';$('status').textContent=data.error||data.message||'Engine standing by';$('progress-label').textContent=(data.percent||0)+'%';$('bar').style.width=(data.percent||0)+'%';$('elapsed').textContent=clock(data.elapsed);$('step-readout').textContent=(data.state==='running'?Math.max(1,Number(data.step)||1):(Number(data.step)||0))+' / '+(data.steps||$('steps').value||8);$('block-readout').textContent=(data.completed_blocks||0)+' / '+(data.total_blocks||((data.steps||$('steps').value||8)*50));$('eta').textContent=data.state==='running'&&data.stage==='transformer'&&Number.isFinite(Number(data.eta_seconds))?clock(data.eta_seconds):'—';$('overlay').classList.toggle('show',data.state==='running');$('overlay-text').textContent=data.message||'GENERATING';
if(data.telemetry){const t=data.telemetry,g=t.gpu||{},h=t.host||{};
if(g.available){const used=g.used_mib||0,total=g.total_mib||1;$('gpu-memory').textContent=Math.round(used)+' / '+Math.round(total)+' MiB';$('gpu-memory-detail').textContent='USED '+Math.round(used)+' · ALLOC '+Math.round(g.allocated_mib||0)+' MiB';$('gpu-meter').style.width=Math.min(100,used/total*100)+'%'}
if(h.available){const used=h.system_used_mib||0,total=h.system_total_mib||1,available=h.system_available_mib||0;$('host-memory').textContent=Math.round(used)+' / '+Math.round(total)+' MiB';$('host-available').textContent=Math.round(available)+' MiB';$('host-memory-detail').textContent='USED '+Math.round(used)+' · PROCESS '+Math.round(h.process_rss_mib||0)+' MiB';$('host-meter').style.width=Math.min(100,used/total*100)+'%'}
}
$('engine-state').textContent=data.state==='running'?'RUNNING':data.state==='error'?'ERROR':data.state==='complete'?'COMPLETE':'READY';
$('generate').disabled=submitting||data.state==='running';
if(data.result){const result=data.result,player=$('video-output');$('dimensions').textContent=result.width+' × '+result.height+' PX';$('duration-readout').textContent=result.decoded_frames+' DECODED FRAMES · '+result.decoded_seconds.toFixed(2)+' SEC ACTUAL';player.src=result.url+'?v='+Date.now();player.style.display='block';$('empty-preview').style.display='none'}
if(data.state!=='running'&&poller){clearInterval(poller);poller=null}
if(data.state!=='running'&&!submitting){$('generate').textContent='✳  GENERATE VIDEO'}
}catch(e){$('status').textContent='Connection to local engine lost'}}
$('generate').onclick=async()=>{if(submitting||poller||$('generate').disabled)return;const duration=Number($('duration').value),steps=Number($('steps').value),width=Number($('width').value),height=Number($('height').value),seed=Number($('seed').value);if(!Number.isInteger(duration)||duration<1||duration>20){$('duration').reportValidity();return}if(!Number.isInteger(steps)||steps<1||steps>20){$('steps').focus();return}if(!Number.isInteger(width)||!Number.isInteger(height)||width<64||height<64||width%32||height%32){$('width').focus();$('status').textContent='Width and height must be multiples of 32 (minimum 64).';return}const turboEnabled=$('turbo-lora').checked,turboStrength=Number($('turbo-strength').value);if(turboEnabled&&(!Number.isFinite(turboStrength)||turboStrength<0||turboStrength>2)){$('turbo-strength').focus();$('status').textContent='Turbo LoRA strength must be between 0 and 2.';return}const payload={prompt:$('prompt').value,width,height,duration,fps:24,steps,sampler:$('sampler').value,seed:Number.isFinite(seed)?seed:-1,turbo_lora:turboEnabled,turbo_lora_strength:turboStrength};submitting=true;$('generate').disabled=true;$('generate').textContent='GENERATING…';$('video-output').pause();$('video-output').removeAttribute('src');$('video-output').style.display='none';$('empty-preview').style.display='block';$('bar').style.width='0%';$('progress-label').textContent='0%';$('live-label').textContent='STARTING';$('status').textContent='Submitting generation…';try{const r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const data=await r.json();if(!r.ok)throw new Error(data.error||'Could not start generation');submitting=false;poller=setInterval(poll,1000);await poll()}catch(e){submitting=false;$('generate').disabled=false;$('generate').textContent='✳  GENERATE VIDEO';$('live-label').textContent='ERROR';$('status').textContent=e.message}};
$('cancel').onclick=async()=>{try{await fetch('/api/cancel',{method:'POST'});$('status').textContent='Cancellation requested…'}catch(e){$('status').textContent='Could not send cancellation request'}};
updateDuration();updateFormat();poll();setInterval(()=>{if(!poller)poll()},5000);
