"""Self-contained trajectory overlay: measured, shortest, authored and beam paths."""
import html
import json
from pathlib import Path

def write_report(path, grid, episode, result, beams=()):
    payload={"map":grid.to_dict() if grid else None,"episode":episode,"result":result,"beams":list(beams)}
    data=json.dumps(payload,allow_nan=False).replace("<","\\u003c")
    document="""<!doctype html><meta charset="utf-8"><title>HERA navigation trajectory</title>
<style>body{font:15px system-ui;margin:24px;max-width:1200px}canvas{border:1px solid #ddd;width:min(100%,900px)}
label{margin-right:18px}pre{white-space:pre-wrap}input[type=range]{width:400px}</style>
<h1>Navigation trajectory</h1><div id="metrics"></div><p>
<label><input id="actual" type="checkbox" checked>Measured path</label>
<label><input id="shortest" type="checkbox" checked>Shortest path</label>
<label><input id="reference" type="checkbox" checked>Authored reference</label>
<label><input id="beams" type="checkbox">Planned beams</label></p>
<input id="step" type="range" min="0"><span id="position"></span><p><canvas width="900" height="700" id="map"></canvas></p>
<details><summary>Scoring configuration and evidence</summary><pre id="details"></pre></details>
<script>const D=__DATA__;
const c=document.querySelector('canvas'),ctx=c.getContext('2d'),m=D.map;
const all=[...(D.result.pred_path||[]),...(D.episode.reference_path||[]),...(D.episode.shortest_path||[])];
let x0=m?m.origin[0]:Math.min(...all.map(p=>p[0]))-1,y0=m?m.origin[1]:Math.min(...all.map(p=>p[1]))-1;
let w=m?m.blocked[0].length*m.resolution:Math.max(...all.map(p=>p[0]))-x0+1;
let h=m?m.blocked.length*m.resolution:Math.max(...all.map(p=>p[1]))-y0+1;
let scale=Math.min(880/w,680/h);function xy(p){return [10+(p[0]-x0)*scale,690-(p[1]-y0)*scale]}
function line(ps,color,dash=[]){if(!ps||!ps.length)return;ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash);ps.forEach((p,i)=>{let q=xy(p);i?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.stroke();ctx.setLineDash([])}
let slider=document.getElementById('step');slider.max=Math.max(0,D.result.pred_path.length-1);slider.value=slider.max;
function draw(){ctx.clearRect(0,0,900,700);if(m){ctx.fillStyle='#d9dde3';m.blocked.forEach((r,y)=>r.forEach((v,x)=>{if(v){let p=xy([x0+x*m.resolution,y0+(y+1)*m.resolution]);ctx.fillRect(p[0],p[1],m.resolution*scale+.2,m.resolution*scale+.2)}}))}
if(document.getElementById('reference').checked)line(D.episode.reference_path,'#c98120',[5,3]);
if(document.getElementById('shortest').checked)line(D.episode.shortest_path,'#219653');
if(document.getElementById('beams').checked)D.beams.forEach(b=>(b.paths||[]).forEach(p=>line(p,'#b6a0cf')));
let n=+slider.value;if(document.getElementById('actual').checked)line(D.result.pred_path.slice(0,n+1),'#225de0');
let p=D.result.pred_path[n];if(p){ctx.fillStyle='#225de0';ctx.beginPath();ctx.arc(...xy(p),5,0,7);ctx.fill()}
document.getElementById('position').textContent='Sample '+n+' / '+slider.max;}
document.querySelectorAll('input').forEach(x=>x.oninput=draw);
document.getElementById('metrics').textContent=JSON.stringify(Object.fromEntries(['validity','NE','SR','OSR','SPL','TL','nDTW','sDTW','CLS'].map(k=>[k,D.result[k]])));
document.getElementById('details').textContent=JSON.stringify({episode:D.episode,metrics:D.result},null,2);draw();</script>
"""
    Path(path).write_text(document.replace("__DATA__",data))
