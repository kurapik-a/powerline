"""Standalone lightweight interactive polyline/instance annotator for ext_val15.

Pure Python standard library HTTP server + single-page HTML5 Canvas UI.
Strictly isolated from review_records_v1/, main dataset annotations, and sealed test split.
Saves atomically to experiments/ext_val15_prep_20261226/annotations/{id}.json
using the exact visible_polylines_revision_v1 schema compatible with eval_ext_val15.py.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

OUT = Path(__file__).resolve().parent
EX = OUT.parent
RGB_DIR = EX / 'img_inference_20261226/rgb'
C2F_PRED_DIR = EX / 'c2f_corridor_img61_20261226/pred'
TMPL_DIR = OUT / 'templates'
DEFAULT_ANN_DIR = OUT / 'annotations'
MANIFEST_PATH = OUT / 'selected_15_manifest.json'
VALID_ID_RE = re.compile(r'^[0-9]{2}$')

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>ext_val15 独立跨场景精标工具</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --border: #263244; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8; --ok: #10b981; --warn: #f59e0b; --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font-family: "Microsoft YaHei", system-ui, sans-serif; overflow: hidden; }
  .app { display: grid; grid-template-columns: 220px 1fr 290px; grid-template-rows: 48px 1fr 28px; height: 100vh; }
  header { grid-column: 1 / -1; background: #0f172a; border-bottom: 1px solid var(--border); display: flex; align-items: center; padding: 0 14px; gap: 10px; }
  header h1 { font-size: 15px; margin: 0; color: #f8fafc; white-space: nowrap; }
  .sp { flex: 1; }
  button { background: #1e293b; color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 5px 10px; font-size: 12.5px; cursor: pointer; font-family: inherit; }
  button:hover { border-color: var(--accent); background: #26354d; }
  button.active { background: #0284c7; border-color: #38bdf8; color: white; }
  button.primary { background: #0369a1; border-color: #38bdf8; color: white; font-weight: 600; }
  button.ok { background: #047857; border-color: #10b981; color: white; font-weight: 600; }
  button.danger { background: #7f1d1d; border-color: #ef4444; color: #fecaca; }
  .left, .right { background: var(--panel); overflow-y: auto; padding: 10px; }
  .left { border-right: 1px solid var(--border); }
  .right { border-left: 1px solid var(--border); display: flex; flex-direction: column; gap: 10px; }
  .item { padding: 7px 9px; margin-bottom: 5px; border-radius: 6px; border: 1px solid transparent; cursor: pointer; display: flex; flex-direction: column; gap: 2px; font-size: 12px; }
  .item:hover { background: #1e293b; }
  .item.sel { background: #172554; border-color: var(--accent); }
  .item .row { display: flex; justify-content: space-between; align-items: center; }
  .tag { font-size: 11px; padding: 1px 6px; border-radius: 999px; }
  .tag.pending { background: #334155; color: #cbd5e1; }
  .tag.draft { background: #78350f; color: #fde68a; }
  .tag.verified { background: #064e3b; color: #6ee7b7; }
  .stage { position: relative; background: #020617; overflow: hidden; cursor: crosshair; }
  canvas { display: block; width: 100%; height: 100%; }
  .hud { position: absolute; top: 10px; left: 10px; background: rgba(15,23,42,0.82); border: 1px solid #334155; border-radius: 6px; padding: 5px 9px; font-size: 12px; pointer-events: none; color: #cbd5e1; }
  .section { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 9px; }
  .section h3 { margin: 0 0 7px 0; font-size: 12.5px; color: #7dd3fc; }
  .btns { display: flex; flex-wrap: wrap; gap: 6px; }
  .inst-list { max-height: 290px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
  .inst { border: 1px solid #263244; border-radius: 6px; padding: 5px 7px; font-size: 12px; cursor: pointer; background: #111827; }
  .inst.sel { border-color: var(--accent); background: #172554; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
  .frag-chip { display: inline-block; font-size: 11px; padding: 1px 6px; margin: 3px 3px 0 0; border-radius: 4px; border: 1px solid #334155; background: #1e293b; cursor: pointer; }
  .frag-chip.sel { border-color: #facc15; background: #422006; color: #fef08a; }
  textarea { width: 100%; min-height: 56px; background: #020617; color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 6px; font-size: 12px; font-family: inherit; resize: vertical; }
  label.chk { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #cbd5e1; cursor: pointer; margin-top: 4px; }
  .help { font-size: 11.5px; color: var(--muted); line-height: 1.55; }
  footer { grid-column: 1 / -1; background: #0f172a; border-top: 1px solid var(--border); display: flex; align-items: center; padding: 0 14px; font-size: 12px; color: var(--muted); gap: 16px; }
  .ok-txt { color: #34d399; } .warn-txt { color: #fbbf24; }
</style>
</head>
<body>
<div class="app">
  <header>
    <h1>ext_val15 精标台</h1>
    <button id="btnModeNew" class="active" title="N">新建导线 (N)</button>
    <button id="btnModeFrag" title="F">同根补段 (F)</button>
    <button id="btnFinish" title="Enter / 双击">结束当前段 (Enter)</button>
    <button id="btnUndo" title="Ctrl+Z">撤销</button>
    <button id="btnFit" title="R">适应画布 (R)</button>
    <div class="sp"></div>
    <button id="btnSave" class="primary" title="Ctrl+S">保存 (Ctrl+S)</button>
    <button id="btnVerify" class="ok">标记为已人工确认</button>
  </header>

  <aside class="left">
    <div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">进度：<b id="progTxt">0 / 15</b></div>
    <div id="imgList"></div>
  </aside>

  <main class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="hud" id="hud">加载中...</div>
  </main>

  <aside class="right">
    <div class="section">
      <h3>当前图像</h3>
      <div id="imgMeta" class="help">—</div>
      <label class="chk"><input type="checkbox" id="chkHide"> 隐藏标注看原图（或按住 H）</label>
      <label class="chk"><input type="checkbox" id="chkPred"> 叠加 C2F_A 参考预测（默认关，仅参考）</label>
    </div>

    <div class="section">
      <h3>实例与片段（<span id="instCount">0</span> 根）</h3>
      <div class="btns" style="margin-bottom:6px;">
        <button id="btnDelFrag" class="danger">删选中片段</button>
        <button id="btnDelInst" class="danger">删选中导线</button>
      </div>
      <div class="inst-list" id="instList"></div>
    </div>

    <div class="section">
      <h3>备注 / 不确定说明</h3>
      <textarea id="notesBox" placeholder="记录遮挡、远景糊束或特殊说明..."></textarea>
    </div>

    <div class="section">
      <h3>快捷键与规范</h3>
      <div class="help">
        • 左键加点；<b>Enter / 双击</b>成段；<b>Backspace</b>退点；<b>Esc</b>取消当前段<br>
        • <b>滚轮</b>缩放；<b>右键拖动</b>（或按住 <b>Space</b> 拖动）平移；<b>R</b>适应画面<br>
        • <b>N</b> 新建子导线；<b>F</b> 为当前选中导线补新可见段（跳过不可见遮挡，<b>共 ID 留空不猜</b>）<br>
        • <b>不标</b>：塔材、OSD 水印、树枝、绝缘子主体、挂物<br>
        • <b>Ctrl+S</b> 原子保存，完成后点<b>标记为已人工确认</b>
      </div>
    </div>
  </aside>

  <footer>
    <span id="statusTxt">就绪</span>
    <span id="dirtyTxt"></span>
    <span class="sp"></span>
    <span id="coordTxt">x: -, y: -</span>
  </footer>
</div>

<script>
const PALETTE = ['#00e5ff','#ff4d6d','#a3e635','#facc15','#c084fc','#fb923c','#2dd4bf','#f472b6','#60a5fa','#f87171'];
let manifest = [], curId = null, doc = null, img = null, predData = null;
let view = { x: 0, y: 0, s: 1 };
let mode = 'new'; // 'new' | 'frag'
let selInst = -1, selFrag = -1;
let draft = []; // [[x,y], ...]
let undoStack = [];
let dirty = false, hideAnn = false, showPred = false, holdHide = false;
let panning = false, spaceDown = false, panStart = { x: 0, y: 0, vx: 0, vy: 0 };

const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), stage = document.getElementById('stage');

function setStatus(msg, cls='') {
  const el = document.getElementById('statusTxt');
  el.textContent = msg; el.className = cls;
}
function setDirty(v) {
  dirty = v;
  document.getElementById('dirtyTxt').textContent = v ? '● 有未保存修改' : '';
  document.getElementById('dirtyTxt').className = v ? 'warn-txt' : '';
}
function pushUndo() {
  undoStack.push(JSON.stringify(doc.instances));
  if (undoStack.length > 60) undoStack.shift();
}
function setMode(m) {
  mode = m;
  document.getElementById('btnModeNew').classList.toggle('active', m === 'new');
  document.getElementById('btnModeFrag').classList.toggle('active', m === 'frag');
  updateHud();
}
function updateHud() {
  if (!doc) return;
  const ml = mode === 'new' ? '新建导线' : (selInst >= 0 ? `同根补段 (ID ${doc.instances[selInst].instance_id})` : '同根补段 (请先选导线)');
  const st = doc.annotation_status === 'human_verified' ? '已确认' : (doc.instances.length ? '草稿' : '待标');
  document.getElementById('hud').textContent = `#${curId} [${doc.viewpoint_group}] | ${st} | 模式: ${ml} | 当前段点数: ${draft.length} | 缩放: ${(view.s*100).toFixed(0)}%`;
}
function resizeCanvas() {
  const r = stage.getBoundingClientRect();
  cv.width = Math.max(1, Math.floor(r.width * devicePixelRatio));
  cv.height = Math.max(1, Math.floor(r.height * devicePixelRatio));
  draw();
}
function fitView() {
  if (!img) return;
  const r = stage.getBoundingClientRect();
  const s = Math.min(r.width / img.width, r.height / img.height) * 0.96;
  view.s = s;
  view.x = (r.width - img.width * s) / 2;
  view.y = (r.height - img.height * s) / 2;
  updateHud(); draw();
}
function scr2img(cx, cy) {
  const r = stage.getBoundingClientRect();
  return [(cx - r.left - view.x) / view.s, (cy - r.top - view.y) / view.s];
}
function draw() {
  const r = stage.getBoundingClientRect();
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, r.width, r.height);
  if (!img) return;
  ctx.save();
  ctx.translate(view.x, view.y);
  ctx.scale(view.s, view.s);
  ctx.imageSmoothingEnabled = view.s < 2.5;
  ctx.drawImage(img, 0, 0);

  // Optional read-only C2F_A reference overlay (OFF by default)
  if (showPred && predData && predData.C2F_A) {
    ctx.save();
    ctx.lineWidth = Math.max(1, 1.8 / view.s);
    ctx.setLineDash([6 / view.s, 4 / view.s]);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    for (const grp of predData.C2F_A.groups) {
      for (const p of grp) {
        if (p.length < 2) continue;
        ctx.beginPath(); ctx.moveTo(p[0][0], p[0][1]);
        for (let i = 1; i < p.length; i++) ctx.lineTo(p[i][0], p[i][1]);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // Human annotations
  if (doc && !hideAnn && !holdHide) {
    doc.instances.forEach((ins, ii) => {
      const col = PALETTE[ii % PALETTE.length];
      const isI = (ii === selInst);
      ins.fragments.forEach((fr, fi) => {
        const pts = fr.polyline_xy || [];
        if (pts.length < 1) return;
        const isF = isI && (fi === selFrag);
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let k = 1; k < pts.length; k++) ctx.lineTo(pts[k][0], pts[k][1]);
        ctx.strokeStyle = isF ? '#fef08a' : col;
        ctx.lineWidth = (isF ? 3.2 : (isI ? 2.6 : 1.9)) / view.s;
        ctx.stroke();
        // vertices & endpoints
        const rad = (isF ? 3.8 : 2.6) / view.s;
        pts.forEach((pt, k) => {
          ctx.beginPath(); ctx.arc(pt[0], pt[1], rad, 0, Math.PI * 2);
          ctx.fillStyle = (k === 0 || k === pts.length - 1) ? '#ffffff' : col;
          ctx.fill();
        });
        if (isI && pts.length > 0) {
          ctx.fillStyle = '#0f172a'; ctx.globalAlpha = 0.78;
          ctx.fillRect(pts[0][0] + 4/view.s, pts[0][1] - 15/view.s, 28/view.s, 14/view.s);
          ctx.globalAlpha = 1.0; ctx.fillStyle = '#ffffff';
          ctx.font = `bold ${Math.max(10, 11/view.s)}px sans-serif`;
          ctx.fillText('#' + ins.instance_id, pts[0][0] + 6/view.s, pts[0][1] - 4/view.s);
        }
      });
    });
    // Current draft polyline
    if (draft.length > 0) {
      ctx.beginPath(); ctx.moveTo(draft[0][0], draft[0][1]);
      for (let k = 1; k < draft.length; k++) ctx.lineTo(draft[k][0], draft[k][1]);
      ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.4 / view.s;
      ctx.setLineDash([5 / view.s, 3 / view.s]); ctx.stroke(); ctx.setLineDash([]);
      draft.forEach(pt => {
        ctx.beginPath(); ctx.arc(pt[0], pt[1], 3.5 / view.s, 0, Math.PI * 2);
        ctx.fillStyle = '#38bdf8'; ctx.fill();
      });
    }
  }
  ctx.restore();
}

function renderList() {
  const el = document.getElementById('imgList');
  let vcnt = 0;
  el.innerHTML = manifest.map(it => {
    const st = it.status === 'human_verified' ? 'verified' : (it.n_inst > 0 ? 'draft' : 'pending');
    const stLbl = st === 'verified' ? '已确认' : (st === 'draft' ? `草稿(${it.n_inst})` : '待标');
    if (st === 'verified') vcnt++;
    return `<div class="item ${it.id === curId ? 'sel' : ''}" onclick="openImg('${it.id}')">
      <div class="row"><b>#${it.id} · ${it.viewpoint_group}</b><span class="tag ${st}">${stLbl}</span></div>
      <div class="row" style="color:#94a3b8;"><span>${it.category === 'field' ? '现场高分' : '近景'}</span><span>${it.width}×${it.height}</span></div>
    </div>`;
  }).join('');
  document.getElementById('progTxt').textContent = `${vcnt} / ${manifest.length}`;
}

function renderInstances() {
  const el = document.getElementById('instList');
  document.getElementById('instCount').textContent = doc ? doc.instances.length : 0;
  if (!doc) { el.innerHTML = ''; return; }
  el.innerHTML = doc.instances.map((ins, ii) => {
    const col = PALETTE[ii % PALETTE.length];
    const chips = ins.fragments.map((fr, fi) =>
      `<span class="frag-chip ${ii===selInst&&fi===selFrag?'sel':''}" onclick="event.stopPropagation();selInst=${ii};selFrag=${fi};renderInstances();draw();">${fr.fragment_id} (${fr.polyline_xy.length}pt)</span>`
    ).join('');
    return `<div class="inst ${ii===selInst?'sel':''}" onclick="selInst=${ii};selFrag=${ins.fragments.length-1};renderInstances();updateHud();draw();">
      <div><span class="swatch" style="background:${col}"></span><b>ID ${ins.instance_id}</b> <span style="color:#94a3b8;">· ${ins.fragments.length} 段</span></div>
      <div>${chips}</div>
    </div>`;
  }).join('');
}

async function refreshList() {
  const r = await fetch('/api/list');
  manifest = await r.json();
  renderList();
}

async function openImg(id) {
  if (dirty && !confirm('当前图像有未保存修改，确定丢弃并切换？')) return;
  if (draft.length && !confirm('当前绘制中的线段尚未成段，确定丢弃并切换？')) return;
  curId = id; draft = []; undoStack = []; selInst = -1; selFrag = -1; predData = null; setDirty(false);
  renderList();
  const [dr, pr] = await Promise.all([
    fetch(`/api/doc/${id}`).then(r => r.json()),
    fetch(`/api/pred/${id}`).then(r => r.ok ? r.json() : null).catch(() => null),
  ]);
  doc = dr; predData = pr;
  document.getElementById('notesBox').value = doc.notes || '';
  document.getElementById('imgMeta').innerHTML =
    `ID: <b>#${id}</b> (${doc.viewpoint_group}) · ${doc.width}×${doc.height}<br>scale=${doc.scale_vs_864} · 双容差 4.0 / ${doc.eval_tolerances_px.equiv_864_4px} px`;
  const im = new Image();
  im.onload = () => { img = im; fitView(); renderInstances(); setStatus(`已加载 #${id}`); };
  im.src = `/api/image/${id}.png`;
}

function nextInstId() {
  const nums = (doc.instances || []).map(x => parseInt(x.instance_id, 10)).filter(n => !isNaN(n));
  return String(nums.length ? Math.max(...nums) + 1 : 1);
}
function nextFragId(ins) {
  return `c${String((ins.fragments || []).length + 1).padStart(3, '0')}`;
}
function commitDraft() {
  if (draft.length < 2) { draft = []; updateHud(); draw(); return; }
  pushUndo();
  const pts = draft.map(p => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]);
  if (mode === 'frag' && selInst >= 0 && doc.instances[selInst]) {
    const ins = doc.instances[selInst];
    ins.fragments.push({ fragment_id: nextFragId(ins), polyline_xy: pts });
    selFrag = ins.fragments.length - 1;
  } else {
    const nid = nextInstId();
    doc.instances.push({
      instance_id: nid, group_id: null, track_id: null,
      fragment_order_rule: 'manual_storage_order',
      occluded_geometry_ground_truth_available: false,
      fragments: [{ fragment_id: 'c001', polyline_xy: pts }],
    });
    selInst = doc.instances.length - 1; selFrag = 0;
  }
  draft = [];
  if (doc.annotation_status === 'human_verified') doc.annotation_status = 'human_revision_pending_review';
  setDirty(true); renderInstances(); updateHud(); draw();
}

async function saveDoc(verify=false) {
  if (!doc) return;
  if (draft.length >= 2) commitDraft();
  doc.notes = document.getElementById('notesBox').value;
  if (verify) {
    doc.annotation_status = 'human_verified';
    doc.qa_status = 'verified';
    doc.all_target_instances_confirmed_by_annotator = true;
  } else if (doc.annotation_status === 'pending_human_annotation' && doc.instances.length > 0) {
    doc.annotation_status = 'human_revision_pending_review';
  }
  const r = await fetch(`/api/save/${curId}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc),
  });
  const res = await r.json();
  if (!r.ok) { setStatus('保存失败: ' + (res.error || r.status), 'warn-txt'); return; }
  setDirty(false);
  setStatus(verify ? `已保存并确认 #${curId}（${doc.instances.length} 根）` : `已保存 #${curId}（${doc.instances.length} 根）`, 'ok-txt');
  await refreshList(); updateHud();
}

cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => {
  if (!img) return;
  if (e.button === 2 || e.button === 1 || spaceDown) {
    panning = true; panStart = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }; return;
  }
  if (e.button === 0) {
    const [ix, iy] = scr2img(e.clientX, e.clientY);
    if (ix >= 0 && iy >= 0 && ix <= img.width && iy <= img.height) {
      draft.push([ix, iy]); updateHud(); draw();
    }
  }
});
window.addEventListener('mousemove', e => {
  if (img) {
    const [ix, iy] = scr2img(e.clientX, e.clientY);
    document.getElementById('coordTxt').textContent = `x: ${ix.toFixed(1)}, y: ${iy.toFixed(1)}`;
  }
  if (panning) {
    view.x = panStart.vx + (e.clientX - panStart.x);
    view.y = panStart.vy + (e.clientY - panStart.y);
    draw();
  }
});
window.addEventListener('mouseup', () => { panning = false; });
cv.addEventListener('dblclick', e => { e.preventDefault(); if (draft.length >= 2) { draft.pop(); commitDraft(); } });
cv.addEventListener('wheel', e => {
  e.preventDefault();
  if (!img) return;
  const r = stage.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  const ns = Math.min(20, Math.max(0.1, view.s * factor));
  view.x = mx - (mx - view.x) * (ns / view.s);
  view.y = my - (my - view.y) * (ns / view.s);
  view.s = ns; updateHud(); draw();
}, { passive: false });

document.getElementById('btnModeNew').onclick = () => setMode('new');
document.getElementById('btnModeFrag').onclick = () => setMode('frag');
document.getElementById('btnFinish').onclick = () => commitDraft();
document.getElementById('btnFit').onclick = () => fitView();
document.getElementById('btnSave').onclick = () => saveDoc(false);
document.getElementById('btnVerify').onclick = () => saveDoc(true);
document.getElementById('btnUndo').onclick = () => {
  if (!undoStack.length) return;
  doc.instances = JSON.parse(undoStack.pop());
  selInst = Math.min(selInst, doc.instances.length - 1);
  selFrag = selInst >= 0 ? Math.min(selFrag, doc.instances[selInst].fragments.length - 1) : -1;
  setDirty(true); renderInstances(); updateHud(); draw();
};
document.getElementById('btnDelFrag').onclick = () => {
  if (selInst < 0 || selFrag < 0) return;
  pushUndo();
  const ins = doc.instances[selInst];
  ins.fragments.splice(selFrag, 1);
  if (!ins.fragments.length) { doc.instances.splice(selInst, 1); selInst = -1; selFrag = -1; }
  else selFrag = Math.max(0, selFrag - 1);
  setDirty(true); renderInstances(); updateHud(); draw();
};
document.getElementById('btnDelInst').onclick = () => {
  if (selInst < 0) return;
  pushUndo(); doc.instances.splice(selInst, 1); selInst = -1; selFrag = -1;
  setDirty(true); renderInstances(); updateHud(); draw();
};
document.getElementById('chkHide').onchange = e => { hideAnn = e.target.checked; draw(); };
document.getElementById('chkPred').onchange = e => { showPred = e.target.checked; draw(); };
document.getElementById('notesBox').oninput = () => setDirty(true);

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') { spaceDown = true; e.preventDefault(); }
  else if (e.key === 'h' || e.key === 'H') { holdHide = true; draw(); }
  else if (e.key === 'n' || e.key === 'N') setMode('new');
  else if (e.key === 'f' || e.key === 'F') setMode('frag');
  else if (e.key === 'r' || e.key === 'R') fitView();
  else if (e.key === 'Enter') { e.preventDefault(); commitDraft(); }
  else if (e.key === 'Backspace') { e.preventDefault(); draft.pop(); updateHud(); draw(); }
  else if (e.key === 'Escape') { draft = []; updateHud(); draw(); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); saveDoc(false); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); document.getElementById('btnUndo').click(); }
});
window.addEventListener('keyup', e => {
  if (e.code === 'Space') spaceDown = false;
  if (e.key === 'h' || e.key === 'H') { holdHide = false; draw(); }
});
window.addEventListener('resize', resizeCanvas);
window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });

(async () => {
  resizeCanvas();
  await refreshList();
  if (manifest.length) openImg(manifest[0].id);
})();
</script>
</body>
</html>
"""


def _load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))


def make_handler(ann_dir: Path):
    ann_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    by_id = {m['id']: m for m in manifest}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/' or path == '/index.html':
                body = INDEX_HTML.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == '/api/list':
                items = []
                for m in manifest:
                    ap = ann_dir / f"{m['id']}.json"
                    if ap.exists():
                        d = json.loads(ap.read_text(encoding='utf-8'))
                        st, ni = d.get('annotation_status', 'pending_human_annotation'), len(d.get('instances', []))
                    else:
                        st, ni = 'pending_human_annotation', 0
                    items.append({
                        'id': m['id'], 'category': m['category'], 'viewpoint_group': m['viewpoint_group'],
                        'width': m['width'], 'height': m['height'], 'status': st, 'n_inst': ni,
                    })
                self._send_json(items)
                return

            if path.startswith('/api/image/') and path.endswith('.png'):
                iid = path[len('/api/image/'):-4]
                if not VALID_ID_RE.match(iid) or iid not in by_id:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                fp = RGB_DIR / f'{iid}.png'
                if not fp.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = fp.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(str(fp))[0] or 'image/png')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith('/api/doc/'):
                iid = path[len('/api/doc/'):]
                if not VALID_ID_RE.match(iid) or iid not in by_id:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ap = ann_dir / f'{iid}.json'
                src = ap if ap.exists() else (TMPL_DIR / f'{iid}.json')
                self._send_json(json.loads(src.read_text(encoding='utf-8')))
                return

            if path.startswith('/api/pred/'):
                iid = path[len('/api/pred/'):]
                if not VALID_ID_RE.match(iid) or iid not in by_id:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                fp = C2F_PRED_DIR / f'{iid}_c2f.json'
                if not fp.exists():
                    self._send_json({'error': 'not_found'}, 404)
                    return
                self._send_json(json.loads(fp.read_text(encoding='utf-8')))
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            path = self.path.split('?', 1)[0]
            if not path.startswith('/api/save/'):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            iid = path[len('/api/save/'):]
            if not VALID_ID_RE.match(iid) or iid not in by_id:
                self._send_json({'error': 'invalid_id'}, 400)
                return
            length = int(self.headers.get('Content-Length', '0'))
            try:
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
            except Exception as e:
                self._send_json({'error': f'invalid_json: {e}'}, 400)
                return
            # Minimal schema integrity check matching visible_polylines_revision_v1
            if payload.get('schema_version') != 'visible_polylines_revision_v1' or not isinstance(payload.get('instances'), list):
                self._send_json({'error': 'bad_schema'}, 400)
                return
            payload['ext_id'] = iid
            payload['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S+08:00')
            dest = ann_dir / f'{iid}.json'
            tmp = dest.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(dest)
            self._send_json({'ok': True, 'saved': str(dest.name), 'instances': len(payload['instances'])})

    return Handler


def run_self_test():
    sys.path.insert(0, str(OUT))
    from eval_ext_val15 import score_predictions
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        tmp_ann = Path(td)
        srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(tmp_ann))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f'http://127.0.0.1:{port}'
            html = urllib.request.urlopen(base + '/').read().decode('utf-8')
            assert 'ext_val15 精标台' in html
            lst = json.loads(urllib.request.urlopen(base + '/api/list').read().decode('utf-8'))
            assert len(lst) == 15
            doc = json.loads(urllib.request.urlopen(base + '/api/doc/04').read().decode('utf-8'))
            assert doc['schema_version'] == 'visible_polylines_revision_v1' and doc['width'] == 1920
            img_b = urllib.request.urlopen(base + '/api/image/04.png').read()
            assert img_b[:8] == b'\x89PNG\r\n\x1a\n' and len(img_b) > 100000

            # POST save round-trip + verify compatibility with eval_ext_val15.score_predictions
            doc['instances'] = [{
                'instance_id': '1', 'group_id': None, 'track_id': None,
                'fragment_order_rule': 'manual_storage_order',
                'occluded_geometry_ground_truth_available': False,
                'fragments': [{'fragment_id': 'c001', 'polyline_xy': [[100.0, 100.0], [300.0, 200.0]]}],
            }]
            doc['annotation_status'] = 'human_verified'
            req = urllib.request.Request(
                base + '/api/save/04',
                data=json.dumps(doc).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            res = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))
            assert res['ok'] is True and res['instances'] == 1
            saved = json.loads((tmp_ann / '04.json').read_text(encoding='utf-8'))
            sc = score_predictions([[np.array([[100.0, 100.0], [300.0, 200.0]])]], saved, scale_tol=float(saved['scale_vs_864']))
            assert sc['f1_nat4'] == 100.0 and sc['tp_nat4'] == 1
            print(f'[SELF-TEST PASSED] HTTP endpoints, atomic POST save & eval_ext_val15 compat verified (port={port}).')
        finally:
            srv.shutdown()
            srv.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=3195)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    srv = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(DEFAULT_ANN_DIR))
    url = f'http://127.0.0.1:{args.port}/'
    print(f'ext_val15 精标工具已启动：{url}', flush=True)
    print(f'标注保存目录：{DEFAULT_ANN_DIR}', flush=True)
    print('按 Ctrl+C 停止服务。', flush=True)
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止服务。')
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
