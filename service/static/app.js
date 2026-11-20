// Web page for the segmentation service: token, upload, job list, result view with a three.js viewer.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { zipFiles } from './zip.js';

const $ = (s) => document.querySelector(s);
let token = '';
try { token = localStorage.getItem('segkit-token') || ''; } catch (e) { /* storage blocked */ }
{ // a link with ?token=... saves the token and removes it from the address bar
  const q = new URLSearchParams(location.search);
  if (q.get('token')) {
    token = q.get('token');
    try { localStorage.setItem('segkit-token', token); } catch (e) { /* ignore */ }
    history.replaceState(null, '', location.pathname + location.hash);
  }
}
let info = null;
let selected = null;
let pollTimer = null;
const FILE_LABELS = {
  'points_labelled.laz': 'Labelled point cloud (LAZ, class = 64 + label)',
  'points_labelled.ply': 'Labelled point cloud (PLY)',
  'mesh_labelled.glb': 'Labelled mesh, one object per class (GLB)',
  'mesh_labelled.ply': 'Labelled mesh (PLY, label per face)',
  'labels.npy': 'Labels (NumPy)',
  'classes.json': 'Class names',
  'run.json': 'Run details',
};

async function api(path, opts = {}) {
  let r;
  try {
    r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), 'X-Token': token } });
  } catch (e) {
    const err = new Error('connection dropped (a VPN, proxy or firewall may be blocking uploads)');
    err.network = true;
    throw err;
  }
  if (r.status === 401) { askToken(); throw new Error('token needed'); }
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (e) { /* keep statusText */ }
    const err = new Error(msg);
    err.status = r.status;
    throw err;
  }
  return r;
}
const fileUrl = (id, name) => `/api/jobs/${id}/files/${name}?token=${encodeURIComponent(token)}`;

function askToken() { $('#token-box').classList.remove('hidden'); }
$('#token-form').addEventListener('submit', (e) => {
  e.preventDefault();
  token = $('#token-input').value.trim();
  try { localStorage.setItem('segkit-token', token); } catch (err) { /* ignore */ }
  $('#token-box').classList.add('hidden');
  start();
});

// ---------------------------------------------------------------- upload
let chosen = null;
const drop = $('#drop');
$('#file').addEventListener('change', (e) => choose(e.target.files));
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); choose(e.dataTransfer.files); });

const DROP_TEXT = $('#drop-text').textContent;
const MODEL_EXT = ['.glb', '.gltf', '.fbx', '.obj', '.dae', '.stl', '.off', '.e57', '.las', '.laz', '.ply', '.txt', '.csv', '.npz'];
const extOf = (name) => (name.match(/\.[^.]+$/) || [''])[0].toLowerCase();

// One file is uploaded as it is. Several files (a .gltf with its .bin and textures, an .obj with its .mtl)
// are packed into one .zip in the browser; the service unpacks it and segments the main model.
function choose(files) {
  const list = files ? Array.from(files) : [];
  if (list.length <= 1) {
    chosen = list[0] || null;
  } else {
    const main = list.filter((f) => MODEL_EXT.includes(extOf(f.name)))
      .sort((a, b) => MODEL_EXT.indexOf(extOf(a.name)) - MODEL_EXT.indexOf(extOf(b.name)))[0];
    if (!main) {
      chosen = null;
      $('#drop-text').textContent = 'None of these files is a model or point cloud.';
      $('#upload').disabled = true;
      return;
    }
    chosen = { files: list, name: main.name.replace(/\.[^.]+$/, '') + '.zip', size: list.reduce((s, f) => s + f.size, 0) };
  }
  $('#drop-text').textContent = !chosen ? DROP_TEXT : chosen.files
    ? `${chosen.files.length} files, sent as ${chosen.name} (${(chosen.size / 2 ** 20).toFixed(1)} MB)`
    : `${chosen.name}  (${(chosen.size / 2 ** 20).toFixed(1)} MB)`;
  $('#upload').disabled = !chosen;
}


$('#upload').addEventListener('click', async () => {
  if (!chosen) return;
  $('#upbar').classList.remove('hidden');
  $('#upload').disabled = true;
  upProgress(0);
  try {
    if (chosen.files) $('#upmsg').textContent = 'packing files...';
    const r = await uploadAny(chosen.files ? await zipFiles(chosen.files, chosen.name) : chosen);
    $('#upmsg').textContent = 'uploaded, queued';
    choose(null);
    await loadJobs();
    select(r.id);
  } catch (e) {
    if (e.status === 401) askToken();
    $('#upmsg').textContent = `upload failed: ${e.message}`;
    $('#upload').disabled = false;
  } finally {
    $('#upbar').classList.add('hidden');
  }
});

// ---------------------------------------------------------------- upload transports
const CHUNK = 4 << 20;
const RETRIES = 3;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

function upProgress(frac) {
  $('#upbar div').style.width = `${(100 * frac).toFixed(1)}%`;
  $('#upmsg').textContent = `uploading ${(100 * frac).toFixed(0)}%`;
}

async function uploadHttp(f) {
  const init = await (await api(`/api/uploads?filename=${encodeURIComponent(f.name)}`, { method: 'POST' })).json();
  const { id, chunk_size } = init;
  try {
    for (let index = 0, start = 0; start < f.size; index++, start += chunk_size) {
      const blob = f.slice(start, Math.min(start + chunk_size, f.size));
      let last = null;
      for (let attempt = 1; attempt <= RETRIES; attempt++) {
        try {
          const r = await api(`/api/uploads/${id}?index=${index}`, {
            method: 'PUT', headers: { 'Content-Type': 'application/octet-stream' }, body: blob,
          });
          upProgress((await r.json()).received / f.size);
          last = null;
          break;
        } catch (e) {
          last = e;
          if (e.status && e.status < 500 && e.status !== 429) break;
          await sleep(400 * attempt);
        }
      }
      if (last) throw last;
    }
    return await (await api(`/api/uploads/${id}/complete`, { method: 'POST' })).json();
  } catch (e) {
    await api(`/api/uploads/${id}`, { method: 'DELETE' }).catch(() => {});
    throw e;
  }
}

function uploadWs(f) {
  return new Promise((resolve, reject) => {
    if (!f.size) { reject(new Error('empty file')); return; }
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${scheme}://${location.host}/api/ws/upload?token=${encodeURIComponent(token)}` +
      `&filename=${encodeURIComponent(f.name)}`);
    ws.binaryType = 'arraybuffer';
    let offset = 0, settled = false;
    const fail = (e) => {
      if (settled) return;
      settled = true;
      try { ws.close(); } catch (err) { /* ignore */ }
      reject(e);
    };
    const send = () => {
      if (offset >= f.size) { ws.send(JSON.stringify({ done: true })); return; }
      const end = Math.min(offset + CHUNK, f.size);
      f.slice(offset, end).arrayBuffer().then((buf) => ws.send(buf)).catch(fail);
    };
    ws.onerror = () => fail(new Error('websocket upload failed (connection)'));
    ws.onclose = (e) => { if (!settled && e.code !== 1000) fail(new Error(`websocket closed (${e.code})`)); };
    ws.onopen = () => { ws.send(JSON.stringify({ start: f.size, name: f.name })); send(); };
    ws.onmessage = (e) => {
      let m;
      try { m = JSON.parse(e.data); } catch (err) { return; }
      if (m.error) { fail(new Error(m.error)); return; }
      if (m.received != null) { offset = m.received; upProgress(offset / f.size); send(); return; }
      if (m.id) { settled = true; resolve(m); ws.close(); }
    };
  });
}

async function uploadAny(f) {
  try {
    return await uploadHttp(f);
  } catch (e) {
    if (!(e.network || (e.status && e.status >= 500))) throw e;
    $('#upmsg').textContent = 'HTTP upload blocked, trying websocket...';
    return await uploadWs(f);
  }
}

// ---------------------------------------------------------------- jobs
const fmtTime = (t) => new Date(t * 1000).toLocaleString();
function statusText(j) {
  if (j.status === 'running') return `running: ${j.stage} (${Math.round(100 * j.progress)}%)`;
  return j.status;
}

async function loadJobs() {
  const jobs = await (await api('/api/jobs')).json();
  const tb = $('#jobs tbody');
  tb.innerHTML = '';
  $('#no-jobs').classList.toggle('hidden', jobs.length > 0);
  for (const j of jobs) {
    const tr = document.createElement('tr');
    if (selected && selected.id === j.id) tr.classList.add('sel');
    tr.innerHTML = `<td></td><td>${j.kind === 'mesh' ? 'Mesh' : 'Point cloud'}</td>
      <td class="status-${j.status}">${statusText(j)}</td><td class="small">${fmtTime(j.created)}</td>
      <td><button class="link">${j.status === 'done' ? 'Open' : 'Details'}</button></td>`;
    tr.cells[0].textContent = j.filename;
    tr.querySelector('button').addEventListener('click', () => select(j.id));
    tb.appendChild(tr);
  }
  const busy = jobs.some((j) => j.status === 'queued' || j.status === 'running');
  clearTimeout(pollTimer);
  if (busy) pollTimer = setTimeout(async () => {
    await loadJobs();
    if (selected && selected.status !== 'done' && selected.status !== 'failed') select(selected.id);
  }, 2000);
  return jobs;
}
$('#refresh').addEventListener('click', loadJobs);

async function select(id) {
  const j = await (await api(`/api/jobs/${id}`)).json();
  const changed = !selected || selected.id !== id || selected.status !== j.status;
  selected = j;
  history.replaceState(null, '', `#job=${id}`);
  document.querySelectorAll('#jobs tr').forEach((tr) => tr.classList.remove('sel'));
  $('#result').classList.remove('hidden');
  $('#result-title').textContent = j.filename;
  if (j.status !== 'done') {
    $('#result-meta').textContent = statusText(j);
    $('#classes tbody').innerHTML = '';
    $('#downloads').innerHTML = j.status === 'failed' ? `<li>Failed</li>` : '';
    if (j.status === 'failed') {
      const pre = document.createElement('pre'); pre.className = 'err'; pre.textContent = j.error || '';
      $('#downloads').appendChild(pre);
    }
    $('#preview').removeAttribute('src');
    clearViewer(j.status === 'failed' ? 'No result.' : 'Waiting for the result...');
    return;
  }
  if (!changed) return;
  const r = j.result;
  const n = r.kind === 'mesh' ? `${r.faces.toLocaleString()} faces` : `${r.points.toLocaleString()} points`;
  $('#result-meta').textContent = `${n}, ${r.seconds.toFixed(0)} s, classes: ${r.classes}`;
  const colors = info.models[r.kind].colors;
  const tb = $('#classes tbody');
  tb.innerHTML = '';
  r.class_names.forEach((name, i) => {
    const share = r.share_percent[name];
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><input type="checkbox" checked data-class="${i}"></td>
      <td><span class="swatch" style="background:${colors[i]}"></span> ${name.replace('_', '/')}</td>
      <td class="num">${share.toFixed(1)}%</td>`;
    if (share === 0) tr.classList.add('muted');
    tr.querySelector('input').addEventListener('change', (e) => toggleClass(i, e.target.checked));
    tb.appendChild(tr);
  });
  const dl = $('#downloads');
  dl.innerHTML = '';
  for (const f of Object.keys(FILE_LABELS)) {
    if (!r.files.includes(f)) continue;
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = fileUrl(j.id, f); a.textContent = FILE_LABELS[f]; a.download = '';
    li.appendChild(a); dl.appendChild(li);
  }
  $('#preview').src = fileUrl(j.id, 'preview.jpg');
  showIn3D(j);
}

// ---------------------------------------------------------------- viewer
const box = $('#viewer');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf7f8fa);
const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.01, 1e6);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8890a0, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(1, 2, 1.5); scene.add(sun);
const root = new THREE.Group(); root.rotation.x = -Math.PI / 2; scene.add(root);  // data is z-up
let byClass = {};

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(box);
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

function clearViewer(msg) {
  root.clear(); byClass = {};
  $('#viewer-msg').textContent = msg || '';
}

function frame() {
  const b = new THREE.Box3().setFromObject(root);
  const c = b.getCenter(new THREE.Vector3()), r = b.getSize(new THREE.Vector3()).length() / 2 || 1;
  controls.target.copy(c);
  camera.position.copy(c).add(new THREE.Vector3(r * 1.3, r * 0.9, r * 1.3));
  camera.near = r / 500; camera.far = r * 50; camera.updateProjectionMatrix();
}

function toggleClass(i, on) { (byClass[i] || []).forEach((o) => { o.visible = on; }); }

async function showIn3D(j) {
  clearViewer('Loading 3D view...');
  try {
    if (j.result.kind === 'mesh') {
      const buf = await (await api(`/api/jobs/${j.id}/files/mesh_labelled.glb`)).arrayBuffer();
      const gltf = await new GLTFLoader().parseAsync(buf, '');
      const names = j.result.class_names;
      gltf.scene.traverse((o) => {
        if (!o.isMesh) return;
        const name = (o.name || (o.parent && o.parent.name) || '');
        const i = names.findIndex((n) => name === n || name.startsWith(n + '_') || name.startsWith(n + '.'));
        if (i >= 0) (byClass[i] = byClass[i] || []).push(o);
        o.material.side = THREE.DoubleSide;
      });
      root.add(gltf.scene);
    } else {
      const buf = await (await api(`/api/jobs/${j.id}/files/viewer.ply`)).arrayBuffer();
      const loader = new PLYLoader();
      loader.setCustomPropertyNameMapping({ label: ['label'] });
      const g = loader.parse(buf);
      const lab = g.getAttribute('label').array, pos = g.getAttribute('position').array, col = g.getAttribute('color').array;
      const groups = {};
      for (let k = 0; k < lab.length; k++) (groups[lab[k]] = groups[lab[k]] || []).push(k);
      for (const [c, ids] of Object.entries(groups)) {
        const p = new Float32Array(ids.length * 3), q = new Float32Array(ids.length * 3);
        ids.forEach((k, m) => { for (let d = 0; d < 3; d++) { p[3 * m + d] = pos[3 * k + d]; q[3 * m + d] = col[3 * k + d]; } });
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(p, 3));
        geo.setAttribute('color', new THREE.BufferAttribute(q, 3));
        const pts = new THREE.Points(geo, new THREE.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: true }));
        root.add(pts);
        (byClass[c] = byClass[c] || []).push(pts);
      }
    }
    document.querySelectorAll('#classes input').forEach((cb) => toggleClass(Number(cb.dataset.class), cb.checked));
    frame();
    $('#viewer-msg').textContent = '';
  } catch (e) {
    $('#viewer-msg').textContent = `Could not show the 3D view: ${e.message}`;
  }
}

// ---------------------------------------------------------------- start
async function start() {
  if (!token) { askToken(); return; }
  try {
    info = await (await api('/api/info')).json();
  } catch (e) { return; }
  $('#accepted').textContent = `Point clouds: ${info.accepted.pointcloud.join(' ')}   Meshes: ${info.accepted.mesh.join(' ')}   ` +
    `Models in several files: select all of them, or upload one .zip   ` +
    `(up to ${info.max_upload_gb} GB)`;
  const ws = () => api('/api/info').then((r) => r.json()).then((i) => {
    info = i;
    $('#worker-state').textContent = i.worker === 'ready' ? '' : `Model: ${i.worker}${i.worker_error ? ' - ' + i.worker_error : ''}`;
    if (i.worker !== 'ready' && i.worker !== 'failed') setTimeout(ws, 3000);
  }).catch(() => {});
  ws();
  const jobs = await loadJobs();
  const want = (location.hash.match(/job=([0-9a-f]+)/) || [])[1];  // #job=<id> opens that job (shareable link)
  if (want && jobs.some((j) => j.id === want)) select(want);
}
start();
