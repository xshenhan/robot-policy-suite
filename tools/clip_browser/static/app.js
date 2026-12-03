/* Clip Browser front end: overview grid, session and table views, and a synchronized multi-camera player
   with state and command charts. Served by tools/clip_browser/serve.py. */
'use strict';

const LABELS = {
  policy: { name: 'Policy rollout', plural: 'Policy rollouts', short: 'Policy' },
  teleop: { name: 'Human teleop', plural: 'Human teleop clips', short: 'Teleop' },
  unlabeled: { name: 'Unlabeled', plural: 'Unlabeled clips', short: 'Unlabeled' },
};
const LABEL_ORDER = ['policy', 'teleop', 'unlabeled'];
const CAMERA_NAMES = { ego: 'Head camera', head: 'Head camera', wrist_left: 'Left wrist', wrist_right: 'Right wrist' };
const STORE_PREFIX = 'clip-browser:';
const PAGE_SIZE = 120;
const NO_KEPT_FRAMES = 'Not in the training overlay';
const SVG_NS = 'http://www.w3.org/2000/svg';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function stored(key, fallback) {
  try {
    const raw = localStorage.getItem(STORE_PREFIX + key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch (error) {
    return fallback;
  }
}
function remember(key, value) {
  try { localStorage.setItem(STORE_PREFIX + key, JSON.stringify(value)); } catch (error) { /* Storage is optional; ignore failures. */ }
}

const formatInt = (n) => Number(n || 0).toLocaleString('en-US');
const pad2 = (n) => String(n).padStart(2, '0');
function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${pad2(m)}:${pad2(s % 60)}` : `${m}:${pad2(s % 60)}`;
}
function formatSpan(seconds) {
  if (seconds >= 3600) return `${(seconds / 3600).toFixed(2)} h`;
  return `${(seconds / 60).toFixed(1)} min`;
}
function clockOf(seconds) {
  if (seconds === null || seconds === undefined) return '—';
  return `${pad2(Math.floor(seconds / 3600))}:${pad2(Math.floor((seconds % 3600) / 60))}:${pad2(seconds % 60)}`;
}
function niceStep(range, target) {
  const raw = range / Math.max(1, target);
  const power = 10 ** Math.floor(Math.log10(raw || 1));
  const unit = raw / power;
  return (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 2.5 ? 2.5 : unit <= 5 ? 5 : 10) * power;
}
function svg(tag, attributes = {}, parent) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}
const labelChip = (label) => `<span class="chip"><i class="swatch ${label}"></i>${LABELS[label].name}</span>`;

const state = {
  summary: null,
  clips: [],
  byId: new Map(),
  sessions: [],
  sessionById: new Map(),
  dates: [],
  filters: Object.assign(
    { q: '', label: 'all', training: 'all', quality: 'all', sort: 'time', view: 'grid' },
    stored('filters', {})),
  filtered: [],
  filteredIds: new Set(),
  gridShown: 0,
  tableSort: { key: 'time', asc: true },
  overviewScroll: 0,
  detail: null,
};

/* ---------- Tooltip ---------- */

const tooltip = $('#tooltip');
function showTip(html, x, y) {
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  let left = x + 14;
  let top = y + 16;
  if (left + box.width > window.innerWidth - 8) left = x - box.width - 14;
  if (top + box.height > window.innerHeight - 8) top = y - box.height - 14;
  tooltip.style.left = `${Math.max(8, left)}px`;
  tooltip.style.top = `${Math.max(8, top)}px`;
}
function hideTip() { tooltip.hidden = true; }

function clipTip(clip) {
  const training = clip.training;
  let keptRow = '';
  if (training?.kept_frames) {
    keptRow = `<div class="tt-row"><span>Kept for training</span><b>${formatInt(training.kept_frames)} f</b></div>`;
  } else if (training) {
    keptRow = `<div class="tt-row">${NO_KEPT_FRAMES}</div>`;
  }
  return `<div class="tt-title"><i class="swatch ${clip.label}"></i>Clip ${clip.index} · ${LABELS[clip.label].name}</div>
    <div class="tt-row"><span>Duration</span><b>${formatDuration(clip.duration)}</b></div>
    <div class="tt-row"><span>Frames</span><b>${formatInt(clip.frames)}</b></div>${keptRow}`;
}

/* ---------- Data ---------- */

async function fetchSummary() {
  const response = await fetch('/api/summary', { cache: 'no-store' });
  if (!response.ok) throw new Error(`summary request failed (${response.status})`);
  return response.json();
}

async function loadSummary(prefetched) {
  const summary = prefetched || await fetchSummary();
  state.summary = summary;
  state.clips = summary.clips;
  state.byId = new Map(summary.clips.map((clip) => [clip.id, clip]));

  const sessions = new Map();
  for (const clip of summary.clips) {
    let session = sessions.get(clip.session);
    if (!session) {
      session = { id: clip.session, date: clip.date, start: clip.session_start, clips: [] };
      sessions.set(clip.session, session);
    }
    session.clips.push(clip);
  }
  for (const session of sessions.values()) {
    session.clips.sort((a, b) => a.index - b.index);
    let cursor = 0;
    for (const clip of session.clips) {
      clip.offset = Number.isFinite(clip.clip_offset) ? clip.clip_offset : cursor;
      cursor = clip.offset + clip.frames;
    }
    session.frames = Math.max(...session.clips.map((clip) => clip.offset + clip.frames));
    session.fps = session.clips[0].fps || 30;
    session.span = session.frames / session.fps;
  }
  state.sessions = [...sessions.values()].sort((a, b) =>
    (a.date || '').localeCompare(b.date || '') || (a.start ?? 0) - (b.start ?? 0) || a.id.localeCompare(b.id));
  state.sessions.forEach((session, index) => { session.number = index + 1; });
  state.sessionById = sessions;
  state.dates = [...new Set(summary.clips.map((clip) => clip.date).filter(Boolean))].sort();

  for (const clip of summary.clips) {
    clip.motionTotal = (clip.motion?.left || 0) + (clip.motion?.right || 0);
    clip.search = [clip.name, clip.session, clockOf(clip.session_start), clip.collector, clip.quality,
      LABELS[clip.label].name, `#${clip.index}`, clip.dagger || ''].join(' ').toLowerCase();
  }

  const tasks = [...new Set(summary.clips.map((clip) => clip.task).filter(Boolean))];
  const title = summary.title || [tasks.join(', '), state.dates.join(', ')].filter(Boolean).join(' · ');
  $('#dataset-title').textContent = title || summary.root;
  document.title = title ? `${title} · Clip Browser` : 'Clip Browser';
  updateStatus();
}

function updateStatus() {
  const summary = state.summary;
  if (!summary) return;
  const when = new Date(summary.scanned_at * 1000);
  const parts = [`${formatInt(summary.clips.length)} clips indexed ${pad2(when.getHours())}:${pad2(when.getMinutes())}`];
  if (summary.error_count) parts.push(`${summary.error_count} unreadable`);
  $('#index-status').textContent = parts.join(' · ');
  $('#index-status').title = summary.error_count
    ? `Unreadable files (often still syncing):\n${summary.errors.slice(0, 10).map((e) => e.file).join('\n')}`
    : summary.root;

  let overlayError = $('#overlay-error');
  if (!overlayError && summary.overlay_error) {
    overlayError = document.createElement('p');
    overlayError.id = 'overlay-error';
    overlayError.setAttribute('role', 'status');
    $('#overview').before(overlayError);
  }
  if (overlayError) {
    overlayError.textContent = summary.overlay_error || '';
    overlayError.hidden = !summary.overlay_error;
  }
}

/* ---------- Overview ---------- */

function renderTiles() {
  const clips = state.clips;
  const byLabel = Object.fromEntries(LABEL_ORDER.map((label) => [label, { count: 0, seconds: 0 }]));
  let seconds = 0;
  let keptSeconds = 0;
  let keptSegments = 0;
  let keptClips = 0;
  const collectors = new Set();
  for (const clip of clips) {
    byLabel[clip.label].count += 1;
    byLabel[clip.label].seconds += clip.duration;
    seconds += clip.duration;
    if (clip.collector) collectors.add(clip.collector);
    if (clip.training?.kept_frames) {
      keptSeconds += clip.training.kept_frames / clip.fps;
      keptSegments += clip.training.kept.length;
      keptClips += 1;
    }
  }
  const fps = clips[0]?.fps || 30;
  const total = clips.length || 1;
  const bar = LABEL_ORDER.filter((label) => byLabel[label].count)
    .map((label) => `<span class="bg-${label}" style="flex:${byLabel[label].count}" title="${LABELS[label].name}"></span>`).join('');
  const tile = (label, value, sub, extra = '', swatch = '') => `
    <div class="tile">
      <div class="tile-label">${swatch ? `<i class="swatch ${swatch}"></i>` : ''}${label}</div>
      <div class="tile-value num">${value}</div>
      <div class="tile-sub num">${sub}</div>${extra}
    </div>`;
  const labelTile = (label) => tile(LABELS[label].plural,
    formatInt(byLabel[label].count),
    `${formatSpan(byLabel[label].seconds)} · ${Math.round((byLabel[label].count / total) * 100)}% of clips`, '', label);
  const overlay = state.summary.overlay;
  const keptTile = overlay
    ? tile('Kept for training', formatSpan(keptSeconds),
      `${formatInt(keptSegments)} segments from ${formatInt(keptClips)} of ${formatInt(clips.length)} clips`, '', 'kept')
    : tile('Kept for training', '—', 'No training overlay loaded', '', 'kept');
  $('#tiles').innerHTML = [
    tile('Clips', formatInt(clips.length),
      `${formatInt(state.sessions.length)} sessions · ${formatInt(collectors.size)} collector${collectors.size === 1 ? '' : 's'}`,
      `<div class="tile-bar">${bar}</div>`),
    tile('Recorded', formatSpan(seconds), `${formatInt(clips.reduce((n, c) => n + c.frames, 0))} frames at ${fps} fps`),
    labelTile('policy'),
    labelTile('teleop'),
    labelTile('unlabeled'),
    keptTile,
  ].join('');
}

function segmented(container, options, value, onChange) {
  container.innerHTML = options.map((option) => `
    <button type="button" data-value="${escapeHtml(option.value)}" aria-pressed="${option.value === value}">
      ${option.swatch ? `<i class="swatch ${option.swatch}"></i>` : ''}${escapeHtml(option.label)}
      ${option.count !== undefined ? `<span class="count num">${formatInt(option.count)}</span>` : ''}
    </button>`).join('');
  container.onclick = (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    $$('button', container).forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
    onChange(button.dataset.value);
  };
}

function renderToolbar() {
  const f = state.filters;
  const counts = Object.fromEntries(LABEL_ORDER.map((label) => [label, state.clips.filter((c) => c.label === label).length]));
  segmented($('#label-filter'), [
    { value: 'all', label: 'All', count: state.clips.length },
    ...LABEL_ORDER.filter((label) => counts[label]).map((label) => ({ value: label, label: LABELS[label].short, count: counts[label], swatch: label })),
  ], f.label, (value) => { f.label = value; applyFilters(); });

  const trainingBox = $('#training-filter');
  trainingBox.hidden = !state.summary.overlay;
  if (!state.summary.overlay) f.training = 'all';
  segmented(trainingBox, [
    { value: 'all', label: 'Any use' },
    { value: 'kept', label: 'Kept', swatch: 'kept' },
    { value: 'not', label: 'Not kept' },
  ], f.training, (value) => { f.training = value; applyFilters(); });

  const qualities = [...new Set(state.clips.map((c) => c.quality).filter(Boolean))].sort();
  const quality = $('#quality-filter');
  quality.hidden = qualities.length < 2;
  quality.innerHTML = `<option value="all">All quality</option>${qualities.map((q) => `<option value="${escapeHtml(q)}">Quality: ${escapeHtml(q)}</option>`).join('')}`;
  if (!qualities.includes(f.quality)) f.quality = 'all';
  quality.value = f.quality;
  quality.onchange = () => { f.quality = quality.value; applyFilters(); };

  const sort = $('#sort');
  sort.value = f.sort;
  sort.onchange = () => { f.sort = sort.value; state.tableSort = { key: 'time', asc: true }; applyFilters(); };

  const search = $('#search');
  search.value = f.q;
  let timer = null;
  search.oninput = () => {
    clearTimeout(timer);
    timer = setTimeout(() => { f.q = search.value; applyFilters(); }, 120);
  };

  $$('#view-switch button').forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.view === f.view)));
  $('#view-switch').onclick = (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    f.view = button.dataset.view;
    $$('#view-switch button').forEach((b) => b.setAttribute('aria-pressed', String(b === button)));
    applyFilters();
  };
}

function trainingMatches(clip, mode) {
  if (mode === 'all') return true;
  const kept = (clip.training?.kept_frames || 0) > 0;
  return mode === 'kept' ? kept : !kept;
}

const SORTERS = {
  time: null,
  'duration-desc': (a, b) => b.duration - a.duration,
  'duration-asc': (a, b) => a.duration - b.duration,
  'motion-desc': (a, b) => b.motionTotal - a.motionTotal,
  'motion-asc': (a, b) => a.motionTotal - b.motionTotal,
};

function applyFilters() {
  const f = state.filters;
  const terms = f.q.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const list = state.clips.filter((clip) =>
    (f.label === 'all' || clip.label === f.label)
    && (f.quality === 'all' || clip.quality === f.quality)
    && trainingMatches(clip, f.training)
    && terms.every((term) => clip.search.includes(term)));
  if (SORTERS[f.sort]) list.sort(SORTERS[f.sort]);
  state.filtered = list;
  state.filteredIds = new Set(list.map((clip) => clip.id));
  remember('filters', f);
  renderResults();
}

function renderResults() {
  const list = state.filtered;
  const seconds = list.reduce((sum, clip) => sum + clip.duration, 0);
  $('#result-count').innerHTML = list.length === state.clips.length
    ? `<span class="num">${formatInt(list.length)}</span> clips · <span class="num">${formatSpan(seconds)}</span>`
    : `Showing <span class="num">${formatInt(list.length)}</span> of <span class="num">${formatInt(state.clips.length)}</span> clips · <span class="num">${formatSpan(seconds)}</span>`;
  const view = state.filters.view;
  $('#view-grid').hidden = view !== 'grid';
  $('#view-sessions').hidden = view !== 'sessions';
  $('#view-table').hidden = view !== 'table';
  $('#grid-sentinel').hidden = view !== 'grid';
  const empty = $('#empty');
  if (!state.clips.length) {
    empty.hidden = false;
    empty.innerHTML = `<h3>No clips yet</h3><p>Nothing indexed under <code>${escapeHtml(state.summary.root)}</code>.<br>
      Copy clip JSON and videos there, then press the rescan button.</p>`;
    $('#view-grid').innerHTML = $('#view-sessions').innerHTML = $('#view-table').innerHTML = '';
    return;
  }
  if (!list.length) {
    empty.hidden = false;
    empty.innerHTML = '<h3>No clips match</h3><p>Try clearing the search or the filters.</p>';
  } else {
    empty.hidden = true;
  }
  if (view === 'grid') renderGrid();
  if (view === 'sessions') renderSessions();
  if (view === 'table') renderTable();
}

function keptTrack(clip) {
  if (!clip.training) return '';
  const spans = clip.training.kept.map(([a, b]) =>
    `<span style="left:${(a / clip.frames) * 100}%;width:${((b - a) / clip.frames) * 100}%"></span>`).join('');
  return `<div class="kept-track" title="${trainingSummary(clip)}">${spans}</div>`;
}

function cardHtml(clip) {
  const id = encodeURIComponent(clip.id);
  const hasVideo = clip.cameras.some((camera) => camera.available);
  const image = state.summary.thumbnails && hasVideo
    ? `<img loading="lazy" decoding="async" alt="" src="/thumbs/${id}.jpg">` : '';
  const date = state.dates.length > 1 ? `${clip.date} ` : '';
  return `<a class="card" href="#/clip/${id}" data-id="${escapeHtml(clip.id)}">
    <div class="thumb">
      <div class="placeholder"><div><svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3"></rect><path d="m10 9.5 4.5 2.5-4.5 2.5z"></path></svg>${hasVideo ? '' : 'Video not synced'}</div></div>
      ${image}
      <span class="chip"><i class="swatch ${clip.label}"></i>${LABELS[clip.label].short}</span>
      <span class="duration num">${formatDuration(clip.duration)}</span>
    </div>
    <div class="card-body">
      <div class="card-title"><span>Clip ${clip.index}</span><span class="muted num">${formatInt(clip.frames)} frames</span></div>
      <div class="card-meta"><span class="num">${date}Session ${clockOf(clip.session_start)}</span><span>${escapeHtml(clip.quality)}</span></div>
      ${keptTrack(clip)}
    </div>
  </a>`;
}

function renderGrid(append = false) {
  const grid = $('#view-grid');
  if (!append) {
    grid.innerHTML = '';
    state.gridShown = 0;
  }
  const next = state.filtered.slice(state.gridShown, state.gridShown + PAGE_SIZE);
  grid.insertAdjacentHTML('beforeend', next.map(cardHtml).join(''));
  state.gridShown += next.length;
}

function sessionStrip(session, { currentId = null, labels = false, width = 0, scale = session.frames } = {}) {
  return session.clips.map((clip) => {
    const left = (clip.offset / scale) * 100;
    const size = (clip.frames / scale) * 100;
    const dim = currentId ? '' : (state.filteredIds.has(clip.id) ? '' : ' dim');
    const current = clip.id === currentId ? ' current' : '';
    const kept = clip.training?.kept_frames
      ? clip.training.kept.map(([a, b]) => `<span class="kept-mark" style="left:${(a / clip.frames) * 100}%;width:${((b - a) / clip.frames) * 100}%"></span>`).join('')
      : '';
    const text = labels && width * (size / 100) > 30 ? `<span class="seg-label">${clip.index}</span>` : '';
    return `<button type="button" class="seg bg-${clip.label}${dim}${current}" data-id="${escapeHtml(clip.id)}"
      style="left:${left}%;width:max(3px, calc(${size}% - 2px))" aria-label="Clip ${clip.index}, ${LABELS[clip.label].name}, ${formatDuration(clip.duration)}">${kept}${text}</button>`;
  }).join('');
}

function renderSessions() {
  const box = $('#view-sessions');
  const visible = state.sessions.filter((session) => session.clips.some((clip) => state.filteredIds.has(clip.id)));
  if (!visible.length) {
    box.innerHTML = '';
    return;
  }
  const maxSpan = Math.max(...visible.map((session) => session.span));
  const step = niceStep(maxSpan, 7);
  const ticks = [];
  for (let t = 0; t <= maxSpan + 1e-6; t += step) {
    ticks.push(`<span style="left:${(t / maxSpan) * 100}%">${t >= 60 ? formatDuration(t) : `${t}s`}</span>`);
  }
  const multiDate = state.dates.length > 1;
  box.innerHTML = `<div class="session-axis"><div class="muted" style="font-size:12px">Session start</div><div class="axis-track">${ticks.join('')}</div></div>`
    + visible.map((session) => {
      const scaleFrames = maxSpan * session.fps;
      return `<div class="session-row">
        <div class="session-label"><strong class="num">${multiDate ? `${session.date} ` : ''}${clockOf(session.start)}</strong>
          <span class="num">${session.clips.length} clips · ${formatDuration(session.span)}</span></div>
        <div class="strip">${sessionStrip(session, { scale: scaleFrames })}</div>
      </div>`;
    }).join('');
}

const TABLE_COLUMNS = [
  { key: 'time', label: 'Clip', value: (c) => c.index, cell: (c) => `Clip ${c.index}` },
  { key: 'session', label: 'Session', value: (c) => `${c.date} ${clockOf(c.session_start)}`, cell: (c) => `${state.dates.length > 1 ? `${c.date} ` : ''}${clockOf(c.session_start)}` },
  { key: 'label', label: 'Label', value: (c) => c.label, cell: (c) => `<span class="dot-label"><i class="swatch ${c.label}"></i>${LABELS[c.label].name}</span>` },
  { key: 'frames', label: 'Frames', right: true, value: (c) => c.frames, cell: (c) => formatInt(c.frames) },
  { key: 'duration', label: 'Duration', right: true, value: (c) => c.duration, cell: (c) => formatDuration(c.duration) },
  { key: 'kept', label: 'Kept frames', right: true, value: (c) => c.training?.kept_frames ?? -1, cell: (c) => {
    if (!c.training) return '—';
    return c.training.kept_frames ? formatInt(c.training.kept_frames) : NO_KEPT_FRAMES;
  } },
  { key: 'quality', label: 'Quality', value: (c) => c.quality, cell: (c) => escapeHtml(c.quality || '—') },
  { key: 'collector', label: 'Collector', value: (c) => c.collector, cell: (c) => escapeHtml(c.collector || '—') },
  { key: 'motion-left', label: 'Left arm path', right: true, value: (c) => c.motion?.left || 0, cell: (c) => `${(c.motion?.left || 0).toFixed(2)} m` },
  { key: 'motion-right', label: 'Right arm path', right: true, value: (c) => c.motion?.right || 0, cell: (c) => `${(c.motion?.right || 0).toFixed(2)} m` },
];

function renderTable() {
  const { key, asc } = state.tableSort;
  let rows = state.filtered;
  if (key !== 'time' || !asc) {
    const column = TABLE_COLUMNS.find((c) => c.key === key);
    const order = new Map(state.clips.map((clip, index) => [clip.id, index]));
    rows = [...rows].sort((a, b) => {
      let va = column.value(a);
      let vb = column.value(b);
      if (key === 'time') { va = order.get(a.id); vb = order.get(b.id); }
      const result = typeof va === 'number' ? va - vb : String(va).localeCompare(String(vb));
      return asc ? result : -result;
    });
  }
  $('#view-table').innerHTML = `<table>
    <thead><tr>${TABLE_COLUMNS.map((c) => `<th data-key="${c.key}" class="${c.right ? 'right' : ''}${c.key === key ? ` sorted${asc ? ' asc' : ''}` : ''}">${c.label}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((clip) => `<tr data-id="${escapeHtml(clip.id)}">${TABLE_COLUMNS.map((c) => `<td class="num${c.right ? ' right' : ''}">${c.cell(clip)}</td>`).join('')}</tr>`).join('')}</tbody>
  </table>`;
}

function bindOverview() {
  const grid = $('#view-grid');
  grid.addEventListener('load', (event) => { if (event.target.tagName === 'IMG') event.target.classList.add('loaded'); }, true);
  grid.addEventListener('error', (event) => { if (event.target.tagName === 'IMG') event.target.remove(); }, true);
  new IntersectionObserver((entries) => {
    if (entries.some((entry) => entry.isIntersecting) && state.filters.view === 'grid'
        && state.gridShown < state.filtered.length && !$('#overview').hidden) {
      renderGrid(true);
    }
  }, { rootMargin: '900px' }).observe($('#grid-sentinel'));

  const sessions = $('#view-sessions');
  sessions.addEventListener('click', (event) => {
    const seg = event.target.closest('.seg');
    if (seg) location.hash = `#/clip/${encodeURIComponent(seg.dataset.id)}`;
  });
  sessions.addEventListener('mousemove', (event) => {
    const seg = event.target.closest('.seg');
    if (!seg) return hideTip();
    showTip(clipTip(state.byId.get(seg.dataset.id)), event.clientX, event.clientY);
  });
  sessions.addEventListener('mouseleave', hideTip);

  const table = $('#view-table');
  table.addEventListener('click', (event) => {
    const header = event.target.closest('th');
    if (header) {
      const key = header.dataset.key;
      state.tableSort = state.tableSort.key === key ? { key, asc: !state.tableSort.asc } : { key, asc: key === 'time' || key === 'session' || key === 'label' || key === 'quality' || key === 'collector' };
      renderTable();
      return;
    }
    const row = event.target.closest('tr[data-id]');
    if (row) location.hash = `#/clip/${encodeURIComponent(row.dataset.id)}`;
  });
}

/* ---------- Charts ---------- */

function lineChart(container, options) {
  const { frames, fps, height = 170, lines, format, suffix = '', kept = [], onSeek, title = '', compact = false } = options;
  const chart = document.createElement('div');
  chart.className = 'chart';
  container.appendChild(chart);
  let playheadFrame = 0;
  let parts = null;

  function draw() {
    const width = chart.clientWidth;
    if (!width) return;
    chart.innerHTML = '';
    const directLabels = lines.length > 1;
    const margin = { left: 48, right: directLabels ? 22 : 8, top: compact ? 6 : 8, bottom: compact ? 6 : 20 };
    const innerWidth = Math.max(10, width - margin.left - margin.right);
    const innerHeight = height - margin.top - margin.bottom;
    let low = Infinity;
    let high = -Infinity;
    for (const line of lines) {
      for (const values of [line.state, line.command]) {
        for (const v of values || []) {
          if (Number.isFinite(v)) { low = Math.min(low, v); high = Math.max(high, v); }
        }
      }
    }
    if (!Number.isFinite(low)) { low = 0; high = 1; }
    if (high - low < 1e-6) { low -= 0.5; high += 0.5; }
    const pad = (high - low) * 0.08;
    low -= pad;
    high += pad;
    const step = niceStep(high - low, compact ? 2 : 4);
    const decimals = clamp(-Math.floor(Math.log10(step) + 1e-9), 0, 4);
    const x = (frame) => margin.left + (frames > 1 ? (frame / (frames - 1)) * innerWidth : 0);
    const y = (value) => margin.top + (1 - (value - low) / (high - low)) * innerHeight;

    const root = svg('svg', { viewBox: `0 0 ${width} ${height}`, height, role: 'img', 'aria-label': title });
    for (let v = Math.ceil(low / step) * step; v <= high; v += step) {
      svg('line', { class: 'gridline', x1: margin.left, x2: margin.left + innerWidth, y1: y(v), y2: y(v) }, root);
      svg('text', { class: 'tick', x: margin.left - 8, y: y(v) + 3.5, 'text-anchor': 'end' }, root).textContent = `${(Math.abs(v) < step / 1e6 ? 0 : v).toFixed(decimals)}${suffix}`;
    }
    svg('line', { class: 'baseline', x1: margin.left, x2: margin.left + innerWidth, y1: margin.top + innerHeight, y2: margin.top + innerHeight }, root);
    for (const [a, b] of kept) {
      svg('rect', { class: 'kept-band', x: x(a), y: margin.top + innerHeight - 1.5, width: Math.max(2, x(Math.min(b, frames - 1)) - x(a)), height: 3, rx: 1.5 }, root);
    }
    if (!compact) {
      const duration = frames / fps;
      const tStep = niceStep(duration, Math.max(2, Math.floor(innerWidth / 90)));
      for (let t = 0; t <= duration + 1e-6; t += tStep) {
        svg('text', { class: 'tick', x: x(t * fps), y: height - 4, 'text-anchor': t === 0 ? 'start' : 'middle' }, root)
          .textContent = `${Number(t.toFixed(2))}s`;
      }
    }
    if (compact && title) {
      svg('text', { class: 'tick', x: margin.left + 6, y: margin.top + 11, 'font-weight': 600 }, root).textContent = title;
    }
    const pathOf = (values) => {
      let d = '';
      values.forEach((v, i) => { if (Number.isFinite(v)) d += `${d ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`; });
      return d;
    };
    for (const line of lines) {
      if (line.command) svg('path', { class: 'series command', d: pathOf(line.command), stroke: line.color }, root);
      if (line.state) svg('path', { class: 'series', d: pathOf(line.state), stroke: line.color }, root);
    }
    if (directLabels) {
      const ends = lines.map((line) => {
        const values = line.state || line.command || [];
        return { line, y: y(values[values.length - 1] ?? low) };
      }).sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i += 1) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 12);
      for (const end of ends) {
        svg('text', { class: 'direct', x: margin.left + innerWidth + 6, y: end.y + 4 }, root).textContent = end.line.label;
      }
    }
    const hoverLine = svg('line', { class: 'hover-line', y1: margin.top, y2: margin.top + innerHeight, visibility: 'hidden' }, root);
    const dots = lines.map((line) => svg('circle', { class: 'hover-dot', r: 4, fill: line.color, visibility: 'hidden' }, root));
    const playhead = svg('line', { class: 'playhead', y1: margin.top - 2, y2: margin.top + innerHeight }, root);
    const hit = svg('rect', { x: margin.left, y: 0, width: innerWidth, height, fill: 'transparent', style: 'cursor:crosshair' }, root);
    chart.appendChild(root);
    parts = { x, playhead };
    setPlayhead(playheadFrame);

    const frameAt = (event) => {
      const box = root.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * width;
      return clamp(Math.round(((px - margin.left) / innerWidth) * (frames - 1)), 0, frames - 1);
    };
    hit.addEventListener('mousemove', (event) => {
      const frame = frameAt(event);
      hoverLine.setAttribute('x1', x(frame));
      hoverLine.setAttribute('x2', x(frame));
      hoverLine.setAttribute('visibility', 'visible');
      const rows = lines.map((line, i) => {
        const value = line.state?.[frame] ?? line.command?.[frame];
        if (Number.isFinite(value)) {
          dots[i].setAttribute('cx', x(frame));
          dots[i].setAttribute('cy', y(value));
          dots[i].setAttribute('visibility', 'visible');
        }
        const stateValue = line.state?.[frame];
        const commandValue = line.command?.[frame];
        return `<div class="tt-row"><span class="tt-key"><i class="swatch" style="background:${line.color}"></i>${escapeHtml(line.label || title)}</span>
          <b class="num">${Number.isFinite(stateValue) ? format(stateValue) : '—'}${Number.isFinite(commandValue) ? ` <span class="muted">→ ${format(commandValue)}</span>` : ''}</b></div>`;
      }).join('');
      showTip(`<div class="tt-title num">Frame ${frame} · ${(frame / fps).toFixed(2)} s</div>${rows}
        <div class="tt-row" style="margin-top:4px"><span class="muted">state → command · click to seek</span></div>`, event.clientX, event.clientY);
    });
    hit.addEventListener('mouseleave', () => {
      hoverLine.setAttribute('visibility', 'hidden');
      dots.forEach((dot) => dot.setAttribute('visibility', 'hidden'));
      hideTip();
    });
    hit.addEventListener('click', (event) => onSeek?.(frameAt(event)));
  }

  function setPlayhead(frame) {
    playheadFrame = frame;
    if (!parts) return;
    const px = parts.x(frame);
    parts.playhead.setAttribute('x1', px);
    parts.playhead.setAttribute('x2', px);
  }

  const observer = new ResizeObserver(() => draw());
  observer.observe(chart);
  return { setPlayhead, destroy: () => observer.disconnect() };
}

/* ---------- Player ---------- */

class Player {
  constructor(root, clip) {
    this.clip = clip;
    this.fps = clip.fps || 30;
    this.frames = Math.max(1, clip.frames);
    this.videos = $$('video', root);
    this.frame = 0;
    this.playing = false;
    this.loop = stored('loop', true);
    this.rate = stored('rate', 1);
    this.listeners = new Set();
    this.lastSync = 0;
    for (const video of this.videos) {
      video.playbackRate = this.rate;
      video.addEventListener('loadedmetadata', () => this.place(video, this.frame));
      video.addEventListener('error', () => {
        video.closest('.cam').insertAdjacentHTML('beforeend', '<div class="missing">Video could not be loaded</div>');
        this.videos = this.videos.filter((v) => v !== video);
      });
      video.addEventListener('ended', () => { if (video === this.videos[0] && this.playing) this.finish(); });
    }
    this.tick = this.tick.bind(this);
    this.raf = requestAnimationFrame(this.tick);
  }

  on(listener) { this.listeners.add(listener); }
  emit() { for (const listener of this.listeners) listener(this.frame, this); }
  timeFor(video, frame) { return (Number(video.dataset.start || 0) + frame + 0.5) / this.fps; }
  place(video, frame) {
    if (video.readyState >= 1) video.currentTime = this.timeFor(video, frame);
  }

  seek(frame) {
    this.frame = clamp(Math.round(frame), 0, this.frames - 1);
    for (const video of this.videos) this.place(video, this.frame);
    this.clockStart = performance.now();
    this.clockFrame = this.frame;
    this.emit();
  }

  play() {
    if (this.frame >= this.frames - 1) this.seek(0);
    this.playing = true;
    this.clockStart = performance.now();
    this.clockFrame = this.frame;
    for (const video of this.videos) video.play().catch(() => {});
    this.emit();
  }

  pause() {
    this.playing = false;
    for (const video of this.videos) video.pause();
    this.seek(this.frame);
  }

  toggle() { if (this.playing) this.pause(); else this.play(); }

  setRate(rate) {
    this.rate = rate;
    remember('rate', rate);
    for (const video of this.videos) video.playbackRate = rate;
    this.clockStart = performance.now();
    this.clockFrame = this.frame;
  }

  setLoop(loop) { this.loop = loop; remember('loop', loop); }

  finish() {
    if (this.loop) {
      this.seek(0);
      this.play();
    } else {
      this.pause();
      this.seek(this.frames - 1);
    }
  }

  tick(now) {
    if (this.playing) {
      const master = this.videos[0];
      let frame;
      if (master && master.readyState >= 2) {
        const position = master.currentTime * this.fps - Number(master.dataset.start || 0);
        frame = Math.floor(position + 1e-3);
        if (now - this.lastSync > 400) {
          this.lastSync = now;
          for (const video of this.videos.slice(1)) {
            const target = (Number(video.dataset.start || 0) + position) / this.fps;
            if (video.readyState >= 1 && Math.abs(video.currentTime - target) > 0.1) video.currentTime = target;
          }
        }
      } else {
        frame = this.clockFrame + Math.floor(((now - this.clockStart) / 1000) * this.fps * this.rate);
      }
      if (frame >= this.frames - 1) {
        this.finish();
      } else if (frame !== this.frame && frame >= 0) {
        this.frame = frame;
        this.emit();
      }
    }
    this.raf = requestAnimationFrame(this.tick);
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    for (const video of $$('video', document)) {
      video.pause();
      video.removeAttribute('src');
      video.load();
    }
    this.listeners.clear();
  }
}

/* ---------- Detail ---------- */

const ICONS = {
  back: '<svg viewBox="0 0 24 24"><path d="M15 18 9 12l6-6"></path></svg>',
  prev: '<svg viewBox="0 0 24 24"><path d="M15 18 9 12l6-6"></path></svg>',
  next: '<svg viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"></path></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M7 4.5v15l12.5-7.5z"></path></svg>',
  pause: '<svg viewBox="0 0 24 24"><path d="M6.5 4.5h4v15h-4zM13.5 4.5h4v15h-4z"></path></svg>',
  stepBack: '<svg viewBox="0 0 24 24"><path d="M18 6v12M14 6 7 12l7 6"></path></svg>',
  stepForward: '<svg viewBox="0 0 24 24"><path d="M6 6v12M10 6l7 6-7 6"></path></svg>',
  copy: '<svg viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"></rect><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"></path></svg>',
};

function neighbors(clip) {
  const list = state.filteredIds.has(clip.id) ? state.filtered : state.clips;
  const index = list.findIndex((c) => c.id === clip.id);
  return { prev: index > 0 ? list[index - 1] : null, next: index >= 0 && index < list.length - 1 ? list[index + 1] : null, list, index };
}

function trainingSummary(clip) {
  const training = clip.training;
  if (!training) return 'No training overlay';
  if (!training.kept_frames) return NO_KEPT_FRAMES;
  const percent = Math.round((training.kept_frames / clip.frames) * 100);
  return `${formatInt(training.kept_frames)} of ${formatInt(clip.frames)} frames (${percent}%)`;
}

function renderDetail(clipId) {
  teardownDetail();
  const box = $('#detail');
  const clip = state.byId.get(clipId);
  if (!clip) {
    box.innerHTML = `<div class="empty"><h3>Clip not found</h3><p><a class="button" href="#/">Back to all clips</a></p></div>`;
    return;
  }
  const session = state.sessionById.get(clip.session);
  const { prev, next, list, index } = neighbors(clip);
  const training = trainingSummary(clip);
  const cameras = clip.cameras;
  const main = cameras[0];
  const side = cameras.slice(1, 3);
  const cam = (camera) => `<figure class="cam">
      ${camera.available
        ? `<video muted playsinline preload="auto" data-start="${camera.start}" src="/media/${encodeURIComponent(clip.id)}/${encodeURIComponent(camera.name)}"></video>`
        : '<div class="missing">Video not synced yet</div>'}
      <figcaption>${escapeHtml(CAMERA_NAMES[camera.name] || camera.name)}</figcaption>
    </figure>`;
  const sessionLabel = `${state.dates.length > 1 ? `${clip.date} ` : ''}${clockOf(clip.session_start)}`;
  const keptList = clip.training?.kept?.length
    ? `<span class="kept-list num">${clip.training.kept.map(([a, b]) => `<span>${a} – ${b}</span>`).join('')}</span>` : '—';

  box.innerHTML = `
    <div class="detail-head">
      <nav class="crumbs">
        <a href="#/">All clips</a><span class="sep">/</span>
        <span class="num">Session ${sessionLabel}</span><span class="sep">/</span>
        <span>Clip ${clip.index}</span>
        <span class="muted num">· ${index + 1} of ${formatInt(list.length)}${list === state.filtered && list.length !== state.clips.length ? ' filtered' : ''}</span>
      </nav>
      <div class="nav-buttons">
        <a class="button" href="#/">${ICONS.back}All clips <kbd>Esc</kbd></a>
        <button class="button" type="button" data-nav="prev" ${prev ? '' : 'disabled'}>${ICONS.prev}Previous <kbd>K</kbd></button>
        <button class="button" type="button" data-nav="next" ${next ? '' : 'disabled'}>Next <kbd>J</kbd>${ICONS.next}</button>
      </div>
    </div>
    <div class="detail-title">
      <h1>Clip ${clip.index}</h1>
      ${labelChip(clip.label)}
      <span class="sub num">${formatDuration(clip.duration)} · ${formatInt(clip.frames)} frames · Session ${sessionLabel}</span>
    </div>
    <div class="detail-body">
      <div class="detail-main">
        <div class="panel player-panel">
          <div class="player">
            ${main ? cam(main) : '<figure class="cam"><div class="missing">No camera in this clip</div></figure>'}
            ${side.length ? `<div class="player-side">${side.map(cam).join('')}</div>` : ''}
          </div>
          <div class="transport">
            <button class="button primary play-button" type="button" data-action="play" aria-label="Play">${ICONS.play}</button>
            <button class="button" type="button" data-action="back" aria-label="Previous frame">${ICONS.stepBack}</button>
            <button class="button" type="button" data-action="forward" aria-label="Next frame">${ICONS.stepForward}</button>
            <span class="readout num"></span>
            <span class="spacer"></span>
            <label class="toggle"><input type="checkbox" data-action="loop"> Loop</label>
            <select data-action="rate" aria-label="Playback speed">
              ${[0.25, 0.5, 1, 1.5, 2, 4].map((r) => `<option value="${r}">${r}×</option>`).join('')}
            </select>
          </div>
          <div class="scrub" aria-label="Timeline"></div>
          <div class="scrub-caption"></div>
        </div>

        <div class="panel context-panel">
          <div class="section-title"><span>Session ${sessionLabel}</span>
            <span class="muted num">${session.clips.length} clips · ${formatDuration(session.span)} · click a clip to open it</span></div>
          <div class="strip context-strip"></div>
        </div>

        <div class="panel charts-panel">
          <div class="segmented chart-tabs" role="tablist">
            ${[['position', 'End-effector position'], ['rotation', 'Rotation'], ['gripper', 'Gripper'], ['joints', 'Joints']]
              .map(([key, label]) => `<button type="button" data-tab="${key}">${label}</button>`).join('')}
          </div>
          <div class="chart-area"><div class="loading">Loading signals…</div></div>
        </div>
      </div>

      <aside class="panel meta-panel">
        <h3>Clip details</h3>
        <dl class="meta-list">
          <dt>Label</dt><dd>${LABELS[clip.label].name}</dd>
          <dt>DAgger tag</dt><dd><code>${escapeHtml(clip.dagger ?? 'none')}</code></dd>
          <dt>Training use</dt><dd>${training}</dd>
          <dt>Kept ranges</dt><dd>${keptList}</dd>
          <div class="meta-divider"></div>
          <dt>Session</dt><dd class="num">${sessionLabel} <span class="muted">(#${session.number} of ${state.sessions.length})</span></dd>
          <dt>Position in session</dt><dd class="num">${formatDuration(clip.offset / clip.fps)} in</dd>
          <dt>Frames</dt><dd class="num">${formatInt(clip.frames)} at ${clip.fps} fps</dd>
          <dt>Duration</dt><dd class="num">${formatDuration(clip.duration)}</dd>
          <dt>Quality</dt><dd>${escapeHtml(clip.quality || '—')}</dd>
          <dt>Collector</dt><dd>${escapeHtml(clip.collector || '—')}</dd>
          <dt>Accumulated count</dt><dd class="num">${escapeHtml(clip.accum ?? '—')}</dd>
          <dt>Camera type</dt><dd>${escapeHtml(clip.camera_type || '—')}</dd>
          <dt>Arm path</dt><dd class="num">L ${(clip.motion?.left || 0).toFixed(2)} m · R ${(clip.motion?.right || 0).toFixed(2)} m</dd>
          <dt>Instruction</dt><dd>${escapeHtml(clip.instruction || '—')}</dd>
        </dl>
        <div class="path-box">
          ${[['Clip JSON', `${state.summary.root}/${clip.json}`], ...cameras.map((c) => [CAMERA_NAMES[c.name] || c.name, c.path])]
            .map(([label, path]) => `<div><div class="muted" style="font-size:12px;margin-bottom:3px">${escapeHtml(label)}</div>
              <div class="path-row"><code>${escapeHtml(path)}</code><button class="icon-button" type="button" data-copy="${escapeHtml(path)}" title="Copy path" aria-label="Copy path">${ICONS.copy}</button></div></div>`).join('')}
        </div>
        <div class="shortcuts">
          <kbd>Space</kbd><span>Play or pause</span>
          <kbd>← →</kbd><span>Step one frame (Shift: ten)</span>
          <kbd>J K</kbd><span>Next or previous clip</span>
          <kbd>L</kbd><span>Toggle loop</span>
          <kbd>Esc</kbd><span>Back to all clips</span>
        </div>
      </aside>
    </div>`;

  const player = new Player(box, clip);
  const detail = { clip, player, charts: [], destroyers: [] };
  state.detail = detail;

  const playButton = $('[data-action="play"]', box);
  const readout = $('.readout', box);
  const loop = $('[data-action="loop"]', box);
  const rate = $('[data-action="rate"]', box);
  loop.checked = player.loop;
  rate.value = String(player.rate);
  playButton.onclick = () => player.toggle();
  $('[data-action="back"]', box).onclick = () => { player.pause(); player.seek(player.frame - 1); };
  $('[data-action="forward"]', box).onclick = () => { player.pause(); player.seek(player.frame + 1); };
  loop.onchange = () => player.setLoop(loop.checked);
  rate.onchange = () => player.setRate(Number(rate.value));
  $$('[data-nav]', box).forEach((button) => {
    button.onclick = () => {
      const target = button.dataset.nav === 'prev' ? prev : next;
      if (target) location.hash = `#/clip/${encodeURIComponent(target.id)}`;
    };
  });
  $$('[data-copy]', box).forEach((button) => {
    button.onclick = async () => {
      try {
        await navigator.clipboard.writeText(button.dataset.copy);
        button.title = 'Copied';
      } catch (error) {
        const range = document.createRange();
        range.selectNodeContents(button.previousElementSibling);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
      }
    };
  });

  const scrub = buildScrubber($('.scrub', box), $('.scrub-caption', box), clip, player);
  detail.destroyers.push(scrub.destroy);

  const strip = $('.context-strip', box);
  const drawStrip = () => {
    strip.innerHTML = sessionStrip(session, { currentId: clip.id, labels: true, width: strip.clientWidth });
  };
  const stripObserver = new ResizeObserver(drawStrip);
  stripObserver.observe(strip);
  detail.destroyers.push(() => stripObserver.disconnect());
  strip.addEventListener('click', (event) => {
    const seg = event.target.closest('.seg');
    if (seg && seg.dataset.id !== clip.id) location.hash = `#/clip/${encodeURIComponent(seg.dataset.id)}`;
  });
  strip.addEventListener('mousemove', (event) => {
    const seg = event.target.closest('.seg');
    if (!seg) return hideTip();
    showTip(clipTip(state.byId.get(seg.dataset.id)), event.clientX, event.clientY);
  });
  strip.addEventListener('mouseleave', hideTip);

  player.on((frame) => {
    playButton.innerHTML = player.playing ? ICONS.pause : ICONS.play;
    playButton.setAttribute('aria-label', player.playing ? 'Pause' : 'Play');
    readout.innerHTML = `Frame <strong>${frame}</strong> / ${clip.frames - 1} · <strong>${(frame / clip.fps).toFixed(2)}</strong> / ${(clip.frames / clip.fps).toFixed(2)} s`;
    scrub.setPlayhead(frame);
    for (const chart of detail.charts) chart.setPlayhead(frame);
  });
  player.seek(0);

  fetch(`/api/clips/${encodeURIComponent(clip.id)}`)
    .then((response) => (response.ok ? response.json() : Promise.reject(new Error(response.statusText))))
    .then((data) => {
      if (state.detail !== detail) return;
      detail.series = data.series;
      const tabs = $('.chart-tabs', box);
      const show = (tab) => {
        remember('tab', tab);
        $$('button', tabs).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tab === tab)));
        renderCharts($('.chart-area', box), detail, tab);
      };
      tabs.onclick = (event) => { const button = event.target.closest('button'); if (button) show(button.dataset.tab); };
      show(stored('tab', 'position'));
    })
    .catch((error) => {
      $('.chart-area', box).innerHTML = `<div class="loading">Could not load signals: ${escapeHtml(error.message)}</div>`;
    });
}

function buildScrubber(container, caption, clip, player) {
  const training = clip.training;
  const kept = training?.kept || [];
  let width = 0;
  let playhead = null;
  let knob = null;
  let x = () => 0;
  const height = 44;
  const trackTop = 6;
  const trackHeight = 20;

  function draw() {
    width = container.clientWidth;
    if (!width) return;
    container.innerHTML = '';
    const pad = 8;
    const inner = width - pad * 2;
    x = (frame) => pad + (clip.frames > 1 ? (frame / (clip.frames - 1)) * inner : 0);
    const root = svg('svg', { viewBox: `0 0 ${width} ${height}`, height });
    const defs = svg('defs', {}, root);
    const pattern = svg('pattern', { id: 'scrub-hatch', width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(135)' }, defs);
    svg('rect', { width: 6, height: 6, style: 'fill: var(--surface-2)' }, pattern);
    svg('line', { x1: 0, y1: 0, x2: 0, y2: 6, style: 'stroke: var(--hatch); stroke-width: 3' }, pattern);
    const trackFill = training ? 'url(#scrub-hatch)' : 'var(--surface-3)';
    svg('rect', { x: pad, y: trackTop, width: inner, height: trackHeight, rx: 5, style: `fill: ${trackFill}; stroke: var(--border)` }, root);
    for (const [a, b] of kept) {
      svg('rect', { x: x(a), y: trackTop, width: Math.max(2, x(Math.min(b, clip.frames - 1)) - x(a)), height: trackHeight, rx: 4, style: 'fill: var(--kept); opacity: 0.85' }, root);
    }
    const duration = clip.frames / clip.fps;
    const step = niceStep(duration, Math.max(2, Math.floor(inner / 80)));
    for (let t = 0; t <= duration + 1e-6; t += step) {
      svg('text', { x: x(t * clip.fps), y: height - 2, 'text-anchor': t === 0 ? 'start' : 'middle', style: 'fill: var(--text-3); font-size: 10.5px' }, root)
        .textContent = `${Number(t.toFixed(2))}s`;
    }
    playhead = svg('line', { y1: 2, y2: trackTop + trackHeight + 4, style: 'stroke: var(--playhead); stroke-width: 2' }, root);
    knob = svg('circle', { cy: 2, r: 4.5, style: 'fill: var(--playhead); stroke: var(--surface); stroke-width: 2' }, root);
    container.appendChild(root);
    setPlayhead(player.frame);
  }

  function setPlayhead(frame) {
    if (!playhead) return;
    const px = x(frame);
    playhead.setAttribute('x1', px);
    playhead.setAttribute('x2', px);
    knob.setAttribute('cx', px);
  }

  const frameAt = (event) => {
    const box = container.getBoundingClientRect();
    return clamp(Math.round(((event.clientX - box.left - 8) / (box.width - 16)) * (clip.frames - 1)), 0, clip.frames - 1);
  };
  let dragging = false;
  let resume = false;
  container.addEventListener('pointerdown', (event) => {
    dragging = true;
    resume = player.playing;
    if (resume) player.pause();
    container.setPointerCapture(event.pointerId);
    player.seek(frameAt(event));
  });
  container.addEventListener('pointermove', (event) => {
    const frame = frameAt(event);
    if (dragging) player.seek(frame);
    const inKept = kept.some(([a, b]) => frame >= a && frame < b);
    let status = '';
    if (training) {
      status = !training.kept_frames ? NO_KEPT_FRAMES : inKept
        ? '<span class="tt-key"><i class="swatch kept"></i>Kept for training</span>' : 'Not kept';
    }
    showTip(`<div class="tt-title num">Frame ${frame} · ${(frame / clip.fps).toFixed(2)} s</div>${status ? `<div class="tt-row">${status}</div>` : ''}`, event.clientX, event.clientY);
  });
  container.addEventListener('pointerup', () => {
    dragging = false;
    if (resume) player.play();
  });
  container.addEventListener('pointerleave', hideTip);

  if (training?.kept_frames) {
    caption.innerHTML = `<span><i class="swatch kept"></i>Kept for training</span>
      <span><i class="hatch-swatch"></i>Not kept</span>`;
  } else if (training) {
    caption.textContent = NO_KEPT_FRAMES;
  }

  const observer = new ResizeObserver(draw);
  observer.observe(container);
  return { setPlayhead, destroy: () => observer.disconnect() };
}

const AXES = ['x', 'y', 'z'];
const SERIES_COLORS = ['var(--s1)', 'var(--s2)', 'var(--s3)'];

function renderCharts(area, detail, tab) {
  for (const chart of detail.charts) chart.destroy();
  detail.charts = [];
  const { clip, player, series } = detail;
  const kept = clip.training?.kept || [];
  const seek = (frame) => { player.pause(); player.seek(frame); };
  const base = { frames: clip.frames, fps: clip.fps, kept, onSeek: seek };
  const arms = [['left', 'Left arm'], ['right', 'Right arm']];
  const pick = (kind, arm, key) => series?.[kind]?.[arm]?.[key];
  const keptKey = kept.length ? '<span><i class="swatch kept"></i>Kept for training (bar on the time axis)</span>' : '';
  const lineKeys = '<span><i class="line-key"></i>State</span><span><i class="line-key dashed"></i>Command</span>';
  area.innerHTML = '';

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  const grid = document.createElement('div');
  grid.className = 'chart-grid';
  area.append(legend, grid);

  if (tab === 'position') {
    legend.innerHTML = `${AXES.map((axis, i) => `<span><i class="swatch" style="background:${SERIES_COLORS[i]}"></i>${axis}</span>`).join('')}${lineKeys}${keptKey}`;
    for (const [arm, name] of arms) {
      const cell = document.createElement('div');
      cell.className = 'chart-cell';
      cell.innerHTML = `<h4>${name}<span class="muted">metres</span></h4>`;
      grid.appendChild(cell);
      const state = pick('state', arm, 'position');
      const command = pick('command', arm, 'position');
      if (!state && !command) { cell.insertAdjacentHTML('beforeend', '<div class="loading">No data</div>'); continue; }
      const lines = AXES.map((axis, i) => ({
        label: axis,
        color: SERIES_COLORS[i],
        state: state?.map((row) => row[i]),
        command: command?.map((row) => row[i]),
      }));
      detail.charts.push(lineChart(cell, { ...base, lines, title: `${name} position`, format: (v) => v.toFixed(3) }));
    }
  } else if (tab === 'rotation' || tab === 'gripper') {
    const key = tab;
    const unit = tab === 'rotation' ? 'degrees from first frame' : 'gripper position';
    legend.innerHTML = `${lineKeys}${keptKey}`;
    for (const [arm, name] of arms) {
      const cell = document.createElement('div');
      cell.className = 'chart-cell';
      cell.innerHTML = `<h4>${name}<span class="muted">${unit}</span></h4>`;
      grid.appendChild(cell);
      const state = pick('state', arm, key);
      const command = pick('command', arm, key);
      if (!state && !command) { cell.insertAdjacentHTML('beforeend', '<div class="loading">No data</div>'); continue; }
      detail.charts.push(lineChart(cell, {
        ...base,
        lines: [{ label: name, color: SERIES_COLORS[0], state, command }],
        title: `${name} ${tab}`,
        format: tab === 'rotation' ? (v) => `${v.toFixed(1)}°` : (v) => v.toFixed(3),
        suffix: tab === 'rotation' ? '°' : '',
      }));
    }
  } else {
    legend.innerHTML = `${lineKeys}${keptKey}<span class="muted">radians</span>`;
    for (const [arm, name] of arms) {
      const cell = document.createElement('div');
      cell.className = 'chart-cell';
      cell.innerHTML = `<h4>${name}<span class="muted">joint angles</span></h4><div class="mini-grid"></div>`;
      grid.appendChild(cell);
      const state = pick('state', arm, 'joints');
      const command = pick('command', arm, 'joints');
      if (!state && !command) { cell.insertAdjacentHTML('beforeend', '<div class="loading">No data</div>'); continue; }
      const count = (state || command)[0].length;
      for (let j = 0; j < count; j += 1) {
        detail.charts.push(lineChart($('.mini-grid', cell), {
          ...base,
          height: 64,
          compact: true,
          title: `J${j + 1}`,
          lines: [{ label: `J${j + 1}`, color: SERIES_COLORS[0], state: state?.map((row) => row[j]), command: command?.map((row) => row[j]) }],
          format: (v) => v.toFixed(3),
        }));
      }
    }
  }
  for (const chart of detail.charts) chart.setPlayhead(player.frame);
}

function teardownDetail() {
  const detail = state.detail;
  if (!detail) return;
  detail.player.destroy();
  for (const chart of detail.charts) chart.destroy();
  for (const destroy of detail.destroyers) destroy();
  state.detail = null;
  hideTip();
}

/* ---------- Routing, keys, theme ---------- */

function route() {
  const match = location.hash.match(/^#\/clip\/(.+)$/);
  const overview = $('#overview');
  const detail = $('#detail');
  if (match) {
    if (!overview.hidden) state.overviewScroll = window.scrollY;
    overview.hidden = true;
    detail.hidden = false;
    renderDetail(decodeURIComponent(match[1]));
    window.scrollTo(0, 0);
  } else {
    teardownDetail();
    detail.innerHTML = '';
    detail.hidden = true;
    const wasHidden = overview.hidden;
    overview.hidden = false;
    if (wasHidden) requestAnimationFrame(() => window.scrollTo(0, state.overviewScroll));
  }
}

function onKey(event) {
  if (event.target.closest('input, select, textarea') || event.metaKey || event.ctrlKey || event.altKey) return;
  const detail = state.detail;
  if (!detail) {
    if (event.key === '/') { event.preventDefault(); $('#search').focus(); }
    return;
  }
  const { player, clip } = detail;
  const go = (target) => { if (target) location.hash = `#/clip/${encodeURIComponent(target.id)}`; };
  switch (event.key) {
    case ' ': event.preventDefault(); player.toggle(); break;
    case 'ArrowLeft': event.preventDefault(); player.pause(); player.seek(player.frame - (event.shiftKey ? 10 : 1)); break;
    case 'ArrowRight': event.preventDefault(); player.pause(); player.seek(player.frame + (event.shiftKey ? 10 : 1)); break;
    case 'Home': event.preventDefault(); player.seek(0); break;
    case 'End': event.preventDefault(); player.seek(clip.frames - 1); break;
    case 'j': case 'J': case ']': go(neighbors(clip).next); break;
    case 'k': case 'K': case '[': go(neighbors(clip).prev); break;
    case 'l': case 'L': {
      player.setLoop(!player.loop);
      const box = $('[data-action="loop"]');
      if (box) box.checked = player.loop;
      break;
    }
    case 'Escape': location.hash = '#/'; break;
    default: break;
  }
}

const THEMES = ['auto', 'light', 'dark'];
function applyTheme(theme) {
  if (theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('#theme').title = `Theme: ${theme}`;
  try {
    if (theme === 'auto') localStorage.removeItem(STORE_PREFIX + 'theme');
    else localStorage.setItem(STORE_PREFIX + 'theme', theme);
  } catch (error) { /* Storage is optional; ignore failures. */ }
}

function renderOverview() {
  renderTiles();
  renderToolbar();
  applyFilters();
}

async function refresh() {
  const button = $('#rescan');
  button.classList.add('spinning');
  try {
    await fetch('/api/rescan', { method: 'POST' });
    await loadSummary();
    renderOverview();
    if (state.detail) route();
  } finally {
    button.classList.remove('spinning');
  }
}

async function start() {
  bindOverview();
  document.addEventListener('keydown', onKey);
  window.addEventListener('hashchange', route);
  $('#rescan').onclick = refresh;
  let theme = 'auto';
  try { theme = localStorage.getItem(STORE_PREFIX + 'theme') || 'auto'; } catch (error) { /* Storage is optional; ignore failures. */ }
  applyTheme(THEMES.includes(theme) ? theme : 'auto');
  $('#theme').onclick = () => {
    const current = document.documentElement.dataset.theme || 'auto';
    applyTheme(THEMES[(THEMES.indexOf(current) + 1) % THEMES.length]);
  };
  try {
    await loadSummary();
  } catch (error) {
    $('#overview').hidden = false;
    $('#empty').hidden = false;
    $('#empty').innerHTML = `<h3>Cannot reach the server</h3><p>${escapeHtml(error.message)}</p>`;
    return;
  }
  renderOverview();
  route();

  // Poll for clips that arrive while a copy is still running.
  setInterval(async () => {
    if (document.hidden || state.detail) return;
    try {
      const summary = await fetchSummary();
      const changed = summary.clips.length !== state.clips.length || summary.error_count !== state.summary.error_count
        || summary.clips.some((clip, i) => clip.cameras.some((c, j) => c.available !== state.clips[i]?.cameras[j]?.available));
      if (changed) {
        await loadSummary(summary);
        renderOverview();
      } else {
        state.summary.scanned_at = summary.scanned_at;
        state.summary.overlay_error = summary.overlay_error;
        updateStatus();
      }
    } catch (error) { /* Keep the current view if the poll fails. */ }
  }, 60000);
}

start();
