(() => {
  'use strict';

  const TOKEN = window.__ORIS_TOKEN__ || '';

  const DEFAULT_OPTIONS = {
    mode: 'quality',
    restore: true,
    upscale: 'auto',
    whiten_paper: false,
    whole_shapes: true,
    monochrome: false,
    no_background: false,
    colors: null,
    merge: null,
    precision: null,
    min_area: null,
    editability: null,
    harmonize: true,
    detect_strokes: true,
    hypotheses: false,
    max_dim: 0,
  };

  const state = {
    items: [],
    activeId: null,
    imgW: 0,
    imgH: 0,
    svgViewBox: { x: 0, y: 0, w: 1, h: 1 },
    zoom: 1,
    panX: 0,
    panY: 0,
    viewMode: 'split', // 'split' | 'sidebyside' | 'svg' | 'original'
    splitPct: 50,
    inspectorOn: false,
    selectedEl: null,
    selectedHidden: false,
    focusMode: false,
    bulkRunning: false,
    bulkPollTimer: null,
    traceDebounceTimer: null,
    traceSeq: 0,
    options: { ...DEFAULT_OPTIONS },
  };

  const $ = (id) => document.getElementById(id);

  const elWorkspace = $('workspace');
  const elViewport = $('viewport');
  const elPanePrimary = $('pane-primary');
  const elPaneSecondary = $('pane-secondary');
  const elWorldSvg = $('world-svg');
  const elWorldRaster = $('world-raster');
  const elSvgHost = $('svg-host');
  const elInspectorOverlay = $('inspector-overlay');
  const elSourceImg = $('source-img');
  const elSplitDivider = $('split-divider');
  const elDropOverlay = $('drop-overlay');
  const elEmptyState = $('empty-state');
  const elTraceProgress = $('trace-progress');
  const elEngineBadge = $('engine-badge');
  const elActiveFilename = $('active-filename');
  const elRouteBadge = $('route-badge');
  const elCanvasMeta = $('canvas-meta');
  const elZoomReadout = $('zoom-readout');
  const elFilmstrip = $('filmstrip-list');
  const elQueueCount = $('queue-count');
  const elBulkStatus = $('bulk-status-text');
  const elBtnSaveSvg = $('btn-save-svg');
  const elBtnBulkTrace = $('btn-bulk-trace');
  const elBtnBulkStop = $('btn-bulk-stop');
  const elBtnBulkExport = $('btn-bulk-export');
  const elInspectorChip = $('inspector-chip');
  const elToast = $('toast');

  let toastTimer = null;

  function showToast(msg, isError = false) {
    elToast.textContent = msg;
    elToast.classList.toggle('error', isError);
    elToast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => elToast.classList.add('hidden'), 3600);
  }

  async function apiFetch(url, opts = {}) {
    const headers = new Headers(opts.headers || {});
    headers.set('X-Oris-Token', TOKEN);
    const resp = await fetch(url, { ...opts, headers });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { raw: text };
    }
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function authUrl(path) {
    const sep = path.includes('?') ? '&' : '?';
    return `${path}${sep}token=${encodeURIComponent(TOKEN)}`;
  }

  // Theme
  function initTheme() {
    const saved = localStorage.getItem('oris_theme');
    const prefersLight = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
    const theme = saved || (prefersLight ? 'light' : 'dark');
    applyTheme(theme);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    $('icon-sun').classList.toggle('hidden', theme !== 'dark');
    $('icon-moon').classList.toggle('hidden', theme === 'dark');
  }

  $('btn-theme').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    const next = cur === 'dark' ? 'light' : 'dark';
    localStorage.setItem('oris_theme', next);
    applyTheme(next);
  });

  // Slider visual fill
  function updateSliderVisual(slider) {
    const min = parseFloat(slider.min || '0');
    const max = parseFloat(slider.max || '100');
    const val = parseFloat(slider.value || '0');
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    slider.style.background = `linear-gradient(to right, var(--slider-fill) 0%, var(--slider-fill) ${pct}%, var(--slider-track) ${pct}%, var(--slider-track) 100%)`;
  }

  function syncOptionsUI() {
    const o = state.options;

    document.querySelectorAll('.segmented[data-opt]').forEach((group) => {
      const key = group.dataset.opt;
      let targetVal;
      if (key === 'mode') targetVal = o.mode;
      else if (key === 'upscale') targetVal = o.upscale;
      else if (key === 'monochrome') targetVal = String(o.monochrome);
      else if (key === 'editability') targetVal = o.editability === null ? 'auto' : String(o.editability);

      group.querySelectorAll('button').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.val === targetVal);
      });
    });

    $('opt-restore').checked = o.restore;
    $('opt-whiten-paper').checked = o.whiten_paper;
    $('opt-whole-shapes').checked = o.whole_shapes;
    $('opt-no-background').checked = o.no_background;
    $('opt-harmonize').checked = o.harmonize;
    $('opt-detect-strokes').checked = o.detect_strokes;
    $('opt-hypotheses').checked = o.hypotheses;

    $('opt-colors').value = o.colors ?? 0;
    $('val-colors').textContent = o.colors ? String(o.colors) : 'Auto';

    $('opt-merge').value = o.merge ?? 0;
    $('val-merge').textContent = o.merge !== null ? `${o.merge}` : 'Auto';

    $('opt-precision').value = o.precision ?? 0;
    $('val-precision').textContent = o.precision ? `${o.precision}` : 'Auto';

    $('opt-min-area').value = o.min_area ?? 0;
    $('val-min-area').textContent = o.min_area !== null ? `${o.min_area} px` : 'Auto';

    $('opt-max-dim').value = o.max_dim || 0;
    $('val-max-dim').textContent = o.max_dim > 0 ? `${o.max_dim} px` : 'Original';

    document.querySelectorAll('.slider').forEach(updateSliderVisual);
    elViewport.classList.toggle('checkerboard', !!o.no_background);
  }

  function scheduleRetrace(immediate = false) {
    clearTimeout(state.traceDebounceTimer);
    if (!state.activeId) return;
    if (immediate) {
      traceActiveItem();
    } else {
      state.traceDebounceTimer = setTimeout(() => traceActiveItem(), 160);
    }
  }

  function bindSidebarControls() {
    document.querySelectorAll('.segmented[data-opt]').forEach((group) => {
      group.addEventListener('click', (e) => {
        const btn = e.target.closest('button[data-val]');
        if (!btn) return;
        const key = group.dataset.opt;
        const val = btn.dataset.val;
        if (key === 'mode') state.options.mode = val;
        else if (key === 'upscale') state.options.upscale = val;
        else if (key === 'monochrome') state.options.monochrome = val === 'true';
        else if (key === 'editability') state.options.editability = val === 'auto' ? null : val === 'true';
        syncOptionsUI();
        scheduleRetrace(true);
      });
    });

    const toggleBindings = [
      ['opt-restore', 'restore'],
      ['opt-whiten-paper', 'whiten_paper'],
      ['opt-whole-shapes', 'whole_shapes'],
      ['opt-no-background', 'no_background'],
      ['opt-harmonize', 'harmonize'],
      ['opt-detect-strokes', 'detect_strokes'],
      ['opt-hypotheses', 'hypotheses'],
    ];
    for (const [elId, optKey] of toggleBindings) {
      $(elId).addEventListener('change', (e) => {
        state.options[optKey] = !!e.target.checked;
        syncOptionsUI();
        scheduleRetrace(true);
      });
    }

    const sliderBindings = [
      ['opt-colors', (v) => (v === 0 ? null : Math.round(v)), 'colors'],
      ['opt-merge', (v) => (v === 0 ? null : v), 'merge'],
      ['opt-precision', (v) => (v === 0 ? null : v), 'precision'],
      ['opt-min-area', (v) => (v === 0 ? null : v), 'min_area'],
      ['opt-max-dim', (v) => Math.round(v), 'max_dim'],
    ];
    for (const [elId, mapFn, optKey] of sliderBindings) {
      const slider = $(elId);
      slider.addEventListener('input', () => {
        state.options[optKey] = mapFn(parseFloat(slider.value));
        syncOptionsUI();
        scheduleRetrace(false);
      });
      slider.addEventListener('change', () => {
        state.options[optKey] = mapFn(parseFloat(slider.value));
        syncOptionsUI();
        scheduleRetrace(true);
      });
    }

    $('btn-reset-opts').addEventListener('click', () => {
      state.options = { ...DEFAULT_OPTIONS };
      syncOptionsUI();
      scheduleRetrace(true);
    });
  }

  // View Modes, Zoom & Pan
  function applyViewMode() {
    elViewport.classList.remove('mode-split', 'mode-sidebyside', 'mode-svg', 'mode-original');
    elViewport.classList.add(`mode-${state.viewMode}`);

    document.querySelectorAll('.view-tab').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === state.viewMode);
    });

    if (state.viewMode === 'split') {
      elPanePrimary.classList.remove('hidden');
      elPaneSecondary.classList.remove('hidden');
      elSplitDivider.classList.remove('hidden');
      elSplitDivider.style.left = `${state.splitPct}%`;
      elPaneSecondary.style.clipPath = `inset(0 0 0 ${state.splitPct}%)`;
    } else if (state.viewMode === 'sidebyside') {
      elPanePrimary.classList.remove('hidden');
      elPaneSecondary.classList.remove('hidden');
      elSplitDivider.classList.add('hidden');
      elPaneSecondary.style.clipPath = 'none';
    } else if (state.viewMode === 'svg') {
      elPanePrimary.classList.remove('hidden');
      elPaneSecondary.classList.add('hidden');
      elSplitDivider.classList.add('hidden');
    } else {
      elPanePrimary.classList.add('hidden');
      elPaneSecondary.classList.remove('hidden');
      elSplitDivider.classList.add('hidden');
      elPaneSecondary.style.clipPath = 'none';
    }

    applyTransform();
  }

  function applyTransform() {
    elZoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
    if (!state.imgW || !state.imgH) return;

    const t = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    elWorldRaster.style.transform = t;
    elSourceImg.classList.toggle('pixelated', state.zoom >= 2);

    const paneRect = getActivePaneRect();
    const paneW = Math.max(1, Math.round(paneRect.width));
    const paneH = Math.max(1, Math.round(paneRect.height));
    const vb = state.svgViewBox;
    const scaleX = vb.w / state.imgW;
    const scaleY = vb.h / state.imgH;
    const camX = vb.x + (-state.panX / state.zoom) * scaleX;
    const camY = vb.y + (-state.panY / state.zoom) * scaleY;
    const camW = (paneW / state.zoom) * scaleX;
    const camH = (paneH / state.zoom) * scaleY;
    const camBox = `${camX} ${camY} ${camW} ${camH}`;

    const cameraSvg = $('live-svg-camera');
    if (cameraSvg) {
      cameraSvg.setAttribute('viewBox', camBox);
      cameraSvg.setAttribute('width', String(paneW));
      cameraSvg.setAttribute('height', String(paneH));
      cameraSvg.setAttribute('preserveAspectRatio', 'none');
    }

    elInspectorOverlay.setAttribute('viewBox', camBox);
    elInspectorOverlay.setAttribute('width', String(paneW));
    elInspectorOverlay.setAttribute('height', String(paneH));
    elInspectorOverlay.setAttribute('preserveAspectRatio', 'none');

    renderInspectorOverlay();
  }

  function getActivePaneRect() {
    const r = elPanePrimary.classList.contains('hidden')
      ? elPaneSecondary.getBoundingClientRect()
      : elPanePrimary.getBoundingClientRect();
    return r.width > 0 ? r : elViewport.getBoundingClientRect();
  }

  function fitToView() {
    if (!state.imgW || !state.imgH) return;
    const rect = getActivePaneRect();
    const pad = 28;
    const availW = Math.max(40, rect.width - pad * 2);
    const availH = Math.max(40, rect.height - pad * 2);
    state.zoom = Math.min(availW / state.imgW, availH / state.imgH, 8);
    state.panX = (rect.width - state.imgW * state.zoom) * 0.5;
    state.panY = (rect.height - state.imgH * state.zoom) * 0.5;
    applyTransform();
  }

  function zoomToActual() {
    if (!state.imgW || !state.imgH) return;
    const rect = getActivePaneRect();
    state.zoom = 1;
    state.panX = (rect.width - state.imgW) * 0.5;
    state.panY = (rect.height - state.imgH) * 0.5;
    applyTransform();
  }

  function zoomAt(factor, clientX, clientY) {
    if (!state.imgW || !state.imgH) return;
    const rect = getActivePaneRect();
    const cx = clientX !== undefined ? clientX - rect.left : rect.width * 0.5;
    const cy = clientY !== undefined ? clientY - rect.top : rect.height * 0.5;
    const oldZoom = state.zoom;
    const newZoom = Math.min(Math.max(oldZoom * factor, 0.05), 32);
    const ratio = newZoom / oldZoom;
    state.panX = cx - (cx - state.panX) * ratio;
    state.panY = cy - (cy - state.panY) * ratio;
    state.zoom = newZoom;
    applyTransform();
  }

  document.querySelectorAll('.view-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const prevMode = state.viewMode;
      state.viewMode = btn.dataset.view;
      applyViewMode();
      if ((prevMode === 'sidebyside') !== (state.viewMode === 'sidebyside')) {
        fitToView();
      }
    });
  });

  $('btn-zoom-in').addEventListener('click', () => zoomAt(1.25));
  $('btn-zoom-out').addEventListener('click', () => zoomAt(0.8));
  $('btn-zoom-100').addEventListener('click', zoomToActual);
  $('btn-zoom-fit').addEventListener('click', fitToView);

  $('btn-focus').addEventListener('click', () => {
    state.focusMode = !state.focusMode;
    elWorkspace.classList.toggle('focus-mode', state.focusMode);
    requestAnimationFrame(() => fitToView());
  });

  // Viewport Pan & Wheel Zoom
  let panDrag = null;
  elViewport.addEventListener('mousedown', (e) => {
    if (e.target.closest('.split-divider') || e.target.closest('.canvas-tools') || e.target.closest('.inspector-chip')) {
      return;
    }
    if (e.button !== 0 && e.button !== 1) return;
    panDrag = {
      startX: e.clientX,
      startY: e.clientY,
      origPanX: state.panX,
      origPanY: state.panY,
      moved: false,
    };
  });

  window.addEventListener('mousemove', (e) => {
    if (!panDrag) return;
    const dx = e.clientX - panDrag.startX;
    const dy = e.clientY - panDrag.startY;
    if (Math.hypot(dx, dy) > 3) panDrag.moved = true;
    state.panX = panDrag.origPanX + dx;
    state.panY = panDrag.origPanY + dy;
    applyTransform();
  });

  window.addEventListener('mouseup', () => {
    if (panDrag) {
      const wasMoved = panDrag.moved;
      panDrag = null;
      if (wasMoved) {
        // suppress immediate click selection after a pan drag
        elViewport.dataset.justDragged = '1';
        setTimeout(() => { delete elViewport.dataset.justDragged; }, 50);
      }
    }
  });

  elViewport.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoomAt(factor, e.clientX, e.clientY);
  }, { passive: false });

  // Draggable A/B Split Divider
  let splitDrag = false;
  elSplitDivider.addEventListener('mousedown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    splitDrag = true;
  });

  window.addEventListener('mousemove', (e) => {
    if (!splitDrag) return;
    const rect = elViewport.getBoundingClientRect();
    const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
    state.splitPct = Math.max(0, Math.min(100, pct));
    applyViewMode();
  });

  window.addEventListener('mouseup', () => {
    splitDrag = false;
  });

  elSplitDivider.addEventListener('dblclick', () => {
    state.splitPct = 50;
    applyViewMode();
  });

  function parseViewBox(svgEl, fallbackW, fallbackH) {
    const raw = svgEl.getAttribute('viewBox');
    if (raw) {
      const nums = raw.trim().split(/[\s,]+/).map(Number);
      if (nums.length === 4 && nums.every(Number.isFinite) && nums[2] > 0 && nums[3] > 0) {
        return { x: nums[0], y: nums[1], w: nums[2], h: nums[3] };
      }
    }
    return { x: 0, y: 0, w: Math.max(1, fallbackW), h: Math.max(1, fallbackH) };
  }

  // Live SVG Mounting & Inspector
  function mountSvg(svgText) {
    clearSelectedShape();
    elSvgHost.innerHTML = '';
    if (!svgText) return;

    const parser = new DOMParser();
    const doc = parser.parseFromString(svgText, 'image/svg+xml');
    const root = doc.documentElement;
    if (!root || root.nodeName.toLowerCase() !== 'svg') return;

    const adopted = document.importNode(root, true);
    const vb = parseViewBox(adopted, state.imgW, state.imgH);
    state.svgViewBox = vb;

    adopted.setAttribute('x', String(vb.x));
    adopted.setAttribute('y', String(vb.y));
    adopted.setAttribute('width', String(vb.w));
    adopted.setAttribute('height', String(vb.h));
    adopted.setAttribute('viewBox', `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
    adopted.setAttribute('overflow', 'hidden');
    adopted.removeAttribute('style');

    const ns = 'http://www.w3.org/2000/svg';
    const cameraSvg = document.createElementNS(ns, 'svg');
    cameraSvg.id = 'live-svg-camera';
    cameraSvg.setAttribute('xmlns', ns);
    cameraSvg.setAttribute('preserveAspectRatio', 'none');
    cameraSvg.style.width = '100%';
    cameraSvg.style.height = '100%';
    cameraSvg.style.display = 'block';
    cameraSvg.appendChild(adopted);
    elSvgHost.appendChild(cameraSvg);

    applyTransform();
  }

  function setInspectorMode(on) {
    state.inspectorOn = on;
    elViewport.classList.toggle('inspector-on', on);
    $('btn-inspector').classList.toggle('active', on);
    if (!on) clearSelectedShape();
  }

  $('btn-inspector').addEventListener('click', () => setInspectorMode(!state.inspectorOn));

  function clearSelectedShape() {
    if (state.selectedEl && state.selectedHidden) {
      state.selectedEl.style.display = '';
    }
    state.selectedEl = null;
    state.selectedHidden = false;
    elInspectorOverlay.innerHTML = '';
    elInspectorChip.classList.add('hidden');
  }

  $('btn-clear-shape').addEventListener('click', clearSelectedShape);

  $('btn-toggle-shape').addEventListener('click', () => {
    if (!state.selectedEl) return;
    state.selectedHidden = !state.selectedHidden;
    state.selectedEl.style.display = state.selectedHidden ? 'none' : '';
    $('btn-toggle-shape').textContent = state.selectedHidden ? 'Show' : 'Hide';
  });

  elSvgHost.addEventListener('click', (e) => {
    if (!state.inspectorOn || elViewport.dataset.justDragged) return;
    const shape = e.target.closest('path, circle, ellipse, rect, polygon, polyline');
    if (!shape || !elSvgHost.contains(shape)) {
      clearSelectedShape();
      return;
    }
    if (state.selectedEl && state.selectedEl !== shape && state.selectedHidden) {
      state.selectedEl.style.display = '';
    }
    state.selectedEl = shape;
    state.selectedHidden = shape.style.display === 'none';
    updateInspectorChip(shape);
    renderInspectorOverlay();
  });

  function updateInspectorChip(el) {
    const tag = el.tagName.toLowerCase();
    const fill = el.getAttribute('fill') || getComputedStyle(el).fill || 'none';
    const stroke = el.getAttribute('stroke') || 'none';
    const displayColor = fill && fill !== 'none' ? fill : stroke;

    $('chip-tag').textContent = `<${tag}>`;
    $('chip-swatch').style.background = displayColor !== 'none' ? displayColor : 'transparent';
    $('chip-color').textContent = displayColor;

    let nodeInfo = '';
    if (tag === 'path') {
      const { anchors } = parsePathGeometry(el.getAttribute('d') || '');
      nodeInfo = `${anchors.length} anchors`;
    } else if (typeof el.getBBox === 'function') {
      const bb = el.getBBox();
      nodeInfo = `${Math.round(bb.width)}×${Math.round(bb.height)}`;
    }
    $('chip-nodes').textContent = nodeInfo;
    $('btn-toggle-shape').textContent = state.selectedHidden ? 'Show' : 'Hide';
    elInspectorChip.classList.remove('hidden');
  }

  function renderInspectorOverlay() {
    elInspectorOverlay.innerHTML = '';
    const el = state.selectedEl;
    if (!el || !elSvgHost.contains(el)) return;

    const svgEl = $('live-svg-camera') || elSvgHost.querySelector('svg');
    if (!svgEl) return;

    const ns = 'http://www.w3.org/2000/svg';
    const vbScale = state.svgViewBox.w / Math.max(1, state.imgW);
    const invScale = vbScale / Math.max(0.05, state.zoom);

    try {
      const bb = el.getBBox();
      const bboxRect = document.createElementNS(ns, 'rect');
      bboxRect.setAttribute('x', bb.x);
      bboxRect.setAttribute('y', bb.y);
      bboxRect.setAttribute('width', bb.width);
      bboxRect.setAttribute('height', bb.height);
      bboxRect.setAttribute('fill', 'none');
      bboxRect.setAttribute('stroke', '#38bdf8');
      bboxRect.setAttribute('stroke-width', String(1.5 * invScale));
      bboxRect.setAttribute('stroke-dasharray', `${5 * invScale} ${3 * invScale}`);
      elInspectorOverlay.appendChild(bboxRect);
    } catch {
      // ignore unrendered element
    }

    if (el.tagName.toLowerCase() === 'path') {
      const { anchors, handles } = parsePathGeometry(el.getAttribute('d') || '');
      const cap = 450; // keep overlay silky-smooth on dense artwork
      for (const h of handles.slice(0, cap)) {
        const line = document.createElementNS(ns, 'line');
        line.setAttribute('x1', h.ax);
        line.setAttribute('y1', h.ay);
        line.setAttribute('x2', h.cx);
        line.setAttribute('y2', h.cy);
        line.setAttribute('stroke', '#f59e0b');
        line.setAttribute('stroke-width', String(1.1 * invScale));
        elInspectorOverlay.appendChild(line);

        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('cx', h.cx);
        c.setAttribute('cy', h.cy);
        c.setAttribute('r', String(2.6 * invScale));
        c.setAttribute('fill', '#ffffff');
        c.setAttribute('stroke', '#f59e0b');
        c.setAttribute('stroke-width', String(1.2 * invScale));
        elInspectorOverlay.appendChild(c);
      }

      const rAnchor = 2.8 * invScale;
      for (const a of anchors.slice(0, cap)) {
        if (!Number.isFinite(a.x) || !Number.isFinite(a.y)) continue;
        const sq = document.createElementNS(ns, 'rect');
        sq.setAttribute('x', a.x - rAnchor);
        sq.setAttribute('y', a.y - rAnchor);
        sq.setAttribute('width', rAnchor * 2);
        sq.setAttribute('height', rAnchor * 2);
        sq.setAttribute('fill', '#38bdf8');
        sq.setAttribute('stroke', '#0f172a');
        sq.setAttribute('stroke-width', String(0.9 * invScale));
        elInspectorOverlay.appendChild(sq);
      }
    }
  }

  function parsePathGeometry(d) {
    const anchors = [];
    const handles = [];
    let pos = 0;
    const len = d.length;
    let cmd = '';
    let cx = 0, cy = 0, sx = 0, sy = 0;
    let lastC2x = null, lastC2y = null, lastQx = null, lastQy = null;

    const numRe = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/;
    const skipSep = () => {
      while (pos < len && (d[pos] === ',' || d[pos] <= ' ')) pos++;
    };
    const isCmdChar = (ch) => /[a-zA-Z]/.test(ch);
    const hasNum = () => {
      skipSep();
      return pos < len && numRe.test(d.slice(pos));
    };
    const readNum = () => {
      skipSep();
      const m = numRe.exec(d.slice(pos));
      if (!m) return NaN;
      pos += m[0].length;
      return parseFloat(m[0]);
    };
    const readFlag = () => {
      skipSep();
      if (pos < len && (d[pos] === '0' || d[pos] === '1')) {
        return parseInt(d[pos++], 10);
      }
      return NaN;
    };
    const pushAnchor = (x, y) => {
      if (Number.isFinite(x) && Number.isFinite(y)) anchors.push({ x, y });
    };
    const pushHandle = (ax, ay, hx, hy) => {
      if (Number.isFinite(ax) && Number.isFinite(ay) && Number.isFinite(hx) && Number.isFinite(hy)) {
        handles.push({ ax, ay, cx: hx, cy: hy });
      }
    };

    while (pos < len) {
      skipSep();
      if (pos >= len) break;
      if (isCmdChar(d[pos])) {
        cmd = d[pos++];
        if (cmd === 'Z' || cmd === 'z') {
          cx = sx;
          cy = sy;
          lastC2x = lastC2y = lastQx = lastQy = null;
          continue;
        }
      }
      if (!hasNum()) {
        pos++;
        continue;
      }

      const rel = cmd === cmd.toLowerCase();
      const uc = cmd.toUpperCase();

      if (uc === 'M') {
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        cx = sx = x;
        cy = sy = y;
        pushAnchor(x, y);
        cmd = rel ? 'l' : 'L';
        lastC2x = lastC2y = lastQx = lastQy = null;
      } else if (uc === 'L') {
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        cx = x;
        cy = y;
        pushAnchor(x, y);
        lastC2x = lastC2y = lastQx = lastQy = null;
      } else if (uc === 'H') {
        const x = readNum() + (rel ? cx : 0);
        if (!Number.isFinite(x)) break;
        cx = x;
        pushAnchor(cx, cy);
        lastC2x = lastC2y = lastQx = lastQy = null;
      } else if (uc === 'V') {
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(y)) break;
        cy = y;
        pushAnchor(cx, cy);
        lastC2x = lastC2y = lastQx = lastQy = null;
      } else if (uc === 'C') {
        const x1 = readNum() + (rel ? cx : 0);
        const y1 = readNum() + (rel ? cy : 0);
        const x2 = readNum() + (rel ? cx : 0);
        const y2 = readNum() + (rel ? cy : 0);
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        pushHandle(cx, cy, x1, y1);
        pushHandle(x, y, x2, y2);
        pushAnchor(x, y);
        lastC2x = x2;
        lastC2y = y2;
        lastQx = lastQy = null;
        cx = x;
        cy = y;
      } else if (uc === 'S') {
        const x1 = lastC2x !== null ? 2 * cx - lastC2x : cx;
        const y1 = lastC2y !== null ? 2 * cy - lastC2y : cy;
        const x2 = readNum() + (rel ? cx : 0);
        const y2 = readNum() + (rel ? cy : 0);
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        pushHandle(cx, cy, x1, y1);
        pushHandle(x, y, x2, y2);
        pushAnchor(x, y);
        lastC2x = x2;
        lastC2y = y2;
        lastQx = lastQy = null;
        cx = x;
        cy = y;
      } else if (uc === 'Q') {
        const qx = readNum() + (rel ? cx : 0);
        const qy = readNum() + (rel ? cy : 0);
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        pushHandle(cx, cy, qx, qy);
        pushHandle(x, y, qx, qy);
        pushAnchor(x, y);
        lastQx = qx;
        lastQy = qy;
        lastC2x = lastC2y = null;
        cx = x;
        cy = y;
      } else if (uc === 'T') {
        const qx = lastQx !== null ? 2 * cx - lastQx : cx;
        const qy = lastQy !== null ? 2 * cy - lastQy : cy;
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) break;
        pushHandle(cx, cy, qx, qy);
        pushAnchor(x, y);
        lastQx = qx;
        lastQy = qy;
        lastC2x = lastC2y = null;
        cx = x;
        cy = y;
      } else if (uc === 'A') {
        const rx = readNum();
        const ry = readNum();
        const rot = readNum();
        const large = readFlag();
        const sweep = readFlag();
        const x = readNum() + (rel ? cx : 0);
        const y = readNum() + (rel ? cy : 0);
        if ([rx, ry, rot, large, sweep, x, y].some((v) => !Number.isFinite(v))) break;
        cx = x;
        cy = y;
        pushAnchor(x, y);
        lastC2x = lastC2y = lastQx = lastQy = null;
      } else {
        pos++;
      }
    }
    return { anchors, handles };
  }

  // Status, Queue & Tracing
  async function refreshStatus(selectId = null, autoTrace = false) {
    const data = await apiFetch('/api/status');
    state.items = data.items || [];
    state.bulkRunning = !!(data.bulk && data.bulk.running);

    if (data.restorer_available && data.upscaler_available) {
      elEngineBadge.textContent = 'NAFNet v2.1 + 2× Ready';
      elEngineBadge.className = 'status-pill ready';
      elEngineBadge.title = `${data.weights_path || 'restorer_v2_1.onnx'}\n${data.upscaler_weights_path || 'upscaler_v1.onnx'}`;
    } else if (data.restorer_available) {
      elEngineBadge.textContent = 'NAFNet v2.1 Ready';
      elEngineBadge.className = 'status-pill ready';
      elEngineBadge.title = data.weights_path || 'restorer_v2_1.onnx';
    } else if (data.upscaler_available) {
      elEngineBadge.textContent = 'Upscaler 2× Ready';
      elEngineBadge.className = 'status-pill ready';
      elEngineBadge.title = data.upscaler_weights_path || 'upscaler_v1.onnx';
    } else {
      elEngineBadge.textContent = 'Inkvec Only (No ONNX Weights)';
      elEngineBadge.className = 'status-pill warn';
    }

    renderFilmstrip();
    updateBulkUI(data.bulk);

    if (selectId && state.items.some((it) => it.id === selectId)) {
      await selectItem(selectId, autoTrace);
    } else if (!state.activeId && state.items.length > 0) {
      await selectItem(state.items[0].id, true);
    } else if (state.items.length === 0) {
      state.activeId = null;
      elEmptyState.classList.remove('hidden');
      elSvgHost.innerHTML = '';
      elSourceImg.removeAttribute('src');
      elBtnSaveSvg.disabled = true;
    } else if (state.activeId && !state.items.some((it) => it.id === state.activeId)) {
      await selectItem(state.items[0].id, true);
    }
  }

  function updateBulkUI(bulk) {
    const total = state.items.length;
    const tracedCount = state.items.filter((it) => it.has_svg).length;
    elQueueCount.textContent = total === 1 ? '1 image' : `${total} images`;
    elBtnBulkTrace.classList.toggle('hidden', !!bulk.running);
    elBtnBulkStop.classList.toggle('hidden', !bulk.running);
    elBtnBulkTrace.disabled = total === 0;
    elBtnBulkExport.disabled = tracedCount === 0 || !!bulk.running;

    if (bulk.running) {
      elBulkStatus.textContent = `Tracing ${bulk.done} / ${bulk.total} in parallel…`;
    } else if (bulk.last_export_dir) {
      elBulkStatus.textContent = `Exported to ${bulk.last_export_dir}`;
    } else if (tracedCount > 0) {
      elBulkStatus.textContent = `${tracedCount} / ${total} vectorized`;
    } else {
      elBulkStatus.textContent = 'Ready for single or bulk processing';
    }
  }

  function renderFilmstrip() {
    elFilmstrip.innerHTML = '';
    for (const item of state.items) {
      const card = document.createElement('div');
      card.className = `thumb-card${item.id === state.activeId ? ' active' : ''}`;
      card.dataset.id = String(item.id);

      const img = document.createElement('img');
      img.src = authUrl(`/api/items/${item.id}/image`);
      img.alt = item.name;
      img.loading = 'lazy';

      const cap = document.createElement('div');
      cap.className = 'thumb-caption';

      const name = document.createElement('span');
      name.className = 'thumb-name';
      name.textContent = item.name;
      name.title = `${item.name} (${item.width}×${item.height})`;

      const badge = document.createElement('span');
      badge.className = `thumb-badge ${item.status.kind}`;
      if (item.status.kind === 'done' && item.meta) {
        badge.textContent = `${(item.meta.svg_bytes / 1024).toFixed(1)}k`;
      } else if (item.status.kind === 'tracing') {
        badge.textContent = '…';
      } else if (item.status.kind === 'error') {
        badge.textContent = 'ERR';
        badge.title = item.status.message || 'Error';
      } else {
        badge.textContent = `${item.width}×${item.height}`;
      }

      const rm = document.createElement('button');
      rm.className = 'thumb-remove';
      rm.textContent = '×';
      rm.title = 'Remove from queue';
      rm.addEventListener('click', async (e) => {
        e.stopPropagation();
        await apiFetch(`/api/items/${item.id}/remove`, { method: 'POST' });
        await refreshStatus(null, false);
      });

      cap.appendChild(name);
      cap.appendChild(badge);
      card.appendChild(img);
      card.appendChild(cap);
      card.appendChild(rm);

      card.addEventListener('click', () => selectItem(item.id, true));
      elFilmstrip.appendChild(card);
    }
  }

  async function selectItem(id, traceIfPending = true) {
    const item = state.items.find((it) => it.id === id);
    if (!item) return;

    state.activeId = id;
    elEmptyState.classList.add('hidden');
    elActiveFilename.textContent = item.name;
    elActiveFilename.title = item.name;
    state.imgW = item.width;
    state.imgH = item.height;
    state.svgViewBox = { x: 0, y: 0, w: item.width, h: item.height };

    elWorldRaster.style.width = `${item.width}px`;
    elWorldRaster.style.height = `${item.height}px`;
    elSourceImg.width = item.width;
    elSourceImg.height = item.height;
    elSourceImg.style.width = `${item.width}px`;
    elSourceImg.style.height = `${item.height}px`;
    elSourceImg.src = authUrl(`/api/items/${id}/image`);

    renderFilmstrip();
    fitToView();

    if (item.has_svg) {
      const resp = await fetch(authUrl(`/api/items/${id}/svg`));
      if (resp.ok) {
        const svgText = await resp.text();
        mountSvg(svgText);
        updateMetaHeader(item);
        elBtnSaveSvg.disabled = false;
        return;
      }
    }

    elSvgHost.innerHTML = '';
    elBtnSaveSvg.disabled = true;
    updateMetaHeader(item);
    if (traceIfPending) {
      await traceActiveItem();
    }
  }

  function updateMetaHeader(item) {
    if (!item) {
      elCanvasMeta.textContent = '—';
      elRouteBadge.classList.add('hidden');
      return;
    }
    const dim = `${item.width}×${item.height} px`;
    if (item.meta) {
      const m = item.meta;
      const kb = (m.svg_bytes / 1024).toFixed(1);
      const ssim = m.self_ssim !== null && m.self_ssim !== undefined ? ` · SSIM ${m.self_ssim.toFixed(3)}` : '';
      elCanvasMeta.textContent = `${dim} · ${kb} KB · ${m.node_count} nodes · ${(m.elapsed_ms / 1000).toFixed(2)}s${ssim}`;
      elRouteBadge.textContent = m.upscaled
        ? 'Upscaled 2×'
        : m.restored
          ? `Restored · ${m.route}`
          : m.route;
      elRouteBadge.classList.remove('hidden');
    } else {
      elCanvasMeta.textContent = dim;
      elRouteBadge.classList.add('hidden');
    }
  }

  async function traceActiveItem() {
    const id = state.activeId;
    if (!id) return;
    const seq = ++state.traceSeq;
    elTraceProgress.classList.remove('hidden');

    try {
      const res = await apiFetch(`/api/items/${id}/trace`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(state.options),
      });

      if (seq !== state.traceSeq || state.activeId !== id) {
        return;
      }

      const item = state.items.find((it) => it.id === id);
      if (item) {
        item.status = { kind: 'done' };
        item.meta = res.meta;
        item.has_svg = true;
      }
      mountSvg(res.svg);
      updateMetaHeader(item);
      elBtnSaveSvg.disabled = false;
      renderFilmstrip();
      updateBulkUI({ running: state.bulkRunning, done: 0, total: state.items.length, last_export_dir: null });
    } catch (err) {
      if (seq === state.traceSeq) {
        showToast(`Trace failed: ${err.message}`, true);
      }
    } finally {
      if (seq === state.traceSeq) {
        elTraceProgress.classList.add('hidden');
      }
    }
  }

  // Open / Upload / Save / Bulk Actions
  async function openFilesDialog() {
    try {
      const res = await apiFetch('/api/pick-files', { method: 'POST' });
      if (res.added && res.added.length > 0) {
        await refreshStatus(res.added[0].id, true);
        showToast(`Loaded ${res.added.length} image(s)`);
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $('btn-open-files').addEventListener('click', openFilesDialog);
  $('btn-empty-open').addEventListener('click', openFilesDialog);

  $('btn-open-folder').addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/pick-folder', { method: 'POST' });
      if (res.added && res.added.length > 0) {
        await refreshStatus(res.added[0].id, true);
        showToast(`Loaded ${res.added.length} image(s) from folder`);
      } else if (res.folder) {
        showToast('No supported images found in selected folder', true);
      }
    } catch (err) {
      showToast(err.message, true);
    }
  });

  elBtnSaveSvg.addEventListener('click', async () => {
    if (!state.activeId) return;
    try {
      const res = await apiFetch(`/api/save-svg/${state.activeId}`, { method: 'POST' });
      if (res.saved_path) {
        showToast(`Saved SVG to ${res.saved_path}`);
      }
    } catch (err) {
      showToast(err.message, true);
    }
  });

  elBtnBulkTrace.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/bulk/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ options: state.options, export_to_folder: false }),
      });
      if (res.started) {
        showToast(`Vectorizing ${res.total} images in parallel…`);
        startBulkPolling();
      }
    } catch (err) {
      showToast(err.message, true);
    }
  });

  elBtnBulkStop.addEventListener('click', async () => {
    await apiFetch('/api/bulk/cancel', { method: 'POST' });
    showToast('Stopping bulk job…');
  });

  elBtnBulkExport.addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/bulk/export', { method: 'POST' });
      if (!res.cancelled) {
        showToast(`Exported ${res.exported_count} SVG file(s) to ${res.folder}`);
        await refreshStatus(state.activeId, false);
      }
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $('btn-queue-clear').addEventListener('click', async () => {
    await apiFetch('/api/queue/clear', { method: 'POST' });
    state.activeId = null;
    await refreshStatus(null, true);
  });

  function startBulkPolling() {
    clearInterval(state.bulkPollTimer);
    state.bulkPollTimer = setInterval(async () => {
      try {
        const data = await apiFetch('/api/status');
        const prevActive = state.items.find((it) => it.id === state.activeId);
        state.items = data.items || [];
        state.bulkRunning = !!(data.bulk && data.bulk.running);
        renderFilmstrip();
        updateBulkUI(data.bulk);

        const curActive = state.items.find((it) => it.id === state.activeId);
        if (curActive && curActive.has_svg && (!prevActive || !prevActive.has_svg || curActive.meta?.elapsed_ms !== prevActive.meta?.elapsed_ms)) {
          const resp = await fetch(authUrl(`/api/items/${curActive.id}/svg`));
          if (resp.ok) {
            mountSvg(await resp.text());
            updateMetaHeader(curActive);
            elBtnSaveSvg.disabled = false;
          }
        }

        if (!state.bulkRunning) {
          clearInterval(state.bulkPollTimer);
          const doneCount = state.items.filter((it) => it.status.kind === 'done').length;
          showToast(`Bulk finished: ${doneCount} / ${state.items.length} vectorized`);
        }
      } catch {
        clearInterval(state.bulkPollTimer);
      }
    }, 350);
  }

  // Native Drag & Drop hooks (invoked from wry) + HTML5 fallback for --browser mode
  window.__orisSetDragOver = (active) => {
    elDropOverlay.classList.toggle('hidden', !active);
  };

  window.__orisOnNativeFilesAdded = async (firstId) => {
    elDropOverlay.classList.add('hidden');
    await refreshStatus(firstId || null, true);
  };

  async function uploadFile(file) {
    const resp = await fetch('/api/upload', {
      method: 'POST',
      headers: {
        'X-Oris-Token': TOKEN,
        'X-Filename': encodeURIComponent(file.name || 'image.png'),
      },
      body: file,
    });
    if (!resp.ok) throw new Error(await resp.text());
    return resp.json();
  }

  document.addEventListener('dragover', (e) => {
    e.preventDefault();
    elDropOverlay.classList.remove('hidden');
  });

  document.addEventListener('dragleave', (e) => {
    if (e.relatedTarget === null) {
      elDropOverlay.classList.add('hidden');
    }
  });

  document.addEventListener('drop', async (e) => {
    e.preventDefault();
    elDropOverlay.classList.add('hidden');
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length === 0) return;
    let firstId = null;
    for (const f of files) {
      try {
        const added = await uploadFile(f);
        if (!firstId) firstId = added.id;
      } catch (err) {
        showToast(err.message, true);
      }
    }
    if (firstId) await refreshStatus(firstId, true);
  });

  // Clipboard Ctrl+V Paste
  document.addEventListener('paste', async (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const it of items) {
      if (it.type.startsWith('image/')) {
        e.preventDefault();
        const file = it.getAsFile();
        if (!file) continue;
        try {
          const added = await uploadFile(file);
          await refreshStatus(added.id, true);
          showToast('Pasted image from clipboard');
        } catch (err) {
          showToast(err.message, true);
        }
        return;
      }
    }
  });

  // Keyboard shortcuts & native context menu guard
  document.addEventListener('contextmenu', (e) => {
    if (!e.target.closest('input, textarea')) {
      e.preventDefault();
    }
  });

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      if (!elBtnSaveSvg.disabled) elBtnSaveSvg.click();
      return;
    }
    if (e.target.closest('input, textarea')) return;

    const k = e.key.toLowerCase();
    if (k === '0') fitToView();
    else if (k === '1') zoomToActual();
    else if (k === 'i') setInspectorMode(!state.inspectorOn);
    else if (k === 'f') $('btn-focus').click();
    else if (k === 'escape') clearSelectedShape();
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      if (state.items.length < 2) return;
      const idx = state.items.findIndex((it) => it.id === state.activeId);
      const delta = e.key === 'ArrowRight' ? 1 : -1;
      const next = (idx + delta + state.items.length) % state.items.length;
      selectItem(state.items[next].id, true);
    }
  });

  window.addEventListener('resize', () => fitToView());

  // Boot
  initTheme();
  bindSidebarControls();
  syncOptionsUI();
  applyViewMode();
  refreshStatus(null, true).catch((err) => {
    elEngineBadge.textContent = 'Connection Error';
    elEngineBadge.className = 'status-pill warn';
    showToast(`Failed connecting to backend: ${err.message}`, true);
  });
})();
