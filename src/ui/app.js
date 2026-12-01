/* yuuzu-rag embedded workbench. Vanilla JS; the one dependency is PDF.js, vendored under
 * /ui/vendor/pdfjs and loaded only to draw citation chunk images.
 * All user- or server-supplied text reaches the DOM through textContent
 * (el()/text nodes) — never through innerHTML. */
'use strict';

(() => {
  // ---------------------------------------------------------------- DOM helpers
  const $ = (selector, root = document) => root.querySelector(selector);

  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value == null || value === false) continue;
        if (key === 'class') node.className = value;
        else if (key === 'text') node.textContent = value;
        else if (key === 'dataset') Object.assign(node.dataset, value);
        else if (key === 'style') node.style.cssText = value;
        else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
        else if (key in node && typeof value !== 'string') node[key] = value;
        else node.setAttribute(key, value === true ? '' : String(value));
      }
    }
    append(node, children);
    return node;
  }

  function append(node, children) {
    for (const child of children.flat(Infinity)) {
      if (child == null || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  const ICON_NAME = /^[a-z-]+$/;
  function icon(name, extra = '') {
    if (!ICON_NAME.test(name)) throw new Error('bad icon name');
    const holder = document.createElement('span');
    // Static markup with a validated constant name; no user data involved.
    holder.innerHTML = '<svg class="icon ' + extra + '" aria-hidden="true"><use href="#i-' + name + '"></use></svg>';
    return holder.firstChild;
  }

  const fmtMs = (ms) => (ms == null ? '—' : ms + ' ms');
  const fmtScore = (score) => (Number.isFinite(score) ? score.toFixed(3) : String(score));
  const fmtNum = (value) => (value == null ? '—' : Number(value).toLocaleString('zh-TW'));
  const fmtCoord = (value) => (Number.isFinite(value) ? (Math.round(value * 100) / 100).toString() : String(value));
  const shortId = (id, head = 8) => (id && id.length > head + 6 ? id.slice(0, head) + '…' + id.slice(-4) : id || '');
  const extOf = (name) => { const m = /\.([a-z0-9]+)$/i.exec(name || ''); return m ? m[1].toLowerCase() : ''; };
  const ACCEPTED_EXT = ['pdf', 'docx', 'md', 'txt'];
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const enc = encodeURIComponent;

  function fmtBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1024 / 1024).toFixed(2) + ' MB';
  }

  function emptyState(iconName, title, text, small) {
    return el('div', { class: 'empty' + (small ? ' empty-sm' : '') },
      el('div', { class: 'empty-icon' }, icon(iconName)),
      el('div', { class: 'empty-title', text: title }),
      text ? el('div', { class: 'empty-text', text }) : null);
  }

  function skeletonRows(count, cls) {
    return Array.from({ length: count }, () => el('div', { class: 'skeleton ' + cls }));
  }

  function setBusy(button, busy) {
    button.disabled = busy;
    button.classList.toggle('loading', busy);
    button.setAttribute('aria-busy', busy ? 'true' : 'false');
  }

  // ---------------------------------------------------------------- API client
  class ApiError extends Error {
    constructor(code, message, status, ms) {
      super(message);
      this.code = code;
      this.status = status;
      this.ms = ms;
    }
  }

  async function api(method, path, { json, form, acceptStatus = [] } = {}) {
    const init = { method, headers: { accept: 'application/json' } };
    if (form) init.body = form;
    else if (json !== undefined) {
      init.headers['content-type'] = 'application/json';
      init.body = JSON.stringify(json);
    }
    const started = performance.now();
    let response;
    try {
      response = await fetch(path, init);
    } catch (error) {
      throw new ApiError('NETWORK_ERROR', '無法連線至 yuuzu-rag 服務：' + (error && error.message ? error.message : error), 0, Math.round(performance.now() - started));
    }
    const raw = await response.text();
    const ms = Math.round(performance.now() - started);
    let data = null;
    if (raw) {
      try { data = JSON.parse(raw); } catch { data = null; }
    }
    if (!response.ok && !acceptStatus.includes(response.status)) {
      const detail = data && data.error;
      throw new ApiError(
        (detail && detail.code) || 'HTTP_' + response.status,
        (detail && detail.message) || raw.slice(0, 300) || response.statusText || '請求失敗',
        response.status, ms);
    }
    return { data, ms, status: response.status };
  }

  // ---------------------------------------------------------------- toasts & dialog
  const toastRoot = $('#toasts');
  const TOAST_ICON = { success: 'check', error: 'alert', warn: 'alert', info: 'info' };

  function toast(kind, title, text, { code, mono, timeout } = {}) {
    const node = el('div', { class: 'toast t-' + kind, role: kind === 'error' ? 'alert' : 'status' },
      icon(TOAST_ICON[kind] || 'info'),
      el('div', { class: 'toast-body' },
        el('div', { class: 'toast-title', text: title }),
        code ? el('div', { class: 'toast-code', text: code }) : null,
        text ? el('div', { class: 'toast-text' + (mono ? ' mono' : ''), text }) : null),
      el('button', { class: 'toast-close', type: 'button', 'aria-label': '關閉通知', onclick: () => dismiss() }, icon('x')));
    let timer = 0;
    const dismiss = () => {
      clearTimeout(timer);
      if (!node.isConnected) return;
      node.classList.add('leaving');
      setTimeout(() => node.remove(), 180);
    };
    const arm = () => { timer = setTimeout(dismiss, timeout || (kind === 'error' ? 8000 : 4500)); };
    node.addEventListener('mouseenter', () => clearTimeout(timer));
    node.addEventListener('mouseleave', arm);
    toastRoot.prepend(node);
    while (toastRoot.children.length > 5) toastRoot.lastChild.remove();
    arm();
  }

  function toastError(title, error) {
    if (error instanceof ApiError) {
      const suffix = error.status ? ' · HTTP ' + error.status : '';
      toast('error', title, error.message, { code: error.code + suffix });
    } else {
      toast('error', title, String(error && error.message ? error.message : error), { code: 'CLIENT_ERROR' });
      console.error(error);
    }
  }

  const dialog = $('#confirm-dialog');
  function confirmAction(title, body, okLabel) {
    $('#confirm-title').textContent = title;
    $('#confirm-text').replaceChildren(...[].concat(body));
    $('#confirm-ok').textContent = okLabel || '確認';
    dialog.returnValue = '';
    return new Promise((resolve) => {
      dialog.addEventListener('close', () => resolve(dialog.returnValue === 'confirm'), { once: true });
      dialog.showModal();
      dialog.querySelector('button[value="cancel"]').focus();
    });
  }

  async function copyText(text, button) {
    let ok = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch { ok = false; }
    if (!ok) {
      const area = el('textarea', { style: 'position:fixed;top:-1000px;opacity:0' });
      area.value = text;
      document.body.append(area);
      area.select();
      try { ok = document.execCommand('copy'); } catch { ok = false; }
      area.remove();
    }
    if (ok) {
      if (button) {
        button.classList.add('copied');
        setTimeout(() => button.classList.remove('copied'), 1200);
      }
      toast('success', '已複製到剪貼簿', text, { mono: true, timeout: 2200 });
    } else {
      toast('warn', '無法自動複製', '請手動選取：' + text);
    }
  }

  function copyId(value, label) {
    const button = el('button', { class: 'copy-id', type: 'button', title: (label || '複製') + '：' + value },
      el('span', { class: 'copy-text', text: shortId(value, 10) }), icon('copy'));
    button.addEventListener('click', (event) => { event.stopPropagation(); copyText(value, button); });
    return button;
  }

  // ---------------------------------------------------------------- shared widgets
  class TagInput {
    constructor(root, { initial = [], placeholder = '輸入後按 Enter', onChange } = {}) {
      this.root = root;
      this.tags = [];
      this.onChange = onChange;
      root.classList.add('tag-input');
      this.list = el('span', { class: 'tag-list' });
      this.input = el('input', {
        type: 'text', placeholder, spellcheck: 'false', autocomplete: 'off',
        'aria-label': root.dataset.label || placeholder,
      });
      root.append(this.list, this.input);
      root.addEventListener('mousedown', (event) => {
        if (event.target === root) { event.preventDefault(); this.input.focus(); }
      });
      this.input.addEventListener('keydown', (event) => {
        if (event.isComposing || event.keyCode === 229) return;
        if (event.key === 'Enter' || event.key === ',') {
          if (this.input.value.trim()) { event.preventDefault(); this.commit(); } else if (event.key === ',') event.preventDefault();
        } else if (event.key === 'Backspace' && !this.input.value && this.tags.length) {
          this.remove(this.tags[this.tags.length - 1]);
        }
      });
      this.input.addEventListener('input', () => { if (/[,，、]/.test(this.input.value)) this.commit(); });
      this.input.addEventListener('blur', () => this.commit());
      this.set(initial);
    }

    commit() {
      const raw = this.input.value;
      if (!raw.trim()) { this.input.value = ''; return; }
      this.input.value = '';
      this.add(...raw.split(/[,，、]/));
    }

    add(...names) {
      let changed = false;
      for (const name of names) {
        const tag = String(name).trim();
        if (tag && !this.tags.includes(tag)) { this.tags.push(tag); changed = true; }
      }
      if (changed) this.render();
    }

    remove(tag) { this.tags = this.tags.filter((t) => t !== tag); this.render(); }
    has(tag) { return this.tags.includes(tag); }
    toggle(tag) { if (this.has(tag)) this.remove(tag); else this.add(tag); }
    set(list) { this.tags = [...new Set((list || []).map((t) => String(t).trim()).filter(Boolean))]; this.render(); }
    values() { this.commit(); return [...this.tags]; }

    render() {
      this.list.replaceChildren(...this.tags.map((tag) => el('span', { class: 'tag' },
        el('span', { text: tag }),
        el('button', {
          class: 'tag-x', type: 'button', 'aria-label': '移除 ' + tag, tabindex: '-1',
          onclick: (event) => { event.stopPropagation(); this.remove(tag); this.input.focus(); },
        }, icon('x')))));
      if (this.onChange) this.onChange([...this.tags]);
    }
  }

  /** user_groups preset chips bound to a TagInput. */
  function mountPresets(root, tagInput) {
    const presets = ['all', 'finance', 'hr', 'engineering', 'auditors'];
    const buttons = presets.map((group) => el('button', {
      class: 'preset', type: 'button', 'aria-pressed': 'false', text: group,
      onclick: () => tagInput.toggle(group),
    }));
    const clear = el('button', {
      class: 'preset preset-clear', type: 'button', text: '清空 (測試無權限)',
      title: '清空 user_groups，驗證無權限時不回傳任何片段',
      onclick: () => tagInput.set([]),
    });
    root.replaceChildren(...buttons, clear);
    const sync = (tags) => buttons.forEach((b) => b.setAttribute('aria-pressed', String(tags.includes(b.textContent))));
    const previous = tagInput.onChange;
    tagInput.onChange = (tags) => { if (previous) previous(tags); sync(tags); };
    sync(tagInput.tags);
  }

  /** kb_ids scope: null (all authorized) or an explicit list. */
  class ScopeSelector {
    constructor(root) {
      this.root = root;
      this.selected = new Set();
      this.allBox = el('input', { type: 'checkbox', checked: true, onchange: () => this.render() });
      this.listNode = el('div', { class: 'scope-list' });
      root.replaceChildren(
        el('label', { class: 'checkbox plain scope-all' }, this.allBox,
          el('span', null, '全部已授權知識庫 (', el('code', { text: 'kb_ids=null' }), ')')),
        this.listNode);
      this.kbs = [];
    }

    setKbs(kbs) {
      const known = new Set(kbs.map((kb) => kb.kb_id));
      for (const id of [...this.selected]) if (!known.has(id)) this.selected.delete(id);
      this.kbs = kbs;
      this.render();
    }

    setAll(all) { this.allBox.checked = all; this.render(); }

    value() { return this.allBox.checked ? null : [...this.selected].sort(); }

    describe() {
      const v = this.value();
      return v === null ? 'kb_ids=null（全部已授權）' : 'kb_ids=' + JSON.stringify(v);
    }

    render() {
      const disabled = this.allBox.checked;
      this.listNode.classList.toggle('is-disabled', disabled);
      if (!this.kbs.length) {
        this.listNode.replaceChildren(el('div', { class: 'scope-empty', text: '尚無知識庫' }));
        return;
      }
      this.listNode.replaceChildren(...this.kbs.map((kb) => {
        const box = el('input', {
          type: 'checkbox', checked: this.selected.has(kb.kb_id), disabled,
          onchange: () => { if (box.checked) this.selected.add(kb.kb_id); else this.selected.delete(kb.kb_id); },
        });
        return el('label', { class: 'checkbox' }, box, el('span', { text: kb.kb_id, title: kb.kb_id }),
          el('span', { class: 'badge', text: fmtNum(kb.chunk_count) }));
      }));
    }
  }

  function aclChips(groups) {
    if (!groups || !groups.length) return el('span', { class: 'muted', text: '—' });
    return el('div', { class: 'chips' }, groups.map((g) => el('span', { class: 'chip', title: 'acl_group: ' + g }, icon('shield'), g)));
  }

  function bboxTable(bboxes) {
    if (!bboxes || !bboxes.length) return el('div', { class: 'muted', style: 'font-size:12.5px', text: '此片段沒有 bboxes 座標。' });
    return el('div', { class: 'bbox-wrap' }, el('table', { class: 'table table-compact' },
      el('thead', null, el('tr', null, ['page_no', 'l', 't', 'r', 'b', 'coord_origin'].map((h) => el('th', { text: h })))),
      el('tbody', null, bboxes.map((b) => el('tr', null,
        el('td', { text: String(b.page_no) }), el('td', { text: fmtCoord(b.l) }), el('td', { text: fmtCoord(b.t) }),
        el('td', { text: fmtCoord(b.r) }), el('td', { text: fmtCoord(b.b) }), el('td', { text: b.coord_origin }))))));
  }

  function headingCrumbs(headings) {
    if (!headings || !headings.length) return null;
    const parts = [];
    headings.forEach((h, i) => {
      if (i) parts.push(el('span', { class: 'sep', text: '›' }));
      parts.push(el('span', { class: 'crumb', text: h, title: h }));
    });
    return el('div', { class: 'crumbs' }, parts);
  }

  function pageBadge(pageNo) {
    return pageNo == null ? null : el('span', { class: 'badge page-badge', text: 'P.' + pageNo });
  }

  // ---------------------------------------------------------------- state
  const state = {
    kbs: [],
    kbsLoaded: false,
    ds: { kb: null, docs: [], file: null },
    ck: { kb: null, doc: '', docs: [], offset: 0, limit: 20, items: [], hasMore: false, selected: null, filter: '', loading: false },
    chat: { messages: [], activeMsg: -1, activeCite: null, pending: false },
  };

  // ---------------------------------------------------------------- health / status bar
  const BREAKER_DOT = { closed: 'ok', half_open: 'warn', open: 'danger' };
  const BREAKER_LABEL = { closed: 'closed', half_open: 'half_open', open: 'open' };

  function setStat(id, dot, value, title) {
    const node = $('#' + id);
    const dotNode = node.querySelector('.dot');
    if (dotNode) dotNode.className = 'dot ' + (dot || 'idle');
    const valueNode = node.querySelector('.stat-value');
    if (valueNode) valueNode.textContent = value;
    node.title = title || '';
  }

  function renderHealth(health, error) {
    const providers = $('#st-providers .provider-list');
    if (!health) {
      setStat('st-health', 'danger', 'unreachable', error ? error.code + ': ' + error.message : '');
      setStat('st-device', null, '—');
      setStat('st-qdrant', 'danger', '—');
      providers.replaceChildren(el('span', { class: 'provider' }, el('span', { class: 'dot idle' }), el('span', { class: 'provider-role', text: '無資料' })));
      return;
    }
    const statusDot = { ok: 'ok', degraded: 'warn', error: 'danger' }[health.status] || 'idle';
    setStat('st-health', statusDot, health.status, 'service: ' + health.service + '\nstatus: ' + health.status);
    const device = health.requested_device === health.resolved_device
      ? health.resolved_device
      : health.requested_device + ' → ' + health.resolved_device;
    setStat('st-device', null, device,
      'requested_device: ' + health.requested_device + '\nresolved_device: ' + health.resolved_device +
      '\nlocal_models_compiled: ' + health.local_models_compiled);
    const q = health.qdrant || {};
    const qDot = !q.connected ? 'danger' : q.dim_ok ? 'ok' : 'danger';
    const dim = (q.actual_dim == null ? '?' : q.actual_dim) + '/' + q.expected_dim;
    setStat('st-qdrant', qDot, (q.connected ? q.collection : 'disconnected') + ' · dim ' + dim,
      'connected: ' + q.connected + '\ncollection: ' + q.collection + '\nexpected_dim: ' + q.expected_dim +
      '\nactual_dim: ' + q.actual_dim + '\ndim_ok: ' + q.dim_ok + (q.error ? '\nerror: ' + q.error : ''));
    providers.replaceChildren(...(health.providers || []).map((p) => {
      const circuit = p.circuit == null ? null : p.circuit;
      return el('span', {
        class: 'provider',
        title: 'role: ' + p.role + '\nkind: ' + p.kind + '\ncircuit: ' + (circuit == null ? 'n/a' : BREAKER_LABEL[circuit] || circuit),
      }, el('span', { class: 'dot ' + (circuit == null ? 'idle' : BREAKER_DOT[circuit] || 'warn') }),
      el('span', { class: 'provider-role', text: p.role }),
      el('span', { class: 'provider-kind', text: p.kind }));
    }));
  }

  async function loadHealth() {
    try {
      const { data } = await api('GET', '/api/v1/health', { acceptStatus: [503] });
      renderHealth(data);
    } catch (error) {
      renderHealth(null, error);
    }
    $('#st-updated').textContent = new Date().toLocaleTimeString('zh-TW', { hour12: false });
  }

  // ---------------------------------------------------------------- knowledge bases
  async function loadKbs({ quiet } = {}) {
    try {
      const { data } = await api('GET', '/api/v1/kbs');
      state.kbs = data.kbs || [];
      state.kbsLoaded = true;
    } catch (error) {
      if (!quiet) toastError('無法載入知識庫清單', error);
      state.kbsLoaded = true;
    }
    if (!state.ds.kb && state.kbs.length) state.ds.kb = state.kbs[0].kb_id;
    if (!state.ck.kb && state.kbs.length) state.ck.kb = state.ds.kb || state.kbs[0].kb_id;
    renderKbList();
    renderDatasetHeader();
    renderChunkKbSelect();
    retrieval.scope.setKbs(state.kbs);
    chat.scope.setKbs(state.kbs);
  }

  const kbById = (id) => state.kbs.find((kb) => kb.kb_id === id);

  function renderKbList() {
    const list = $('#kb-list');
    $('#kb-total').textContent = String(state.kbs.length);
    if (!state.kbsLoaded) { list.replaceChildren(...skeletonRows(4, 'sk-block')); return; }
    const items = state.kbs.map((kb) => kbItem(kb.kb_id, kb));
    if (state.ds.kb && !kbById(state.ds.kb)) items.unshift(kbItem(state.ds.kb, null));
    if (!items.length) {
      list.replaceChildren(emptyState('db', '尚無知識庫', '在上方輸入新的 kb_id（例如 kb-demo），再上傳第一份文件。', true));
      return;
    }
    list.replaceChildren(...items);
  }

  function kbItem(kbId, kb) {
    const selected = kbId === state.ds.kb;
    return el('button', {
      class: 'kb-item' + (kb ? '' : ' kb-new'), type: 'button', role: 'option', 'aria-selected': String(selected),
      title: kbId, onclick: () => selectDatasetKb(kbId),
    },
    el('span', { class: 'kb-avatar' }, icon(kb ? 'db' : 'folder-plus')),
    el('span', { class: 'kb-info' },
      el('span', { class: 'kb-name', text: kbId }),
      el('span', { class: 'kb-stats' }, kb
        ? [el('span', { class: 'badge', text: fmtNum(kb.doc_count) + ' 文件' }), el('span', { class: 'badge badge-primary', text: fmtNum(kb.chunk_count) + ' chunks' })]
        : el('span', { class: 'badge badge-warn', text: '新知識庫 · 待上傳' }))));
  }

  // ---------------------------------------------------------------- workspace 1: datasets
  function selectDatasetKb(kbId) {
    state.ds.kb = kbId;
    state.ds.docs = [];
    renderKbList();
    renderDatasetHeader();
    $('#upload-result').hidden = true;
    loadDocuments();
  }

  function renderDatasetHeader() {
    const kbId = state.ds.kb;
    const kb = kbId && kbById(kbId);
    $('#ds-kb-title').textContent = kbId || '尚未選擇知識庫';
    $('#ds-kb-sub').textContent = !kbId
      ? '從左側選擇知識庫，或輸入新的 kb_id。'
      : kb
        ? fmtNum(kb.doc_count) + ' 份文件 · ' + fmtNum(kb.chunk_count) + ' 個 chunks'
        : '新的知識庫：上傳第一份文件後即會建立。';
    $('#ds-open-chunks').disabled = !kb;
  }

  async function loadDocuments() {
    const kbId = state.ds.kb;
    const body = $('#docs-body');
    if (!kbId) {
      body.replaceChildren(docsEmptyRow(emptyState('db', '尚未選擇知識庫', '選擇左側知識庫以檢視其文件。')));
      $('#docs-count').textContent = '0';
      return;
    }
    if (!kbById(kbId)) {
      state.ds.docs = [];
      $('#docs-count').textContent = '0';
      body.replaceChildren(docsEmptyRow(emptyState('upload', '此知識庫尚無文件', '使用上方的上傳區上傳 .pdf / .docx / .md / .txt，系統將以 kb_id「' + kbId + '」建立知識庫。')));
      return;
    }
    body.replaceChildren(...Array.from({ length: 3 }, () => el('tr', null, el('td', { colspan: '6' }, el('div', { class: 'skeleton sk-line' })))));
    try {
      const { data } = await api('GET', '/api/v1/kbs/' + enc(kbId) + '/documents');
      if (state.ds.kb !== kbId) return;
      state.ds.docs = data.documents || [];
      renderDocuments();
    } catch (error) {
      if (state.ds.kb !== kbId) return;
      body.replaceChildren(docsEmptyRow(emptyState('alert', '文件清單載入失敗', (error.code || 'CLIENT_ERROR') + '：' + error.message)));
      toastError('無法載入文件清單', error);
    }
  }

  function docsEmptyRow(content) {
    return el('tr', null, el('td', { colspan: '6' }, content));
  }

  function renderDocuments() {
    const docs = state.ds.docs;
    $('#docs-count').textContent = String(docs.length);
    const body = $('#docs-body');
    if (!docs.length) {
      body.replaceChildren(docsEmptyRow(emptyState('file', '此知識庫目前沒有文件', '上傳文件後會顯示於此。')));
      return;
    }
    body.replaceChildren(...docs.map((doc) => {
      const ext = extOf(doc.filename);
      const pct = doc.chunk_count ? Math.round((doc.enabled_count / doc.chunk_count) * 100) : 0;
      return el('tr', null,
        el('td', null, el('div', { class: 'doc-name' },
          el('span', { class: 'doc-icon t-' + (ACCEPTED_EXT.includes(ext) ? ext : 'txt'), text: (ext || 'doc').toUpperCase() }),
          el('div', { style: 'min-width:0' },
            el('div', { class: 'doc-title', text: doc.filename }),
            el('div', { class: 'doc-hash', title: 'source_hash: ' + doc.source_hash, text: 'sha ' + shortId(doc.source_hash, 12) })))),
        el('td', { class: 'num' }, el('div', { class: 'ratio', title: '啟用 ' + doc.enabled_count + ' / 總計 ' + doc.chunk_count },
          el('span', { class: 'ratio-text' }, String(doc.enabled_count), el('span', { class: 'muted', text: ' / ' + doc.chunk_count })),
          el('span', { class: 'ratio-bar' }, el('span', { style: 'width:' + pct + '%' })))),
        el('td', null, aclChips(doc.acl_groups)),
        el('td', null, el('div', { class: 'tpl' },
          el('span', { class: 'badge badge-outline', text: doc.template_type }),
          el('span', { class: 'tpl-date', text: doc.effective_date || '未設定生效日' }))),
        el('td', null, copyId(doc.doc_id, '複製 doc_id')),
        el('td', { class: 'actions' }, el('div', { class: 'row-actions' },
          el('button', { class: 'btn btn-default btn-xs', type: 'button', onclick: () => openDocumentFile(doc.doc_id, doc.filename, null) }, icon('file'), '原檔'),
          el('button', { class: 'btn btn-default btn-xs', type: 'button', onclick: () => openChunks(state.ds.kb, doc.doc_id) }, icon('eye'), 'Chunks'),
          el('button', { class: 'btn btn-danger-ghost btn-xs', type: 'button', onclick: () => deleteDocument(doc) }, icon('trash'), '刪除'))));
    }));
  }

  async function deleteDocument(doc) {
    const ok = await confirmAction('刪除文件',
      [el('div', null, '確定要刪除 ', el('strong', { text: doc.filename }), ' 嗎？'),
        el('div', { style: 'margin-top:6px' }, '將移除 ', el('strong', { text: String(doc.chunk_count) }), ' 個 chunks，此動作無法復原。'),
        el('div', { class: 'mono', style: 'margin-top:8px;font-size:12px', text: 'doc_id: ' + doc.doc_id })],
      '確認刪除');
    if (!ok) return;
    try {
      const { data, ms } = await api('DELETE', '/api/v1/documents/' + enc(doc.doc_id));
      toast('success', '文件已刪除', 'deleted_chunks: ' + data.deleted_chunks + ' · ' + fmtMs(ms), { mono: true });
      if (state.ck.doc === doc.doc_id) state.ck.doc = '';
      await loadKbs({ quiet: true });
      await loadDocuments();
    } catch (error) {
      toastError('刪除文件失敗', error);
    }
  }

  // upload
  const uploadAcl = new TagInput($('#upload-acl'), { initial: ['hr', 'finance'], placeholder: '輸入群組後按 Enter 或逗號' });

  function setUploadFile(file) {
    const zone = $('#dropzone');
    if (!file) {
      state.ds.file = null;
      zone.classList.remove('has-file');
      $('#dz-title').replaceChildren('拖放檔案至此，或', el('span', { class: 'link', text: '點擊選擇檔案' }));
      $('#dz-sub').textContent = '支援 PDF、DOCX、Markdown、純文字';
      return;
    }
    const ext = extOf(file.name);
    if (!ACCEPTED_EXT.includes(ext)) {
      toast('warn', '不支援的檔案類型', '「' + file.name + '」：僅接受 .pdf、.docx、.md、.txt');
      return;
    }
    state.ds.file = file;
    zone.classList.add('has-file');
    $('#dz-title').textContent = file.name;
    $('#dz-sub').textContent = ext.toUpperCase() + ' · ' + fmtBytes(file.size) + ' · 點擊可更換檔案';
  }

  function mountUpload() {
    const zone = $('#dropzone');
    const input = $('#upload-file');
    input.addEventListener('change', () => { setUploadFile(input.files[0] || null); input.value = ''; });
    zone.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
    });
    ['dragenter', 'dragover'].forEach((type) => zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add('dragover');
    }));
    ['dragleave', 'dragend'].forEach((type) => zone.addEventListener(type, (event) => {
      if (!zone.contains(event.relatedTarget)) zone.classList.remove('dragover');
    }));
    zone.addEventListener('drop', (event) => {
      event.preventDefault();
      zone.classList.remove('dragover');
      const files = event.dataTransfer && event.dataTransfer.files;
      if (files && files.length) setUploadFile(files[0]);
    });
    // Stop the browser from navigating away when a file misses the drop zone.
    window.addEventListener('dragover', (event) => event.preventDefault());
    window.addEventListener('drop', (event) => event.preventDefault());
    $('#upload-form').addEventListener('submit', (event) => { event.preventDefault(); uploadDocument(); });
  }

  async function uploadDocument() {
    const kbId = state.ds.kb;
    if (!kbId) { toast('warn', '請先選擇或建立知識庫', '於左側輸入 kb_id 後按「切換」。'); $('#kb-create-input').focus(); return; }
    const file = state.ds.file;
    if (!file) { toast('warn', '請先選擇檔案', '拖放或點擊上傳區選擇 .pdf / .docx / .md / .txt。'); return; }
    const groups = uploadAcl.values();
    if (!groups.length) { toast('warn', 'acl_groups 不可為空', '至少需要一個存取群組。'); uploadAcl.input.focus(); return; }
    const form = new FormData();
    form.append('file', file, file.name);
    form.append('acl_groups', JSON.stringify(groups));
    const template = $('#upload-template').value.trim();
    if (template) form.append('template_type', template);
    const date = $('#upload-date').value.trim();
    if (date) form.append('effective_date', date);
    form.append('replace_existing', $('#upload-replace').checked ? 'true' : 'false');
    const button = $('#upload-submit');
    setBusy(button, true);
    try {
      const { data, ms } = await api('POST', '/api/v1/kbs/' + enc(kbId) + '/documents', { form });
      renderUploadResult(data, ms);
      toast('success', '上傳完成', data.filename + ' · ' + data.chunk_count + ' chunks · ' + fmtMs(ms));
      setUploadFile(null);
      await loadKbs({ quiet: true });
      if (state.ds.kb === kbId) await loadDocuments();
    } catch (error) {
      toastError('上傳失敗', error);
    } finally {
      setBusy(button, false);
    }
  }

  function renderUploadResult(data, ms) {
    const kv = (label, value, title) => el('div', { class: 'kv' },
      el('span', { class: 'kv-label', text: label }), el('span', { class: 'kv-value', text: String(value), title: title || String(value) }));
    const box = $('#upload-result');
    box.replaceChildren(
      el('div', { class: 'ur-head' }, icon('check'), '上傳並解析完成：', el('span', { class: 'mono', text: data.filename })),
      kv('latency', fmtMs(ms)),
      el('div', { class: 'kv' }, el('span', { class: 'kv-label', text: 'doc_id' }), copyId(data.doc_id, '複製 doc_id')),
      kv('chunk_count', data.chunk_count),
      kv('replaced_chunk_count', data.replaced_chunk_count),
      kv('parser', data.parser),
      kv('kb_id', data.kb_id));
    box.hidden = false;
  }

  function mountDatasets() {
    $('#kb-create-form').addEventListener('submit', (event) => {
      event.preventDefault();
      const input = $('#kb-create-input');
      const kbId = input.value.trim();
      if (!kbId) { input.setAttribute('aria-invalid', 'true'); input.focus(); return; }
      if (/[/\\?#%]/.test(kbId)) {
        input.setAttribute('aria-invalid', 'true');
        toast('warn', 'kb_id 格式不建議', 'kb_id 不應包含 / \\ ? # % 等字元。');
        return;
      }
      input.removeAttribute('aria-invalid');
      input.value = '';
      selectDatasetKb(kbId);
      if (!kbById(kbId)) {
        $('#upload-card').open = true;
        toast('info', '已切換至新知識庫', kbId + '：上傳第一份文件後即會建立。', { mono: false });
      }
    });
    $('#kb-create-input').addEventListener('input', (event) => event.target.removeAttribute('aria-invalid'));
    $('#docs-refresh').addEventListener('click', async () => { await loadKbs({ quiet: true }); await loadDocuments(); });
    $('#ds-open-chunks').addEventListener('click', () => openChunks(state.ds.kb, ''));
    mountUpload();
  }

  // ---------------------------------------------------------------- workspace 2: chunks
  const ck = state.ck;

  function openChunks(kbId, docId) {
    if (!kbId) return;
    ck.kb = kbId;
    ck.doc = docId || '';
    ck.offset = 0;
    ck.selected = null;
    ck.filter = '';
    $('#ck-filter').value = '';
    renderChunkKbSelect();
    navigate('chunks');
    loadChunkDocs().then(loadChunks);
  }

  function renderChunkKbSelect() {
    const select = $('#ck-kb');
    const options = state.kbs.map((kb) => el('option', { value: kb.kb_id, text: kb.kb_id + '  (' + kb.chunk_count + ')' }));
    if (!options.length) options.push(el('option', { value: '', text: '尚無知識庫' }));
    select.replaceChildren(...options);
    select.value = ck.kb || '';
    select.disabled = !state.kbs.length;
  }

  async function loadChunkDocs() {
    const select = $('#ck-doc');
    if (!ck.kb) { ck.docs = []; renderChunkDocSelect(); return; }
    try {
      const kbId = ck.kb;
      const { data } = await api('GET', '/api/v1/kbs/' + enc(kbId) + '/documents');
      if (ck.kb !== kbId) return;
      ck.docs = data.documents || [];
    } catch (error) {
      ck.docs = [];
      toastError('無法載入文件下拉選單', error);
    }
    if (ck.doc && !ck.docs.some((d) => d.doc_id === ck.doc)) ck.doc = '';
    renderChunkDocSelect();
    select.value = ck.doc;
  }

  function renderChunkDocSelect() {
    const select = $('#ck-doc');
    select.replaceChildren(el('option', { value: '', text: '全部文件' }),
      ...ck.docs.map((d) => el('option', { value: d.doc_id, text: d.filename + ' · ' + shortId(d.doc_id, 8) + ' (' + d.chunk_count + ')' })));
    select.value = ck.doc;
  }

  async function loadChunks() {
    const list = $('#ck-list');
    if (!ck.kb) {
      ck.items = [];
      list.replaceChildren(emptyState('layers', '尚無知識庫', '先到「知識庫」上傳文件。'));
      renderChunkDetail();
      renderPager();
      return;
    }
    ck.loading = true;
    renderPager();
    list.replaceChildren(...skeletonRows(5, 'sk-block'));
    const params = new URLSearchParams({ limit: String(ck.limit), offset: String(ck.offset) });
    if (ck.doc) params.set('doc_id', ck.doc);
    const kbId = ck.kb;
    try {
      const { data } = await api('GET', '/api/v1/kbs/' + enc(kbId) + '/chunks?' + params);
      if (ck.kb !== kbId) return;
      ck.items = data.items || [];
      ck.hasMore = !!data.has_more;
      ck.offset = data.offset;
      if (!ck.items.some((c) => c.metadata.chunk_id === ck.selected)) ck.selected = ck.items.length ? ck.items[0].metadata.chunk_id : null;
    } catch (error) {
      ck.items = [];
      ck.hasMore = false;
      ck.selected = null;
      toastError('無法載入 chunks', error);
    } finally {
      ck.loading = false;
    }
    renderChunkList();
    renderChunkDetail();
    renderPager();
  }

  function renderPager() {
    const start = ck.items.length ? ck.offset + 1 : ck.offset;
    $('#ck-pageinfo').textContent = 'offset ' + ck.offset + ' · ' + start + '–' + (ck.offset + ck.items.length);
    $('#ck-prev').disabled = ck.loading || ck.offset === 0;
    $('#ck-next').disabled = ck.loading || !ck.hasMore;
    $('#ck-hasmore').textContent = 'has_more: ' + ck.hasMore;
  }

  function chunkMatches(chunk, needle) {
    if (!needle) return true;
    const m = chunk.metadata;
    return [chunk.content, m.filename, m.doc_id, m.chunk_id, ...(m.headings || []), ...(m.acl_groups || [])]
      .some((v) => String(v).toLowerCase().includes(needle));
  }

  function renderChunkList() {
    const list = $('#ck-list');
    const needle = ck.filter.trim().toLowerCase();
    const visible = ck.items.filter((c) => chunkMatches(c, needle));
    $('#ck-count').textContent = needle ? visible.length + '/' + ck.items.length : String(ck.items.length);
    if (!ck.items.length) {
      list.replaceChildren(emptyState('layers', '沒有 chunks', ck.offset ? '此頁沒有資料，請回上一頁。' : '此範圍內沒有任何片段。'));
      return;
    }
    if (!visible.length) {
      list.replaceChildren(emptyState('filter', '本頁沒有符合篩選的片段', '篩選僅作用於目前頁面，可換頁或清除篩選。', true));
      return;
    }
    list.replaceChildren(...visible.map(chunkCard));
  }

  function chunkCard(chunk) {
    const m = chunk.metadata;
    const selected = m.chunk_id === ck.selected;
    const box = el('input', { type: 'checkbox', checked: m.enabled, 'aria-label': (m.enabled ? '停用' : '啟用') + ' chunk #' + m.chunk_index });
    const toggle = el('label', { class: 'switch', title: m.enabled ? '已啟用：點擊停用' : '已停用：點擊啟用', onclick: (e) => e.stopPropagation() },
      box, el('span', { class: 'track' }));
    box.addEventListener('change', () => toggleChunk(chunk, box.checked, toggle, box));
    const card = el('div', {
      class: 'chunk-card' + (m.enabled ? '' : ' is-disabled'), role: 'option', tabindex: '0',
      'aria-selected': String(selected), dataset: { id: m.chunk_id },
      onclick: () => selectChunk(m.chunk_id),
      onkeydown: (e) => { if (e.target === card && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); selectChunk(m.chunk_id); } },
    },
    el('div', { class: 'chunk-top' },
      el('span', { class: 'chunk-index', text: '#' + m.chunk_index }),
      pageBadge(m.page_no),
      m.enabled ? null : el('span', { class: 'badge badge-danger', text: '已停用' }),
      el('span', { class: 'spacer' }),
      toggle),
    headingCrumbs(m.headings),
    el('div', { class: 'chunk-preview', text: chunk.content.length > 400 ? chunk.content.slice(0, 400) + '…' : chunk.content }),
    aclChips(m.acl_groups));
    return card;
  }

  function selectChunk(chunkId) {
    if (ck.selected === chunkId) return;
    if (detailDirty() && !window.confirm('目前的編輯尚未儲存，確定要切換片段嗎？')) return;
    ck.selected = chunkId;
    for (const node of $('#ck-list').children) {
      if (node.dataset && node.dataset.id) node.setAttribute('aria-selected', String(node.dataset.id === chunkId));
    }
    renderChunkDetail();
  }

  function replaceChunk(updated) {
    const index = ck.items.findIndex((c) => c.metadata.chunk_id === updated.metadata.chunk_id);
    if (index >= 0) ck.items[index] = updated;
  }

  async function toggleChunk(chunk, enabled, toggle, box) {
    const id = chunk.metadata.chunk_id;
    toggle.classList.add('busy');
    box.disabled = true;
    try {
      const { data, ms } = await api('PATCH', '/api/v1/chunks/' + enc(id), { json: { enabled } });
      replaceChunk(data.chunk);
      toast('success', enabled ? '已啟用 chunk #' + data.chunk.metadata.chunk_index : '已停用 chunk #' + data.chunk.metadata.chunk_index,
        'reembedded: ' + data.reembedded + ' · ' + fmtMs(ms), { mono: true });
      renderChunkList();
      if (ck.selected === id && !detailDirty()) renderChunkDetail();
      else if (ck.selected === id) $('#ck-enabled').checked = data.chunk.metadata.enabled;
      loadKbs({ quiet: true });
    } catch (error) {
      box.checked = !enabled;
      toastError('切換啟用狀態失敗', error);
    } finally {
      toggle.classList.remove('busy');
      box.disabled = false;
    }
  }

  let detailAcl = null;
  let detailBaseline = null;

  function detailDirty() {
    if (!detailBaseline || !$('#ck-content')) return false;
    const current = detailSnapshot();
    return current.content !== detailBaseline.content || current.enabled !== detailBaseline.enabled ||
      current.acl.join('\u0000') !== detailBaseline.acl.join('\u0000');
  }

  function detailSnapshot() {
    return {
      content: $('#ck-content').value,
      enabled: $('#ck-enabled').checked,
      acl: detailAcl ? [...detailAcl.tags].sort() : [],
    };
  }

  function updateDirtyUi() {
    const dirty = detailDirty();
    const save = $('#ck-save');
    if (save) save.disabled = !dirty;
    const flag = $('#ck-dirty');
    if (flag) flag.hidden = !dirty;
    const count = $('#ck-charcount');
    if (count) count.textContent = $('#ck-content').value.length + ' 字元';
  }

  function renderChunkDetail() {
    const pane = $('#ck-detail');
    const chunk = ck.items.find((c) => c.metadata.chunk_id === ck.selected);
    detailAcl = null;
    detailBaseline = null;
    if (!chunk) {
      pane.replaceChildren(
        el('div', { class: 'card-head' }, el('span', { class: 'card-title' }, icon('edit'), '片段詳情')),
        emptyState('layers', '尚未選擇片段', '從左側清單選擇一個 chunk 以檢視與編輯。'));
      return;
    }
    const m = chunk.metadata;
    const content = el('textarea', { class: 'input textarea', id: 'ck-content', spellcheck: 'false', 'aria-label': 'content' });
    content.value = chunk.content;
    content.addEventListener('input', updateDirtyUi);
    const aclRoot = el('div', { dataset: { label: 'acl_groups' } });
    const enabled = el('input', { type: 'checkbox', id: 'ck-enabled', checked: m.enabled, onchange: updateDirtyUi });
    const save = el('button', { class: 'btn btn-primary', type: 'button', id: 'ck-save', disabled: true, onclick: () => saveChunk(chunk) }, icon('save'), '儲存變更');
    const result = el('span', { class: 'save-result', id: 'ck-save-result' },
      el('span', { class: 'dirty-dot', id: 'ck-dirty', hidden: true, title: '有未儲存的變更' }),
      el('span', { id: 'ck-save-text', text: '修改 content 會重新嵌入（reembedded: true）' }));
    const meta = [
      ['chunk_id', copyId(m.chunk_id, '複製 chunk_id')],
      ['doc_id', copyId(m.doc_id, '複製 doc_id')],
      ['kb_id', m.kb_id],
      ['filename', m.filename],
      ['chunk_index', String(m.chunk_index)],
      ['page_no', m.page_no == null ? '—' : String(m.page_no)],
      ['headings', m.headings && m.headings.length ? m.headings.join(' › ') : '—'],
      ['template_type', m.template_type],
      ['effective_date', m.effective_date || '—'],
      ['source_hash', m.source_hash],
    ];
    pane.replaceChildren(
      el('div', { class: 'card-head' },
        el('span', { class: 'card-title' }, icon('edit'), '片段 ', el('span', { class: 'mono', text: '#' + m.chunk_index }), pageBadge(m.page_no)),
        el('div', { class: 'row-actions' },
          el('button', {
            class: 'btn btn-default btn-xs', type: 'button',
            onclick: () => openDocumentFile(m.doc_id, m.filename, m.page_no),
          }, icon('file'), m.page_no != null ? '查看原檔 (P.' + m.page_no + ')' : '查看原檔'),
          el('span', { class: 'card-meta', text: shortId(m.chunk_id, 13) }))),
      el('div', { class: 'detail-body' },
        el('div', { class: 'field' },
          el('div', { class: 'field-label-row' }, el('label', { class: 'field-label', for: 'ck-content', text: 'content' }), el('span', { class: 'char-count', id: 'ck-charcount' })),
          content),
        el('div', { class: 'field' }, el('span', { class: 'field-label', text: 'acl_groups' }), aclRoot),
        el('div', { class: 'detail-row' },
          el('label', { class: 'checkbox' }, enabled, el('span', { text: 'enabled' }), el('span', { class: 'hint', text: '停用後不參與檢索' }))),
        el('div', { class: 'section-title', text: '來源資訊 (provenance)' }),
        el('dl', { class: 'meta-grid' }, meta.map(([k, v]) => [el('dt', { text: k }), el('dd', null, v)])),
        el('div', { class: 'section-title', text: 'bboxes · ' + (m.bboxes ? m.bboxes.length : 0) }),
        bboxTable(m.bboxes)),
      el('div', { class: 'detail-foot' }, result, save));
    detailAcl = new TagInput(aclRoot, { initial: m.acl_groups, placeholder: '輸入群組後按 Enter', onChange: () => updateDirtyUi() });
    detailBaseline = { content: chunk.content, enabled: m.enabled, acl: [...detailAcl.tags].sort() };
    updateDirtyUi();
  }

  async function saveChunk(chunk) {
    const m = chunk.metadata;
    detailAcl.commit();
    const current = detailSnapshot();
    const body = {};
    if (current.content !== detailBaseline.content) {
      if (!current.content.trim()) { toast('warn', 'content 不可為空', '請輸入片段內容。'); $('#ck-content').focus(); return; }
      body.content = current.content;
    }
    if (current.enabled !== detailBaseline.enabled) body.enabled = current.enabled;
    const acl = detailAcl.values();
    if ([...acl].sort().join('\u0000') !== detailBaseline.acl.join('\u0000')) {
      if (!acl.length) { toast('warn', 'acl_groups 不可為空', '至少需要一個存取群組。'); return; }
      body.acl_groups = acl;
    }
    if (!Object.keys(body).length) { toast('info', '沒有變更', '內容與目前儲存的版本相同。'); return; }
    const save = $('#ck-save');
    setBusy(save, true);
    try {
      const { data, ms } = await api('PATCH', '/api/v1/chunks/' + enc(m.chunk_id), { json: body });
      replaceChunk(data.chunk);
      renderChunkList();
      renderChunkDetail();
      const text = $('#ck-save-text');
      text.replaceChildren(el('span', { class: 'badge ' + (data.reembedded ? 'badge-primary' : 'badge-ok'), text: 'reembedded: ' + data.reembedded }), ' ' + fmtMs(ms));
      toast('success', '片段已儲存', 'reembedded: ' + data.reembedded + ' · ' + fmtMs(ms) + ' · 欄位：' + Object.keys(body).join(', '), { mono: true });
      if ('enabled' in body) loadKbs({ quiet: true });
    } catch (error) {
      toastError('儲存片段失敗', error);
      setBusy(save, false);
      updateDirtyUi();
    }
  }

  function mountChunks() {
    $('#ck-kb').addEventListener('change', (event) => {
      ck.kb = event.target.value || null;
      ck.doc = '';
      ck.offset = 0;
      ck.selected = null;
      loadChunkDocs().then(loadChunks);
    });
    $('#ck-doc').addEventListener('change', (event) => {
      ck.doc = event.target.value;
      ck.offset = 0;
      ck.selected = null;
      loadChunks();
    });
    $('#ck-filter').addEventListener('input', (event) => { ck.filter = event.target.value; renderChunkList(); });
    $('#ck-prev').addEventListener('click', () => { ck.offset = Math.max(0, ck.offset - ck.limit); loadChunks(); });
    $('#ck-next').addEventListener('click', () => { if (ck.hasMore) { ck.offset += ck.limit; loadChunks(); } });
  }

  // ---------------------------------------------------------------- workspace 3: retrieval
  const retrieval = {
    groups: new TagInput($('#rt-groups'), { initial: ['finance', 'hr'], placeholder: '輸入群組後按 Enter' }),
    scope: new ScopeSelector($('#rt-scope')),
    running: false,
  };

  function readInt(input, lo, hi, label) {
    const value = Number(input.value);
    if (!Number.isInteger(value) || value < lo || value > hi) {
      input.setAttribute('aria-invalid', 'true');
      throw new RangeError(label + ' 必須是 ' + lo + '–' + hi + ' 的整數');
    }
    input.removeAttribute('aria-invalid');
    return value;
  }

  async function runRetrieval({ kbIds } = {}) {
    if (retrieval.running) return;
    const query = $('#rt-query').value.trim();
    if (!query) { toast('warn', '請輸入查詢', '查詢內容不可為空白。'); $('#rt-query').focus(); return; }
    let topK;
    let candidateK;
    try {
      topK = readInt($('#rt-topk'), 1, 50, 'top_k');
      candidateK = readInt($('#rt-candk'), 20, 200, 'candidate_k');
    } catch (error) {
      toast('warn', '參數超出範圍', error.message);
      return;
    }
    const scope = kbIds !== undefined ? kbIds : retrieval.scope.value();
    const body = {
      query,
      user_groups: retrieval.groups.values(),
      kb_ids: scope,
      top_k: topK,
      score_threshold: Number($('#rt-threshold').value),
      candidate_k: candidateK,
    };
    $('#rt-request').hidden = false;
    $('#rt-request-body').textContent = JSON.stringify(body, null, 2);
    const button = $('#rt-submit');
    retrieval.running = true;
    setBusy(button, true);
    $('#rt-results').replaceChildren(...skeletonRows(3, 'sk-block'));
    try {
      const { data, ms } = await api('POST', '/api/v1/retrieval/test', { json: body });
      renderRetrieval(data, ms, body);
    } catch (error) {
      $('#rt-results').replaceChildren(emptyState('alert', '檢索失敗', (error.code || 'CLIENT_ERROR') + '：' + error.message));
      resetSummary();
      toastError('檢索失敗', error);
    } finally {
      retrieval.running = false;
      setBusy(button, false);
    }
  }

  function resetSummary() {
    ['#rt-sum-hits', '#rt-sum-ms', '#rt-sum-expand', '#rt-sum-scope'].forEach((s) => { $(s).textContent = '—'; });
    $('#rt-sum-expand').classList.remove('is-true');
    $('#rt-expand-banner').hidden = true;
  }

  function renderRetrieval(data, ms, body) {
    $('#rt-sum-hits').textContent = String(data.total_hits);
    $('#rt-sum-ms').textContent = fmtMs(ms);
    $('#rt-sum-expand').textContent = String(data.suggest_expand_kb);
    $('#rt-sum-expand').classList.toggle('is-true', !!data.suggest_expand_kb);
    const scopeText = 'user_groups=' + JSON.stringify(body.user_groups) + ' · kb_ids=' + JSON.stringify(body.kb_ids);
    $('#rt-sum-scope').textContent = scopeText;
    $('#rt-sum-scope').title = scopeText;
    $('#rt-expand-banner').hidden = !data.suggest_expand_kb;
    const results = $('#rt-results');
    if (!data.chunks.length) {
      let hint = '沒有片段通過 ACL 過濾與 score_threshold 門檻。可降低門檻或調整 user_groups / kb_ids。';
      if (!body.user_groups.length) hint = 'user_groups 為空：依 ACL 規則不會回傳任何片段（預期行為）。';
      else if (Array.isArray(body.kb_ids) && !body.kb_ids.length) hint = 'kb_ids 為顯式空陣列 []：檢索範圍為空，不會回傳任何片段（預期行為）。';
      results.replaceChildren(emptyState('search', '沒有命中結果', hint));
      return;
    }
    results.replaceChildren(...data.chunks.map((hit, i) => hitCard(hit, i + 1, body.score_threshold)));
  }

  function scoreBar(score, threshold) {
    const pct = clamp(Math.round(score * 100), 0, 100);
    return el('div', { class: 'score', title: 'score: ' + score },
      el('div', { class: 'score-top' }, el('span', { class: 'score-label', text: 'score' }), el('span', { class: 'score-value', text: fmtScore(score) })),
      el('div', { class: 'score-track' },
        el('div', { class: 'score-fill', style: 'width:' + pct + '%' }),
        threshold == null ? null : el('div', { class: 'score-mark', style: 'left:calc(' + clamp(threshold * 100, 0, 100) + '% - 1px)', title: 'score_threshold ' + threshold })),
      el('span', { class: 'score-pct', text: pct + '%' + (threshold == null ? '' : ' · 門檻 ' + Number(threshold).toFixed(2)) }));
  }

  function hitCard(hit, rank, threshold) {
    const m = hit.metadata;
    const bboxCount = m.bboxes ? m.bboxes.length : 0;
    return el('article', { class: 'card hit-card' },
      el('div', { class: 'hit-head' },
        el('span', { class: 'rank', text: String(rank) }),
        el('div', { class: 'hit-title' },
          el('div', { class: 'hit-file', text: m.filename, title: m.filename }),
          el('div', { class: 'hit-badges' },
            el('span', { class: 'badge badge-primary', title: 'kb_id', text: m.kb_id }),
            pageBadge(m.page_no),
            el('span', { class: 'badge', text: '#' + m.chunk_index }),
            m.template_type ? el('span', { class: 'badge badge-outline', text: m.template_type }) : null)),
        scoreBar(hit.score, threshold)),
      headingCrumbs(m.headings),
      el('div', { class: 'hit-content', text: hit.content }),
      el('div', { class: 'hit-foot' },
        aclChips(m.acl_groups),
        el('div', { class: 'hit-foot-actions' },
          el('button', {
            class: 'btn btn-default btn-xs', type: 'button',
            onclick: () => openDocumentFile(m.doc_id, m.filename, m.page_no),
          }, icon('file'), m.page_no != null ? '查看原檔 (P.' + m.page_no + ')' : '查看原檔'),
          copyId(m.chunk_id, '複製 chunk_id'))),
      el('details', { class: 'bbox-details' },
        el('summary', null, icon('chevron-right'), 'bboxes 座標 · ' + bboxCount),
        bboxTable(m.bboxes)));
  }

  function bindThreshold(rangeId, outId) {
    const range = $(rangeId);
    const out = $(outId);
    const sync = () => { out.textContent = Number(range.value).toFixed(2); };
    range.addEventListener('input', sync);
    sync();
  }

  function mountRetrieval() {
    mountPresets($('#rt-presets'), retrieval.groups);
    bindThreshold('#rt-threshold', '#rt-threshold-out');
    $('#rt-form').addEventListener('submit', (event) => { event.preventDefault(); runRetrieval(); });
    $('#rt-query').addEventListener('keydown', (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') { event.preventDefault(); runRetrieval(); }
    });
    $('#rt-empty-scope').addEventListener('click', () => runRetrieval({ kbIds: [] }));
    $('#rt-expand-btn').addEventListener('click', () => {
      retrieval.scope.setAll(true);
      runRetrieval({ kbIds: null });
    });
    ['#rt-topk', '#rt-candk'].forEach((s) => $(s).addEventListener('input', (e) => e.target.removeAttribute('aria-invalid')));
    $('#rt-results').replaceChildren(emptyState('search', '尚未執行檢索', '設定 user_groups、kb_ids 與門檻後輸入查詢，按「執行檢索」或 Ctrl + Enter。'));
  }

  // ---------------------------------------------------------------- workspace 4: chat
  const chat = {
    groups: new TagInput($('#ch-groups'), { initial: ['finance', 'hr'], placeholder: '輸入群組後按 Enter' }),
    scope: new ScopeSelector($('#ch-scope')),
  };
  const chatState = state.chat;

  // ---------------------------------------------------------------- citation chunk images
  // Like RAGFlow, a citation shows the region of the original page its chunk came from.
  // PDF.js (vendored under /ui/vendor/pdfjs, loaded on first use) renders the cited page of
  // /api/v1/documents/{doc_id}/file, and the chunk's bboxes choose the crop.
  const PDFJS_BASE = '/ui/vendor/pdfjs/';
  const CHUNK_IMAGE_WIDTH = 640; // CSS px a crop is rendered for
  const MAX_OPEN_PDFS = 6;
  let pdfjsLoading = null;
  const pdfDocs = new Map(); // doc_id -> { loading, pdf }, least recently used first
  const chunkImages = new Map(); // chunk key -> Promise<{ url, width } | { error } | null>
  const chunkTexts = new Map(); // doc_id -> Promise<Map<chunk_id, content>>
  let renderQueue = Promise.resolve();

  const citedPage = (c) => (c.page_no != null ? c.page_no : (c.bboxes && c.bboxes.length ? c.bboxes[0].page_no : null));
  const hasPageImage = (c) => extOf(c.filename) === 'pdf' && citedPage(c) != null;

  function loadPdfjs() {
    if (!pdfjsLoading) {
      pdfjsLoading = import(PDFJS_BASE + 'pdf.min.mjs').then((lib) => {
        lib.GlobalWorkerOptions.workerSrc = PDFJS_BASE + 'pdf.worker.min.mjs';
        return lib;
      });
      pdfjsLoading.catch(() => { pdfjsLoading = null; });
    }
    return pdfjsLoading;
  }

  function loadPdf(docId) {
    let entry = pdfDocs.get(docId);
    if (entry) {
      pdfDocs.delete(docId);
      pdfDocs.set(docId, entry);
      return entry.pdf;
    }
    const loading = loadPdfjs().then((lib) => lib.getDocument({
      url: '/api/v1/documents/' + enc(docId) + '/file',
      cMapUrl: PDFJS_BASE + 'cmaps/',
      cMapPacked: true,
      wasmUrl: PDFJS_BASE + 'wasm/',
      iccUrl: PDFJS_BASE + 'iccs/',
    }));
    entry = { loading, pdf: loading.then((task) => task.promise) };
    entry.pdf.catch(() => { if (pdfDocs.get(docId) === entry) pdfDocs.delete(docId); });
    pdfDocs.set(docId, entry);
    while (pdfDocs.size > MAX_OPEN_PDFS) {
      const [oldest, old] = pdfDocs.entries().next().value;
      pdfDocs.delete(oldest);
      old.loading.then((task) => task.destroy(), () => {});
    }
    return entry.pdf;
  }

  // The chunk's bboxes on one page as rectangles of a scale-1 viewport. Docling boxes are in
  // points of the displayed page, origin bottom-left unless coord_origin says TOPLEFT.
  function bboxRects(viewport, bboxes, pageNo) {
    return (bboxes || []).filter((b) => b.page_no === pageNo).map((b) => {
      const fromTop = String(b.coord_origin || '').toUpperCase() === 'TOPLEFT';
      const ys = fromTop ? [b.t, b.b] : [viewport.height - b.t, viewport.height - b.b];
      const x = clamp(Math.min(b.l, b.r), 0, viewport.width);
      const y = clamp(Math.min(ys[0], ys[1]), 0, viewport.height);
      const w = clamp(Math.max(b.l, b.r), 0, viewport.width) - x;
      const h = clamp(Math.max(ys[0], ys[1]), 0, viewport.height) - y;
      return { x, y, w, h };
    }).filter((r) => r.w >= 1 && r.h >= 1);
  }

  function unionRect(rects, viewport, pad) {
    if (!rects.length) return { x: 0, y: 0, w: viewport.width, h: viewport.height };
    const left = clamp(Math.min(...rects.map((r) => r.x)) - pad, 0, viewport.width);
    const top = clamp(Math.min(...rects.map((r) => r.y)) - pad, 0, viewport.height);
    const right = clamp(Math.max(...rects.map((r) => r.x + r.w)) + pad, 0, viewport.width);
    const bottom = clamp(Math.max(...rects.map((r) => r.y + r.h)) + pad, 0, viewport.height);
    return { x: left, y: top, w: right - left, h: bottom - top };
  }

  // One PDF.js render at a time keeps memory flat when a reply cites many chunks.
  function enqueueRender(task) {
    const run = renderQueue.then(task, task);
    renderQueue = run.catch(() => {});
    return run;
  }

  function pdfErrorText(error) {
    const message = (error && error.message) || String(error);
    if ((error && error.status === 404) || /\b404\b/.test(message)) return '此文件尚未在本實例保存原檔，重新上傳後即可顯示。';
    return '無法產生片段圖片：' + message;
  }

  function chunkImage(c) {
    const key = c.chunk_id + ':' + JSON.stringify(c.bboxes || []);
    let job = chunkImages.get(key);
    if (!job) {
      job = enqueueRender(async () => {
        const pageNo = citedPage(c);
        const pdf = await loadPdf(c.doc_id);
        if (pageNo < 1 || pageNo > pdf.numPages) return null;
        const page = await pdf.getPage(pageNo);
        const base = page.getViewport({ scale: 1 });
        const rect = unionRect(bboxRects(base, c.bboxes, pageNo), base, 6);
        const dpr = window.devicePixelRatio || 1;
        const scale = clamp((CHUNK_IMAGE_WIDTH * dpr) / rect.w, 0.5, 6);
        const viewport = page.getViewport({ scale, offsetX: -rect.x * scale, offsetY: -rect.y * scale });
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(rect.w * scale));
        canvas.height = Math.max(1, Math.round(rect.h * scale));
        await page.render({ canvas, viewport }).promise;
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
        return blob ? { url: URL.createObjectURL(blob), width: Math.round(canvas.width / dpr) } : null;
      }).catch((error) => ({ error: pdfErrorText(error) }));
      chunkImages.set(key, job);
    }
    return job;
  }

  function chunkText(c) {
    let job = chunkTexts.get(c.doc_id);
    if (!job) {
      job = (async () => {
        const texts = new Map();
        for (let offset = 0; offset < 2000; offset += 200) {
          const params = new URLSearchParams({ doc_id: c.doc_id, limit: '200', offset: String(offset) });
          const { data } = await api('GET', '/api/v1/kbs/' + enc(c.kb_id) + '/chunks?' + params);
          for (const item of data.items || []) texts.set(item.metadata.chunk_id, item.content);
          if (!data.has_more) break;
        }
        return texts;
      })();
      job.catch(() => { if (chunkTexts.get(c.doc_id) === job) chunkTexts.delete(c.doc_id); });
      chunkTexts.set(c.doc_id, job);
    }
    return job.then((texts) => texts.get(c.chunk_id) || '');
  }

  function fillChunkFigure(figure, c, onSettled) {
    figure.replaceChildren(el('div', { class: 'skeleton cite-figure-skeleton' }));
    chunkImage(c).then((image) => {
      if (image && image.url) {
        figure.replaceChildren(el('img', {
          class: 'cite-figure-img', src: image.url, style: 'width:' + image.width + 'px',
          alt: '引用 [' + c.index + '] 在原檔第 ' + citedPage(c) + ' 頁的位置',
        }));
      } else {
        figure.replaceChildren(el('div', { class: 'cite-figure-note', text: image && image.error ? image.error : '此頁不在原檔中。' }));
      }
      if (onSettled) onSettled();
    });
  }

  let citePop = null;
  let citePopAnchor = null;
  let citePopTimer = 0;

  function hideCitePopover() {
    clearTimeout(citePopTimer);
    citePopAnchor = null;
    if (citePop) citePop.hidden = true;
  }

  function hideCitePopoverSoon() {
    clearTimeout(citePopTimer);
    citePopTimer = setTimeout(hideCitePopover, 160);
  }

  function placeCitePopover() {
    if (!citePop || citePop.hidden) return;
    if (!citePopAnchor || !citePopAnchor.isConnected) { hideCitePopover(); return; }
    const a = citePopAnchor.getBoundingClientRect();
    const w = citePop.offsetWidth;
    const h = citePop.offsetHeight;
    const left = clamp(a.left + a.width / 2 - w / 2, 8, window.innerWidth - w - 8);
    const below = a.bottom + 8 + h <= window.innerHeight - 8;
    citePop.style.left = Math.round(left) + 'px';
    citePop.style.top = Math.round(below ? a.bottom + 8 : Math.max(8, a.top - 8 - h)) + 'px';
  }

  function showCitePopover(anchor, c) {
    clearTimeout(citePopTimer);
    if (!citePop) {
      citePop = el('div', { class: 'cite-pop', role: 'tooltip', hidden: true });
      citePop.addEventListener('mouseenter', () => clearTimeout(citePopTimer));
      citePop.addEventListener('mouseleave', hideCitePopoverSoon);
      document.addEventListener('scroll', hideCitePopover, true);
      document.body.append(citePop);
    }
    if (citePopAnchor === anchor && !citePop.hidden) return;
    citePopAnchor = anchor;
    const pageNo = citedPage(c);
    const text = el('div', { class: 'cite-pop-text is-loading', text: '載入片段內容…' });
    const figure = hasPageImage(c) ? el('div', { class: 'cite-figure' }) : null;
    citePop.replaceChildren(
      el('div', { class: 'cite-pop-head' },
        el('span', { class: 'cite-index', text: '[' + c.index + ']' }),
        el('span', { class: 'cite-file', text: c.filename, title: c.filename }),
        pageNo != null ? el('span', { class: 'badge', text: 'P.' + pageNo }) : null),
      figure, text);
    if (figure) fillChunkFigure(figure, c, placeCitePopover);
    chunkText(c).then((content) => {
      if (citePopAnchor !== anchor) return;
      text.classList.remove('is-loading');
      text.textContent = content ? (content.length > 360 ? content.slice(0, 360) + '…' : content) : '（找不到此片段的內容）';
      placeCitePopover();
    }, () => {
      if (citePopAnchor === anchor) text.textContent = '（無法載入片段內容）';
    });
    citePop.hidden = false;
    placeCitePopover();
  }

  async function renderHighlightedPage(docId, pageNo, bboxes, cssWidth) {
    const pdf = await loadPdf(docId);
    const page = await pdf.getPage(pageNo);
    const base = page.getViewport({ scale: 1 });
    const width = Math.round(clamp(cssWidth - 48, 320, 1000));
    const dpr = window.devicePixelRatio || 1;
    const viewport = page.getViewport({ scale: (width / base.width) * dpr });
    const canvas = el('canvas', { class: 'page-canvas' });
    canvas.width = Math.round(viewport.width);
    canvas.height = Math.round(viewport.height);
    await enqueueRender(() => page.render({ canvas, viewport }).promise);
    const pct = (value, total) => (value / total * 100).toFixed(3) + '%';
    const marks = bboxRects(base, bboxes, pageNo).map((r) => el('div', {
      class: 'page-highlight',
      style: 'left:' + pct(r.x, base.width) + ';top:' + pct(r.y, base.height) + ';width:' + pct(r.w, base.width) + ';height:' + pct(r.h, base.height),
    }));
    const stage = el('div', { class: 'page-stage' },
      el('div', { class: 'page-stage-note', text: '第 ' + pageNo + ' 頁 · 黃框為引用片段的位置' }),
      el('div', { class: 'page-sheet', style: 'width:' + width + 'px' }, canvas, marks));
    if (marks.length) requestAnimationFrame(() => marks[0].scrollIntoView({ block: 'center' }));
    return stage;
  }

  function renderAnswer(text, citations, msgIndex) {
    const byIndex = new Map((citations || []).map((c) => [c.index, c]));
    const nodes = [];
    const pattern = /\[(\d+)\]/g;
    let last = 0;
    let match;
    while ((match = pattern.exec(text))) {
      if (match.index > last) nodes.push(document.createTextNode(text.slice(last, match.index)));
      const index = Number(match[1]);
      if (byIndex.has(index)) {
        const active = chatState.activeMsg === msgIndex && chatState.activeCite === index;
        const citation = byIndex.get(index);
        nodes.push(el('button', {
          class: 'cite' + (active ? ' is-active' : ''), type: 'button', text: '[' + index + ']',
          'aria-label': '檢視引用 [' + index + ']：' + citation.filename,
          onclick: () => { hideCitePopover(); selectCitation(msgIndex, index, true); },
          onmouseenter: (event) => showCitePopover(event.currentTarget, citation),
          onmouseleave: hideCitePopoverSoon,
          onfocus: (event) => showCitePopover(event.currentTarget, citation),
          onblur: hideCitePopoverSoon,
        }));
      } else {
        nodes.push(el('span', { class: 'cite-missing', text: match[0], title: '此標記沒有對應的引用（超出檢索片段範圍）' }));
      }
      last = pattern.lastIndex;
    }
    if (last < text.length) nodes.push(document.createTextNode(text.slice(last)));
    return nodes;
  }

  function renderMessages() {
    const root = $('#ch-messages');
    if (!chatState.messages.length) {
      root.replaceChildren(emptyState('chat', '開始對話', '問題會先經過 ACL 與 kb_ids 過濾的檢索，再交由 LLM 依片段回答；回答中的 [N] 可點擊檢視來源。'));
      return;
    }
    root.replaceChildren(...chatState.messages.map((msg, i) => messageNode(msg, i)));
    root.scrollTop = root.scrollHeight;
  }

  function messageNode(msg, i) {
    if (msg.role === 'user') {
      return el('div', { class: 'msg msg-user' },
        el('span', { class: 'msg-avatar' }, icon('user')),
        el('div', { class: 'msg-col' }, el('div', { class: 'bubble', text: msg.text })));
    }
    if (msg.pending) {
      return el('div', { class: 'msg msg-assistant' },
        el('span', { class: 'msg-avatar' }, icon('bot')),
        el('div', { class: 'msg-col' }, el('div', { class: 'bubble' },
          el('span', { class: 'typing' }, el('span'), el('span'), el('span')),
          el('span', { class: 'typing-label', text: '檢索與生成中…' }))));
    }
    if (msg.error) {
      return el('div', { class: 'msg msg-assistant msg-error' },
        el('span', { class: 'msg-avatar' }, icon('alert')),
        el('div', { class: 'msg-col' },
          el('div', { class: 'bubble' }, el('strong', { class: 'mono', text: msg.error.code }), '\n' + msg.error.message),
          el('div', { class: 'msg-meta' }, el('span', { class: 'badge', text: fmtMs(msg.error.ms) }))));
    }
    const r = msg.response;
    const meta = el('div', { class: 'msg-meta' },
      el('span', { class: 'badge ' + (r.llm_called ? 'badge-primary' : 'badge-outline'), text: 'llm_called: ' + r.llm_called }),
      el('span', { class: 'badge', text: 'retrieved_count: ' + r.retrieved_count }),
      el('span', { class: 'badge', text: 'citations: ' + r.citations.length }),
      el('span', { class: 'badge', text: fmtMs(msg.ms) }),
      el('span', { class: 'badge badge-outline', title: '本次請求範圍', text: msg.scopeLabel }));
    const notice = r.suggest_expand_kb ? el('div', { class: 'msg-notice' },
      icon('alert'),
      el('span', null, el('code', { text: 'suggest_expand_kb=true' }), '：指定的知識庫中沒有足夠證據。'),
      el('button', { class: 'btn btn-warn btn-xs', type: 'button', onclick: () => { chat.scope.setAll(true); toast('info', '已放寬為全部知識庫', 'kb_ids=null：重新提問即可在所有已授權知識庫中檢索。'); $('#ch-input').focus(); } },
        icon('expand'), '放寬為全部知識庫')) : null;
    return el('div', { class: 'msg msg-assistant' + (chatState.activeMsg === i ? ' is-active' : '') },
      el('span', { class: 'msg-avatar' }, icon('bot')),
      el('div', { class: 'msg-col' },
        el('div', { class: 'bubble' }, renderAnswer(r.answer, r.citations, i)),
        meta, notice));
  }

  function selectCitation(msgIndex, index, fromAnswer) {
    chatState.activeMsg = msgIndex;
    chatState.activeCite = index;
    const scroller = $('#ch-messages');
    const keep = scroller.scrollTop;
    renderMessages();
    scroller.scrollTop = keep;
    renderCitations();
    if (fromAnswer) {
      const card = $('#ch-citations .cite-card[data-index="' + index + '"]');
      if (card) {
        card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        card.classList.remove('flash');
        void card.offsetWidth;
        card.classList.add('flash');
      }
    }
  }

  function citationThumb(c) {
    if (!hasPageImage(c)) return null;
    const figure = el('button', {
      class: 'cite-figure cite-thumb', type: 'button', title: '放大檢視此片段在原檔中的位置',
      onclick: (event) => { event.stopPropagation(); openDocumentFile(c.doc_id, c.filename, citedPage(c), c.bboxes); },
    });
    fillChunkFigure(figure, c);
    return figure;
  }

  function renderCitations() {
    const root = $('#ch-citations');
    const msg = chatState.messages[chatState.activeMsg];
    const citations = msg && msg.response ? msg.response.citations : [];
    $('#ch-cite-count').textContent = String(citations.length);
    if (!msg || !msg.response) {
      root.replaceChildren(emptyState('quote', '尚無引用', '助理回覆中的 [N] 標記會對應到此處的來源片段。', true));
      return;
    }
    if (!citations.length) {
      root.replaceChildren(emptyState('quote', '此回覆沒有引用', msg.response.llm_called ? '回答中沒有可對應到檢索片段的 [N] 標記。' : '未呼叫 LLM（llm_called: false），沒有可引用的片段。', true));
      return;
    }
    const position = chatState.messages.slice(0, chatState.activeMsg + 1).filter((m) => m.role === 'assistant').length;
    root.replaceChildren(
      el('div', { class: 'citation-context', text: '第 ' + position + ' 則助理回覆 · 共 ' + citations.length + ' 筆引用' }),
      ...citations.map((c) => {
        const pct = clamp(Math.round(c.score * 100), 0, 100);
        const active = chatState.activeCite === c.index;
        return el('div', {
          class: 'cite-card' + (active ? ' is-active' : ''), dataset: { index: String(c.index) }, tabindex: '0',
          onclick: () => selectCitation(chatState.activeMsg, c.index, false),
          onkeydown: (e) => { if (e.key === 'Enter') selectCitation(chatState.activeMsg, c.index, false); },
        },
        el('div', { class: 'cite-card-head' },
          el('span', { class: 'cite-index', text: '[' + c.index + ']' }),
          el('span', { class: 'cite-file', text: c.filename, title: c.filename }),
          el('span', { class: 'cite-score', text: fmtScore(c.score) })),
        citationThumb(c),
        el('div', { class: 'mini-bar', title: 'score ' + pct + '%' }, el('span', { style: 'width:' + pct + '%' })),
        el('dl', { class: 'cite-rows' },
          el('dt', { text: 'kb_id' }), el('dd', { text: c.kb_id, title: c.kb_id }),
          el('dt', { text: 'page_no' }), el('dd', { text: c.page_no == null ? '—' : String(c.page_no) }),
          el('dt', { text: 'chunk_id' }), el('dd', null, copyId(c.chunk_id, '複製 chunk_id')),
          el('dt', { text: 'doc_id' }), el('dd', { text: c.doc_id, title: c.doc_id })),
        el('div', { class: 'cite-actions' },
          el('button', {
            class: 'btn btn-default btn-xs', type: 'button',
            onclick: (event) => { event.stopPropagation(); openDocumentFile(c.doc_id, c.filename, c.page_no, c.bboxes); },
          }, icon('file'), c.page_no != null ? '查看原檔 (P.' + c.page_no + ')' : '查看原檔')),
        active ? bboxTable(c.bboxes) : (c.bboxes && c.bboxes.length ? el('div', { class: 'hint', text: c.bboxes.length + ' 個 bboxes 座標 · 點擊展開' }) : null));
      }));
  }

  async function sendChat() {
    if (chatState.pending) return;
    const input = $('#ch-input');
    const query = input.value.trim();
    if (!query) { input.focus(); return; }
    let topK;
    try { topK = readInt($('#ch-topk'), 1, 50, 'top_k'); } catch (error) { toast('warn', '參數超出範圍', error.message); return; }
    const body = {
      query,
      user_groups: chat.groups.values(),
      kb_ids: chat.scope.value(),
      top_k: topK,
      score_threshold: Number($('#ch-threshold').value),
    };
    input.value = '';
    autosize(input);
    chatState.pending = true;
    $('#ch-send').disabled = true;
    chatState.messages.push({ role: 'user', text: query });
    const pending = { role: 'assistant', pending: true };
    chatState.messages.push(pending);
    renderMessages();
    const index = chatState.messages.length - 1;
    try {
      const { data, ms } = await api('POST', '/api/v1/chat', { json: body });
      chatState.messages[index] = { role: 'assistant', response: data, ms, scopeLabel: chat.scope.describe() };
      chatState.activeMsg = index;
      chatState.activeCite = data.citations.length ? data.citations[0].index : null;
    } catch (error) {
      chatState.messages[index] = { role: 'assistant', error: { code: error.code || 'CLIENT_ERROR', message: error.message, ms: error.ms } };
      toastError('問答失敗', error);
    } finally {
      chatState.pending = false;
      $('#ch-send').disabled = false;
    }
    renderMessages();
    renderCitations();
    input.focus();
  }

  function autosize(area) {
    area.style.height = 'auto';
    area.style.height = Math.min(area.scrollHeight + 2, 180) + 'px';
  }

  function mountChat() {
    mountPresets($('#ch-presets'), chat.groups);
    bindThreshold('#ch-threshold', '#ch-threshold-out');
    const input = $('#ch-input');
    $('#ch-form').addEventListener('submit', (event) => { event.preventDefault(); sendChat(); });
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        sendChat();
      }
    });
    input.addEventListener('input', () => autosize(input));
    $('#ch-clear').addEventListener('click', () => {
      if (chatState.pending) return;
      chatState.messages = [];
      chatState.activeMsg = -1;
      chatState.activeCite = null;
      renderMessages();
      renderCitations();
      toast('info', '已清除對話', '對話紀錄與引用檢視器已重置。');
    });
    renderMessages();
    renderCitations();
  }

  // ---------------------------------------------------------------- original file viewer
  const fileDialog = $('#file-dialog');

  function mountFileViewer() {
    $('#fv-close').addEventListener('click', () => fileDialog.close());
    fileDialog.addEventListener('click', (event) => {
      if (event.target === fileDialog) fileDialog.close();
    });
    fileDialog.addEventListener('close', () => {
      $('#fv-body').replaceChildren();
    });
  }

  async function openDocumentFile(docId, filename, pageNo, bboxes) {
    if (!docId) return;
    const baseUrl = '/api/v1/documents/' + enc(docId) + '/file';
    const ext = extOf(filename);
    const viewUrl = ext === 'pdf' && pageNo != null ? baseUrl + '#page=' + pageNo : baseUrl;
    $('#fv-title').textContent = filename || docId;
    const pageTag = $('#fv-page');
    if (pageNo != null) {
      pageTag.textContent = 'P.' + pageNo;
      pageTag.hidden = false;
    } else {
      pageTag.hidden = true;
    }
    $('#fv-open-tab').href = viewUrl;
    $('#fv-download').href = baseUrl + '?download=1';
    $('#fv-download').setAttribute('download', filename || 'document');

    const body = $('#fv-body');
    body.replaceChildren(emptyState('file', '載入原檔中…', filename || docId, true));
    if (!fileDialog.open) fileDialog.showModal();

    try {
      if (ext === 'pdf') {
        const probe = await fetch(baseUrl, { method: 'HEAD' });
        if (!probe.ok) {
          body.replaceChildren(emptyState('alert', '無法預覽原檔（HTTP ' + probe.status + '）',
            probe.status === 404
              ? '此文件尚未在本實例保存原檔，請重新上傳後即可內嵌檢視。'
              : '讀取原檔時發生錯誤，請稍後再試。'));
          return;
        }
        if (pageNo != null && bboxes && bboxes.length) {
          try {
            body.replaceChildren(await renderHighlightedPage(docId, pageNo, bboxes, body.clientWidth));
            return;
          } catch (error) {
            console.warn('highlighted page view unavailable, using the browser PDF viewer', error);
          }
        }
        body.replaceChildren(el('iframe', {
          class: 'file-iframe',
          src: viewUrl,
          title: '原檔預覽：' + (filename || docId),
        }));
      } else if (ext === 'md' || ext === 'markdown' || ext === 'txt') {
        const resp = await fetch(baseUrl);
        if (!resp.ok) {
          body.replaceChildren(emptyState('alert', '無法讀取原檔（HTTP ' + resp.status + '）',
            resp.status === 404 ? '此文件尚未在本實例保存原檔，請重新上傳後即可檢視。' : '讀取原檔失敗。'));
          return;
        }
        const text = await resp.text();
        body.replaceChildren(el('pre', { class: 'file-text', text }));
      } else {
        const probe = await fetch(baseUrl, { method: 'HEAD' });
        if (!probe.ok) {
          body.replaceChildren(emptyState('alert', '找不到原檔（HTTP ' + probe.status + '）',
            '此文件尚未在本實例保存原檔，請重新上傳後即可下載。'));
          return;
        }
        body.replaceChildren(emptyState('download', '此格式不支援瀏覽器內嵌預覽',
          '「' + (filename || docId) + '」請點擊右上角「下載原檔」檢視完整內容。'));
      }
    } catch (error) {
      body.replaceChildren(emptyState('alert', '原檔載入失敗', String(error && error.message ? error.message : error)));
    }
  }

  // ---------------------------------------------------------------- workspace 5: settings
  let currentSettings = null;
  let settingsSyncedThresholds = false;

  function fillPresetSelect(select, items, filterProvider) {
    const filtered = filterProvider ? items.filter((it) => it.provider === filterProvider) : items;
    select.replaceChildren(
      el('option', { value: '', text: '— 選擇合規模型快速填入 —' }),
      ...filtered.map((it) => el('option', { value: it.id, text: it.label })));
  }

  function renderHeaderNamesHint(target, names) {
    if (Array.isArray(names) && names.length) {
      target.textContent = '目前：' + names.join(', ');
    } else {
      target.textContent = '目前未設定';
    }
  }

  function parseExtraHeadersInput(selector, label) {
    const raw = $(selector).value.trim();
    if (!raw) return undefined;
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (error) {
      throw new Error(label + ' 不是有效的 JSON：' + error.message);
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error(label + ' 必須是 JSON 物件（例如 {"X-Title":"yuuzu-rag"} 或 {}）');
    }
    const headers = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (!key.trim()) throw new Error(label + ' 包含空白標頭名稱');
      if (typeof value !== 'string') throw new Error(label + ' 標頭 "' + key + '" 的值必須是字串');
      headers[key] = value;
    }
    return headers;
  }

  function syncSettingsVisibility() {
    const llmProv = $('#set-llm-provider').value;
    if (currentSettings) {
      const llmKeySet = !!currentSettings.llm.api_key_set;
      $('#set-llm-key-badge').textContent = llmKeySet
        ? 'API Key 已設定'
        : (llmProv === 'custom_provider' ? 'custom · 選填 Key' : '未設定 Key');
      $('#set-llm-key-badge').className = 'badge ' + (llmKeySet
        ? 'badge-ok'
        : (llmProv === 'custom_provider' ? 'badge-outline' : 'badge-warn'));
    }

    const embProv = $('#set-emb-provider').value;
    const isEmbApi = embProv === 'openai_compatible' || embProv === 'custom_provider';
    $('#set-emb-url-wrap').hidden = !isEmbApi;
    $('#set-emb-key-wrap').hidden = !isEmbApi;
    $('#set-emb-headers-wrap').hidden = !isEmbApi;
    $('#set-emb-senddim-wrap').hidden = !isEmbApi;
    $('#set-emb-cache-wrap').hidden = isEmbApi;
    if (currentSettings) {
      const embPresetFilter = embProv === 'custom_provider' ? 'openai_compatible' : embProv;
      fillPresetSelect($('#set-emb-preset'), currentSettings.presets.embedding_models, embPresetFilter);
      if (embProv === 'local') {
        $('#set-emb-key-badge').textContent = 'local · dim ' + currentSettings.embedding.dim;
        $('#set-emb-key-badge').className = 'badge';
      } else if (currentSettings.embedding.api_key_set) {
        $('#set-emb-key-badge').textContent = 'API Key 已設定';
        $('#set-emb-key-badge').className = 'badge badge-ok';
      } else {
        $('#set-emb-key-badge').textContent = embProv === 'custom_provider' ? 'custom · 選填 Key' : '未設定 Key';
        $('#set-emb-key-badge').className = 'badge ' + (embProv === 'custom_provider' ? 'badge-outline' : 'badge-warn');
      }
    }

    const rrProv = $('#set-rr-provider').value;
    const isRrNone = rrProv === 'none';
    const isRrApi = rrProv === 'custom_api' || rrProv === 'custom_provider';
    $('#set-rr-model-wrap').hidden = isRrNone;
    $('#set-rr-url-wrap').hidden = !isRrApi;
    $('#set-rr-key-wrap').hidden = !isRrApi;
    $('#set-rr-headers-wrap').hidden = !isRrApi;
    $('#set-rr-cache-wrap').hidden = rrProv !== 'local';
    if (currentSettings) {
      const rrPresetFilter = isRrNone ? '__none__' : (rrProv === 'custom_provider' ? 'custom_api' : rrProv);
      fillPresetSelect($('#set-rr-preset'), currentSettings.presets.reranker_models, rrPresetFilter);
      $('#set-rr-key-badge').textContent = rrProv;
    }

    const parserProv = $('#set-parser-provider').value;
    $('#set-docling-panel').hidden = parserProv !== 'docling_serve';

    const ocrEngine = $('#set-docling-engine').value;
    const isVlmApi = ocrEngine === 'vlm_api' || ocrEngine === 'hybrid';
    const needsLang = ['tesseract', 'tesseract_best', 'tesserocr', 'easyocr', 'ocrmac'].includes(ocrEngine);
    const usesTableMode = ['tesseract', 'tesseract_best', 'tesserocr', 'easyocr', 'ocrmac'].includes(ocrEngine);
    $('#set-vlm-panel').hidden = !isVlmApi;
    $('#set-vlm-hybrid-conf-wrap').hidden = ocrEngine !== 'hybrid';
    $('#set-docling-lang-wrap').hidden = !needsLang;
    $('#set-docling-tmode-wrap').hidden = !usesTableMode;
  }

  function populateOcrEngineSelect(models, currentEngine) {
    const select = $('#set-docling-engine');
    if (Array.isArray(models) && models.length) {
      select.replaceChildren(
        ...models.map((m) => el('option', { value: m.id, text: m.id + ' — ' + m.label })));
    }
    select.value = currentEngine || 'tesseract_best';
  }

  function populateSettingsForm(data) {
    currentSettings = data;
    $('#set-device-badge').textContent = data.compute_device + ' → ' + data.resolved_device;
    $('#set-device').value = data.compute_device;
    $('#set-cache-cap').value = String(data.limits.query_embed_cache_capacity);
    $('#set-qdrant-col').value = data.qdrant.collection;
    $('#set-runtime-meta').replaceChildren(
      el('span', { class: 'badge', text: 'qdrant: ' + data.qdrant.url }),
      el('span', { class: 'badge ' + (data.local_models_compiled ? 'badge-ok' : 'badge-outline'), text: 'local_models: ' + data.local_models_compiled }),
      el('span', { class: 'badge ' + (data.cuda_available ? 'badge-ok' : 'badge-outline'), text: 'cuda: ' + data.cuda_available }),
      el('span', { class: 'badge badge-primary', text: '原檔儲存: ' + data.document_store_mode }));

    // LLM
    $('#set-llm-provider').value = data.llm.provider || 'openai_compatible';
    fillPresetSelect($('#set-llm-preset'), data.presets.llm_models, null);
    $('#set-llm-model').value = data.llm.model;
    $('#set-llm-url').value = data.llm.base_url;
    $('#set-llm-key').value = '';
    $('#set-llm-headers').value = '';
    renderHeaderNamesHint($('#set-llm-headers-meta'), data.llm.extra_header_names);
    $('#set-llm-temp').value = String(data.llm.temperature);
    $('#set-llm-timeout').value = String(data.llm.timeout_secs);

    // Embedding
    $('#set-emb-provider').value = data.embedding.provider;
    $('#set-emb-model').value = data.embedding.model;
    $('#set-emb-dim').value = String(data.embedding.dim);
    $('#set-emb-batch').value = String(data.embedding.batch_size);
    $('#set-emb-url').value = data.embedding.base_url || '';
    $('#set-emb-key').value = '';
    $('#set-emb-headers').value = '';
    renderHeaderNamesHint($('#set-emb-headers-meta'), data.embedding.extra_header_names);
    $('#set-emb-cache').value = data.embedding.cache_dir || '';
    $('#set-emb-senddim').checked = !!data.embedding.send_dimensions;

    // Reranker
    $('#set-rr-provider').value = data.reranker.provider;
    $('#set-rr-key-badge').textContent = data.reranker.provider;
    $('#set-rr-model').value = data.reranker.model || '';
    $('#set-rr-threshold').value = String(data.reranker.score_threshold);
    $('#set-rr-url').value = data.reranker.base_url || '';
    $('#set-rr-key').value = '';
    $('#set-rr-headers').value = '';
    renderHeaderNamesHint($('#set-rr-headers-meta'), data.reranker.extra_header_names);
    $('#set-rr-cache').value = data.reranker.cache_dir || '';

    // Parser & Sparse
    $('#set-parser-provider').value = data.parser.provider;
    $('#set-sparse-provider').value = data.sparse_provider;
    $('#set-max-chars').value = String(data.parser.max_chunk_chars);
    $('#set-overlap-chars').value = String(data.parser.chunk_overlap_chars);
    $('#set-docling-url').value = data.parser.docling_url || '';
    populateOcrEngineSelect(data.presets.ocr_models, data.parser.ocr_engine || 'tesseract');
    $('#set-docling-lang').value = (data.parser.ocr_lang || []).join(',');
    $('#set-docling-tmode').value = data.parser.table_mode || 'accurate';
    $('#set-docling-scale').value = data.parser.images_scale != null ? String(data.parser.images_scale) : '';
    $('#set-docling-batch').value = String(data.parser.page_batch_size != null ? data.parser.page_batch_size : 12);
    $('#set-docling-timeout').value = String(data.parser.docling_timeout_secs || 240);
    $('#set-docling-key').value = '';
    $('#set-docling-ocr').checked = !!data.parser.do_ocr;
    $('#set-docling-table').checked = !!data.parser.do_table_structure;
    fillPresetSelect($('#set-vlm-preset'), data.presets.vlm_ocr_models || [], null);
    $('#set-vlm-model').value = data.parser.vlm_api_model || '';
    $('#set-vlm-url').value = data.parser.vlm_api_url || '';
    $('#set-vlm-key').value = '';
    $('#set-vlm-key-badge').textContent = data.parser.vlm_api_key_set ? 'API Key 已設定' : '選填';
    $('#set-vlm-key-badge').className = 'badge ' + (data.parser.vlm_api_key_set ? 'badge-ok' : 'badge-outline');
    $('#set-vlm-prompt').value = data.parser.vlm_prompt || '';
    $('#set-vlm-hybrid-conf').value = data.parser.hybrid_min_conf != null ? String(data.parser.hybrid_min_conf) : '';
    $('#set-vlm-custom').checked = !!data.parser.vlm_custom_provider;
    $('#set-vlm-headers').value = '';
    renderHeaderNamesHint($('#set-vlm-headers-meta'), data.parser.vlm_extra_header_names);

    syncSettingsVisibility();

    if (!settingsSyncedThresholds && Number.isFinite(data.reranker.score_threshold)) {
      settingsSyncedThresholds = true;
      const clamped = clamp(data.reranker.score_threshold, 0, 1).toFixed(2);
      $('#rt-threshold').value = clamped;
      $('#rt-threshold-out').textContent = clamped;
      $('#ch-threshold').value = clamped;
      $('#ch-threshold-out').textContent = clamped;
    }
  }

  async function loadSettings({ quiet } = {}) {
    try {
      const { data } = await api('GET', '/api/v1/settings');
      populateSettingsForm(data);
    } catch (error) {
      if (!quiet) toastError('無法載入系統設定', error);
    }
  }

  async function saveSettings() {
    const llmProvider = $('#set-llm-provider').value;
    const embProvider = $('#set-emb-provider').value;
    const rrProvider = $('#set-rr-provider').value;
    const parserProvider = $('#set-parser-provider').value;

    const payload = {
      compute_device: $('#set-device').value,
      sparse_provider: $('#set-sparse-provider').value,
      qdrant_collection: $('#set-qdrant-col').value.trim(),
      query_embed_cache_capacity: Number($('#set-cache-cap').value),
      llm: {
        provider: llmProvider,
        base_url: $('#set-llm-url').value.trim(),
        model: $('#set-llm-model').value.trim(),
        temperature: Number($('#set-llm-temp').value),
        timeout_secs: Number($('#set-llm-timeout').value),
      },
      embedding: {
        provider: embProvider,
        model: $('#set-emb-model').value.trim(),
        dim: Number($('#set-emb-dim').value),
        batch_size: Number($('#set-emb-batch').value),
        send_dimensions: $('#set-emb-senddim').checked,
      },
      reranker: {
        provider: rrProvider,
        score_threshold: Number($('#set-rr-threshold').value),
      },
      parser: {
        provider: parserProvider,
        max_chunk_chars: Number($('#set-max-chars').value),
        chunk_overlap_chars: Number($('#set-overlap-chars').value),
      },
    };

    try {
      const llmHeaders = parseExtraHeadersInput('#set-llm-headers', 'LLM_EXTRA_HEADERS');
      if (llmHeaders !== undefined) payload.llm.extra_headers = llmHeaders;

      const llmKey = $('#set-llm-key').value.trim();
      if (llmKey) payload.llm.api_key = llmKey;

      if (embProvider === 'openai_compatible' || embProvider === 'custom_provider') {
        payload.embedding.base_url = $('#set-emb-url').value.trim();
        const embKey = $('#set-emb-key').value.trim();
        if (embKey) payload.embedding.api_key = embKey;
        const embHeaders = parseExtraHeadersInput('#set-emb-headers', 'EMBEDDING_EXTRA_HEADERS');
        if (embHeaders !== undefined) payload.embedding.extra_headers = embHeaders;
      } else {
        const embCache = $('#set-emb-cache').value.trim();
        if (embCache) payload.embedding.cache_dir = embCache;
      }

      if (rrProvider !== 'none') {
        payload.reranker.model = $('#set-rr-model').value.trim();
      }
      if (rrProvider === 'custom_api' || rrProvider === 'custom_provider') {
        payload.reranker.base_url = $('#set-rr-url').value.trim();
        const rrKey = $('#set-rr-key').value.trim();
        if (rrKey) payload.reranker.api_key = rrKey;
        const rrHeaders = parseExtraHeadersInput('#set-rr-headers', 'RERANKER_EXTRA_HEADERS');
        if (rrHeaders !== undefined) payload.reranker.extra_headers = rrHeaders;
      } else if (rrProvider === 'local') {
        const rrCache = $('#set-rr-cache').value.trim();
        if (rrCache) payload.reranker.cache_dir = rrCache;
      }

      if (parserProvider === 'docling_serve') {
        payload.parser.docling_url = $('#set-docling-url').value.trim();
        payload.parser.do_ocr = $('#set-docling-ocr').checked;
        payload.parser.ocr_engine = $('#set-docling-engine').value;
        payload.parser.ocr_lang = $('#set-docling-lang').value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
        payload.parser.do_table_structure = $('#set-docling-table').checked;
        payload.parser.table_mode = $('#set-docling-tmode').value;
        payload.parser.docling_timeout_secs = Number($('#set-docling-timeout').value);
        const batchRaw = $('#set-docling-batch').value.trim();
        if (batchRaw !== '') payload.parser.page_batch_size = Number(batchRaw);
        const scaleRaw = $('#set-docling-scale').value.trim();
        if (scaleRaw) payload.parser.images_scale = Number(scaleRaw);
        const dKey = $('#set-docling-key').value.trim();
        if (dKey) payload.parser.docling_api_key = dKey;
        if (payload.parser.ocr_engine === 'vlm_api' || payload.parser.ocr_engine === 'hybrid') {
          payload.parser.vlm_api_url = $('#set-vlm-url').value.trim();
          payload.parser.vlm_api_model = $('#set-vlm-model').value.trim();
          const vKey = $('#set-vlm-key').value.trim();
          if (vKey) payload.parser.vlm_api_key = vKey;
          payload.parser.vlm_prompt = $('#set-vlm-prompt').value.trim();
          payload.parser.vlm_custom_provider = $('#set-vlm-custom').checked;
          if (payload.parser.ocr_engine === 'hybrid') {
            const confRaw = $('#set-vlm-hybrid-conf').value.trim();
            payload.parser.hybrid_min_conf = confRaw === '' ? null : Number(confRaw);
          }
          const vlmHeaders = parseExtraHeadersInput('#set-vlm-headers', 'DOCLING_VLM_EXTRA_HEADERS');
          if (vlmHeaders !== undefined) payload.parser.vlm_extra_headers = vlmHeaders;
        }
      }
    } catch (error) {
      toast('warn', '自訂標頭格式錯誤', error.message);
      return;
    }

    const button = $('#set-save');
    setBusy(button, true);
    try {
      const { data, ms } = await api('PUT', '/api/v1/settings', { json: payload });
      settingsSyncedThresholds = false;
      populateSettingsForm(data.settings);
      const reloaded = data.reloaded && data.reloaded.length ? data.reloaded.join(', ') : '無變更';
      toast('success', '設定已套用', '已熱重載：' + reloaded + ' · ' + fmtMs(ms), { mono: true });
      await Promise.all([loadHealth(), loadKbs({ quiet: true })]);
      if (currentWs === 'datasets') await loadDocuments();
    } catch (error) {
      toastError('套用設定失敗', error);
    } finally {
      setBusy(button, false);
    }
  }

  function mountSettings() {
    $('#set-form').addEventListener('submit', (event) => { event.preventDefault(); saveSettings(); });
    $('#set-reload').addEventListener('click', () => loadSettings());
    $('#set-llm-provider').addEventListener('change', syncSettingsVisibility);
    $('#set-emb-provider').addEventListener('change', syncSettingsVisibility);
    $('#set-rr-provider').addEventListener('change', syncSettingsVisibility);
    $('#set-parser-provider').addEventListener('change', syncSettingsVisibility);
    $('#set-docling-engine').addEventListener('change', (event) => {
      const eng = event.target.value;
      const langInput = $('#set-docling-lang');
      const curLang = langInput.value.trim();
      if (eng === 'easyocr' && (!curLang || curLang === 'chi_tra,eng')) {
        langInput.value = 'ch_tra,en';
      } else if (['tesseract', 'tesseract_best', 'tesserocr'].includes(eng) && (!curLang || curLang === 'ch_tra,en')) {
        langInput.value = 'chi_tra,eng';
      }
      syncSettingsVisibility();
    });
    $('#set-vlm-preset').addEventListener('change', (event) => {
      if (event.target.value) $('#set-vlm-model').value = event.target.value;
    });
    $('#set-llm-preset').addEventListener('change', (event) => {
      if (event.target.value) $('#set-llm-model').value = event.target.value;
    });
    $('#set-emb-preset').addEventListener('change', (event) => {
      if (!event.target.value || !currentSettings) return;
      const found = currentSettings.presets.embedding_models.find((m) => m.id === event.target.value);
      if (found) {
        $('#set-emb-model').value = found.id;
        if (found.dim) $('#set-emb-dim').value = String(found.dim);
      }
    });
    $('#set-rr-preset').addEventListener('change', (event) => {
      if (event.target.value) $('#set-rr-model').value = event.target.value;
    });
  }

  // ---------------------------------------------------------------- router & boot
  const WORKSPACES = ['datasets', 'chunks', 'retrieval', 'chat', 'settings'];
  let currentWs = null;

  function navigate(ws) {
    if (location.hash !== '#' + ws) location.hash = ws;
    else showWorkspace(ws);
  }

  function showWorkspace(ws) {
    if (!WORKSPACES.includes(ws)) ws = 'datasets';
    const first = currentWs === null;
    const changed = currentWs !== ws;
    currentWs = ws;
    for (const section of document.querySelectorAll('.ws')) section.hidden = section.dataset.ws !== ws;
    for (const link of document.querySelectorAll('.rail-item')) {
      if (link.dataset.ws === ws) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (first || !changed) return;
    if (ws === 'datasets') loadDocuments();
    if (ws === 'chunks' && !ck.items.length && ck.kb) loadChunkDocs().then(loadChunks);
    if (ws === 'settings') loadSettings();
  }

  async function refreshAll() {
    const button = $('#btn-refresh');
    button.classList.add('spinning');
    button.disabled = true;
    try {
      await Promise.all([loadHealth(), loadKbs(), loadSettings({ quiet: true })]);
      if (currentWs === 'datasets') await loadDocuments();
      if (currentWs === 'chunks' && ck.kb) { await loadChunkDocs(); await loadChunks(); }
    } finally {
      button.classList.remove('spinning');
      button.disabled = false;
    }
  }

  async function boot() {
    mountDatasets();
    mountChunks();
    mountRetrieval();
    mountChat();
    mountFileViewer();
    mountSettings();
    renderKbList();
    window.addEventListener('hashchange', () => showWorkspace(location.hash.slice(1)));
    showWorkspace(location.hash.slice(1));
    $('#btn-refresh').addEventListener('click', refreshAll);
    loadHealth();
    loadSettings({ quiet: true });
    setInterval(() => { if (!document.hidden) loadHealth(); }, 30000);
    await loadKbs();
    await loadDocuments();
    if (ck.kb) { await loadChunkDocs(); await loadChunks(); } else { renderChunkDetail(); renderPager(); }
  }

  boot();
})();
