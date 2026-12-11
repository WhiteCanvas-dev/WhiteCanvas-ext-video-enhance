// video-enhance の専用の画面（sandbox iframe の中で動く。T358）。左に今の設定・プリセット・動かし方、右に待ちの列と出来上がりの
// 見比べ・置き換え、モデル。並びと見た目は video-convert の画面に合わせる（左の欄は変えたらすぐ保存・右はチェックしてまとめて操作）。
// 外とのやり取りは wcPage だけ: wcPage.call で plugins/main.js の provides を呼ぶ。進み具合は短い間隔で読み直す
// （区間の進み具合は Native が持っていて、台本が知らせる合図が無いため）。inline の onclick は CSP で動かないので addEventListener で付ける。
// 作ったものの再生は thumb:// の /media/<id>/file/<名前>（本体が Range で返す）、元のファイルは ?size=full。元のファイルには触らない

(function () {
  var t = wcPage.t;
  var esc = wcPage.escapeHtml;
  var $ = function (id) { return document.getElementById(id); };
  // 動いているものがあるときの読み直しの間隔。無いときは長くする（Native に区間の状態を聞くので、空回りさせない）
  var POLL_BUSY_MS = 1500;
  var POLL_IDLE_MS = 5000;
  // 容量は数えるのにフォルダを歩くので、ほかより間を空ける
  var USAGE_EVERY_MS = 15000;
  // 見比べの 2 本のずれがこれを超えたら、従う側を合わせ直す（小さいずれまで直すと音が途切れる）
  var DRIFT_SEC = 0.08;
  var MAX_HEIGHTS = [720, 1080, 1440, 2160];
  // 出力の画質（NVENC の CQ。plugins/main.js の QUALITY_MIN / MAX と同じ範囲）。選択肢は名前の付いた 4 段で、数値も打てる。
  // 画質の無い設定は前の版の列の項目で、19 で作っていた
  var QUALITY_MIN = 1;
  var QUALITY_MAX = 51;
  var QUALITY_STEPS = [{ q: 19, key: 'best' }, { q: 23, key: 'high' }, { q: 26, key: 'standard' }, { q: 28, key: 'small' }];
  function qualityOf(s) { var q = s && s.quality; return typeof q === 'number' && q >= QUALITY_MIN && q <= QUALITY_MAX ? q : 19; }
  // 選択肢は、数値が名前の付いた段に当たればその段・当たらなければ「数値で指定」
  function renderQuality(q) {
    var hit = QUALITY_STEPS.some(function (st) { return st.q === q; });
    $('ve-set-quality').innerHTML = QUALITY_STEPS.map(function (st) {
      return '<option value="' + st.q + '"' + (st.q === q ? ' selected' : '') + '>' + esc(t('videoEnhance.side.qualityStep.' + st.key, { q: st.q })) + '</option>';
    }).join('') + '<option value=""' + (hit ? '' : ' selected') + '>' + esc(t('videoEnhance.side.qualityCustom')) + '</option>';
    $('ve-set-quality-num').value = String(q);
  }
  // 打った値は 1〜51 の整数に丸めて欄にも戻す
  function clampQuality(v) {
    var n = Math.round(Number(v));
    if (!isFinite(n)) n = 23;
    n = Math.max(QUALITY_MIN, Math.min(QUALITY_MAX, n));
    $('ve-set-quality-num').value = String(n);
    return n;
  }
  var FACTORS = [2, 3, 4];
  var PROVIDERS = ['auto', 'directml', 'tensorrt'];
  var STATE_ORDER = { running: 0, waiting: 1, added: 2, paused: 3, error: 4, done: 5 };
  // 「開始」で待機中に回せる状態（main.js の STARTABLE_STATES と同じ）
  var STARTABLE = ['added', 'paused', 'error'];
  // 保存の知らせを出しておく時間と、消えていく時間（CSS の .ve-toast--fade と同じ長さ）
  var TOAST_SHOW_MS = 1200;
  var TOAST_ERROR_MS = 4000;
  var TOAST_FADE_MS = 1500;
  // ONNX Runtime + DirectML の大きさの目安（Native は大きさを返さない。README と同じ値）
  var DML_SIZE_TEXT = '40 MB';

  var state = {
    tab: 'queue',
    queue: [],
    presets: [],
    models: [],
    current: null, // 今の設定 { settings, hash, summary, provider }
    runtime: null,
    usage: null,
    previews: {}, // mediaId → preview.status の結果
    eta: {}, // mediaId → { t0, p0 }（残り時間の見積もりの起点）
    checked: {}, // mediaId → true（チェックした行）
    anchorId: null, // Shift+クリックの範囲選択の起点
    pendingConfirm: null,
    saveAsId: null,
    compare: null, // 開いている見比べ { mediaId, which, offset, master, slave }
    usageAt: 0,
    timer: null,
  };

  function applyI18n() {
    document.querySelectorAll('[data-i18n]').forEach(function (el) {
      el.textContent = t(el.getAttribute('data-i18n'));
    });
    $('ve-set-provider').setAttribute('aria-label', t('videoEnhance.side.provider'));
    // 「開始」は一時停止・失敗のものにも効くので、何が起きるかを添える
    $('ve-bulk-start').title = t('videoEnhance.action.startTitle');
    wcPage.setTitle(t('videoEnhance.main.title'));
  }

  function errText(e) { return String((e && e.message) || e); }

  function setStatus(text, isError) {
    var el = $('ve-status');
    el.textContent = text || '';
    el.classList.toggle('ve-status--error', !!isError);
  }

  function formatSize(bytes) {
    var n = Number(bytes) || 0;
    var units = ['B', 'KB', 'MB', 'GB', 'TB'];
    var i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return (i === 0 ? String(n) : n.toFixed(n >= 100 ? 0 : 1)) + ' ' + units[i];
  }

  function formatTime(sec) {
    var s = Math.max(0, Math.round(Number(sec) || 0));
    var h = Math.floor(s / 3600);
    var m = Math.floor((s % 3600) / 60);
    var ss = s % 60;
    var pad = function (x) { return (x < 10 ? '0' : '') + x; };
    return (h > 0 ? h + ':' + pad(m) : m) + ':' + pad(ss);
  }

  // 行に出す元の動画の情報（解像度・fps・コーデック・長さ・大きさ）。調べる前は本体の記録の解像度と大きさだけ
  function srcLine(it) {
    var s = it.src;
    var w = s ? s.width : it.width;
    var h = s ? s.height : it.height;
    var parts = [];
    if (w && h) parts.push(w + '×' + h);
    if (s && s.fps) {
      var fps = (Math.round(s.fps * 100) / 100) + 'fps';
      if (s.vfr) fps += ' ' + t('videoEnhance.src.vfr');
      if (s.interlaced) fps += ' ' + t('videoEnhance.src.interlaced');
      parts.push(fps);
    }
    if (s && s.videoCodec) parts.push(String(s.videoCodec).toUpperCase() + (s.audioCodec ? ' / ' + String(s.audioCodec).toUpperCase() : ''));
    if (s && s.durationMs) parts.push(formatTime(s.durationMs / 1000));
    if (s && s.bitRate) parts.push((Math.round(s.bitRate / 100000) / 10) + ' Mbps');
    if (it.fileSize) parts.push(formatSize(it.fileSize));
    return parts.join(' · ');
  }

  // 元の高さが出力の高さの上限以上なら、縮めてから補正する（plugins/main.js の inputSize と同じ決まり）
  function shrinks(it) {
    var h = it.src ? it.src.height : it.height;
    return !!(it.settings && h && h >= it.settings.maxHeight);
  }

  function presetName(p) { return p ? (p.nameKey ? t(p.nameKey) : p.name) : ''; }
  function findPreset(id) { return state.presets.filter(function (p) { return p.id === id; })[0] || null; }
  function findModel(id) { return state.models.filter(function (m) { return m.id === id; })[0] || null; }
  function modelName(id) { var m = findModel(id); return m ? m.name : id; }

  // 設定の要約（例: animevideov3 ・1080p ・補間 ×2（60fps まで））。plugins/main.js の settingsSummary と同じ形を、
  // この画面の表示言語で作る（台本の要約は台本を起動したときの言語のままなので、画面には使わない）
  function summaryOf(s) {
    if (!s || !s.upscale || !Array.isArray(s.upscale.models)) return '';
    var ms = s.upscale.models;
    var ups = ms.length > 1
      ? ms.map(function (id, i) { return modelName(id) + ' ' + Math.round((Number(s.upscale.weights[i]) || 0) * 100) + '%'; }).join(' + ')
      : modelName(ms[0]);
    var it = s.interpolate;
    return [ups, s.maxHeight + 'p', it ? t('videoEnhance.summary.interp', { factor: it.factor, fps: it.maxFps }) : t('videoEnhance.summary.noInterp'), t('videoEnhance.summary.quality', { q: qualityOf(s) })].join(t('videoEnhance.summary.sep'));
  }
  function currentSummary() { return state.current ? summaryOf(state.current.settings) : ''; }

  // 列の失敗の理由（plugins/main.js の codeError は「code: 詳しく」）。知っている code は訳し、詳しくは後ろに残す
  var KNOWN_ERRORS = ['too_large', 'no_video', 'no_duration', 'no_encoder', 'model_unknown', 'model_missing', 'download_failed',
    'download_stalled', 'segment_stalled', 'segment_frames_mismatch', 'segment_missing', 'concat_failed', 'timer_unavailable',
    'unknown_preset', 'probe_failed', 'canceled', 'preview_src_failed', 'segment_key', 'preview_missing', 'result_missing', 'tensorrt_session_failed'];
  function reasonText(raw) {
    var s = String(raw || '');
    var m = /^([a-z_]+)(?::\s*(.*))?$/.exec(s);
    if (m && KNOWN_ERRORS.indexOf(m[1]) >= 0) {
      return t('videoEnhance.err.' + m[1]) + (m[2] ? '（' + m[2] + '）' : '');
    }
    return s;
  }

  // ── 確認（上のバーの中）──────────────────────────────────────────
  function confirmBar(text, okLabel, onOk) {
    state.pendingConfirm = onOk;
    $('ve-confirm-text').textContent = text;
    $('ve-confirm-ok').textContent = okLabel;
    $('ve-confirm').hidden = false;
  }
  function closeConfirm() { state.pendingConfirm = null; $('ve-confirm').hidden = true; }

  // ── 待ちの列 ────────────────────────────────────────────────────
  // 進み具合（0〜1）: 済んだ区間 + 今の区間の Native の出したコマ数。つなぐ段階は区間がそろっているので 1 に近い値
  function progressOf(it) {
    var total = Math.max(1, Number(it.segTotal) || 0);
    var done = (it.segDone || []).length;
    var cur = 0;
    if (it.phase === 'segment' && Number(it.outFrames) > 0 && typeof it.framesOut === 'number') cur = Math.min(1, it.framesOut / it.outFrames);
    if (it.phase === 'concat') return 0.99;
    return Math.min(1, (done + cur) / total);
  }

  // 残り時間（秒）。この画面で見始めてからの進み方で見積もる（区間ごとの速さはモデル・GPU で大きく違うので、決め打ちしない）
  function etaOf(it, p) {
    var now = Date.now();
    var e = state.eta[it.mediaId];
    if (!e || p < e.p0) { state.eta[it.mediaId] = { t0: now, p0: p }; return null; }
    var dt = (now - e.t0) / 1000;
    var dp = p - e.p0;
    if (dt < 5 || dp <= 0) return null;
    return (1 - p) * dt / dp;
  }

  function stateHtml(it) {
    var html = '<div class="ve-state ve-state--' + esc(it.state) + '">' + esc(t('videoEnhance.state.' + it.state)) + '</div>';
    if (it.state === 'running') {
      var p = progressOf(it);
      var line;
      if (it.phase === 'download') line = t('videoEnhance.phase.download');
      else if (it.phase === 'prepare') line = t('videoEnhance.phase.prepare');
      else if (it.phase === 'concat') line = t('videoEnhance.phase.concat');
      else if (it.building) line = t('videoEnhance.phase.building');
      else line = t('videoEnhance.phase.segment', { seg: (Number(it.segIndex) || 0) + 1, total: it.segTotal || '?', pct: Math.round(p * 100) });
      var eta = it.phase === 'segment' ? etaOf(it, p) : null;
      html += '<div class="ve-muted">' + esc(line) + '</div>';
      if (it.provider) html += '<div class="ve-muted">' + esc(t('videoEnhance.runtime.using', { provider: providerLabel(it.provider) })) + '</div>';
      if (eta !== null) html += '<div class="ve-muted">' + esc(t('videoEnhance.eta', { time: formatTime(eta) })) + '</div>';
      html += '<div class="ve-bar"><div class="ve-bar__fill" style="width:' + Math.round(p * 100) + '%"></div></div>';
    } else if ((it.state === 'paused' || it.state === 'waiting' || it.state === 'added') && it.segTotal > 0 && (it.segDone || []).length > 0) {
      html += '<div class="ve-muted">' + esc(t('videoEnhance.phase.pausedAt', { done: (it.segDone || []).length, total: it.segTotal })) + '</div>';
    } else if (it.state === 'done') {
      var size = it.outSize !== null && it.outSize !== undefined ? formatSize(it.outSize) : '';
      if (size) html += '<div class="ve-muted">' + esc(t('videoEnhance.queue.outSize', { size: size })) + '</div>';
      if (it.changed) html += '<p class="ve-warn">' + esc(t('videoEnhance.error.changed')) + '</p>';
    }
    if (it.error) html += '<p class="ve-error">' + esc(reasonText(it.error)) + '</p>';
    var pv = state.previews[it.mediaId];
    if (pv && pv.state !== 'none') {
      var pvText = pv.state === 'done' ? t('videoEnhance.preview.ready')
        : pv.state === 'error' ? t('videoEnhance.preview.failed', { error: reasonText(pv.error) })
          : pv.state === 'running' && pv.building ? t('videoEnhance.preview.building')
            : pv.state === 'running' && pv.outFrames ? t('videoEnhance.preview.running', { pct: Math.round(100 * (pv.framesOut || 0) / pv.outFrames) })
            : t('videoEnhance.preview.preparing');
      html += '<div class="' + (pv.state === 'error' ? 've-error' : 've-muted') + '">' + esc(pvText) + '</div>';
    }
    return html;
  }

  function btn(act, key, extraClass) {
    return '<button type="button" class="ve-btn ve-btn--small' + (extraClass ? ' ' + extraClass : '') + '" data-act="' + act + '">' + esc(t(key)) + '</button>';
  }

  function actionsHtml(it) {
    var b = [];
    var pv = state.previews[it.mediaId];
    var pvBusy = pv && (pv.state === 'preparing' || pv.state === 'running');
    if (it.state === 'done') {
      b.push(btn('compare', 'videoEnhance.action.compare', 've-btn--primary'));
      b.push(btn('replace', 'videoEnhance.action.replace'));
      b.push(btn('saveas', 'videoEnhance.action.saveAs'));
      b.push(btn('discard', 'videoEnhance.action.discard'));
    } else {
      if (it.state === 'added') b.push(btn('start', 'videoEnhance.action.start', 've-btn--primary'));
      if (it.state === 'waiting' || it.state === 'running') b.push(btn('pause', 'videoEnhance.action.pause'));
      if (it.state === 'paused' || it.state === 'error') b.push(btn('resume', 'videoEnhance.action.resume'));
      if (!pvBusy) b.push(btn('preview', 'videoEnhance.action.preview'));
      b.push(btn('remove', 'videoEnhance.action.remove'));
    }
    if (pv && pv.state === 'done') b.push(btn('compare-preview', 'videoEnhance.action.comparePreview'));
    return '<div class="ve-actions">' + b.join('') + '</div>';
  }

  // 並びは状態の順（処理中 → 待機中 → 未開始 → … → 完了）。待機中は始める順（seq）。チェックの範囲選択もこの並びで取る
  function stateRank(s) { return STATE_ORDER[s] === undefined ? 9 : STATE_ORDER[s]; }
  function sortedQueue() {
    return state.queue.slice().sort(function (a, b) {
      var d = stateRank(a.state) - stateRank(b.state);
      if (d !== 0 || a.state !== 'waiting') return d;
      return (Number(a.seq) || 0) - (Number(b.seq) || 0);
    });
  }

  function settingsCellHtml(it) {
    if (it.settings) return '<div class="ve-summary">' + esc(summaryOf(it.settings)) + '</div>';
    // 前の版で積んだ項目で、プリセットが無くなったもの（「今の設定で作り直す」で設定を付けられる）
    return '<div class="ve-muted">' + esc(t('videoEnhance.queue.noSettings')) + '</div>';
  }

  function renderQueue() {
    var rows = sortedQueue();
    $('ve-count-queue').textContent = String(rows.length);
    $('ve-empty').hidden = rows.length > 0;
    $('ve-rows').innerHTML = rows.map(function (it) {
      var name = it.filename || it.mediaId;
      var dims = srcLine(it);
      var on = !!state.checked[it.mediaId];
      return '<tr data-id="' + esc(it.mediaId) + '" class="ve-row' + (on ? ' ve-row--checked' : '') + '">' +
        '<td class="ve-col-check"><input type="checkbox" data-check="' + esc(it.mediaId) + '"' + (on ? ' checked' : '') + ' /></td>' +
        '<td class="ve-col-thumb"><img loading="lazy" src="' + esc(wcPage.thumbUrl(it.mediaId)) + '" alt="" /></td>' +
        '<td><div class="ve-name">' + esc(name) + '</div>' +
        (dims ? '<div class="ve-muted">' + esc(dims) + '</div>' : '') +
        (shrinks(it) ? '<div class="ve-muted">' + esc(t('videoEnhance.queue.shrink', { height: it.settings.maxHeight })) + '</div>' : '') +
        (it.filename === null ? '<div class="ve-warn">' + esc(t('videoEnhance.queue.mediaGone')) + '</div>' : '') + '</td>' +
        '<td>' + settingsCellHtml(it) + '</td>' +
        '<td>' + stateHtml(it) + '</td>' +
        '<td class="ve-col-actions">' + actionsHtml(it) + '</td></tr>';
    }).join('');
    updateBulk();
  }

  // チェックした項目（states を渡せば、その状態のものだけ）
  function checkedIds(states) {
    return state.queue.filter(function (it) { return state.checked[it.mediaId] && (!states || states.indexOf(it.state) >= 0); })
      .map(function (it) { return it.mediaId; });
  }

  function updateBulk() {
    $('ve-bulk-start').disabled = checkedIds(STARTABLE).length === 0;
    $('ve-bulk-pause').disabled = checkedIds(['waiting', 'running']).length === 0;
    $('ve-bulk-resume').disabled = checkedIds(['paused', 'error']).length === 0;
    $('ve-bulk-remake').disabled = checkedIds().length === 0;
    $('ve-bulk-remove').disabled = checkedIds().length === 0;
    $('ve-check-all').checked = state.queue.length > 0 && state.queue.every(function (it) { return state.checked[it.mediaId]; });
  }

  async function loadQueue() {
    state.queue = (await wcPage.call('videoEnhance.queue.list', {})) || [];
    // 列から消えたものの見積もりとチェックを捨てる
    var live = {};
    state.queue.forEach(function (it) { live[it.mediaId] = true; if (it.state !== 'running') delete state.eta[it.mediaId]; });
    Object.keys(state.eta).forEach(function (id) { if (!live[id]) delete state.eta[id]; });
    Object.keys(state.checked).forEach(function (id) { if (!live[id]) delete state.checked[id]; });
  }

  async function loadPreviews(ids) {
    for (var i = 0; i < ids.length; i++) {
      try {
        state.previews[ids[i]] = await wcPage.call('videoEnhance.preview.status', { mediaId: ids[i] });
      } catch (e) { /* 1 件読めなくてもほかは出す */ }
    }
  }

  function busyPreviews() {
    return Object.keys(state.previews).filter(function (id) {
      var p = state.previews[id];
      return p && (p.state === 'preparing' || p.state === 'running');
    });
  }

  async function queueAction(act, id) {
    var it = state.queue.filter(function (x) { return x.mediaId === id; })[0];
    if (!it) return;
    try {
      if (act === 'start') await wcPage.call('videoEnhance.queue.start', { mediaIds: [id] });
      else if (act === 'pause') await wcPage.call('videoEnhance.queue.pause', { mediaIds: [id] });
      else if (act === 'resume') await wcPage.call('videoEnhance.queue.resume', { mediaIds: [id] });
      else if (act === 'remove') {
        confirmBar(t('videoEnhance.confirm.remove', { name: it.filename || id }), t('videoEnhance.action.remove'), async function () {
          await wcPage.call('videoEnhance.queue.remove', { mediaIds: [id] });
          await refresh(true);
        });
        return;
      } else if (act === 'preview') {
        // お試しは、その項目の設定で作る（列に入れたときの設定。作り直すと替わる）
        state.previews[id] = await wcPage.call('videoEnhance.preview', { mediaId: id });
      } else if (act === 'compare') { await openCompare(id, 'result'); return; }
      else if (act === 'compare-preview') { await openCompare(id, 'preview'); return; }
      else if (act === 'replace') { askReplace(id); return; }
      else if (act === 'saveas') { openSaveAs(id); return; }
      else if (act === 'discard') { askDiscard(id); return; }
      await refresh(false);
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
    }
  }

  // まとめての操作（上のバーのボタン）
  // 開始: 未開始のものを待機中の最後に並べる（一時停止は再開と同じ・失敗は残した区間から作り直す）
  async function bulkStart() {
    var ids = checkedIds(STARTABLE);
    if (ids.length === 0) return;
    try {
      var r = await wcPage.call('videoEnhance.queue.start', { mediaIds: ids });
      var n = (r && r.started) || 0;
      setStatus(n > 0 ? t('videoEnhance.status.started', { count: n }) : t('videoEnhance.status.startedNone'));
    } catch (e) { setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true); }
    await refresh(false);
  }

  async function bulkPause() {
    var ids = checkedIds(['waiting', 'running']);
    if (ids.length === 0) return;
    try { await wcPage.call('videoEnhance.queue.pause', { mediaIds: ids }); } catch (e) { setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true); }
    await refresh(false);
  }

  async function bulkResume() {
    var ids = checkedIds(['paused', 'error']);
    if (ids.length === 0) return;
    try { await wcPage.call('videoEnhance.queue.resume', { mediaIds: ids }); } catch (e) { setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true); }
    await refresh(false);
  }

  function bulkRemake() {
    var ids = checkedIds();
    if (ids.length === 0) return;
    var summary = currentSummary();
    confirmBar(t('videoEnhance.confirm.remake', { count: ids.length, summary: summary }), t('videoEnhance.action.remake'), async function () {
      var r = await wcPage.call('videoEnhance.queue.remake', { mediaIds: ids });
      var n = (r && r.remade) || 0;
      setStatus(n > 0 ? t('videoEnhance.status.remade', { count: n }) : t('videoEnhance.status.remadeNone'));
      await refresh(false);
    });
  }

  function bulkRemove() {
    var ids = checkedIds();
    if (ids.length === 0) return;
    confirmBar(t('videoEnhance.confirm.removeMany', { count: ids.length }), t('videoEnhance.action.remove'), async function () {
      await wcPage.call('videoEnhance.queue.remove', { mediaIds: ids });
      ids.forEach(function (id) { delete state.checked[id]; delete state.previews[id]; });
      await refresh(true);
    });
  }

  // 起点から押した行までにチェックを付ける（video-convert と同じ。付けるだけで外さない・範囲は画面の並び）。
  // 起点が見えていなければ false（ふつうのクリックとして扱う）
  function selectRange(fromId, toId) {
    var ids = sortedQueue().map(function (it) { return it.mediaId; });
    var a = ids.indexOf(fromId);
    var b = ids.indexOf(toId);
    if (a < 0 || b < 0) return false;
    for (var i = Math.min(a, b); i <= Math.max(a, b); i++) state.checked[ids[i]] = true;
    renderQueue();
    return true;
  }

  // ── 置き換える・別名で保存・捨てる ──────────────────────────────────
  function itemOf(id) { return state.queue.filter(function (x) { return x.mediaId === id; })[0] || null; }

  function askReplace(id) {
    var it = itemOf(id);
    confirmBar(t('videoEnhance.confirm.replace', { name: (it && it.filename) || id }), t('videoEnhance.action.replace'), async function () {
      var r = await wcPage.call('videoEnhance.replace', { mediaId: id });
      if (r && r.ok) {
        closeCompare();
        setStatus(t('videoEnhance.status.replaced', { name: r.filename }));
      } else {
        // 断られた理由（ドライブがつながっていない・元のファイルが無い など）をそのまま出す。作ったファイルは残っている
        setStatus(t('videoEnhance.status.replaceRefused', { error: (r && r.error) || '' }), true);
      }
      await refresh(true);
    });
  }

  function askDiscard(id) {
    var it = itemOf(id);
    confirmBar(t('videoEnhance.confirm.discard', { name: (it && it.filename) || id }), t('videoEnhance.action.discard'), async function () {
      await wcPage.call('videoEnhance.discard', { mediaId: id });
      delete state.previews[id];
      closeCompare();
      setStatus(t('videoEnhance.status.discarded'));
      await refresh(true);
    });
  }

  function openSaveAs(id) {
    var it = itemOf(id);
    if (!it) return;
    state.saveAsId = id;
    var stem = String(it.filename || id).replace(/\.[^.]*$/, '');
    var height = it.settings ? it.settings.maxHeight : '';
    $('ve-saveas-lead').textContent = t('videoEnhance.saveAs.lead', { name: it.filename || id });
    $('ve-saveas-name').value = t('videoEnhance.saveAs.defaultName', { stem: stem, height: height });
    $('ve-saveas-error').hidden = true;
    $('ve-saveas').hidden = false;
    $('ve-saveas-name').focus();
  }

  async function doSaveAs() {
    var id = state.saveAsId;
    var name = $('ve-saveas-name').value.trim();
    if (!id || !name) return;
    $('ve-saveas-ok').disabled = true;
    try {
      var r = await wcPage.call('videoEnhance.saveAs', { mediaId: id, name: name });
      if (r && r.ok) {
        $('ve-saveas').hidden = true;
        state.saveAsId = null;
        closeCompare();
        setStatus(t('videoEnhance.status.savedAs', { name: r.filename }));
        await refresh(true);
      } else {
        $('ve-saveas-error').textContent = (r && r.error) || '';
        $('ve-saveas-error').hidden = false;
      }
    } catch (e) {
      $('ve-saveas-error').textContent = errText(e);
      $('ve-saveas-error').hidden = false;
    } finally {
      $('ve-saveas-ok').disabled = false;
    }
  }

  // ── 見比べ ────────────────────────────────────────────────────
  // 2 本を同時に再生する。音のある側を「主」にし、もう片方をそれに合わせる（主を合わせ直すと音が途切れるため）。
  // offset: 右（高画質化したもの）の t 秒に合わせる左の位置は t + offset（お試しの元は最初の時刻が 1 コマほど後ろ）
  var syncRaf = null;
  var volumeReady = false;
  var volumeStepPct = 5; // ホイール 1 目盛りの音量（%）。見比べを開くたびに本体の設定から読む

  function leftTimeFor(rightTime) { return rightTime + state.compare.offset; }
  function rightTimeFor(leftTime) { return leftTime - state.compare.offset; }

  function slaveTarget() {
    var c = state.compare;
    return c.master === 'left' ? rightTimeFor($('ve-compare-left').currentTime) : leftTimeFor($('ve-compare-right').currentTime);
  }
  function masterEl() { return state.compare.master === 'left' ? $('ve-compare-left') : $('ve-compare-right'); }
  function slaveEl() { return state.compare.master === 'left' ? $('ve-compare-right') : $('ve-compare-left'); }

  function alignSlave(force) {
    var s = slaveEl();
    if (s.readyState < 1 || s.dataset.failed) return;
    var target = slaveTarget();
    if (force || Math.abs(s.currentTime - target) > DRIFT_SEC) s.currentTime = Math.max(0, target);
  }

  function compareTick() {
    syncRaf = null;
    if (!state.compare) return;
    var m = masterEl();
    if (!m.paused) alignSlave(false);
    var dur = isFinite(m.duration) ? m.duration : 0;
    $('ve-compare-time').textContent = formatTime(m.currentTime) + ' / ' + formatTime(dur);
    if (dur > 0 && document.activeElement !== $('ve-compare-seek')) $('ve-compare-seek').value = String(Math.round(1000 * m.currentTime / dur));
    $('ve-compare-play').textContent = m.paused ? t('videoEnhance.compare.play') : t('videoEnhance.compare.pause');
    syncRaf = requestAnimationFrame(compareTick);
  }

  function playBoth() {
    alignSlave(true);
    var m = masterEl();
    var s = slaveEl();
    m.play().catch(function () { /* 再生できなければ手で */ });
    if (!s.dataset.failed) s.play().catch(function () {});
  }
  function pauseBoth() {
    masterEl().pause();
    slaveEl().pause();
    alignSlave(true);
  }

  function sideLabel(which, el) {
    var key = which === 'left' ? 'videoEnhance.compare.before' : 'videoEnhance.compare.after';
    var dims = el.videoWidth ? el.videoWidth + '×' + el.videoHeight : '';
    return t(key) + (dims ? ' — ' + dims : '');
  }

  async function openCompare(id, which) {
    var info;
    try {
      info = await wcPage.call('videoEnhance.compare', { mediaId: id, which: which });
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
      return;
    }
    var it = itemOf(id);
    // leftProxy: 左が見比べ用に写した元（それでも再生できなければ、もう写し直さない）
    state.compare = { mediaId: id, which: which, offset: Number(info.offset) || 0, master: info.audio === 'left' ? 'left' : 'right', leftProxy: which === 'result' && info.left.kind !== 'original' };
    $('ve-compare-title').textContent = t(which === 'preview' ? 'videoEnhance.compare.titlePreview' : 'videoEnhance.compare.titleResult', { name: (it && it.filename) || id });
    // 出来上がりの見比べのときだけ、置き換えなどのボタンを出す（お試しは置き換えに使えない）
    $('ve-compare-actions').hidden = which !== 'result';
    var base = wcPage.thumbUrl(id);
    // 作り直したときに前の中身が出ないよう、作った時刻を付ける
    var bust = '?v=' + encodeURIComponent(info.doneAt || String(Date.now()));
    var srcOf = function (side) { return compareSrcUrl(id, side, bust); };
    var vs;
    try { vs = await wcPage.viewer.getSettings(); } catch (e) { vs = { initialVolume: 0.2 }; }
    volumeReady = false;
    volumeStepPct = Math.max(1, Math.min(10, Math.round((Number(vs.volumeStep) || 0.05) * 100)));
    $('ve-compare-volume').value = String(Math.round((Number(vs.initialVolume) || 0) * 100));
    [['left', info.left], ['right', info.right]].forEach(function (pair) {
      var el = $('ve-compare-' + pair[0]);
      delete el.dataset.failed;
      $('ve-compare-' + pair[0] + '-error').hidden = true;
      $('ve-compare-' + pair[0] + '-label').textContent = sideLabel(pair[0], el);
      el.muted = pair[0] !== state.compare.master;
      el.volume = Number(vs.initialVolume) || 0;
      el.src = srcOf(pair[1]);
    });
    volumeReady = true;
    $('ve-compare').hidden = false;
    renderFullButton();
    if (syncRaf === null) syncRaf = requestAnimationFrame(compareTick);
  }

  // 左右の動画の URL。写した元（compare-src.mp4）は作った時刻（v）で、出来上がりは作った時刻（bust）で前の中身を避ける
  function compareSrcUrl(id, side, bust) {
    var base = wcPage.thumbUrl(id);
    if (side.kind === 'original') return base + '?size=full';
    return base + '/file/' + side.name + (side.v ? '?v=' + encodeURIComponent(side.v) : bust);
  }

  // 出来上がりの見比べで元（左）がこの画面で再生できなかったとき: 見比べ用に写した元を作ってもらい、できたら左を差し替える。
  // 進み具合は左の欄に出す。見比べを閉じても作るのは止めない（開き直したときにすぐ見られる。本体の台本が 1 本だけ作る）
  var convertTimer = null;
  function showLeftNote(text, isError) {
    var err = $('ve-compare-left-error');
    err.textContent = text;
    err.classList.toggle('ve-compare__error--info', !isError);
    err.hidden = false;
  }
  function stopConvertWatch() {
    if (convertTimer !== null) { clearTimeout(convertTimer); convertTimer = null; }
  }
  async function convertLeft(c, method) {
    stopConvertWatch();
    if (state.compare !== c) return;
    var r;
    try {
      r = await wcPage.call(method, { mediaId: c.mediaId });
    } catch (e) {
      if (state.compare === c) showLeftNote(t('videoEnhance.compare.cannotPlay') + '\n' + t('videoEnhance.compare.convertFailed', { error: errText(e) }), true);
      return;
    }
    if (state.compare !== c) return;
    if (r.state === 'building') {
      var pct = typeof r.pct === 'number' ? Math.floor(r.pct * 100) : 0;
      showLeftNote(t('videoEnhance.compare.converting', { pct: pct }), false);
      convertTimer = setTimeout(function () { convertLeft(c, 'videoEnhance.compareSrc.status'); }, 700);
      return;
    }
    if (r.state === 'ready') { switchLeft(c, r); return; }
    // none（作っていない。ほかの動画の分に替えられた）なら作り直してもらう。失敗は理由を出す
    if (r.state === 'none' && method !== 'videoEnhance.compareSrc.start') { convertLeft(c, 'videoEnhance.compareSrc.start'); return; }
    showLeftNote(t('videoEnhance.compare.cannotPlay') + '\n' + t('videoEnhance.compare.convertFailed', { error: r.error || r.state }), true);
  }
  // 左を写した元に替える。再生中ならそのまま続け、時刻は右に合わせる（ずれは写した元で測り直したもの）
  function switchLeft(c, r) {
    var el = $('ve-compare-left');
    c.offset = Number(r.offset) || 0;
    c.leftProxy = true;
    delete el.dataset.failed;
    $('ve-compare-left-error').hidden = true;
    var playing = !masterEl().paused;
    el.muted = c.master !== 'left';
    el.addEventListener('loadeddata', function once() {
      el.removeEventListener('loadeddata', once);
      if (state.compare !== c) return;
      alignSlave(true);
      if (playing && !masterEl().paused) el.play().catch(function () {});
    });
    el.src = compareSrcUrl(c.mediaId, r.left, '');
  }

  function compareBox() { return document.querySelector(".ve-compare"); }
  function isCompareFull() { return document.fullscreenElement === compareBox() || compareBox().classList.contains("ve-compare--max"); }
  function renderFullButton() {
    $("ve-compare-full").textContent = t(isCompareFull() ? "videoEnhance.compare.exitFullscreen" : "videoEnhance.compare.fullscreen");
  }
  // 2 つの映像を並べたまま全画面にする（片方ずつの全画面だと見比べられない）
  function toggleCompareFull() {
    var box = compareBox();
    if (isCompareFull()) {
      box.classList.remove("ve-compare--max");
      if (document.fullscreenElement) document.exitFullscreen().catch(function () {});
      renderFullButton();
      return;
    }
    // 全画面を断られたら（窓にフォーカスが無い・許可が無いなど）、ページの中いっぱいに広げて代える
    var fallback = function () { box.classList.add("ve-compare--max"); renderFullButton(); };
    var p;
    try { p = box.requestFullscreen(); } catch (e) { fallback(); return; }
    if (p && p.catch) p.catch(fallback);
  }

  function closeCompare() {
    if (!state.compare) return;
    stopConvertWatch();
    compareBox().classList.remove("ve-compare--max");
    if (document.fullscreenElement) document.exitFullscreen().catch(function () {});
    state.compare = null;
    if (syncRaf !== null) { cancelAnimationFrame(syncRaf); syncRaf = null; }
    ['left', 'right'].forEach(function (s) {
      var el = $('ve-compare-' + s);
      el.pause();
      el.removeAttribute('src');
      el.load();
    });
    $('ve-compare').hidden = true;
  }

  // ── 今の設定（左の欄。変えたらすぐ保存する）──────────────────────────────
  function upscaleModels() { return state.models.filter(function (m) { return m.kind === 'frame' || m.kind === 'video'; }); }
  function interpModels() { return state.models.filter(function (m) { return m.kind === 'interpolate'; }); }

  // 取ってきていないモデルも出す（選ぶと、最初に使うときに取ってくる）
  function modelOption(m, selected, withScale) {
    var label = m.name + (withScale ? ' (×' + m.scale + ')' : '') + (m.installed ? '' : ' — ' + t('videoEnhance.side.notDownloaded'));
    return '<option value="' + esc(m.id) + '"' + (m.id === selected ? ' selected' : '') + '>' + esc(label) + '</option>';
  }

  // 一覧に無いモデル（消した・取り込み前）も選んだままにしておく（黙って別のものに変えない）
  function keepUnknown(selectEl, id) {
    if (id && !findModel(id)) selectEl.innerHTML += '<option value="' + esc(id) + '" selected>' + esc(id) + '</option>';
  }

  // 出来上がりに効く値だけを比べる（プリセットの名前などは見ない）
  function sameSettings(a, b) {
    var pick = function (s) { return JSON.stringify([s.upscale, s.maxHeight, s.interpolate || null, qualityOf(s)]); };
    return !!a && !!b && pick(a) === pick(b);
  }

  // 2 つめのモデルは 1 つめと同じ倍率のものだけ（倍率が違うと出力の大きさがそろわず混ぜられない）
  function fillModel2(selected) {
    var m1 = findModel($('ve-set-model1').value);
    var opts = '<option value="">' + esc(t('videoEnhance.side.none')) + '</option>';
    upscaleModels().forEach(function (m) {
      if (m1 && m.id !== m1.id && m.scale === m1.scale) opts += modelOption(m, selected, false);
    });
    $('ve-set-model2').innerHTML = opts;
    if (selected && $('ve-set-model2').value !== selected) keepUnknown($('ve-set-model2'), selected);
    updateWeight();
  }

  function updateWeight() {
    var two = $('ve-set-model2').value !== '';
    $('ve-set-weight-wrap').hidden = !two;
    if (two) {
      var w = Number($('ve-set-weight').value);
      $('ve-set-weight-label').textContent = t('videoEnhance.side.weight', {
        a: modelName($('ve-set-model1').value), pa: w, b: modelName($('ve-set-model2').value), pb: 100 - w,
      });
    }
  }

  function renderPresetSelect() {
    var cur = state.current && state.current.settings;
    var match = state.presets.filter(function (p) { return sameSettings(p, cur); })[0] || null;
    var opts = '<option value=""' + (match ? '' : ' selected') + '>' + esc(t(match ? 'videoEnhance.side.presetPick' : 'videoEnhance.side.presetNone')) + '</option>';
    state.presets.forEach(function (p) {
      opts += '<option value="' + esc(p.id) + '"' + (match && match.id === p.id ? ' selected' : '') + '>' + esc(presetName(p) + (p.builtin ? '' : ' ' + t('videoEnhance.side.presetMine'))) + '</option>';
    });
    $('ve-preset-select').innerHTML = opts;
    // 消せるのは利用者が足したものだけ（既定のアニメ・実写は消さない）
    $('ve-preset-delete').disabled = !match || !!match.builtin;
  }

  function renderSettings() {
    var s = state.current ? state.current.settings : null;
    if (!s) return;
    var m1 = s.upscale.models[0];
    $('ve-set-model1').innerHTML = upscaleModels().map(function (m) { return modelOption(m, m1, true); }).join('');
    keepUnknown($('ve-set-model1'), m1);
    $('ve-set-weight').value = String(Math.round((s.upscale.weights[0] || 0.5) * 100));
    fillModel2(s.upscale.models[1] || '');
    $('ve-set-maxh').innerHTML = MAX_HEIGHTS.map(function (h) { return '<option value="' + h + '"' + (h === s.maxHeight ? ' selected' : '') + '>' + h + 'p</option>'; }).join('');
    var it = s.interpolate;
    $('ve-set-interp').innerHTML = '<option value="0"' + (it ? '' : ' selected') + '>' + esc(t('videoEnhance.side.interpOff')) + '</option>' +
      FACTORS.map(function (f) { return '<option value="' + f + '"' + (it && it.factor === f ? ' selected' : '') + '>' + esc(t('videoEnhance.side.interpFactor', { factor: f })) + '</option>'; }).join('');
    var im = it ? it.model : (interpModels()[0] || {}).id;
    $('ve-set-imodel').innerHTML = interpModels().map(function (m) { return modelOption(m, im, false); }).join('');
    keepUnknown($('ve-set-imodel'), it ? it.model : '');
    $('ve-set-maxfps').value = String(it ? it.maxFps : 60);
    $('ve-set-interp-box').hidden = !it;
    renderQuality(qualityOf(s));
    $('ve-set-provider').innerHTML = PROVIDERS.map(function (p) {
      return '<option value="' + p + '"' + (p === state.current.provider ? ' selected' : '') + '>' + esc(t('videoEnhance.settings.provider.options.' + p)) + '</option>';
    }).join('');
    renderPresetSelect();
  }

  function settingsFromForm() {
    var m1 = $('ve-set-model1').value;
    var m2 = $('ve-set-model2').value;
    var out = {};
    if (m2) {
      var w = Math.round(Number($('ve-set-weight').value)) / 100;
      out.upscale = { models: [m1, m2], weights: [w, Math.round((1 - w) * 100) / 100] };
    } else {
      out.upscale = { models: [m1], weights: [1] };
    }
    out.maxHeight = Number($('ve-set-maxh').value);
    var f = Number($('ve-set-interp').value);
    out.interpolate = f > 0 ? { model: $('ve-set-imodel').value, factor: f, maxFps: clampFps($('ve-set-maxfps').value) } : null;
    out.quality = clampQuality($('ve-set-quality-num').value);
    return out;
  }

  // 最大 fps は 1〜360（plugins/main.js の MAX_FPS_LIMIT と同じ）。範囲の外は端の値に丸めて欄にも戻す
  var MAX_FPS_LIMIT = 360;
  function clampFps(v) {
    var n = Math.round(Number(v) || 60);
    n = Math.max(1, Math.min(MAX_FPS_LIMIT, n));
    $('ve-set-maxfps').value = String(n);
    return n;
  }

  // 保存の知らせ（ページの上の真ん中のトースト）。続けて保存したら出し直す。間違いは長めに出す
  function showSaved(text, isError) {
    var el = $('ve-toast');
    clearTimeout(showSaved.fadeTimer);
    clearTimeout(showSaved.hideTimer);
    el.textContent = text;
    el.classList.toggle('ve-toast--error', !!isError);
    el.classList.remove('ve-toast--fade');
    el.hidden = false;
    // 消えかけの途中で出し直したとき、透明度の変化を止めてすぐ見えるようにする（クラスを外したことを先に反映させる）
    void el.offsetWidth;
    showSaved.fadeTimer = setTimeout(function () {
      el.classList.add('ve-toast--fade');
      showSaved.hideTimer = setTimeout(function () { el.hidden = true; el.classList.remove('ve-toast--fade'); }, TOAST_FADE_MS);
    }, isError ? TOAST_ERROR_MS : TOAST_SHOW_MS);
  }

  async function saveSettings(params) {
    try {
      state.current = await wcPage.call('videoEnhance.settings.save', params);
      renderPresetSelect();
      if (params.provider !== undefined) renderAvail();
      showSaved(t('videoEnhance.side.saved'));
    } catch (e) {
      showSaved(t('videoEnhance.status.failed', { error: errText(e) }), true);
    }
  }

  function saveFromForm() {
    if (!$('ve-set-model1').value) { showSaved(t('videoEnhance.side.needModel'), true); return; }
    if (Number($('ve-set-interp').value) > 0 && !$('ve-set-imodel').value) { showSaved(t('videoEnhance.side.needInterpModel'), true); return; }
    saveSettings({ settings: settingsFromForm() });
  }

  async function loadCurrent() { state.current = await wcPage.call('videoEnhance.settings.get', {}); }

  // ── プリセット（左の欄の上。呼び出すと今の設定に写す）─────────────────────
  async function loadPresets() { state.presets = (await wcPage.call('videoEnhance.presets.list', {})) || []; }

  async function applyPreset(id) {
    var p = findPreset(id);
    if (!p) { renderPresetSelect(); return; }
    await saveSettings({ settings: { upscale: p.upscale, maxHeight: p.maxHeight, interpolate: p.interpolate || null, quality: qualityOf(p) } });
    renderSettings();
  }

  function openPresetDialog() {
    $('ve-preset-dialog-lead').textContent = t('videoEnhance.presetDialog.lead', { summary: currentSummary() });
    $('ve-preset-name').value = '';
    $('ve-preset-error').hidden = true;
    $('ve-preset-dialog').hidden = false;
    $('ve-preset-name').focus();
  }

  function closePresetDialog() { $('ve-preset-dialog').hidden = true; }

  async function savePreset() {
    var name = $('ve-preset-name').value.trim();
    var err = $('ve-preset-error');
    if (!name) { err.textContent = t('videoEnhance.presetDialog.needName'); err.hidden = false; return; }
    var s = state.current.settings;
    var preset = { id: 'u' + Date.now().toString(36), name: name, upscale: s.upscale, maxHeight: s.maxHeight, interpolate: s.interpolate || null, quality: qualityOf(s), builtin: false };
    try {
      await wcPage.call('videoEnhance.presets.save', { preset: preset });
      closePresetDialog();
      await loadPresets();
      renderPresetSelect();
      setStatus(t('videoEnhance.status.presetSaved', { name: name }));
    } catch (e) {
      err.textContent = errText(e);
      err.hidden = false;
    }
  }

  function deletePreset() {
    var p = findPreset($('ve-preset-select').value);
    if (!p || p.builtin) return;
    confirmBar(t('videoEnhance.confirm.deletePreset', { name: presetName(p) }), t('videoEnhance.side.presetDelete'), async function () {
      await wcPage.call('videoEnhance.presets.remove', { id: p.id });
      await loadPresets();
      renderPresetSelect();
    });
  }

  // ── 動かし方が使えるか ─────────────────────────────────────────────
  function providerLabel(p) {
    return p === 'directml' ? 'DirectML (GPU)' : p === 'tensorrt' ? 'TensorRT' : p === 'cpu' ? 'CPU' : String(p || '');
  }

  function progressPct(prog) {
    var total = Number(prog.total) || 0;
    return total > 0 ? Math.round(100 * (Number(prog.done) || 0) / total) : 5;
  }

  // TensorRT が使えないわけ（使えるなら null）。Native の choose_stack と同じ順で見る
  function trtBlocker(x) {
    if (!x.gpu) return 'noGpu';
    if (!x.supported) return 'unsupported';
    if (x.progress) return 'downloading';
    if (!x.installed) return 'notInstalled';
    if (x.failedBefore) return 'failedBefore';
    return null;
  }

  // 選んだ動かし方について、1 行の結論・詳しい値・取ってくるボタン・注意を出す
  function renderAvail() {
    var r = state.runtime;
    if (!r || !state.current) return;
    var x = r.tensorrt || {};
    var pref = state.current.provider;
    var line = '';
    var tone = 'ok';
    var rows = [];
    var download = null; // { stack, label }
    var prog = null;
    var notes = [];

    function dmlState() {
      if (r.progress) { prog = r.progress; return { text: t('videoEnhance.avail.dmlDownloading'), tone: 'warn' }; }
      if (r.error && !r.installed) return { text: t('videoEnhance.avail.dmlFailed', { error: r.error }), tone: 'error' };
      if (r.installed) return { text: t('videoEnhance.avail.dmlReady'), tone: 'ok' };
      download = { stack: 'directml', label: t('videoEnhance.avail.dmlDownload', { size: DML_SIZE_TEXT }) };
      return { text: t('videoEnhance.avail.dmlWillDownload', { size: DML_SIZE_TEXT }), tone: 'warn' };
    }

    function trtDownloadButton() {
      if (x.supported && !x.installed && !x.progress) {
        download = { stack: 'tensorrt', label: t('videoEnhance.trt.download', { size: formatSize(Number(x.downloadBytes) || 0) }) };
      }
      if (x.progress) prog = x.progress;
    }

    var block = trtBlocker(x);
    if (pref === 'tensorrt') {
      if (block === 'noGpu' || block === 'unsupported') {
        line = t('videoEnhance.avail.trt.' + block);
        tone = 'error';
      } else if (block === 'downloading') {
        line = t('videoEnhance.avail.trt.downloading');
        tone = 'warn';
      } else if (block === 'notInstalled') {
        line = t('videoEnhance.avail.trt.notInstalled');
        tone = 'warn';
      } else if (block === 'failedBefore') {
        line = t('videoEnhance.avail.trt.failedBefore');
        tone = 'error';
      } else {
        line = t('videoEnhance.avail.trt.ready');
      }
      trtDownloadButton();
    } else if (pref === 'directml') {
      var d = dmlState();
      line = d.text;
      tone = d.tone;
    } else {
      // 自動: 実際にどちらを使うかと、そのわけ
      if (block === null) {
        line = t('videoEnhance.avail.auto.trt');
      } else {
        var d2 = dmlState();
        line = t('videoEnhance.avail.auto.dml', { reason: t('videoEnhance.avail.reason.' + block) }) + ' ' + d2.text;
        tone = d2.tone;
        // TensorRT を入れれば自動でも速くなる（入れるのは利用者が押したときだけ）
        if (!download && (block === 'notInstalled' || block === 'downloading')) trtDownloadButton();
      }
    }

    if (x.gpu) rows.push(['GPU', x.gpu.name + ' (' + x.gpu.computeCap + ')']);
    if (pref !== 'directml' && x.gpu && x.supported) {
      rows.push(['TensorRT', x.installed ? 'TensorRT ' + (x.version || '?') + ' / CUDA ' + (x.cudaVersion || '?') + ' / cuDNN ' + (x.cudnnVersion || '?') : t('videoEnhance.model.notInstalled')]);
    }
    if (pref !== 'tensorrt') {
      rows.push(['DirectML', r.installed ? 'ONNX Runtime ' + (r.version || '?') + ' / DirectML ' + (r.directmlVersion || '?') : t('videoEnhance.model.notInstalled')]);
    }
    rows.push([t('videoEnhance.runtime.provider'), r.provider ? providerLabel(r.provider) : t('videoEnhance.runtime.notYet')]);
    if (x.error) rows.push([t('videoEnhance.runtime.error'), x.error]);
    if (r.restartNeeded) notes.push(t('videoEnhance.trt.restart'));

    $('ve-avail-line').textContent = line;
    $('ve-avail-line').className = 've-avail__line ve-avail__line--' + tone;
    $('ve-avail-kv').innerHTML = rows.map(function (kv) { return '<dt>' + esc(kv[0]) + '</dt><dd>' + esc(kv[1]) + '</dd>'; }).join('');
    $('ve-avail-bar').hidden = !prog;
    if (prog) $('ve-avail-fill').style.width = progressPct(prog) + '%';
    var b = $('ve-avail-download');
    b.hidden = !download;
    if (download) { b.textContent = download.label; b.setAttribute('data-stack', download.stack); }
    $('ve-avail-note').textContent = notes.join(' ');
    $('ve-avail-note').hidden = notes.length === 0;
  }

  function runtimeDownloading() {
    var r = state.runtime;
    return !!(r && (r.progress || (r.tensorrt && r.tensorrt.progress)));
  }

  function renderUsage() {
    var u = state.usage;
    if (!u) { $('ve-usage').innerHTML = ''; return; }
    $('ve-usage').innerHTML =
      '<dt>' + esc(t('videoEnhance.usage.cache')) + '</dt><dd>' + esc(t('videoEnhance.usage.files', { size: formatSize(u.cacheBytes), count: u.cacheFiles })) + '</dd>' +
      '<dt>' + esc(t('videoEnhance.usage.data')) + '</dt><dd>' + esc(t('videoEnhance.usage.files', { size: formatSize(u.dataBytes), count: u.dataFiles })) + '</dd>';
  }

  // ── モデル・ONNX Runtime ─────────────────────────────────────────
  function kindLabel(m) {
    return t('videoEnhance.kind.' + m.kind) + (m.kind === 'interpolate' ? '' : ' ×' + m.scale) + (m.kind === 'video' ? ' (' + t('videoEnhance.kind.frames', { n: m.frames }) + ')' : '');
  }

  function modelStateHtml(m) {
    if (m.downloading) {
      var total = Number(m.downloading.total) || 0;
      var pct = total > 0 ? Math.round(100 * (Number(m.downloading.done) || 0) / total) : 0;
      return '<div class="ve-state ve-state--running">' + esc(t('videoEnhance.model.downloading', { pct: pct })) + '</div>' +
        '<div class="ve-bar"><div class="ve-bar__fill" style="width:' + pct + '%"></div></div>';
    }
    var html = m.installed
      ? '<div class="ve-state ve-state--done">' + esc(t('videoEnhance.model.installed')) + '</div>'
      : '<div class="ve-state">' + esc(t('videoEnhance.model.notInstalled')) + '</div>';
    if (m.size) html += '<div class="ve-muted">' + esc(formatSize(m.size)) + '</div>';
    if (m.error) html += '<p class="ve-error">' + esc(m.error) + '</p>';
    return html;
  }

  function renderModels() {
    $('ve-model-rows').innerHTML = state.models.map(function (m) {
      var b = [];
      if (!m.installed && m.downloadable && !m.downloading) b.push(btn('download', 'videoEnhance.model.download', 've-btn--primary'));
      if (m.removable) b.push(btn('remove-model', 'videoEnhance.model.remove'));
      return '<tr data-model="' + esc(m.id) + '">' +
        '<td><div class="ve-name">' + esc(m.name) + '</div><div class="ve-muted">' + esc(m.id) +
        (m.builtin ? ' · ' + esc(t('videoEnhance.model.builtin')) : ' · ' + esc(t('videoEnhance.model.imported'))) +
        (m.dev ? ' · dev' : '') + '</div></td>' +
        '<td>' + esc(kindLabel(m)) + '</td>' +
        '<td class="ve-muted">' + esc(m.license || '') + '</td>' +
        '<td>' + modelStateHtml(m) + '</td>' +
        '<td class="ve-col-actions"><div class="ve-actions">' + b.join('') + '</div></td></tr>';
    }).join('');
  }

  async function loadModels() { state.models = (await wcPage.call('videoEnhance.models.list', {})) || []; }

  async function modelAction(act, id) {
    var m = findModel(id);
    if (!m) return;
    try {
      if (act === 'download') {
        await wcPage.call('videoEnhance.models.download', { id: id });
        await loadModels();
        renderModels();
      } else if (act === 'remove-model') {
        var users = state.presets.filter(function (p) {
          return p.upscale.models.indexOf(id) >= 0 || (p.interpolate && p.interpolate.model === id);
        }).map(presetName);
        var text = t('videoEnhance.confirm.removeModel', { name: m.name }) + (users.length ? ' ' + t('videoEnhance.confirm.modelUsedBy', { presets: users.join(', ') }) : '');
        confirmBar(text, t('videoEnhance.model.remove'), async function () {
          await wcPage.call('videoEnhance.models.remove', { id: id });
          await loadModels();
          renderModels();
          renderSettings();
        });
      }
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
    }
  }

  async function importModel() {
    var paths;
    try {
      paths = await wcPage.pickFiles({ extensions: ['json', 'onnx'], multiple: true });
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
      return;
    }
    if (!paths || paths.length === 0) return;
    try {
      var r = await wcPage.call('videoEnhance.models.import', { paths: paths });
      await loadModels();
      renderModels();
      setStatus(t('videoEnhance.status.imported', { id: (r && r.id) || '' }));
    } catch (e) {
      setStatus(t('videoEnhance.status.importFailed', { error: errText(e) }), true);
    }
  }

  // ── 読み直し ────────────────────────────────────────────────────
  var refreshing = false;
  async function refresh(full) {
    if (refreshing) return;
    refreshing = true;
    try {
      await loadQueue();
      var halt = await wcPage.call('videoEnhance.queue.halt', {});
      $('ve-halt').hidden = !(halt && halt.trt);
      $('ve-halt').textContent = halt && halt.trt ? t(halt.trt === 'explicit' ? 'videoEnhance.trt.haltExplicit' : 'videoEnhance.trt.haltAuto') : '';
      // お試しは列の外（ほかの画面・前の起動）から作られることもあるので、列の全部の分を読み直す（台本の中の値を返すだけで軽い）
      await loadPreviews(state.queue.map(function (it) { return it.mediaId; }));
      renderQueue();
      // 左の欄の「使えるか」は取ってきている間も動くので、そのときも読み直す
      var downloading = state.models.some(function (m) { return !!m.downloading; }) || runtimeDownloading();
      if (full || downloading || state.tab === 'models') {
        await loadModels();
        state.runtime = await wcPage.call('videoEnhance.runtime.status', {});
        renderModels();
        renderAvail();
      }
      if (full || Date.now() - state.usageAt > USAGE_EVERY_MS) {
        state.usageAt = Date.now();
        state.usage = await wcPage.call('videoEnhance.usage', {});
        renderUsage();
      }
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
    } finally {
      refreshing = false;
    }
  }

  function schedule() {
    var busy = state.queue.some(function (it) { return it.state === 'running'; }) || busyPreviews().length > 0 ||
      state.models.some(function (m) { return !!m.downloading; }) || runtimeDownloading();
    state.timer = setTimeout(function () {
      refresh(false).then(schedule, schedule);
    }, busy ? POLL_BUSY_MS : POLL_IDLE_MS);
  }

  function showTab(tab) {
    state.tab = tab;
    document.querySelectorAll('.ve-tab').forEach(function (b) { b.classList.toggle('ve-tab--active', b.getAttribute('data-tab') === tab); });
    $('ve-pane-queue').hidden = tab !== 'queue';
    $('ve-controls-queue').hidden = tab !== 'queue';
    $('ve-pane-models').hidden = tab !== 'models';
  }

  function bind() {
    document.querySelectorAll('.ve-tab').forEach(function (b) {
      b.addEventListener('click', function () { showTab(b.getAttribute('data-tab')); });
    });
    $('ve-confirm-cancel').addEventListener('click', closeConfirm);
    $('ve-confirm-ok').addEventListener('click', async function () {
      var fn = state.pendingConfirm;
      closeConfirm();
      if (!fn) return;
      try { await fn(); } catch (e) { setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true); }
    });

    // 列: ボタンはその行の操作、それ以外の所を押したらチェックの付け外し（Shift で範囲）
    $('ve-rows').addEventListener('click', function (e) {
      var tr = e.target.closest('tr[data-id]');
      if (!tr) return;
      var id = tr.getAttribute('data-id');
      var b = e.target.closest('button[data-act]');
      if (b) { queueAction(b.getAttribute('data-act'), id); return; }
      if (e.target.closest('a, input:not([data-check])')) return;
      if (e.shiftKey && state.anchorId && state.anchorId !== id && selectRange(state.anchorId, id)) return;
      var on = !state.checked[id];
      if (on) state.checked[id] = true; else delete state.checked[id];
      state.anchorId = id;
      // チェックボックスそのものを押したときは、ブラウザが付け外しを済ませている。描き直しで合わせる
      renderQueue();
    });
    $('ve-check-all').addEventListener('change', function () {
      var on = $('ve-check-all').checked;
      state.checked = {};
      if (on) state.queue.forEach(function (it) { state.checked[it.mediaId] = true; });
      renderQueue();
    });
    $('ve-bulk-start').addEventListener('click', bulkStart);
    $('ve-bulk-pause').addEventListener('click', bulkPause);
    $('ve-bulk-resume').addEventListener('click', bulkResume);
    $('ve-bulk-remake').addEventListener('click', bulkRemake);
    $('ve-bulk-remove').addEventListener('click', bulkRemove);

    $('ve-model-rows').addEventListener('click', function (e) {
      var b = e.target.closest('button[data-act]');
      var tr = e.target.closest('tr[data-model]');
      if (b && tr) modelAction(b.getAttribute('data-act'), tr.getAttribute('data-model'));
    });
    $('ve-model-import').addEventListener('click', importModel);

    // 今の設定（変えたらすぐ保存）
    $('ve-set-model1').addEventListener('change', function () { fillModel2($('ve-set-model2').value); saveFromForm(); });
    $('ve-set-model2').addEventListener('change', function () { updateWeight(); saveFromForm(); });
    $('ve-set-weight').addEventListener('input', updateWeight);
    $('ve-set-weight').addEventListener('change', saveFromForm);
    $('ve-set-maxh').addEventListener('change', saveFromForm);
    $('ve-set-interp').addEventListener('change', function () { $('ve-set-interp-box').hidden = Number($('ve-set-interp').value) === 0; saveFromForm(); });
    $('ve-set-imodel').addEventListener('change', saveFromForm);
    $('ve-set-maxfps').addEventListener('change', saveFromForm);
    // 段を選ぶと数値の欄に入れて保存。「数値で指定」を選んだら数値の欄へ移るだけ（今の数値のまま）
    $('ve-set-quality').addEventListener('change', function () {
      var v = $('ve-set-quality').value;
      if (v === '') { $('ve-set-quality-num').focus(); $('ve-set-quality-num').select(); return; }
      $('ve-set-quality-num').value = v;
      saveFromForm();
    });
    // 打った数値が段に当たれば、選択肢もその段に合わせる
    $('ve-set-quality-num').addEventListener('change', function () { renderQuality(clampQuality($('ve-set-quality-num').value)); saveFromForm(); });
    $('ve-set-provider').addEventListener('change', function () { saveSettings({ provider: $('ve-set-provider').value }); });
    $('ve-avail-download').addEventListener('click', async function () {
      try {
        await wcPage.call('videoEnhance.runtime.download', { stack: $('ve-avail-download').getAttribute('data-stack') });
        await refresh(true);
      } catch (e) { setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true); }
    });

    // プリセット
    $('ve-preset-select').addEventListener('change', function () {
      var id = $('ve-preset-select').value;
      if (id) applyPreset(id);
    });
    $('ve-preset-save').addEventListener('click', openPresetDialog);
    $('ve-preset-delete').addEventListener('click', deletePreset);
    $('ve-preset-ok').addEventListener('click', savePreset);
    $('ve-preset-cancel').addEventListener('click', closePresetDialog);
    $('ve-preset-name').addEventListener('keydown', function (e) { if (e.key === 'Enter') savePreset(); });

    // 別名で保存
    $('ve-saveas-ok').addEventListener('click', doSaveAs);
    $('ve-saveas-cancel').addEventListener('click', function () { $('ve-saveas').hidden = true; state.saveAsId = null; });
    $('ve-saveas-name').addEventListener('keydown', function (e) { if (e.key === 'Enter') doSaveAs(); });

    // 見比べ
    $('ve-compare-close').addEventListener('click', closeCompare);
    // 確かめは上のバーに出す。バーは見比べの下に隠れるので、先に見比べを閉じる
    $('ve-compare-replace').addEventListener('click', function () {
      var id = state.compare && state.compare.mediaId;
      if (!id) return;
      closeCompare();
      askReplace(id);
    });
    $('ve-compare-discard').addEventListener('click', function () {
      var id = state.compare && state.compare.mediaId;
      if (!id) return;
      closeCompare();
      askDiscard(id);
    });
    $('ve-compare-saveas').addEventListener('click', function () {
      var id = state.compare && state.compare.mediaId;
      if (!id) return;
      // 本体は出来上がりを写してから消すので、<video> が開いたままだと Windows が消すのを断る。先に閉じて手放す
      closeCompare();
      openSaveAs(id);
    });
    $('ve-compare-play').addEventListener('click', function () { if (masterEl().paused) playBoth(); else pauseBoth(); });
    $('ve-compare-seek').addEventListener('input', function () {
      var m = masterEl();
      if (!isFinite(m.duration)) return;
      m.currentTime = m.duration * Number($('ve-compare-seek').value) / 1000;
      alignSlave(true);
    });
    $('ve-compare-volume').addEventListener('input', function () {
      var v = Number($('ve-compare-volume').value) / 100;
      masterEl().volume = v;
      if (volumeReady) wcPage.viewer.saveVolume(v).catch(function () {});
    });
    // 見比べの上でホイールを回すと音量を変える（1 目盛りは本体のビューアーの設定「音量の刻み」と同じ）
    compareBox().addEventListener('wheel', function (e) {
      if (!state.compare || e.deltaY === 0) return;
      e.preventDefault();
      var slider = $('ve-compare-volume');
      var next = Math.max(0, Math.min(100, Number(slider.value) + (e.deltaY < 0 ? volumeStepPct : -volumeStepPct)));
      if (next === Number(slider.value)) return;
      slider.value = String(next);
      slider.dispatchEvent(new Event('input'));
    }, { passive: false });
    ['left', 'right'].forEach(function (side) {
      var el = $('ve-compare-' + side);
      el.addEventListener('loadedmetadata', function () {
        $('ve-compare-' + side + '-label').textContent = sideLabel(side, el);
        alignSlave(true);
      });
      el.addEventListener('error', function () {
        if (!state.compare) return;
        // 元の動画がページの中で再生できない形式（AVI など）のときは、片方だけで見られるようにする
        el.dataset.failed = '1';
        var c = state.compare;
        // 出来上がりの見比べの元（左）なら、見比べ用に写して見られるようにする（写したものでも再生できなければ諦める）
        if (side === 'left' && c.which === 'result' && !c.leftProxy) {
          c.leftProxy = true;
          convertLeft(c, 'videoEnhance.compareSrc.start');
        } else {
          var err = $('ve-compare-' + side + '-error');
          err.textContent = t('videoEnhance.compare.cannotPlay');
          err.classList.remove('ve-compare__error--info');
          err.hidden = false;
        }
        if (side === state.compare.master) {
          // 主が再生できなければ、もう片方を主にする（音は出なくても見比べの片側は見られる）
          state.compare.master = side === 'left' ? 'right' : 'left';
          slaveEl().muted = true;
          masterEl().muted = false;
        }
      });
      el.addEventListener('ended', function () { if (state.compare && side === state.compare.master) pauseBoth(); });
      // 映像を押したら再生・一時停止（見比べの最中に操作部まで手を動かさずに止められるように）
      el.addEventListener('click', function () { if (masterEl().paused) playBoth(); else pauseBoth(); });
      el.addEventListener('dblclick', function (e) { e.preventDefault(); toggleCompareFull(); });
    });
    $('ve-compare-full').addEventListener('click', toggleCompareFull);
    document.addEventListener('fullscreenchange', function () { if (state.compare) renderFullButton(); });
    document.addEventListener('keydown', function (e) {
      // F で見比べの全画面を切り替える（入力欄にいるときは文字の入力を優先する）
      if ((e.key === 'f' || e.key === 'F') && state.compare && !/^(INPUT|TEXTAREA|SELECT)$/.test((e.target && e.target.tagName) || '')) { e.preventDefault(); toggleCompareFull(); return; }
      if (e.key !== 'Escape') return;
      // 全画面の Esc はブラウザが全画面を抜けるのに使う。見比べまでは閉じない
      if (document.fullscreenElement) return;
      if (compareBox().classList.contains("ve-compare--max")) { toggleCompareFull(); e.preventDefault(); return; }
      if (!$('ve-saveas').hidden) { $('ve-saveas').hidden = true; state.saveAsId = null; e.preventDefault(); return; }
      if (!$('ve-preset-dialog').hidden) { closePresetDialog(); e.preventDefault(); return; }
      if (state.compare) { closeCompare(); e.preventDefault(); }
    });
  }

  async function init() {
    applyI18n();
    bind();
    showTab('queue');
    try {
      await loadPresets();
      await loadModels();
      await loadCurrent();
      renderSettings();
      await loadQueue();
      await loadPreviews(state.queue.map(function (it) { return it.mediaId; }));
      renderQueue();
      renderModels();
    } catch (e) {
      setStatus(t('videoEnhance.status.failed', { error: errText(e) }), true);
    }
    await refresh(true);
    schedule();
  }

  init();
})();
