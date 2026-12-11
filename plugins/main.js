// video-enhance（T358）の本体の台本。AI で動画を高画質化する（拡大・ノイズ除去・フレーム補間）。
// 役割の分け方:
//   - この JS: 今の設定（current_v1）・プリセット・待ちの列（app.storage の queue_v1）・動画を区間（60 秒）に分ける段取り・ffmpeg の起動・
//     区間をつなぐ・起動し直したときの続きから・10 秒のお試し
//   - Native（native/）: モデルと ONNX Runtime の用意、区間 1 つの推論（segment/*）。デコードの ffmpeg が名前付きパイプに
//     書いた生の RGB を読み、高画質化してもう 1 本のパイプに書く。それをエンコードの ffmpeg が読んで区間の mp4 にする
//   区間ごとに mp4 を作って最後につなぐのは、途中で止めても（一時停止・アプリの終了）済んだ区間から続けられるようにするため。
//
// 列の項目は、積んだ時点の設定（settings。プリセットから名前を外したもの）を写して持つ。作るファイルの名前は設定の短いハッシュ
// （tag）で付けるので、設定を変えて作り直しても前の設定で済んだ区間は残り、その設定に戻せば使い直せる。
//
// 上の純粋な関数（defaultPresets / validatePreset / settingsHash / probeInfo / planSegments / decodeArgs など）は app を触らないので、
// Node の vm でも読み込める（scripts/video-enhance.test.mjs）。

var PAGE_MAIN = 'main';
var MAX_HEIGHTS = [720, 1080, 1440, 2160];
var FACTORS = [2, 3, 4];
// 最大 fps の上限（市販のモニターのリフレッシュレートの上の段。これより上は見分けられず、ファイルとかかる時間が増えるだけ）
var MAX_FPS_LIMIT = 360;
// 重みの合計は浮動小数の足し算なので、ぴったり 1 にならない（0.1 + 0.2 など）
var WEIGHT_EPSILON = 1e-6;
// 出力の画質（NVENC の CQ。小さいほどきれいで大きい）。1〜51 の整数（NVENC の CQ の範囲。0 は「自動」の意味なので使わない）。
// 画面は 19 = 最高・23 = 高・26 = 標準・28 = 小さめ を並べ、数値も打てる。1080p で 19 に対して 23 が約 6 割・26 が約 4 割・
// 28 が約 3 割の大きさ（T368 で見比べた。23 で見た目の違いはほぼ分からない）
var QUALITY_MIN = 1;
var QUALITY_MAX = 51;
var DEFAULT_QUALITY = 23;
// T368 より前は 19 で固定だった。quality を持たない列の項目（作りかけ）は 19 のまま続きから作る（ハッシュも変えない）
var LEGACY_QUALITY = 19;
// これらの状態のものは、同じ動画をもう一度積まない（終わった・失敗したものは積み直せる）
var ACTIVE_STATES = ['added', 'waiting', 'running', 'paused'];
// 「開始」で待ちに回せる状態（未開始・一時停止・失敗。失敗は残した区間から作り直す）
var STARTABLE_STATES = ['added', 'paused', 'error'];

// ── プリセット（純粋な関数）─────────────────────────────────────────────
function defaultPresets() {
  return [
    {
      id: 'anime',
      name: 'アニメ',
      nameKey: 'videoEnhance.preset.anime',
      upscale: { models: ['realesr-animevideov3'], weights: [1] },
      maxHeight: 1080,
      interpolate: null,
      quality: DEFAULT_QUALITY,
      builtin: true,
    },
    {
      id: 'live',
      name: '実写',
      nameKey: 'videoEnhance.preset.live',
      // 弱ノイズ除去版（wdn）は ONNX が配られていないので 1 つだけ。2 つを weights で混ぜる仕組みは残す
      upscale: { models: ['realesr-general-x4v3'], weights: [1] },
      maxHeight: 1080,
      interpolate: { model: 'rife-v4', factor: 2, maxFps: 60 },
      quality: DEFAULT_QUALITY,
      builtin: true,
    },
  ];
}

function isQuality(v) { return typeof v === 'number' && Number.isInteger(v) && v >= QUALITY_MIN && v <= QUALITY_MAX; }

function isNonEmptyString(v) { return typeof v === 'string' && v.length > 0; }

function validatePreset(p) {
  if (!p || typeof p !== 'object') return { ok: false, error: 'preset must be an object' };
  if (!isNonEmptyString(p.id)) return { ok: false, error: 'id is required' };
  if (!isNonEmptyString(p.name)) return { ok: false, error: 'name is required' };
  var up = p.upscale;
  if (!up || !Array.isArray(up.models) || !Array.isArray(up.weights)) {
    return { ok: false, error: 'upscale.models and upscale.weights must be arrays' };
  }
  if (up.models.length === 0) return { ok: false, error: 'upscale.models must not be empty' };
  if (up.models.length !== up.weights.length) return { ok: false, error: 'upscale.weights must match upscale.models in length' };
  var sum = 0;
  for (var i = 0; i < up.models.length; i++) {
    if (!isNonEmptyString(up.models[i])) return { ok: false, error: 'upscale.models must be strings' };
    var w = up.weights[i];
    if (typeof w !== 'number' || !isFinite(w) || w < 0) return { ok: false, error: 'upscale.weights must be non-negative numbers' };
    sum += w;
  }
  if (Math.abs(sum - 1) > WEIGHT_EPSILON) return { ok: false, error: 'upscale.weights must add up to 1' };
  if (MAX_HEIGHTS.indexOf(p.maxHeight) < 0) return { ok: false, error: 'maxHeight must be one of ' + MAX_HEIGHTS.join(', ') };
  if (p.interpolate !== null && p.interpolate !== undefined) {
    var it = p.interpolate;
    if (typeof it !== 'object') return { ok: false, error: 'interpolate must be an object or null' };
    if (!isNonEmptyString(it.model)) return { ok: false, error: 'interpolate.model is required' };
    if (FACTORS.indexOf(it.factor) < 0) return { ok: false, error: 'interpolate.factor must be one of ' + FACTORS.join(', ') };
    if (typeof it.maxFps !== 'number' || !isFinite(it.maxFps) || it.maxFps < 1 || it.maxFps > MAX_FPS_LIMIT) return { ok: false, error: 'interpolate.maxFps must be between 1 and ' + MAX_FPS_LIMIT };
  }
  // 無いのは前の版で保存したもの（読む側が補う）
  if (p.quality !== undefined && !isQuality(p.quality)) return { ok: false, error: 'quality must be an integer between ' + QUALITY_MIN + ' and ' + QUALITY_MAX };
  return { ok: true };
}

// ── 設定（純粋な関数）────────────────────────────────────────────────
// 設定 = プリセットから id・名前を外したもの { upscale: { models, weights }, maxHeight, interpolate, quality }。
// 画面の「今の設定」も、列の項目が持つ写しもこの形。quality が無いもの（前の版の列の項目）は 19 で作っていたので 19
function settingsOf(p) {
  var it = p && p.interpolate;
  return {
    upscale: { models: p.upscale.models.slice(), weights: p.upscale.weights.slice() },
    maxHeight: p.maxHeight,
    interpolate: it ? { model: it.model, factor: it.factor, maxFps: it.maxFps } : null,
    quality: isQuality(p.quality) ? p.quality : LEGACY_QUALITY,
  };
}

// 「今の設定」とプリセットは、これから作るものの設定。前の版で保存した（quality が無い）ものは既定の画質にする
// （列の項目と違って作りかけのファイルが無いので 19 を守る理由が無い。T368 でユーザーが既定を 23 に決めた）
function withDefaultQuality(p) {
  if (!p || p.quality !== undefined) return p;
  var c = JSON.parse(JSON.stringify(p));
  c.quality = DEFAULT_QUALITY;
  return c;
}

function validateSettings(s) {
  if (!s || typeof s !== 'object') return { ok: false, error: 'settings must be an object' };
  return validatePreset({ id: 'settings', name: 'settings', upscale: s.upscale, maxHeight: s.maxHeight, interpolate: s.interpolate, quality: s.quality });
}

function defaultSettings() { return settingsOf(defaultPresets()[0]); }

// 設定の短いハッシュ（16 進 8 文字。FNV-1a 32 bit）。作るファイルの名前と区間の分け方の印に使う。
// 並びを決めた配列から作るので、オブジェクトの鍵の順番や余分な項目（名前など）では変わらない
function settingsHash(s) {
  var c = settingsOf(s);
  var it = c.interpolate;
  var parts = [c.upscale.models, c.upscale.weights, c.maxHeight, it ? [it.model, it.factor, it.maxFps] : null];
  // 19 のときは足さない（T368 より前に作った区間・出来上がりのファイル名を変えず、続きから使えるように）
  if (c.quality !== LEGACY_QUALITY) parts.push(c.quality);
  var text = JSON.stringify(parts);
  var h = 0x811c9dc5;
  for (var i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return ('00000000' + h.toString(16)).slice(-8);
}

// 列の行に出す短い要約（例: 「Real-ESRGAN animevideov3 ・1080p ・補間 ×2（60fps まで）」）。
// models は models/list の結果（名前を引く。無ければ ID のまま）、tr は訳の関数 tr(key, params)
function settingsSummary(s, models, tr) {
  if (!s || !s.upscale || !Array.isArray(s.upscale.models)) return '';
  var name = function (id) {
    var m = (models || []).filter(function (x) { return x && x.id === id; })[0];
    return m && m.name ? m.name : id;
  };
  var ms = s.upscale.models;
  var ups = ms.length > 1
    ? ms.map(function (id, i) { return name(id) + ' ' + Math.round((Number(s.upscale.weights[i]) || 0) * 100) + '%'; }).join(' + ')
    : name(ms[0]);
  var parts = [ups, s.maxHeight + 'p'];
  parts.push(s.interpolate
    ? tr('videoEnhance.summary.interp', { factor: s.interpolate.factor, fps: s.interpolate.maxFps })
    : tr('videoEnhance.summary.noInterp'));
  parts.push(tr('videoEnhance.summary.quality', { q: isQuality(s.quality) ? s.quality : LEGACY_QUALITY }));
  // 区切りは言語ごと（日本語は「・」。英語の画面に全角の記号を混ぜない）
  return parts.join(tr('videoEnhance.summary.sep'));
}

// ファイル名に使う（前の版はプリセットの id で名前を付けていた。利用者が決めた id なので、ファイル名に使えない文字を外す）
function fileTag(presetId) { return String(presetId).replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 40) || 'preset'; }

// 項目のファイルの名前の頭（今の設定のハッシュ。前の版から移した項目はプリセットの id）
function itemTag(it) { return it.tag || (it.settings ? settingsHash(it.settings) : fileTag(it.legacyPreset || 'preset')); }

// 右クリックで送った項目は「未開始」（added）で列に入るだけ。画面の「開始」で待ち（waiting）に回して初めて作り始める
// （送った時点で始めると、設定を見直す前に重い処理が動き出すため。ユーザーと決めた）
function newItem(mediaId, cfg) {
  return { mediaId: mediaId, settings: settingsOf(cfg), tag: settingsHash(cfg), state: 'added', segDone: [], segTotal: 0, error: null, out: null };
}

// 待ちの順番（seq）。開始した順に後ろへ並べる。前の版の待ち（seq が無い）は 0 とみなし、列の並びの順で先に回す
function seqOf(it) { return typeof it.seq === 'number' ? it.seq : 0; }
function nextSeq(queue) {
  var max = 0;
  (queue || []).forEach(function (x) { max = Math.max(max, seqOf(x)); });
  return max + 1;
}

// 次に始める項目: 待ち（waiting）のうち seq が最も小さいもの（同じなら列の並びの順）。未開始・一時停止などは見ない
function nextWaiting(queue) {
  var best = null;
  (queue || []).forEach(function (it) {
    if (!it || it.state !== 'waiting') return;
    if (!best || seqOf(it) < seqOf(best)) best = it;
  });
  return best;
}

// 項目を待ちに回して待ちの最後に並べる（「開始」・再開・作り直し）。queue は同じ列（seq を決めるため）
function startItem(queue, it) {
  it.state = 'waiting';
  it.error = null;
  it.seq = nextSeq(queue);
}

// 「開始」: 選んだ項目のうち未開始・一時停止・失敗のものを待ちの最後に並べる。動いている項目があってもよい（後ろに付く）。
// 回した件数を返す
function startItems(queue, ids) {
  var n = 0;
  (ids || []).forEach(function (id) {
    var it = (queue || []).filter(function (x) { return x.mediaId === id; })[0];
    if (!it || STARTABLE_STATES.indexOf(it.state) < 0) return;
    startItem(queue, it);
    n++;
  });
  return n;
}

// 項目の設定を cfg に替えて待ちに戻す（「今の設定で作り直す」・同じ動画を積み直したとき）。今の設定で作った分
// （済んだ区間・出来上がり）は variants に残し、前に使った設定に戻すなら残してあった分から続ける。
// 同じ設定で出来上がっているものは何もしない（false）。変えたら true
// nextState: 'added'（右クリックで送り直した。始めない）/ 'waiting'（待ちに戻す）。渡さなければ、未開始のものは未開始のまま、
// ほかは待ちに戻す（「今の設定で作り直す」で未開始のものを勝手に始めない）。待ちに戻すときは queue を渡すと最後に並べる
function remakeItem(it, cfg, nextState, queue) {
  var tag = settingsHash(cfg);
  var same = !!it.settings && it.tag === tag;
  if (same && it.state === 'done') return false;
  var to = nextState || (it.state === 'added' ? 'added' : 'waiting');
  if (!same) {
    var vs = it.variants || {};
    var curTag = itemTag(it);
    if ((it.segDone || []).length > 0 || (it.segTotal || 0) > 0 || it.state === 'done') {
      vs[curTag] = { segDone: (it.segDone || []).slice(), segTotal: it.segTotal || 0, planSig: it.planSig || null, outReady: it.state === 'done' || !!it.outReady };
    }
    var back = vs[tag] || null;
    delete vs[tag];
    it.variants = vs;
    it.settings = settingsOf(cfg);
    it.tag = tag;
    delete it.legacyPreset;
    it.segDone = back ? back.segDone : [];
    it.segTotal = back ? back.segTotal : 0;
    it.planSig = back ? back.planSig : null;
    it.outReady = back ? !!back.outReady : false;
  }
  if (to === 'waiting' && it.state !== 'waiting' && it.state !== 'running') it.seq = nextSeq(queue || [it]);
  it.state = to;
  it.error = null;
  it.out = null;
  delete it.sig;
  delete it.doneAt;
  return true;
}

// 項目が使った（作ったファイルがありうる）ファイルの名前の頭と、その区間の数。外す・捨てる・置き換えるときに全部消す
function itemTags(it) {
  var out = {};
  out[itemTag(it)] = it.segTotal || 0;
  var vs = it.variants || {};
  Object.keys(vs).forEach(function (k) { out[k] = Math.max(out[k] || 0, (vs[k] && vs[k].segTotal) || 0); });
  return out;
}

// 前の版の列の項目（presetId だけを持つ）を、そのプリセットの設定を写した項目に直す。ファイルはプリセットの id の
// 名前のまま使う（tag）。区間の分け方の印には設定のハッシュを足す（中身は同じなので、済んだ区間はそのまま使える）。
// プリセットがもう無いとき: 始めていなければ外す（dropped）、始めていた・出来上がっていれば設定なしで残す
// （出来上がりはそのまま置き換えられる。作りかけは失敗にし、「今の設定で作り直す」で続けられる）
function needsMigration(it) { return !!it && it.settings === undefined && isNonEmptyString(it.presetId); }

function migrateItems(items, presets) {
  var dropped = [];
  var out = [];
  (items || []).forEach(function (it) {
    if (!needsMigration(it)) { out.push(it); return; }
    var p = (presets || []).filter(function (x) { return x && x.id === it.presetId; })[0];
    var c = JSON.parse(JSON.stringify(it));
    delete c.presetId;
    c.tag = fileTag(it.presetId);
    if (p) {
      c.settings = settingsOf(p);
      if (isNonEmptyString(c.planSig)) {
        try { c.planSig = JSON.stringify(Object.assign({ set: settingsHash(c.settings) }, JSON.parse(c.planSig))); } catch (e) { c.planSig = null; }
      }
      out.push(c);
      return;
    }
    var started = c.state === 'done' || (c.segDone || []).length > 0;
    if (!started) { dropped.push(c.mediaId); return; }
    c.settings = null;
    c.legacyPreset = it.presetId;
    if (c.state !== 'done') { c.state = 'error'; c.error = 'unknown_preset: ' + it.presetId; }
    out.push(c);
  });
  return { items: out, dropped: dropped };
}

// ── 動画を調べる・区間に分ける・ffmpeg の引数（純粋な関数）─────────────
// 区切りは `~`（本体の is_own_pipe の決まり。ID に使えない文字なので、ID の頭が同じ別の Extension と重ならない）
var PIPE_PREFIX = '\\\\.\\pipe\\wc-video-enhance~';
// 1 区間の長さ（秒）。短いほど止めたときに捨てる分が少ないが、つなぎ目（重ねて読む分）と ffmpeg の起動が増える
var SEG_SEC = 60;
var PREVIEW_SEC = 10;
// Native の key の決まり（後ろに -in / -out を足してもパイプの名前が 64 文字に収まる）
var KEY_RE = /^[A-Za-z0-9_-]{1,60}$/;
var INTERLACED_ORDERS = ['tt', 'bb', 'tb', 'bt'];
// r_frame_rate と avg_frame_rate の違いがこの割合を超えたら VFR とみなす（丸めの差で CFR を VFR と取り違えない）
var VFR_TOLERANCE = 0.005;
var ENCODERS = ['h264_nvenc', 'h264_amf', 'h264_mf_hw', 'h264_mf'];

function parseRate(s) {
  var m = /^(\d+)\/(\d+)$/.exec(String(s || ''));
  if (!m) return 0;
  var n = Number(m[1]);
  var d = Number(m[2]);
  return d > 0 ? n / d : 0;
}

// ffprobe の JSON（-show_streams -show_format）から、区間の段取りに要る値だけを取り出す。映像が無ければ null
// extra: 映像だけを数え直した結果（probeInfo が needs で頼む）。{ packets }（映像のパケットの数）/ { videoEnd }（映像の最後の時刻）
function probeInfo(json, extra) {
  var streams = (json && json.streams) || [];
  var fmt = (json && json.format) || {};
  var v = null;
  var a = null;
  streams.forEach(function (s) {
    var disp = s.disposition || {};
    if (s.codec_type === 'video' && !disp.attached_pic && !v) v = s;
    else if (s.codec_type === 'audio' && !a) a = s;
  });
  if (!v) return null;
  var r = parseRate(v.r_frame_rate);
  var avg = parseRate(v.avg_frame_rate);
  var fps = avg > 0 ? avg : r;
  var rate = avg > 0 ? String(v.avg_frame_rate) : String(v.r_frame_rate || '');
  var vfr = r > 0 && avg > 0 && Math.abs(r - avg) / r > VFR_TOLERANCE;
  var ex = extra || {};
  var vStart = Number(v.start_time) || 0;
  var durSec = Number(v.duration) || Number(fmt.duration) || 0;
  var nb = parseInt(v.nb_frames, 10);
  var frames = 0;
  // needs: コマ数が見積もりなので、映像だけを数え直してほしい（packets = パケットを数える / end = 最後の時刻を見る）
  var needs = null;
  if (!vfr) {
    if (nb > 0) frames = nb;
    else if (Number(ex.packets) > 0) {
      // MKV / WebM は映像の nb_frames も duration も無い。format.duration は音声の長さと映像の頭の時刻を含むので、
      // そこから出すと多めになる（頭 1.5 秒の mkv で 300 コマが 346）。パケットを数えればちょうどの数
      frames = Number(ex.packets);
      if (fps > 0) durSec = frames / fps;
    } else {
      frames = fps > 0 ? Math.round(durSec * fps) : 0;
      needs = 'packets';
    }
  } else {
    // VFR は平均の fps の格子に並べ直して読むので、コマ数は格子のコマの数（nb_frames は元のコマの数）。
    // 格子は映像の頭から最後のコマの終わりまで。端数のコマも格子は 1 コマ出すので切り上げる
    var end = Number(ex.videoEnd) > 0 ? Number(ex.videoEnd) : (Number(v.duration) > 0 ? vStart + Number(v.duration) : 0);
    if (end > vStart && fps > 0) {
      durSec = end - vStart;
      frames = Math.ceil(durSec * fps - 1e-6);
    } else {
      frames = fps > 0 ? Math.round(durSec * fps) : 0;
      needs = 'end';
    }
  }
  var width = Number(v.width) || 0;
  var height = Number(v.height) || 0;
  var sar = parseSar(v.sample_aspect_ratio);
  // 回転の情報（縦向きで撮ったスマホの動画など）。ffmpeg はデコードのときに向きを直す（640x360・90 度なら 360x640 のコマが来る）ので、
  // 大きさも直した向きで持つ。持たないと Native が届いたコマを違う大きさで読み、絵が崩れる。向きを変えると画素の縦横比も逆になる（T370）
  if (quarterTurn(v)) {
    var t = width; width = height; height = t;
    sar = sar === 1 ? 1 : 1 / sar;
  }
  return {
    width: width,
    height: height,
    // 画素の縦横比（SAR。横 / 縦）。正方形でない（DVD 由来など。720x480 を 16:9 で表示する）ときは、表示上の幅で拡大する（T370）
    sar: sar,
    displayWidth: sar === 1 ? width : even(width * sar),
    fps: fps,
    rate: rate,
    frames: frames,
    durationMs: Math.round(durSec * 1000),
    interlaced: INTERLACED_ORDERS.indexOf(String(v.field_order || '')) >= 0,
    vfr: vfr,
    // 映像の最初の時刻。VFR を並べ直す格子の起点にする（区間ごとに起点が変わらないように）
    startTime: vStart,
    // コマ数がちょうどか（false なら見積もり。最後の区間が短く終わることがある）
    exact: needs === null,
    needs: needs,
    // needs が end のとき、最後の時刻を見るために読み始める位置（秒）
    tailFrom: Math.max(0, (Number(fmt.duration) || 0) + (Number(fmt.start_time) || 0) - 30),
    audioCodec: a ? (a.codec_name || null) : null,
  };
}

// 90 度・270 度の回転か（ffprobe の side_data_list の rotation。古い入れ物は tags.rotate）
function quarterTurn(v) {
  var r = null;
  (v.side_data_list || []).forEach(function (d) { if (d && d.rotation !== undefined && r === null) r = Number(d.rotation); });
  if (r === null && v.tags && v.tags.rotate !== undefined) r = Number(v.tags.rotate);
  if (!isFinite(r)) return false;
  return Math.abs(Math.round(r)) % 180 === 90;
}

// ffprobe の sample_aspect_ratio（"32:27" など）を数に。無い・"0:1"・"N/A"・ほぼ 1（丸めの差）は 1（正方形）
var SAR_TOLERANCE = 0.01;
function parseSar(v) {
  var m = /^(\d+):(\d+)$/.exec(String(v || ''));
  if (!m) return 1;
  var n = Number(m[1]);
  var d = Number(m[2]);
  if (!(n > 0) || !(d > 0)) return 1;
  var r = n / d;
  return Math.abs(r - 1) <= SAR_TOLERANCE ? 1 : r;
}

// 映像のパケットを数える ffprobe の引数（デコードしない。入れ物を最後まで読む）
function countPacketsArgs(path) {
  return ['-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-print_format', 'json', path];
}

// 映像の最後のあたりのパケットの時刻を読む ffprobe の引数（VFR の最後の時刻を見る）
function tailPacketsArgs(path, fromSec) {
  return ['-v', 'error', '-select_streams', 'v:0', '-read_intervals', Math.max(0, fromSec).toFixed(3) + '%',
    '-show_entries', 'packet=pts_time,duration_time', '-print_format', 'json', path];
}

function parsePacketCount(json) {
  var st = (json && json.streams) || [];
  var n = st.length > 0 ? parseInt(st[0].nb_read_packets, 10) : NaN;
  return n > 0 ? n : null;
}

// 最後のコマの終わりの時刻（パケットは表示の順に並んでいないので、いちばん後ろを探す）
function parseVideoEnd(json) {
  var end = 0;
  ((json && json.packets) || []).forEach(function (p) {
    var t = Number(p.pts_time);
    if (!isFinite(t)) return;
    var e = t + (Number(p.duration_time) || 0);
    if (e > end) end = e;
  });
  return end > 0 ? end : null;
}

// 補間の実際の倍数。元の fps × 倍数が maxFps を超えない（60fps の元を 2 倍にしない）。1 なら補間しない
function effectiveFactor(info, preset) {
  var it = preset && preset.interpolate;
  if (!it) return 1;
  var byFps = info.fps > 0 ? Math.floor(it.maxFps / info.fps) : 1;
  return Math.max(1, Math.min(it.factor, byFps));
}

// 拡大の窓の半径。video のモデル（前後のコマも見る）は区間の端で前後のコマが要るので、その分を重ねて読む
function upscaleRadius(preset, models) {
  var r = 0;
  preset.upscale.models.forEach(function (id) {
    var m = (models || []).filter(function (x) { return x && x.id === id; })[0];
    if (m && m.kind === 'video') r = Math.max(r, Math.floor((Number(m.frames) || 1) / 2));
  });
  return r;
}

// 出すコマ [start, end) に、前後の重ねて読む分を付ける。動画の本当の端では重ねない（無いコマは読めない）
function planRange(start, end, total, radius, tailNeed) {
  var skipHead = Math.min(radius, start);
  var skipTail = Math.min(Math.max(radius, tailNeed), total - end);
  return { startFrame: start, frames: end - start + skipHead + skipTail, skipHead: skipHead, skipTail: skipTail };
}

// 区間の並び。startFrame は区間が出す最初のコマ。デコードは startFrame - skipHead から frames コマを送る。
// 補間するなら、区間の最後のコマと次の区間の最初のコマの間も補間するので、後ろに 1 コマ以上重ねる
function planSegments(info, preset, models, segSec) {
  var sec = segSec || SEG_SEC;
  var total = info.frames;
  var segLen = Math.max(1, Math.round(sec * info.fps));
  var radius = upscaleRadius(preset, models);
  var tailNeed = effectiveFactor(info, preset) > 1 ? 1 : 0;
  var out = [];
  for (var s = 0, i = 0; s < total; s += segLen, i++) {
    var seg = planRange(s, Math.min(total, s + segLen), total, radius, tailNeed);
    seg.index = i;
    out.push(seg);
  }
  return out;
}

function pad4(n) { var s = String(n); while (s.length < 4) s = '0' + s; return s; }
function segmentKey(mediaId, index) { return mediaId + '-s' + pad4(index); }
function previewKey(mediaId) { return mediaId + '-pv'; }

// 入力の頭の -ss。目的のコマの半コマ手前に飛ぶ（ちょうどの時刻だと丸めでそのコマを落とすことがある）。0 なら飛ばない
function seekArgs(info, firstFrame) {
  return firstFrame > 0 ? ['-ss', ((firstFrame - 0.5) / info.fps).toFixed(6)] : [];
}

// VFR の区間は、目的のコマよりこれだけ手前から読む（並べ直しの格子のコマは、その時刻より前の元のコマから作られることがある）
var VFR_SEEK_MARGIN_SEC = 3;

// 区間の読み方をそろえるフィルター。インターレースは 1 フィールド 1 コマにしない（コマ数を変えない send_frame）、
// VFR は平均の fps に並べ直す（Native はコマの時刻を持たないので、等間隔でないと補間とつなぎ目がずれる）。
// VFR の格子は動画の頭（startTime）を起点に通しで作り、コマの番号で切り出す（区間ごとに最初のコマの時刻を起点にすると、
// 格子が区間ごとにずれて、つなぎ目で同じコマが 2 回出る・1 枚飛ぶ。テスト版の VFR の動画で 466 コマ中 208 コマ違った）
function videoFilters(info, firstFrame) {
  var vf = [];
  if (info.interlaced) vf.push('bwdif=mode=send_frame');
  if (info.vfr) {
    vf.push('fps=' + info.rate + ':start_time=' + (info.startTime || 0).toFixed(6));
    if (firstFrame > 0) vf.push('trim=start_frame=' + firstFrame);
  }
  return vf;
}

// 入力の頭。CFR は目的のコマの半コマ手前に飛ぶ。VFR は時刻を付け替えずに（-copyts）少し手前から読み、格子のコマの番号で切る
function inputArgs(path, info, firstFrame) {
  if (!info.vfr) return seekArgs(info, firstFrame).concat(['-i', path]);
  var ss = firstFrame / info.fps - VFR_SEEK_MARGIN_SEC;
  return (ss > 0 ? ['-ss', ss.toFixed(6)] : []).concat(['-copyts', '-i', path]);
}

// Native に渡すコマの大きさ。元の高さが出力の高さの上限より低ければそのまま。
// 上限以上（解像度は高いが画質が粗い動画）は断らず、上限の半分の高さに縮めてから通す（出力は上限の高さ）。
// 元の大きさのまま通すと、モデルの時間は画素の数に比例するので 1080p で約 4 倍かかる。粗い動画は細かさが少なく、縮めても失うものは少ない。
// 画素が正方形でない動画は、表示上の幅（displayWidth）に直してから通す（resized）。Native は正方形の画素として拡大するので、
// 保存上の幅のまま通すと出来上がりの比率が崩れる（720x480・16:9 が 1080x720 = 3:2 になった。T370）
// 上限（720p など）は短い辺に当てる。横長は高さ、縦向き（スマホの動画など）は幅（720p の縦向きは 720x1280。T370）
function inputSize(info, cfg) {
  var w = info.displayWidth || info.width;
  var h = info.height;
  var resized = w !== info.width;
  if (Math.min(w, h) < cfg.maxHeight) return { width: w, height: h, shrunk: false, resized: resized };
  var s = even(cfg.maxHeight / 2);
  if (h > w) return { width: s, height: even(h * s / w), shrunk: true, resized: resized };
  return { width: even(w * s / h), height: s, shrunk: true, resized: resized };
}

// Native に渡す出力の高さの上限。Native は高さで上限を決めるので、縦向きは短い辺（幅）が上限になる高さに直して渡す
function outHeightCap(input, cfg) {
  return input.height > input.width ? even(cfg.maxHeight * input.height / input.width) : cfg.maxHeight;
}

// 大きさを変えて Native に渡すか（縮める・画素を正方形にする）
function inputScaled(input) { return !!input && (input.shrunk || input.resized); }

function even(v) {
  return Math.max(2, Math.round(v / 2) * 2);
}

// 前の版で調べた st.prep には input が無い
function prepInput(p) {
  return p.input || inputSize(p.info, p.cfg);
}

function decodeArgs(path, info, seg, pipeIn, input) {
  var first = seg.startFrame - seg.skipHead;
  var args = ['-y', '-hide_banner', '-v', 'error'].concat(inputArgs(path, info, first));
  args.push('-map', '0:v:0', '-an', '-sn', '-dn');
  var vf = videoFilters(info, first);
  // 大きさを変えるのは最後（インターレースの解除と VFR のコマの格子は元の大きさで）。縮めるときは area がいちばん崩れが少ない。
  // 画素を正方形にするだけ（横に引き伸ばす）なら lanczos
  if (inputScaled(input)) vf.push('scale=' + input.width + ':' + input.height + ':flags=' + (input.shrunk ? 'area' : 'lanczos'));
  if (vf.length > 0) args.push('-vf', vf.join(','));
  // passthrough: 半コマ手前に飛ぶと最初のコマの時刻が 0 にならず、rawvideo の既定（CFR に詰める）は頭に同じコマを足す。
  // Native は届いた順に数えるので、それで 1 コマずれる（テスト版で区間 2 つめ以降が 1 コマ遅れた）
  args.push('-fps_mode', 'passthrough', '-frames:v', String(seg.frames), '-pix_fmt', 'rgb24', '-f', 'rawvideo', pipeIn);
  return args;
}

// エンコーダーごとの画質の引数（video-convert の「最高画質」と同じ値。高画質化したものを粗く詰めると台無しなので固定）
// quality は出力の画質（NVENC の CQ）。省くと 19（見比べ用の元・お試しの元は最高画質で作る）。
// AMF の QP は CQ より 1 小さい値（19 のとき 18 にしていた）。Media Foundation の quality（0〜100・大きいほどきれい）は
// 19 で 90 にしていたので、CQ が 1 上がるごとに 2.5 ずつ下げる（0〜100 に収める）。AMF・Media Foundation は CQ と同じ大きさになるかを測っていない
function encoderArgs(name, quality) {
  var q = isQuality(quality) ? quality : LEGACY_QUALITY;
  if (name === 'h264_nvenc') return ['-c:v', 'h264_nvenc', '-preset', 'p6', '-tune', 'hq', '-rc', 'vbr', '-cq', String(q), '-b:v', '0', '-pix_fmt', 'yuv420p'];
  if (name === 'h264_amf') {
    var qp = String(q - 1);
    return ['-c:v', 'h264_amf', '-quality', 'quality', '-rc', 'cqp', '-qp_i', qp, '-qp_p', qp, '-qp_b', qp, '-pix_fmt', 'nv12'];
  }
  // Media Foundation は nv12 しか受けない環境がある（video-convert と同じ）。nv12 も 4:2:0 なので出来上がりは yuv420p と同じ
  var mf = ['-c:v', 'h264_mf', '-rate_control', 'quality', '-quality', String(Math.max(0, Math.min(100, Math.round(90 - (q - LEGACY_QUALITY) * 2.5)))), '-pix_fmt', 'nv12'];
  if (name === 'h264_mf_hw') mf.push('-hw_encoding', '1');
  return mf;
}

// 補間したときの出力の fps を分数のまま（23.976 × 2 を 47.952 に丸めると、つないだときに少しずつずれる）
function scaledRate(rate, factor) {
  var m = /^(\d+)\/(\d+)$/.exec(String(rate || ''));
  return m ? (Number(m[1]) * factor) + '/' + m[2] : null;
}

function encodeArgs(seg, out, encoder, pipeOut, outPath, quality) {
  return ['-y', '-hide_banner', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
    '-s', out.outWidth + 'x' + out.outHeight, '-r', out.rate || String(out.outFps), '-i', pipeOut]
    .concat(encoderArgs(encoder, quality))
    .concat(['-an', '-movflags', '+faststart', outPath]);
}

// 区間をつなぎ（映像はコピー）、元の動画から音声を足す。AAC はそのまま、ほかは MP4 に入る AAC にする。
// 音声は 1 本目だけ（形式を決めているのは 1 本目なので、2 本目以降が MP4 に入らない形式だと全区間を作ったあとで失敗する）
function concatArgs(listPath, srcPath, audioCodec, outPath) {
  var args = ['-y', '-hide_banner', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', listPath];
  if (audioCodec) args.push('-i', srcPath, '-map', '0:v:0', '-map', '1:a:0?');
  else args.push('-map', '0:v:0');
  args.push('-c:v', 'copy');
  if (!audioCodec) args.push('-an');
  else if (audioCodec === 'aac') args.push('-c:a', 'copy');
  else args.push('-c:a', 'aac', '-b:a', '192k');
  args.push('-movflags', '+faststart', outPath);
  return args;
}

// お試しで見比べる元の 10 秒。高画質化したものと同じコマから同じ数だけ（同じフィルター）を、元の大きさのまま H.264 に
function previewSrcArgs(path, info, seg, encoder, outPath) {
  var core = seg.frames - seg.skipHead - seg.skipTail;
  var args = ['-y', '-hide_banner', '-v', 'error'].concat(inputArgs(path, info, seg.startFrame));
  args.push('-map', '0:v:0', '-map', '0:a:0?', '-sn', '-dn');
  var vf = videoFilters(info, seg.startFrame);
  if (vf.length > 0) args.push('-vf', vf.join(','));
  // passthrough: decodeArgs と同じく、頭に同じコマを足さない（高画質化した側とコマをそろえる）。
  // 長さは -frames:v だけで決める（-t は半コマずれた頭の時刻から数えるので 1 コマ足りなくなる。音声も映像の終わりで止まる）
  args.push('-fps_mode', 'passthrough', '-frames:v', String(core));
  return args.concat(encoderArgs(encoder)).concat(['-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', outPath]);
}

// 見比べ用に元の動画を写したもの（compare-src.mp4）。この画面で再生できない形式（wmv・avi など）の元を見比べるためだけに作る。
// 公平な「元」にするため、元の大きさ・コマのまま（縮めない・コマを足さない・時刻もそのまま）で、画質は出来上がりと同じ最高画質。
// 音声も AAC にして入れる（どちらの側からも音を出せるように）。幅・高さが奇数だと 4:2:0 に詰められないので、そのときだけ 1 画素削る
function compareSrcArgs(path, encoder, outPath) {
  return ['-y', '-hide_banner', '-v', 'error', '-i', path, '-map', '0:v:0', '-map', '0:a:0?', '-sn', '-dn',
    '-vf', 'crop=trunc(iw/2)*2:trunc(ih/2)*2', '-fps_mode', 'passthrough']
    .concat(encoderArgs(encoder))
    .concat(['-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', outPath]);
}

// 起動し直したとき: 実行中だったものは待ちに戻す（ffmpeg も Native の区間も残っていない）。済んだ区間は残して続きから
function restoreQueue(saved) {
  if (!Array.isArray(saved)) return [];
  return saved.filter(function (it) { return it && isNonEmptyString(it.mediaId); }).map(function (it) {
    var c = JSON.parse(JSON.stringify(it));
    if (c.state === 'running') c.state = 'waiting';
    if (!Array.isArray(c.segDone)) c.segDone = [];
    return c;
  });
}

// ── 画面のための小さな関数（純粋な関数）────────────────────────────────
// キャッシュの置き場（…\extensions\video-enhance\<2 文字>\<mediaId>）から、この Extension の根（…\extensions\video-enhance）を出す
function cacheRootOf(dir) {
  var parts = String(dir || '').replace(/[\\/]+$/, '').split(/[\\/]/);
  if (parts.length < 3) return null;
  return parts.slice(0, parts.length - 2).join('\\');
}

// 元のファイルの印（大きさと更新日時。video-convert と同じ）。作ったあとで元が変わったかを見るのに使う
function fileSig(m) { return m ? String(m.file_size || 0) + '|' + String(m.mtime || '') : null; }

// 本体の app.media.replaceFile / saveCopyAs の断る理由（replace:<code>: …）の code
function replaceErrorCode(msg) {
  var m = /replace:([A-Za-z]+)/.exec(String(msg || ''));
  return m ? m[1] : null;
}

// 2 本を並べて同時に再生するときのずれ（秒）。右（高画質化したもの）の t 秒には、左の t + offset 秒が同じコマ。
// お試しの元（preview-src.mp4）は半コマ手前に飛んで切り出すので、映像の最初の時刻が 1/fps ほど後ろにある（Task 6）
function syncOffset(leftStart, rightStart) {
  var l = Number(leftStart);
  var r = Number(rightStart);
  return (isFinite(l) ? l : 0) - (isFinite(r) ? r : 0);
}

// ffprobe の JSON（-show_streams）から、映像の最初の時刻（秒）
function videoStartOf(json) {
  var v = ((json && json.streams) || []).filter(function (s) { return s.codec_type === 'video' && !(s.disposition || {}).attached_pic; })[0];
  var t = v ? Number(v.start_time) : NaN;
  return isFinite(t) ? t : 0;
}

// ── 保存（app.storage は文字列だけなので JSON にする）──────────────────
function load(key, fallback) {
  try {
    var v = app.storage.get(key);
    return v === null || v === undefined || v === '' ? fallback : JSON.parse(v);
  } catch (e) {
    return fallback;
  }
}
function save(key, value) { app.storage.set(key, JSON.stringify(value)); }

function t(key, params) {
  var s = app.i18n.t(key);
  if (params) {
    Object.keys(params).forEach(function (k) {
      s = s.split('{' + k + '}').join(String(params[k]));
    });
  }
  return s;
}

function builtinIds() { return defaultPresets().map(function (p) { return p.id; }); }

// 保存してあるのは「利用者が足した分」と「直した既定の分」だけ。既定そのものは持たない（版が上がって既定が変わったら追従できる）
function savedPresets() {
  var v = load('presets_v1', []);
  return Array.isArray(v) ? v.map(withDefaultQuality) : [];
}

function listPresets() {
  var saved = savedPresets();
  var out = defaultPresets().map(function (d) {
    var edited = saved.filter(function (s) { return s && s.id === d.id; })[0];
    if (!edited) return d;
    var merged = JSON.parse(JSON.stringify(edited));
    merged.builtin = true;
    // 名前の訳のキーは既定のものを使い続ける（直した分に無くても表示言語に追従する）
    merged.nameKey = d.nameKey;
    // 画面が「既定に戻す」を出すかを決める印（保存してある = 直してある）
    merged.edited = true;
    return merged;
  });
  var ids = builtinIds();
  saved.forEach(function (s) {
    if (s && ids.indexOf(s.id) < 0) {
      var u = JSON.parse(JSON.stringify(s));
      u.builtin = false;
      out.push(u);
    }
  });
  return out;
}

function findPreset(id) {
  return listPresets().filter(function (p) { return p.id === id; })[0] || null;
}

app.ext.provide('videoEnhance.presets.list', function () { return listPresets(); });

app.ext.provide('videoEnhance.presets.save', function (params) {
  var p = params && params.preset;
  var v = validatePreset(p);
  if (!v.ok) throw new Error(v.error);
  var copy = JSON.parse(JSON.stringify(p));
  copy.builtin = builtinIds().indexOf(copy.id) >= 0;
  delete copy.edited;
  var saved = savedPresets().filter(function (s) { return s && s.id !== copy.id; });
  saved.push(copy);
  save('presets_v1', saved);
  return { ok: true };
});

// 既定は消せない。直してあれば「既定に戻す」（保存した分を捨てる）。利用者の分は消す
app.ext.provide('videoEnhance.presets.remove', function (params) {
  var id = params && params.id;
  if (!isNonEmptyString(id)) throw new Error('id is required');
  save('presets_v1', savedPresets().filter(function (s) { return s && s.id !== id; }));
  return { ok: true };
});

// ── 今の設定（画面の左の欄。右クリックの「AI 高画質化に送る」はこれで積む）──────────────
function loadCurrent() {
  var v = withDefaultQuality(load('current_v1', null));
  return v && validateSettings(v).ok ? settingsOf(v) : defaultSettings();
}

function modelsForSummary() {
  try { return nativeCall('models/list') || []; } catch (e) { return []; }
}

function currentInfo() {
  var cfg = loadCurrent();
  return { settings: cfg, hash: settingsHash(cfg), summary: settingsSummary(cfg, modelsForSummary(), t), provider: providerSetting() };
}

app.ext.provide('videoEnhance.settings.get', function () { return currentInfo(); });

// 画面の左の欄を変えたらすぐ保存する。settings（今の設定）・provider（設定「動かし方」。起動し直すと効く）
app.ext.provide('videoEnhance.settings.save', function (params) {
  var p = params || {};
  if (p.settings !== undefined) {
    var v = validateSettings(p.settings);
    if (!v.ok) throw new Error(v.error);
    save('current_v1', settingsOf(withDefaultQuality(p.settings)));
  }
  if (p.provider !== undefined) {
    if (PROVIDERS.indexOf(p.provider) < 0) throw new Error('invalid provider: ' + p.provider);
    app.settings.set('provider', p.provider);
  }
  return currentInfo();
});

// ── 待ちの列 ─────────────────────────────────────────────────────────
// queue_v1 = { mediaId, settings, tag, state, segDone, segTotal, error, out, planSig?, variants? }[]。
// settings は積んだ時点の設定の写し、tag は作るファイルの名前の頭（設定のハッシュ）。variants は前に使った設定の分
// （tag → { segDone, segTotal, planSig, outReady }。remakeItem）。動かしている間の細かい状態
// （ffmpeg のジョブ・Native の key）はメモリだけに持つ。起動し直したら restoreQueue で列から作り直して続きから
var NOTIFY_ID = 'enhance';
// Native が区間を閉じるのは、エンコードの ffmpeg が終わるのとほぼ同時。まだ running なら少し待って見直す回数（時計 1 回ずつ）
var STATUS_RETRIES = 15;
// 時計の間隔（app.timer.after。QuickJS の台本には setTimeout が無い）。待ち（ダウンロード・区間の閉じ待ち）の見直しと、
// 区間が進んでいるかの見張りに使う
var TICK_MS = 2000;
// 進みが止まったとみなす長さ。区間は Native の出したコマ数、ダウンロードは取れたバイト数がこの間増えなければ失敗にする
// （GPU のドライバが止まる・回線が切れるなどで、列の先頭が running のまま後ろが進まなくなるのを防ぐ）
var STALL_MS = 5 * 60 * 1000;
// TensorRT がエンジンを組み立てている間（segment/status の building）は STALL_MS で止めない。組み立ては GPU と
// モデルによって数分かかる（RTX 4070 SUPER で 1 つ 20〜80 秒）。それでもこれを超えたら止まったとみなす
var BUILD_MAX_MS = 30 * 60 * 1000;
// 同じ key の区間が Native でまだ動いている（segment_running）ときに、止まるのを待つ長さ。一時停止の直後に再開した・
// 台本を読み直す前に始めた区間が残っている、などで起きる。TensorRT のエンジンの組み立ては取り消しで中断できず
// 数分かかることがあるので、組み立ての上限と同じだけ待つ
var SEG_FREE_MAX_MS = BUILD_MAX_MS;
// 設定「動かし方」の値
var PROVIDERS = ['auto', 'directml', 'tensorrt'];

// 区間が止まったかを決める（純粋な関数。s の lastFrames / lastAt / buildAt を進める）。止まっていなければ null
function stallCheck(s, framesOut, building, now) {
  if (framesOut > s.lastFrames) { s.lastFrames = framesOut; s.lastAt = now; s.buildAt = null; return null; }
  if (building) {
    if (!s.buildAt) s.buildAt = now;
    // 組み立てが終わってから STALL_MS を数え直す
    if (now - s.buildAt < BUILD_MAX_MS) { s.lastAt = now; return null; }
    return 'segment_build_stalled';
  }
  if (now - s.lastAt < STALL_MS) return null;
  return 'segment_stalled: ' + framesOut + '/' + s.outFrames;
}

// 設定「動かし方」（auto / directml / tensorrt）。Native には呼ぶたびに渡す（Native は設定を読めない）
function providerSetting() {
  var v = null;
  try { v = app.settings ? app.settings.get('provider') : null; } catch (e) { v = null; }
  return PROVIDERS.indexOf(v) >= 0 ? v : 'auto';
}

// TensorRT で動かせなかった（Native が tensorrt_session_failed を返した）。このプロセスの Native は TensorRT の組を
// 読んでいて DirectML に替えられないので、列を止めて利用者に起動し直してもらう。'auto' / 'explicit'（設定が tensorrt）。
// 台本の中だけに持つ: 起動し直せば null に戻り、「自動」は Native が残した印を見て DirectML で続きから作る
var trtHalt = null;
var TRT_FAILED = 'tensorrt_session_failed';

function isTrtFailure(reason) {
  return String(reason || '').indexOf(TRT_FAILED) === 0;
}

function trtHaltMode() {
  return providerSetting() === 'tensorrt' ? 'explicit' : 'auto';
}

function runtimeStatus() {
  return nativeCall('runtime/status', { provider: providerSetting() }) || {};
}

function loadQueue() {
  var q = load('queue_v1', []);
  if (!Array.isArray(q)) return [];
  // 前の版の項目（プリセットの id だけを持つ）は、読んだときに設定の写しを持つ形に直して保存し直す
  if (q.some(needsMigration)) {
    var m = migrateItems(q, listPresets());
    q = m.items;
    saveQueue(q);
    if (m.dropped.length > 0) console.log('[video-enhance] プリセットが無くなった、始めていない項目を列から外しました: ' + m.dropped.join(', '));
  }
  return q;
}
function saveQueue(q) { save('queue_v1', q); }
function getItem(mediaId) { return loadQueue().filter(function (x) { return x.mediaId === mediaId; })[0] || null; }
function updateItem(mediaId, fn) {
  var q = loadQueue();
  var it = q.filter(function (x) { return x.mediaId === mediaId; })[0];
  if (!it) return null;
  fn(it);
  saveQueue(q);
  return it;
}

// 動いているもの（メモリだけ）
var cur = null;        // 列の先頭で動いている 1 件
var previews = {};     // mediaId → 10 秒のお試し
var jobs = {};         // ffmpeg の jobId → { owner: 'queue'|'preview', state, role, jobId }
var tickTimerId = null; // 待っている時計の ID（app.timer.after）。時計は 1 つだけ回す

// 今の時刻（テストで差し替える）
function nowMs() { return Date.now(); }

function errText(e) { return String((e && e.message) || e); }
function codeError(code, detail) { return new Error(detail ? code + ': ' + detail : code); }

// ffmpeg の標準エラーの末尾の 1 行（理由として列に残す）
function shortError(s) {
  var lines = String(s || '').split(/\r?\n/).filter(function (l) { return l.trim() !== ''; });
  return lines.length > 0 ? lines[lines.length - 1].trim() : '';
}

function nativeCall(method, params) {
  return app.native.call(method, params || {}, { timeoutMs: 30000 });
}

function ffprobeRun(args, timeoutMs) {
  var r = app.ffmpeg.exec(args, { binary: 'ffprobe', timeout_ms: timeoutMs });
  if (!r || r.exit_code !== 0) throw codeError('probe_failed', shortError(r && r.stderr));
  return JSON.parse(r.stdout || '{}');
}

function ffprobe(path) {
  return ffprobeRun(['-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', path], 60000);
}

// 調べて、コマ数が見積もりなら映像だけを数え直す（MKV / WebM など）。数え直せなければ見積もりのまま
// （最後の区間は短く終わってもよいことにしてある。finishSegment）
function probeMedia(path) {
  var json = ffprobe(path);
  var info = probeInfo(json);
  if (!info || !info.needs) return info;
  try {
    // パケットを数えるのは入れ物を最後まで読むので、大きなファイルでは時間がかかる（デコードはしない）
    if (info.needs === 'packets') return probeInfo(json, { packets: parsePacketCount(ffprobeRun(countPacketsArgs(path), 600000)) });
    return probeInfo(json, { videoEnd: parseVideoEnd(ffprobeRun(tailPacketsArgs(path, info.tailFrom), 60000)) });
  } catch (e) {
    return info;
  }
}

function chooseEncoder() {
  var found = null;
  try { found = app.ffmpeg.h264Encoders({}); } catch (e) { found = null; }
  var available = ((found && found.available) || []).filter(function (n) { return ENCODERS.indexOf(n) >= 0; });
  return available.length > 0 ? available[0] : null;
}

// 作るファイルの名前。tag は設定のハッシュ（前の版から移した項目はプリセットの id。itemTag）
function segName(tag, index) { return 'enh-' + tag + '-' + pad4(index) + '.mp4'; }
function listName(tag) { return 'enh-' + tag + '-list.txt'; }
function outName(tag) { return 'enh-' + tag + '.mp4'; }
var PREVIEW_OUT = 'preview.mp4';
var PREVIEW_SRC = 'preview-src.mp4';
var COMPARE_SRC = 'compare-src.mp4';

function frameDir(mediaId) {
  var dir = app.thumb.getFrameDir(mediaId).path;
  // 使っている容量を数えるのに、この Extension のキャッシュの根を覚えておく（getFrameDir は無ければ作るので、
  // 数えるためだけに架空の ID で呼ぶと、ごみのフォルダが残る）
  var root = cacheRootOf(dir);
  if (root && load('cache_root_v1', null) !== root) save('cache_root_v1', root);
  return dir;
}

function removeSegmentFiles(mediaId, tag, count) {
  for (var i = 0; i < count; i++) app.thumb.removeFile(mediaId, segName(tag, i));
  app.thumb.removeFile(mediaId, listName(tag));
}

// 項目が作ったファイルの名前を、どの設定の分も全部（区間・つなぐ一覧・出来上がり・見比べ用に写した元）
function itemFileNames(it) {
  var names = [];
  var tags = itemTags(it);
  Object.keys(tags).forEach(function (tag) {
    var n = Math.max(tags[tag], 1);
    for (var i = 0; i < n; i++) names.push(segName(tag, i));
    names.push(listName(tag));
    names.push(outName(tag));
  });
  names.push(COMPARE_SRC);
  return names;
}

// 項目が作ったファイルを全部消す。見比べ用に写している途中なら止める
function removeItemFiles(it) {
  dropCompareSrc(it.mediaId);
  itemFileNames(it).forEach(function (name) { app.thumb.removeFile(it.mediaId, name); });
}

// ── 見比べ用に写した元（compare-src.mp4）──────────────────────────────
// 元がこの画面で再生できなかったときだけ、画面に頼まれて作る（再生できる元のためには作らない）。作るのは同時に 1 本だけ。
// 見比べを閉じても止めない（開き直したときにすぐ見られるように）。別の動画の分を頼まれたら、前の分は止めて捨てる。
// 出来上がったら元の印（大きさと更新日時）と一緒に覚え、印が変わったら作り直す。項目を捨てる・置き換える・別名で保存する・
// 列から外すときに消す（removeItemFiles）
var compareSrc = null;      // 作っている 1 本 { mediaId, jobId, pct, sig }
var compareSrcErrors = {};  // mediaId → 失敗の理由（次に頼まれるまで）

function compareSrcRecs() { return load('compare_src_v1', {}); }
function setCompareSrcRec(mediaId, rec) {
  var m = compareSrcRecs();
  if (rec) m[mediaId] = rec; else delete m[mediaId];
  save('compare_src_v1', m);
}

// 出来上がっていて、元が変わっていなければその記録。元が変わっていれば捨てる
function compareSrcReady(mediaId) {
  var rec = compareSrcRecs()[mediaId];
  if (!rec) return null;
  if (rec.sig !== mediaSig(mediaId) || !app.thumb.fileExists(mediaId, COMPARE_SRC)) {
    dropCompareSrc(mediaId);
    return null;
  }
  return rec;
}

function dropCompareSrc(mediaId) {
  // 止めた ffmpeg の終わりの知らせ（ffmpeg-job-done）は jobs に残した印で受け、書きかけのファイルを消す
  if (compareSrc && compareSrc.mediaId === mediaId) {
    app.ffmpeg.cancel(compareSrc.jobId);
    compareSrc = null;
  }
  delete compareSrcErrors[mediaId];
  if (compareSrcRecs()[mediaId]) setCompareSrcRec(mediaId, null);
  app.thumb.removeFile(mediaId, COMPARE_SRC);
}

function finishCompareSrc(cs, p) {
  if (compareSrc !== cs) {
    // 止めた・捨てた分。同じ動画を作り直していなければ、書きかけを消す
    if (!(compareSrc && compareSrc.mediaId === cs.mediaId) && !compareSrcRecs()[cs.mediaId]) app.thumb.removeFile(cs.mediaId, COMPARE_SRC);
    return;
  }
  compareSrc = null;
  if (p.ok && app.thumb.fileExists(cs.mediaId, COMPARE_SRC) && mediaSig(cs.mediaId) === cs.sig) {
    setCompareSrcRec(cs.mediaId, { sig: cs.sig, at: String(nowMs()) });
    return;
  }
  compareSrcErrors[cs.mediaId] = p.canceled ? 'canceled' : (shortError(p.error) || 'compare_src_failed');
  app.thumb.removeFile(cs.mediaId, COMPARE_SRC);
}

function startCompareSrc(mediaId) {
  if (compareSrc) dropCompareSrc(compareSrc.mediaId);
  delete compareSrcErrors[mediaId];
  var encoder = chooseEncoder();
  if (!encoder) throw codeError('no_encoder');
  var path = app.media.getFilePath(mediaId).path;
  var dur = 0;
  try { dur = Math.round(Number(((ffprobe(path) || {}).format || {}).duration) * 1000); } catch (e) { dur = 0; }
  var opts = { meta: { mediaId: mediaId, role: 'compare-src' } };
  if (isFinite(dur) && dur > 0) opts.durationMs = dur;
  var sig = mediaSig(mediaId);
  app.thumb.removeFile(mediaId, COMPARE_SRC);
  var r = app.ffmpeg.start(compareSrcArgs(path, encoder, frameDir(mediaId) + '\\' + COMPARE_SRC), opts);
  compareSrc = { mediaId: mediaId, jobId: r.jobId, pct: 0, sig: sig };
  jobs[String(r.jobId)] = { owner: 'compare', state: compareSrc, role: 'compare-src', jobId: r.jobId };
}

// 出来上がりと並べるときのずれ（左に置くファイルのパスから）
function resultOffset(mediaId, leftPath) {
  var it = getItem(mediaId);
  if (!it || it.state !== 'done' || !app.thumb.fileExists(mediaId, outName(itemTag(it)))) throw codeError('result_missing');
  return syncOffset(videoStartOf(ffprobe(leftPath)), videoStartOf(ffprobe(frameDir(mediaId) + '\\' + outName(itemTag(it)))));
}

function compareSrcStatus(mediaId) {
  if (compareSrc && compareSrc.mediaId === mediaId) return { state: 'building', pct: compareSrc.pct };
  var rec = compareSrcReady(mediaId);
  if (rec) return { state: 'ready', left: { kind: 'file', name: COMPARE_SRC, v: rec.at }, offset: resultOffset(mediaId, frameDir(mediaId) + '\\' + COMPARE_SRC) };
  if (compareSrcErrors[mediaId]) return { state: 'error', error: compareSrcErrors[mediaId] };
  return { state: 'none' };
}

function mediaSig(mediaId) {
  try { return fileSig(app.media.get(mediaId)); } catch (e) { return null; }
}

function mediaName(mediaId) {
  try { var m = app.media.get(mediaId); return (m && m.filename) || mediaId; } catch (e) { return mediaId; }
}

// ── 準備: 調べる → モデルと ONNX Runtime がそろうまで待つ（列とお試しで共通）──
// st.prep が無ければ調べて覚える（待っている間に何度も ffprobe しない）。そろっていなければ取りに行き { wait: true }
function prepareStep(st) {
  if (!st.prep) {
    // 積んだ時点の設定の写し（前の版のプリセットが無くなった項目は持たない）
    var cfg = st.settings;
    if (!cfg) throw codeError('unknown_preset', st.legacyPreset || '');
    var path = app.media.getFilePath(st.mediaId).path;
    var info = probeMedia(path);
    if (!info) throw codeError('no_video');
    if (!(info.frames > 0) || !(info.durationMs > 0) || !(info.fps > 0)) throw codeError('no_duration');
    st.prep = { cfg: cfg, path: path, info: info, input: inputSize(info, cfg), factor: effectiveFactor(info, cfg), dir: frameDir(st.mediaId) };
    st.requested = {};
  }
  var p = st.prep;
  var models = nativeCall('models/list') || [];
  var need = p.cfg.upscale.models.slice();
  if (p.factor > 1) need.push(p.cfg.interpolate.model);
  var pending = false;
  var needsRuntime = false;
  need.forEach(function (id) {
    var m = models.filter(function (x) { return x && x.id === id; })[0];
    if (!m) throw codeError('model_unknown', id);
    if (m.io !== 'builtin-nearest') needsRuntime = true;
    if (m.installed) return;
    pending = true;
    if (m.downloading) return;
    // 一度頼んで、取り終わらずに止まっていれば失敗（取ってくることは利用者が事前に了承している。プランの Task 3〜4）
    if (st.requested['model:' + id]) throw codeError('download_failed', m.error || id);
    if (!m.downloadable) throw codeError('model_missing', id);
    nativeCall('models/download', { id: id });
    st.requested['model:' + id] = true;
  });
  var rt = null;
  if (needsRuntime) {
    rt = runtimeStatus();
    // 読むはずの組（設定と GPU で Native が決める。DirectML か TensorRT）がそろっているか
    var ready = rt.ready !== undefined ? !!rt.ready : !!rt.installed;
    if (!ready) {
      pending = true;
      var trt = rt.wanted === 'tensorrt';
      var trtInfo = rt.tensorrt || {};
      if (!(trt ? trtInfo.progress : rt.progress)) {
        if (st.requested.runtime) throw codeError('download_failed', (trt ? trtInfo.error : rt.error) || 'runtime');
        // TensorRT の組（約 1.3GB）を取ってくるのは、設定で TensorRT を選んだときだけ（「自動」なら wanted は directml）
        nativeCall('runtime/download', { provider: providerSetting(), stack: rt.wanted || 'directml' });
        st.requested.runtime = true;
      }
    }
  }
  if (pending) {
    // 取れたバイト数が STALL_MS の間増えなければ失敗（Native が downloading のまま止まっても列を止めない）
    var got = downloadedBytes(models, need, needsRuntime ? rt : null);
    var now = nowMs();
    if (st.dlAt === undefined || got > st.dlGot) { st.dlGot = got; st.dlAt = now; }
    else if (now - st.dlAt >= STALL_MS) throw codeError('download_stalled');
    return { wait: true };
  }
  if (!p.encoder) {
    p.encoder = chooseEncoder();
    if (!p.encoder) throw codeError('no_encoder');
  }
  p.models = models;
  return { wait: false };
}

// 取れたバイト数の合計（モデルの downloading.done と ONNX Runtime の progress.done）
function downloadedBytes(models, need, rt) {
  var sum = 0;
  need.forEach(function (id) {
    var m = models.filter(function (x) { return x && x.id === id; })[0];
    if (m && m.downloading) sum += Number(m.downloading.done) || 0;
  });
  if (rt && rt.progress) sum += Number(rt.progress.done) || 0;
  if (rt && rt.tensorrt && rt.tensorrt.progress) sum += Number(rt.tensorrt.progress.done) || 0;
  return sum;
}

// 時計。回していなければ 1 つ頼む。頼めなければ false（待つ手段が無い）
function requestTick() {
  if (tickTimerId !== null) return true;
  try {
    tickTimerId = app.timer.after(TICK_MS, { role: 'tick' }).id;
    return true;
  } catch (e) {
    return false;
  }
}

// 動いているもの（列の 1 件とお試し）
function liveStates() {
  var out = cur ? [cur] : [];
  Object.keys(previews).forEach(function (id) {
    var pv = previews[id];
    if (pv && (pv.state === 'preparing' || pv.state === 'running')) out.push(pv);
  });
  return out;
}

// 区間が進んでいるかを見る。Native の出したコマ数が STALL_MS の間増えなければ止めて失敗にする
function watchSegment(st) {
  var s = st.seg;
  if (!s || s.done.encode || s.done.decode) return;
  var ns;
  try { ns = nativeCall('segment/status', { key: s.key }) || {}; } catch (e) { return; }
  var reason = stallCheck(s, Number(ns.framesOut) || 0, !!ns.building, nowMs());
  if (!reason) return;
  if (st.owner === 'preview') previewFailed(st, reason);
  else if (cur === st) failCurrent(reason);
}

function onTick() {
  tickTimerId = null;
  liveStates().forEach(function (st) {
    try {
      if (st.waiting) {
        var w = st.waiting;
        st.waiting = null;
        if (w === 'prepare') { if (st.owner === 'preview') previewStep(st); else prepareCurrent(); }
        else if (w === 'status') finishSegment(st);
        else if (w === 'segfree') checkSegmentFree(st);
      } else {
        watchSegment(st);
      }
    } catch (e) {
      if (st.owner === 'preview') previewFailed(st, errText(e));
      else if (cur === st) failCurrent(errText(e));
    }
  });
  // 待っている・区間を動かしているものが残っていれば回し続ける
  if (liveStates().some(function (st) { return st.waiting || st.seg; })) requestTick();
}

app.hooks.register('timer', function (p) {
  if (!p || p.id !== tickTimerId) return;
  onTick();
});

// st に待ちを付けて時計を回す。回せなければ理由を返す（呼んだ側が失敗にする）
function waitTick(st, what) {
  st.waiting = what;
  if (requestTick()) return null;
  st.waiting = null;
  return 'timer_unavailable';
}

// ── 区間 1 つ（列とお試しで共通）──────────────────────────────────────
// segment/start（パイプができてから返る）→ パイプを読むエンコード → パイプに書くデコード の順に起動する
function startSegment(st, seg, key, outPath) {
  if (!KEY_RE.test(key)) throw codeError('segment_key', key);
  var p = st.prep;
  var r = nativeCall('segment/start', {
    key: key,
    srcWidth: prepInput(p).width,
    srcHeight: prepInput(p).height,
    fps: p.info.fps,
    frames: seg.frames,
    skipHead: seg.skipHead,
    skipTail: seg.skipTail,
    upscale: { models: p.cfg.upscale.models, weights: p.cfg.upscale.weights },
    maxHeight: outHeightCap(prepInput(p), p.cfg),
    interpolate: p.factor > 1 ? { model: p.cfg.interpolate.model, factor: p.factor } : null,
    provider: providerSetting(),
  });
  var core = seg.frames - seg.skipHead - seg.skipTail;
  var out = { outWidth: r.outWidth, outHeight: r.outHeight, outFps: r.outFps, rate: scaledRate(p.info.rate, p.factor) };
  var segTag = st.owner === 'preview' ? 'pv' : seg.index;
  var enc;
  try {
    enc = app.ffmpeg.start(encodeArgs(seg, out, p.encoder, r.pipeOut, outPath, p.cfg.quality),
      { durationMs: Math.round(core / p.info.fps * 1000), meta: { mediaId: st.mediaId, seg: segTag, role: 'encode' } });
  } catch (e) {
    try { nativeCall('segment/cancel', { key: key }); } catch (e2) { /* 取り消せなくても Native は 120 秒でつなぐのをやめる */ }
    throw e;
  }
  var dec;
  try {
    dec = app.ffmpeg.start(decodeArgs(p.path, p.info, seg, r.pipeIn, prepInput(p)), { meta: { mediaId: st.mediaId, seg: segTag, role: 'decode' } });
  } catch (e) {
    app.ffmpeg.cancel(enc.jobId);
    try { nativeCall('segment/cancel', { key: key }); } catch (e2) { /* 同上 */ }
    throw e;
  }
  // 動画の最後まで読む区間か（コマ数が見積もりのとき、最後の区間だけは短く終わってよい）
  var first = seg.startFrame - seg.skipHead;
  var last = first + seg.frames >= p.info.frames;
  st.seg = { index: seg.index, key: key, outFrames: r.outFrames, first: first, last: last, done: {}, failed: null, retries: 0, lastFrames: 0, lastAt: nowMs() };
  jobs[String(enc.jobId)] = { owner: st.owner, state: st, role: 'encode', jobId: enc.jobId };
  jobs[String(dec.jobId)] = { owner: st.owner, state: st, role: 'decode', jobId: dec.jobId };
  // 進んでいるかを見張る
  requestTick();
}

// Native が同じ key の区間をまだ動かしている、という断り（segment/start の segment_running）か
function isSegmentRunning(e) { return errText(e).indexOf('segment_running') >= 0; }

// 同じ key の区間が Native に残っている。項目の失敗にはせず（失敗にすると、一時停止 → 再開しただけで止まる）、
// 取り消して止まるのを時計で待ってから始め直す。待てなければ理由を返す（呼んだ側が失敗にする）
function waitSegmentFree(st, key) {
  try { nativeCall('segment/cancel', { key: key }); } catch (e) { /* 終わっていれば ok: false。Native が落ちていれば区間も無い */ }
  if (!st.segFree || st.segFree.key !== key) st.segFree = { key: key, since: nowMs() };
  return waitTick(st, 'segfree');
}

function failOwner(st, reason) {
  if (st.owner === 'preview') previewFailed(st, reason);
  else if (cur === st) failCurrent(reason);
}

// 時計: 残っていた区間が止まったかを見る。止まっていれば（Native が知らない key も）始め直す
function checkSegmentFree(st) {
  var f = st.segFree;
  if (f) {
    var ns;
    try { ns = nativeCall('segment/status', { key: f.key }) || {}; } catch (e) { ns = {}; }
    if (ns.state === 'running') {
      if (nowMs() - f.since >= SEG_FREE_MAX_MS) { st.segFree = null; failOwner(st, 'segment_busy: ' + f.key); return; }
      var why = waitTick(st, 'segfree');
      if (why) failOwner(st, why);
      return;
    }
    st.segFree = null;
  }
  if (st.owner === 'preview') previewStep(st);
  else if (cur === st) runNextSegment();
}

function jobsOf(st) {
  return Object.keys(jobs).filter(function (k) { return jobs[k].state === st; }).map(function (k) { return jobs[k]; });
}

function cancelJobsOf(st) {
  jobsOf(st).forEach(function (j) { app.ffmpeg.cancel(j.jobId); });
}

function cancelSegment(st) {
  if (!st.seg) return;
  try { nativeCall('segment/cancel', { key: st.seg.key }); } catch (e) { /* 終わっていれば ok: false が返るだけ。Native が落ちていればパイプも閉じている */ }
}

// デコードとエンコードの両方が終わったら、Native の区間の結果と合わせて決める
function finishSegment(st) {
  var s = st.seg;
  if (!s || !s.done.encode || !s.done.decode) return;
  var enc = s.done.encode;
  var dec = s.done.decode;
  var ns;
  try { ns = nativeCall('segment/status', { key: s.key }) || {}; } catch (e) { ns = { state: 'error', error: errText(e) }; }
  if (!s.failed && enc.ok && dec.ok && ns.state === 'running' && s.retries < STATUS_RETRIES) {
    s.retries++;
    var why = waitTick(st, 'status');
    if (!why) return;
    ns = { state: 'error', error: why };
  }
  // Native が出したコマ数が segment/start の約束（outFrames）とちょうど同じときだけ成功。デコードが途中で終わると
  // Native は短い入力として最後まで出して done になるので、数で確かめないとつないだ動画からコマが黙って抜ける
  var verdict = segmentVerdict(s, ns);
  var short = verdict === 'mismatch';
  var ok = !s.failed && enc.ok && dec.ok && ns.state === 'done' && !short;
  st.seg = null;
  if (ok) {
    // 最後の区間が動画の終わりで早く終わった: 本当のコマ数を記録する（見積もりが多かった）
    if (verdict === 'eof' && st.owner !== 'preview') {
      updateItem(st.mediaId, function (it) { it.srcFrames = s.first + (Number(ns.framesIn) || 0); });
    }
    segmentSucceeded(st, s);
  } else {
    var reason = ns.error || s.failed || shortError(enc.error) || shortError(dec.error) ||
      (short ? 'segment_frames_mismatch: ' + ns.framesOut + '/' + s.outFrames : 'segment_' + ns.state);
    if (isTrtFailure(ns.error)) {
      trtHalt = trtHaltMode();
      if (st.owner === 'preview') previewFailed(st, TRT_FAILED);
      else haltForTrt(st);
      return;
    }
    if (st.owner === 'preview') previewFailed(st, reason);
    else {
      // この区間のファイルは作りかけ（済んだ区間は failCurrent が残す）
      app.thumb.removeFile(st.mediaId, segName(st.tag, s.index));
      failCurrent(reason);
    }
  }
}

// 区間の結果の決まり（Native が done のとき）。exact = 約束どおり / eof = 最後の区間が動画の終わりで早く終わった /
// mismatch = それ以外で数が違う（コマが抜けた・増えた）。最後以外の区間は、ちょうど同じ数でなければ失敗
function segmentVerdict(s, ns) {
  var got = Number(ns.framesOut);
  var want = Number(s.outFrames);
  if (got === want) return 'exact';
  if (s.last && got > 0 && got < want) return 'eof';
  return 'mismatch';
}

function segmentSucceeded(st, s) {
  if (st.owner === 'preview') { st.segOk = true; maybeFinishPreview(st); return; }
  updateItem(st.mediaId, function (it) {
    if (it.segDone.indexOf(s.index) < 0) it.segDone.push(s.index);
  });
  runNextSegment();
}

// ── 列を動かす ───────────────────────────────────────────────────────
function pump() {
  // テストの仮の app など、ffmpeg や Native の無いところでは動かさない（積むだけ）
  if (!app.ffmpeg || !app.native) return;
  if (cur) return;
  // TensorRT で動かせなかった: 起動し直すまで次を始めない（同じプロセスでは TensorRT でしか動かせない）
  if (trtHalt) return;
  var next = nextWaiting(loadQueue());
  if (!next) { app.notify.dismiss(NOTIFY_ID); return; }
  cur = { owner: 'queue', mediaId: next.mediaId, tag: itemTag(next), settings: next.settings, legacyPreset: next.legacyPreset || null, phase: 'prepare', prep: null, seg: null, stopping: null, waiting: null };
  updateItem(next.mediaId, function (it) { it.state = 'running'; it.error = null; });
  prepareCurrent();
}

function prepareCurrent() {
  var st = cur;
  if (!st) return;
  try {
    var r = prepareStep(st);
    if (cur !== st || st.stopping) return;
    if (r.wait) {
      st.phase = 'download';
      var why = waitTick(st, 'prepare');
      if (why) failCurrent(why);
      return;
    }
    startSegments(st);
  } catch (e) {
    if (cur === st) failCurrent(errText(e));
  }
}

// 区間の長さ。ふだんは SEG_SEC。storage の seg_sec_v1 で変えられる（画面には出さない。回帰で短い動画でも区間を
// 複数にして、つなぐところまで確かめるため）
function segSecSetting() {
  var v = Number(load('seg_sec_v1', 0));
  return v >= 1 && v <= 600 ? v : SEG_SEC;
}

function startSegments(st) {
  var p = st.prep;
  var segSec = segSecSetting();
  st.segs = planSegments(p.info, p.cfg, p.models, segSec);
  // 区間の分け方が変わっていたら（ファイルが変わった・区間の長さを変えた）作った区間は使えない。
  // 元のファイルの大きさと更新日時（src）も入れる: 一時停止・失敗のあいだに元が差し替わったら、古い中身の区間と
  // 新しい中身の区間を混ぜてつながない。設定のハッシュ（set）も入れる: 同じ名前のファイルは同じ設定で作ったものだけ使う
  var srcSig = mediaSig(st.mediaId);
  var sig = JSON.stringify({ set: settingsHash(p.cfg), src: srcSig, frames: p.info.frames, w: p.info.width, h: p.info.height, in: inputScaled(prepInput(p)) ? [prepInput(p).width, prepInput(p).height] : undefined, segSec: segSec, segs: st.segs.length, upscale: p.cfg.upscale, maxHeight: p.cfg.maxHeight, cap: outHeightCap(prepInput(p), p.cfg) !== p.cfg.maxHeight ? outHeightCap(prepInput(p), p.cfg) : undefined, factor: p.factor, interpolate: p.factor > 1 ? p.cfg.interpolate.model : null });
  var reuseOut = false;
  updateItem(st.mediaId, function (it) {
    if (it.planSig !== sig) {
      // 前の分け方で作った区間のファイルも消す（残すと誰も消さない）
      removeSegmentFiles(st.mediaId, st.tag, Math.max(it.segTotal || 0, st.segs.length));
      if (it.outReady) app.thumb.removeFile(st.mediaId, outName(st.tag));
      it.segDone = [];
      it.outReady = false;
    }
    // 作り始めた時点の元の印。置き換えの前に、これと今の元を比べる（作っている途中で変わったものでも置き換えない）
    it.srcSig = srcSig;
    // 済んだはずの区間のファイルが無ければ（キャッシュを消した）作り直す
    it.segDone = it.segDone.filter(function (i) { return i < st.segs.length && app.thumb.fileExists(st.mediaId, segName(st.tag, i)); });
    it.planSig = sig;
    it.segTotal = st.segs.length;
    // この設定で前に出来上がっていた（作り直したあと、この設定に戻した）: 出来上がりがあればそのまま使う
    if (it.outReady && !app.thumb.fileExists(st.mediaId, outName(st.tag))) it.outReady = false;
    reuseOut = !!it.outReady;
  });
  if (reuseOut) { cur = null; markDone(st); pump(); return; }
  runNextSegment();
}

function runNextSegment() {
  var st = cur;
  if (!st) return;
  if (st.stopping) { stopped(st); return; }
  var key = null;
  try {
    var item = getItem(st.mediaId);
    if (!item) { cur = null; pump(); return; }
    var seg = st.segs.filter(function (s) { return item.segDone.indexOf(s.index) < 0; })[0];
    if (!seg) { startConcat(st); return; }
    st.phase = 'segment';
    key = segmentKey(st.mediaId, seg.index);
    startSegment(st, seg, key, st.prep.dir + '\\' + segName(st.tag, seg.index));
    notifyProgress(item, seg.index);
  } catch (e) {
    if (key && isSegmentRunning(e)) {
      var why = waitSegmentFree(st, key);
      if (why) failCurrent(why);
      return;
    }
    failCurrent(errText(e));
  }
}

function startConcat(st) {
  st.phase = 'concat';
  st.seg = null;
  var names = st.segs.map(function (s) { return segName(st.tag, s.index); });
  names.forEach(function (n) { if (!app.thumb.fileExists(st.mediaId, n)) throw codeError('segment_missing', n); });
  // 相対の名前で書く（concat の一覧の中の名前は一覧のファイルのフォルダから引かれる。パスの \ を逃がさなくて済む）
  app.thumb.writeFile(st.mediaId, listName(st.tag), names.map(function (n) { return "file '" + n + "'"; }).join('\n') + '\n');
  var dir = st.prep.dir;
  var r = app.ffmpeg.start(concatArgs(dir + '\\' + listName(st.tag), st.prep.path, st.prep.info.audioCodec, dir + '\\' + outName(st.tag)),
    { durationMs: st.prep.info.durationMs, meta: { mediaId: st.mediaId, role: 'concat' } });
  jobs[String(r.jobId)] = { owner: 'queue', state: st, role: 'concat', jobId: r.jobId };
}

function finishConcat(st, p) {
  cur = null;
  if (p.ok && app.thumb.fileExists(st.mediaId, outName(st.tag))) {
    removeSegmentFiles(st.mediaId, st.tag, st.segs.length);
    markDone(st);
  } else {
    app.thumb.removeFile(st.mediaId, outName(st.tag));
    // 区間はそろっているので残す（積み直さず「再開」すれば、つなぐところからやり直せる）
    updateItem(st.mediaId, function (it) { it.state = 'error'; it.error = shortError(p.error) || 'concat_failed'; });
    postError(st.mediaId, shortError(p.error) || 'concat_failed');
  }
  pump();
}

// 出来上がった（つなぎ終えた・前に同じ設定で作った出来上がりを使い直す）
function markDone(st) {
  var item = updateItem(st.mediaId, function (it) {
    it.state = 'done';
    it.error = null;
    it.out = st.prep.dir + '\\' + outName(st.tag);
    delete it.outReady;
    // 置き換えの前に、作り始めてから元のファイルが変わっていないかを見る（古い中身から作ったもので置き換えない）。
    // 印は作り始めた時点のもの（作り終えた時点で取ると、途中で変わったことに気づけない）
    it.sig = it.srcSig || mediaSig(st.mediaId);
    it.doneAt = new Date().toISOString();
  });
  if (item) app.notify.post({ type: 'success', title: t('videoEnhance.notify.title'), body: t('videoEnhance.notify.done', { name: mediaName(st.mediaId) }) });
}

// 今の 1 件を失敗にして次へ。済んだ区間は残す（止まった・GPU の一時的な失敗・Native が落ちた、など元のファイルも
// 設定も変わっていない失敗が多いので、「再開」で続きから作れるようにする）。区間を捨てるのは、元のファイルか
// 出来上がりに効く設定が変わって区間の分け方の印（planSig）が合わなくなったときだけ（startSegments）
function failCurrent(reason) {
  var st = cur;
  if (!st) return;
  cur = null;
  cancelSegment(st);
  cancelJobsOf(st);
  // 止めたジョブの終わりの知らせは、もう cur ではないので捨てられる
  jobsOf(st).forEach(function (j) { delete jobs[String(j.jobId)]; });
  // 作りかけの区間（済んでいない）のファイルだけ消す。再開すれば作り直す
  if (st.seg) app.thumb.removeFile(st.mediaId, segName(st.tag, st.seg.index));
  st.seg = null;
  updateItem(st.mediaId, function (it) { it.state = 'error'; it.error = reason; });
  postError(st.mediaId, reason);
  pump();
}

// TensorRT で動かせなかった今の 1 件: 失敗にせず、済んだ区間を残して止める。「自動」なら待ちに戻し（起動し直すと
// DirectML で続きから）、設定が TensorRT なら失敗にする（設定を変えないと同じことになるので）。どちらも列は止める
function haltForTrt(st) {
  cur = null;
  cancelSegment(st);
  cancelJobsOf(st);
  jobsOf(st).forEach(function (j) { delete jobs[String(j.jobId)]; });
  var explicit = trtHalt === 'explicit';
  updateItem(st.mediaId, function (it) {
    it.state = explicit ? 'error' : 'waiting';
    it.error = explicit ? TRT_FAILED : null;
  });
  app.notify.dismiss(NOTIFY_ID);
  app.notify.post({ type: 'error', title: t('videoEnhance.notify.title'), body: t(explicit ? 'videoEnhance.trt.haltExplicit' : 'videoEnhance.trt.haltAuto') });
}

function postError(mediaId, reason) {
  app.notify.post({ type: 'error', title: t('videoEnhance.notify.title'), body: t('videoEnhance.notify.failed', { name: mediaName(mediaId), error: reason }) });
}

function notifyProgress(item, index) {
  var waiting = loadQueue().filter(function (it) { return it.state === 'waiting'; }).length;
  app.notify.post({
    id: NOTIFY_ID,
    type: 'progress',
    title: t('videoEnhance.notify.title'),
    body: t('videoEnhance.notify.running', { name: mediaName(item.mediaId), seg: index + 1, total: item.segTotal, waiting: waiting }),
    progress: { current: item.segDone.length, total: Math.max(1, item.segTotal) },
  });
}

// 一時停止・外す。動いているジョブと区間を止め、止まった知らせがそろってから片付ける
// （すぐ次を始めると、止まりきっていない同じ key の区間に Native が segment_running で断る）
function stopCurrent(mode) {
  var st = cur;
  if (!st) return;
  st.stopping = mode;
  st.waiting = null;
  cancelSegment(st);
  var running = jobsOf(st);
  if (running.length === 0) { stopped(st); return; }
  running.forEach(function (j) { app.ffmpeg.cancel(j.jobId); });
}

function stopped(st) {
  if (cur === st) cur = null;
  if (st.stopping === 'remove') {
    forgetItem(st.mediaId);
  } else if (st.phase === 'concat') {
    app.thumb.removeFile(st.mediaId, outName(st.tag));
  }
  pump();
}

// 列から外す: 作りかけの区間・出来上がりも、どの設定の分も消す（キャッシュに置いたものなので、残すと誰も消さない）
function forgetItem(mediaId) {
  var item = getItem(mediaId);
  if (item) removeItemFiles(item);
  else dropCompareSrc(mediaId);
  saveQueue(loadQueue().filter(function (x) { return x.mediaId !== mediaId; }));
}

function idsOf(params) {
  if (params && Array.isArray(params.mediaIds)) return params.mediaIds.filter(isNonEmptyString);
  return params && isNonEmptyString(params.mediaId) ? [params.mediaId] : [];
}

app.hooks.register('ffmpeg-job-progress', function (p) {
  var j = jobs[String(p.jobId)];
  if (j && j.role === 'compare-src') {
    if (typeof p.progressPct === 'number') j.state.pct = p.progressPct;
    return;
  }
  if (!j || j.role !== 'concat' || !j.state) return;
  j.state.concatPct = typeof p.progressPct === 'number' ? p.progressPct : null;
});

app.hooks.register('ffmpeg-job-done', function (p) {
  var key = String(p.jobId);
  var j = jobs[key];
  if (!j) return;
  delete jobs[key];
  if (j.role === 'compare-src') { finishCompareSrc(j.state, p); return; }
  var st = j.state;
  var live = j.owner === 'queue' ? cur === st : previews[st.mediaId] === st;
  if (!live) return;
  try {
    if (st.stopping) {
      if (jobsOf(st).length === 0) stopped(st);
      return;
    }
    if (j.role === 'concat') { finishConcat(st, p); return; }
    if (j.role === 'preview-src') { st.srcDone = p; maybeFinishPreview(st); return; }
    var s = st.seg;
    if (!s) return;
    s.done[j.role] = p;
    if (!p.ok && !s.failed) {
      // 片方が失敗したら、もう片方と Native も止める（デコードが途中で止まると、Native は短い入力として最後まで出してしまう）
      s.failed = p.canceled ? 'canceled' : (shortError(p.error) || (j.role + '_failed'));
      cancelSegment(st);
      cancelJobsOf(st);
    }
    finishSegment(st);
  } catch (e) {
    if (j.owner === 'queue') { if (cur === st) failCurrent(errText(e)); } else previewFailed(st, errText(e));
  }
});

// ── 10 秒のお試し ────────────────────────────────────────────────────
// 列とは別に動かす（列が動いていても試せる）。結果はメモリと、置き場の preview.mp4 / preview-src.mp4
function previewStep(pv) {
  try {
    var r = prepareStep(pv);
    if (previews[pv.mediaId] !== pv) return;
    if (r.wait) {
      pv.state = 'preparing';
      var why = waitTick(pv, 'prepare');
      if (why) previewFailed(pv, why);
      return;
    }
    startPreview(pv);
  } catch (e) {
    // 前のお試しの区間が Native にまだ残っている（TensorRT の組み立て中に作り直したなど）: 止まるのを待つ
    if (isSegmentRunning(e) && previews[pv.mediaId] === pv) {
      var w = waitSegmentFree(pv, previewKey(pv.mediaId));
      if (w) previewFailed(pv, w);
      return;
    }
    previewFailed(pv, errText(e));
  }
}

function startPreview(pv) {
  var p = pv.prep;
  var info = p.info;
  var durSec = info.durationMs / 1000;
  var at = typeof pv.atSec === 'number' && isFinite(pv.atSec) ? pv.atSec : durSec / 2 - PREVIEW_SEC / 2;
  at = Math.max(0, Math.min(at, durSec - PREVIEW_SEC));
  var start = Math.min(info.frames - 1, Math.max(0, Math.round(at * info.fps)));
  var end = Math.min(info.frames, start + Math.round(PREVIEW_SEC * info.fps));
  var seg = planRange(start, end, info.frames, upscaleRadius(p.cfg, p.models), p.factor > 1 ? 1 : 0);
  seg.index = 0;
  app.thumb.removeFile(pv.mediaId, PREVIEW_OUT);
  app.thumb.removeFile(pv.mediaId, PREVIEW_SRC);
  pv.state = 'running';
  startSegment(pv, seg, previewKey(pv.mediaId), p.dir + '\\' + PREVIEW_OUT);
  var src;
  try {
    src = app.ffmpeg.start(previewSrcArgs(p.path, info, seg, p.encoder, p.dir + '\\' + PREVIEW_SRC),
      { meta: { mediaId: pv.mediaId, seg: 'pv', role: 'preview-src' } });
  } catch (e) {
    cancelSegment(pv);
    cancelJobsOf(pv);
    throw e;
  }
  jobs[String(src.jobId)] = { owner: 'preview', state: pv, role: 'preview-src', jobId: src.jobId };
}

function maybeFinishPreview(pv) {
  if (!pv.segOk || !pv.srcDone) return;
  if (!pv.srcDone.ok || !app.thumb.fileExists(pv.mediaId, PREVIEW_SRC)) {
    previewFailed(pv, shortError(pv.srcDone.error) || 'preview_src_failed');
    return;
  }
  pv.state = 'done';
  pv.out = pv.prep.dir + '\\' + PREVIEW_OUT;
  pv.src = pv.prep.dir + '\\' + PREVIEW_SRC;
}

function previewFailed(pv, reason) {
  if (pv.state === 'error') return;
  pv.state = 'error';
  pv.error = reason;
  pv.waiting = null;
  cancelSegment(pv);
  cancelJobsOf(pv);
  jobsOf(pv).forEach(function (j) { delete jobs[String(j.jobId)]; });
  app.thumb.removeFile(pv.mediaId, PREVIEW_OUT);
  app.thumb.removeFile(pv.mediaId, PREVIEW_SRC);
}

function previewStatus(mediaId) {
  var pv = previews[mediaId];
  if (pv) {
    var res = { state: pv.state, out: pv.out || null, src: pv.src || null, error: pv.error || null };
    if (pv.state === 'running' && pv.seg) {
      try {
        var ns = nativeCall('segment/status', { key: pv.seg.key });
        res.framesOut = ns.framesOut;
        res.outFrames = pv.seg.outFrames;
        res.building = !!ns.building;
      } catch (e) { /* 進み具合が取れなくても状態は返す */ }
    }
    return res;
  }
  // 起動し直したあとは、前に作ったものが置き場に残っていればそれを返す
  if (app.thumb.fileExists(mediaId, PREVIEW_OUT) && app.thumb.fileExists(mediaId, PREVIEW_SRC)) {
    var dir = frameDir(mediaId);
    return { state: 'done', out: dir + '\\' + PREVIEW_OUT, src: dir + '\\' + PREVIEW_SRC, error: null };
  }
  return { state: 'none', out: null, src: null, error: null };
}

app.ext.provide('videoEnhance.preview', function (params) {
  var mediaId = params && params.mediaId;
  if (!isNonEmptyString(mediaId)) throw new Error('mediaId is required');
  // 試す設定: 渡された設定 → プリセット → 列の項目の設定 → 今の設定 の順
  var item = getItem(mediaId);
  var cfg = settingsFromParams(params) || (item && item.settings) || loadCurrent();
  var prev = previews[mediaId];
  if (prev && (prev.state === 'preparing' || prev.state === 'running')) return previewStatus(mediaId);
  // TensorRT で動かせなかったあと: 起動し直すまで同じ失敗になるので始めない
  if (trtHalt) throw codeError(TRT_FAILED, trtHalt);
  var atSec = params && typeof params.atSec === 'number' ? params.atSec : null;
  var pv = { owner: 'preview', mediaId: mediaId, settings: cfg, atSec: atSec, state: 'preparing', prep: null, seg: null,
    segOk: false, srcDone: null, out: null, src: null, error: null, waiting: null };
  previews[mediaId] = pv;
  previewStep(pv);
  return previewStatus(mediaId);
});

app.ext.provide('videoEnhance.preview.status', function (params) {
  var mediaId = params && params.mediaId;
  if (!isNonEmptyString(mediaId)) throw new Error('mediaId is required');
  return previewStatus(mediaId);
});

// ── 列の操作（ページから）────────────────────────────────────────────
// 動いている 1 件には、今の区間の進み具合（Native の出したコマ数）と段階を足して返す
// 列が TensorRT の失敗で止まっているか（画面の上に理由を出す）。null / 'auto' / 'explicit'
app.ext.provide('videoEnhance.queue.halt', function () { return { trt: trtHalt }; });

// 列の行に出す元の動画の情報（ffprobe 1 回で入れ物の目次を読むだけ。コマは数え直さない）。
// 一覧を読むたびに、まだ調べていないもの・元が変わったものを SRC_INFO_PER_LIST 件ずつ調べる
// （ネットワークのドライブでは 1 件に数秒かかることがあり、まとめて調べると台本が止まるため）
var SRC_INFO_PER_LIST = 2;

function srcInfo(json) {
  var info = probeInfo(json);
  if (!info) return null;
  var v = ((json && json.streams) || []).filter(function (s) { return s.codec_type === 'video' && !(s.disposition || {}).attached_pic; })[0] || {};
  var a = ((json && json.streams) || []).filter(function (s) { return s.codec_type === 'audio'; })[0] || null;
  var fmt = (json && json.format) || {};
  return {
    width: info.width,
    height: info.height,
    fps: info.fps > 0 ? Math.round(info.fps * 1000) / 1000 : null,
    vfr: info.vfr,
    interlaced: info.interlaced,
    durationMs: info.durationMs || null,
    videoCodec: v.codec_name || null,
    audioCodec: a ? a.codec_name || null : null,
    bitRate: Number(fmt.bit_rate) > 0 ? Number(fmt.bit_rate) : null,
  };
}

// 列の項目ごとの元の情報 { mediaId: { sig, info | null } }。列から消えたものは捨てる
function srcInfos(q) {
  var map = load('srcinfo_v1', {});
  var live = {};
  var changed = false;
  var budget = SRC_INFO_PER_LIST;
  q.forEach(function (it) {
    live[it.mediaId] = true;
    var m = null;
    try { m = app.media.get(it.mediaId); } catch (e) { m = null; }
    var sig = fileSig(m);
    if (!m || (map[it.mediaId] && map[it.mediaId].sig === sig) || budget <= 0) return;
    budget--;
    var info = null;
    try { info = srcInfo(ffprobe(app.media.getFilePath(it.mediaId).path)); } catch (e) { info = null; }
    map[it.mediaId] = { sig: sig, info: info };
    changed = true;
  });
  Object.keys(map).forEach(function (id) { if (!live[id]) { delete map[id]; changed = true; } });
  if (changed) save('srcinfo_v1', map);
  return map;
}

app.ext.provide('videoEnhance.queue.list', function () {
  var q = loadQueue();
  var infos = srcInfos(q);
  // 出来上がりの大きさ（Native が数える。台本にはファイルの大きさを知る口が無い）
  var outs = q.filter(function (it) { return it.state === 'done' && isNonEmptyString(it.out); });
  var sizes = [];
  if (outs.length > 0) {
    try { sizes = nativeCall('fs/sizes', { paths: outs.map(function (it) { return it.out; }) }) || []; } catch (e) { sizes = []; }
  }
  var models = modelsForSummary();
  return q.map(function (it) {
    var c = JSON.parse(JSON.stringify(it));
    delete c.planSig;
    delete c.sig;
    delete c.srcSig;
    delete c.variants;
    delete c.outReady;
    // 行に出す設定の要約（どの設定で作る・作ったか）
    c.summary = settingsSummary(it.settings, models, t);
    var oi = outs.indexOf(it);
    c.outSize = oi >= 0 && typeof sizes[oi] === 'number' ? sizes[oi] : null;
    // 画面に出す名前・元の大きさ（記録が消えていれば null。列の項目は残っているので、画面は ID で出す）
    var m = null;
    try { m = app.media.get(it.mediaId); } catch (e) { m = null; }
    c.filename = m ? m.filename : null;
    c.width = m ? m.width || null : null;
    c.height = m ? m.height || null : null;
    c.fileSize = m ? m.file_size || null : null;
    c.src = infos[it.mediaId] ? infos[it.mediaId].info : null;
    // 作ったあとで元のファイルが変わった（置き換えると古い中身から作ったもので上書きしてしまう）
    c.changed = it.state === 'done' && !!it.sig && fileSig(m) !== it.sig;
    if (cur && cur.mediaId === it.mediaId) {
      c.phase = cur.phase;
      if (cur.seg) {
        c.segIndex = cur.seg.index;
        c.outFrames = cur.seg.outFrames;
        try {
          var ns = nativeCall('segment/status', { key: cur.seg.key });
          c.framesOut = ns.framesOut;
          c.provider = ns.provider || null;
          c.building = !!ns.building;
        } catch (e) { c.framesOut = null; }
      }
      if (cur.phase === 'concat') c.concatPct = typeof cur.concatPct === 'number' ? cur.concatPct : null;
    }
    return c;
  });
});

app.ext.provide('videoEnhance.queue.pause', function (params) {
  idsOf(params).forEach(function (id) {
    var it = getItem(id);
    if (!it || (it.state !== 'waiting' && it.state !== 'running')) return;
    updateItem(id, function (x) { x.state = 'paused'; });
    if (cur && cur.mediaId === id) stopCurrent('pause');
  });
  return { ok: true };
});

// 一時停止したもの・失敗したものを待ちの最後に戻す（一時停止は済んだ区間から続ける）
app.ext.provide('videoEnhance.queue.resume', function (params) {
  var q = loadQueue();
  var ids = idsOf(params).filter(function (id) {
    var it = q.filter(function (x) { return x.mediaId === id; })[0];
    return !!it && (it.state === 'paused' || it.state === 'error');
  });
  startItems(q, ids);
  saveQueue(q);
  pump();
  return { ok: true };
});

// 「開始」: 未開始のもの（と一時停止・失敗のもの）を待ちの最後に並べて回す。処理中のものがあればその後に続く
app.ext.provide('videoEnhance.queue.start', function (params) {
  var q = loadQueue();
  var n = startItems(q, idsOf(params));
  saveQueue(q);
  pump();
  return { started: n };
});

app.ext.provide('videoEnhance.queue.remove', function (params) {
  idsOf(params).forEach(function (id) {
    if (cur && cur.mediaId === id) stopCurrent('remove');
    else forgetItem(id);
  });
  return { ok: true };
});

// 列に入れる（未開始。始めるのは画面の「開始」）。どの動画も cfg（設定）の写しを持つ。すでに列にある未開始・待ち・実行中・
// 一時停止のもの、同じ設定で出来上がっているものは飛ばす。終わった・失敗したものは、その項目の設定を cfg に替えて未開始に戻す
// （前の設定で作った分は残す。remakeItem）
function enqueue(mediaIds, cfg) {
  var v = validateSettings(cfg);
  if (!v.ok) throw new Error(v.error);
  var queue = loadQueue();
  var added = 0;
  var skipped = 0;
  (mediaIds || []).forEach(function (id) {
    if (!isNonEmptyString(id)) return;
    var ex = queue.filter(function (it) { return it.mediaId === id; })[0];
    if (ex && ACTIVE_STATES.indexOf(ex.state) >= 0) { skipped++; return; }
    if (ex) {
      if (remakeItem(ex, cfg, 'added')) added++;
      else skipped++;
      return;
    }
    queue.push(newItem(id, cfg));
    added++;
  });
  saveQueue(queue);
  return { added: added, skipped: skipped };
}

// 呼び出しの引数の設定: settings（設定そのもの）か presetId（プリセットの写し）。どちらも無ければ null
function settingsFromParams(params) {
  if (params && params.settings) {
    var v = validateSettings(params.settings);
    if (!v.ok) throw new Error(v.error);
    return settingsOf(params.settings);
  }
  if (params && isNonEmptyString(params.presetId)) {
    var p = findPreset(params.presetId);
    if (!p) throw new Error('unknown preset: ' + params.presetId);
    return settingsOf(p);
  }
  return null;
}

// 列に入れる（未開始）。設定を渡さなければ今の設定で。start: true なら入れたものをそのまま開始する
app.ext.provide('videoEnhance.enqueue', function (params) {
  var ids = params && params.mediaIds;
  var r = enqueue(ids, settingsFromParams(params) || loadCurrent());
  if (params && params.start === true) {
    var q = loadQueue();
    startItems(q, (ids || []).filter(function (id) {
      var it = q.filter(function (x) { return x.mediaId === id; })[0];
      return !!it && it.state === 'added';
    }));
    saveQueue(q);
    pump();
  }
  return r;
});

// 選んだ項目を今の設定で作り直す（設定を今の設定に替えて待ちに戻す。動いていれば止めてから。未開始のものは未開始のまま）。
// 前の設定で済んだ区間・出来上がりは残す（その設定に戻して作り直せば使い直す）
app.ext.provide('videoEnhance.queue.remake', function (params) {
  var cfg = loadCurrent();
  var remade = 0;
  idsOf(params).forEach(function (id) {
    var changed = false;
    var q = loadQueue();
    var it = q.filter(function (x) { return x.mediaId === id; })[0];
    if (it) { changed = remakeItem(it, cfg, null, q); saveQueue(q); }
    if (!changed) return;
    remade++;
    // 止めた知らせがそろってから次を始める（stopped → pump）。止める前の設定のファイル名（cur.tag）で片付ける
    if (cur && cur.mediaId === id) stopCurrent('remake');
  });
  pump();
  return { remade: remade };
});

// ── 出来上がりの置き換え・別名で保存・捨てる（ページから）──────────────
// 置き換え・別名で保存は本体の口（app.media.replaceFile / saveCopyAs）に任せる。本体はドライブがつながっていない・
// 元のファイルが無い・同じ名前がある、などを断る（replace:<code>）。断られたら作ったファイルは残し、理由を画面に返す
var REPLACE_CODES = ['exists', 'offline', 'missing', 'virtual', 'source', 'copy', 'trash', 'place', 'db', 'name', 'register', 'copyTags'];

function replaceReason(msg) {
  var code = replaceErrorCode(msg);
  return code && REPLACE_CODES.indexOf(code) >= 0 ? t('videoEnhance.replaceError.' + code) : String(msg || '');
}

function mediaIdOf(params) {
  var id = params && params.mediaId;
  if (!isNonEmptyString(id)) throw new Error('mediaId is required');
  return id;
}

// お試しのファイルを消す（動いていれば止める）。置き換えたあと・捨てたときに、古い中身のお試しを残さない
function dropPreview(mediaId) {
  var pv = previews[mediaId];
  if (pv && (pv.state === 'preparing' || pv.state === 'running')) previewFailed(pv, 'canceled');
  delete previews[mediaId];
  app.thumb.removeFile(mediaId, PREVIEW_OUT);
  app.thumb.removeFile(mediaId, PREVIEW_SRC);
}

// 置き換え・別名で保存の前の確かめ。だめなら { ok: false, error }（作ったファイルは残す）
function checkDone(mediaId) {
  var it = getItem(mediaId);
  if (!it || it.state !== 'done') return { ok: false, error: t('videoEnhance.error.notDone') };
  if (!app.thumb.fileExists(mediaId, outName(itemTag(it)))) {
    // 出来上がりが消えている（キャッシュを消した）。列は「失敗」にし、再開で作り直せるようにする
    updateItem(mediaId, function (x) { x.state = 'error'; x.error = t('videoEnhance.error.outMissing'); x.out = null; });
    return { ok: false, error: t('videoEnhance.error.outMissing') };
  }
  var m = null;
  try { m = app.media.get(mediaId); } catch (e) { m = null; }
  if (!m) return { ok: false, error: t('videoEnhance.replaceError.missing') };
  if (it.sig && fileSig(m) !== it.sig) return { ok: false, error: t('videoEnhance.error.changed') };
  return null;
}

app.ext.provide('videoEnhance.replace', function (params) {
  var id = mediaIdOf(params);
  var bad = checkDone(id);
  if (bad) return bad;
  var it = getItem(id);
  var r;
  try {
    r = app.media.replaceFile(id, frameDir(id) + '\\' + outName(itemTag(it)));
  } catch (e) {
    return { ok: false, error: replaceReason(errText(e)) };
  }
  // 出来上がりは本体が移した。ほかの設定で作った分（区間・出来上がり）も消す
  removeItemFiles(it);
  saveQueue(loadQueue().filter(function (x) { return x.mediaId !== id; }));
  dropPreview(id);
  // 一覧のサムネイルを新しい中身から作り直す（大きさ・形式・長さは本体が media-indexed で読み直す）
  try { app.thumb.forceRegenerate(id); } catch (e) { console.error('[video-enhance] サムネイルを作り直せませんでした: ' + errText(e)); }
  app.notify.post({ type: 'success', title: t('videoEnhance.notify.title'), body: t('videoEnhance.notify.replaced', { name: r.filename }) });
  return { ok: true, filename: r.filename, trashMediaId: r.trashMediaId || null };
});

app.ext.provide('videoEnhance.saveAs', function (params) {
  var id = mediaIdOf(params);
  var name = params && params.name;
  if (!isNonEmptyString(name)) return { ok: false, error: t('videoEnhance.replaceError.name') };
  var bad = checkDone(id);
  if (bad) return bad;
  var it = getItem(id);
  var r;
  try {
    r = app.media.saveCopyAs(id, frameDir(id) + '\\' + outName(itemTag(it)), name);
  } catch (e) {
    return { ok: false, error: replaceReason(errText(e)) };
  }
  // ほかの設定で作った分（区間・出来上がり）も消す
  removeItemFiles(it);
  // 出来上がりは本体が写して消したので、列からも外す（元の動画はそのまま）
  saveQueue(loadQueue().filter(function (x) { return x.mediaId !== id; }));
  app.notify.post({ type: 'success', title: t('videoEnhance.notify.title'), body: t('videoEnhance.notify.savedAs', { name: r.filename }) });
  return { ok: true, filename: r.filename, mediaId: r.mediaId || null };
});

// 出来上がり（とお試し）を捨てて列から外す。動いていれば止める
app.ext.provide('videoEnhance.discard', function (params) {
  var id = mediaIdOf(params);
  if (cur && cur.mediaId === id) stopCurrent('remove');
  else forgetItem(id);
  dropPreview(id);
  return { ok: true };
});

// 使っている容量: この Extension のキャッシュ（作りかけの区間・出来上がり・お試し）と、データの置き場（モデル・ONNX Runtime）
app.ext.provide('videoEnhance.usage', function () {
  var r = nativeCall('fs/usage', { root: load('cache_root_v1', null) }) || {};
  return {
    cacheBytes: Number(r.cacheBytes) || 0,
    cacheFiles: Number(r.cacheFiles) || 0,
    dataBytes: Number(r.dataBytes) || 0,
    dataFiles: Number(r.dataFiles) || 0,
  };
});

// 見比べの 2 本。which = 'preview'（お試しの元と高画質化したもの）/ 'result'（元のファイルと出来上がり）。
// 左が元・右が高画質化したもの。offset は右の t 秒に合わせる左の位置のずれ（syncOffset）
app.ext.provide('videoEnhance.compare', function (params) {
  var id = mediaIdOf(params);
  var which = params && params.which;
  var dir = frameDir(id);
  if (which === 'preview') {
    if (!app.thumb.fileExists(id, PREVIEW_OUT) || !app.thumb.fileExists(id, PREVIEW_SRC)) throw codeError('preview_missing');
    var ls = videoStartOf(ffprobe(dir + '\\' + PREVIEW_SRC));
    var rs = videoStartOf(ffprobe(dir + '\\' + PREVIEW_OUT));
    // お試しの高画質化したものには音声が無い（区間の mp4 は映像だけ）ので、音は元から出す
    return { left: { kind: 'file', name: PREVIEW_SRC }, right: { kind: 'file', name: PREVIEW_OUT }, offset: syncOffset(ls, rs), audio: 'left' };
  }
  if (which === 'result') {
    var it = getItem(id);
    if (!it || it.state !== 'done' || !app.thumb.fileExists(id, outName(itemTag(it)))) throw codeError('result_missing');
    var right = { kind: 'file', name: outName(itemTag(it)) };
    // 前に見比べ用に写した元があれば、それを左に（元はこの画面で再生できなかった）
    var rec = compareSrcReady(id);
    if (rec) {
      return { left: { kind: 'file', name: COMPARE_SRC, v: rec.at }, right: right, offset: resultOffset(id, dir + '\\' + COMPARE_SRC), audio: 'right', doneAt: it.doneAt || null };
    }
    return { left: { kind: 'original' }, right: right, offset: resultOffset(id, app.media.getFilePath(id).path), audio: 'right', doneAt: it.doneAt || null };
  }
  throw new Error('which must be preview or result');
});

// 元がこの画面で再生できなかった見比べで、見比べ用に写した元を作る（作り済み・作っている途中ならそのまま）。返すのは status と同じ形
app.ext.provide('videoEnhance.compareSrc.start', function (params) {
  var id = mediaIdOf(params);
  var st = compareSrcStatus(id);
  if (st.state === 'building' || st.state === 'ready') return st;
  startCompareSrc(id);
  return compareSrcStatus(id);
});
// { state: 'none' | 'building'（pct: 0〜1）| 'ready'（left・offset）| 'error'（error）}
app.ext.provide('videoEnhance.compareSrc.status', function (params) { return compareSrcStatus(mediaIdOf(params)); });

// ── モデルと ONNX Runtime（ページから。中身は Native）──────────────────
app.ext.provide('videoEnhance.models.list', function () { return nativeCall('models/list') || []; });
app.ext.provide('videoEnhance.models.download', function (params) {
  var id = params && params.id;
  if (!isNonEmptyString(id)) throw new Error('id is required');
  return nativeCall('models/download', { id: id });
});
// 「参照…」: 記述の .json と、書いてある .onnx（利用者がダイアログで選んだパス）
app.ext.provide('videoEnhance.models.import', function (params) {
  var paths = ((params && params.paths) || []).filter(isNonEmptyString);
  if (paths.length === 0) throw new Error('paths is required');
  return nativeCall('models/import', { paths: paths });
});
app.ext.provide('videoEnhance.models.remove', function (params) {
  var id = params && params.id;
  if (!isNonEmptyString(id)) throw new Error('id is required');
  return nativeCall('models/remove', { id: id });
});
app.ext.provide('videoEnhance.runtime.status', function () { return runtimeStatus(); });
// stack: 'directml' / 'tensorrt'（画面のボタン）。無ければ今の設定で読むはずの組
app.ext.provide('videoEnhance.runtime.download', function (params) {
  var stack = params && params.stack;
  if (stack !== undefined && stack !== 'directml' && stack !== 'tensorrt') throw codeError('invalid_stack', String(stack));
  var args = { provider: providerSetting() };
  if (stack) args.stack = stack;
  return nativeCall('runtime/download', args);
});

// ── 右クリック → 今の設定で列に入れる（未開始）──────────────────────────
// 送る前に尋ねる画面は出さない（設定は専用の画面の左の欄で決めておく。ユーザーと決めた）。始めるのは画面の「開始」
// （送っただけで重い処理を始めない。ユーザーと決めた）。入れた件数と飛ばした件数を知らせる
function sendToQueue(mediaIds) {
  var ids = (mediaIds || []).filter(isNonEmptyString);
  if (ids.length === 0) return;
  var info = currentInfo();
  var r;
  try {
    r = enqueue(ids, info.settings);
  } catch (e) {
    app.notify.post({ type: 'error', title: t('videoEnhance.notify.title'), body: t('videoEnhance.notify.sendFailed', { error: errText(e) }) });
    return;
  }
  var body = r.added > 0 ? t('videoEnhance.notify.sent', { added: r.added, summary: info.summary }) : t('videoEnhance.notify.sentNone');
  if (r.skipped > 0) body += ' ' + t('videoEnhance.notify.sentSkipped', { skipped: r.skipped });
  app.notify.post({ type: r.added > 0 ? 'success' : 'info', title: t('videoEnhance.notify.title'), body: body });
}

app.hooks.register('app-started', function () {
  // 起動し直した（か入れ直した）: 実行中だったものを待ちに戻して続きから。
  // この台本の中で動いているもの（cur）があれば、実行中の記録は本物なので戻さない
  if (!cur) saveQueue(restoreQueue(load('queue_v1', [])));
  // アイコンパネルから専用の画面（今の設定・プリセット・待ちの列・見比べ・モデル）を開く
  app.ui.registerNavItem({
    id: 'video-enhance',
    icon: '<rect x="3" y="5" width="14" height="14" rx="2" stroke="currentColor" stroke-width="1.5" fill="none"/>' +
      '<path d="M17 10l4-2.5v9L17 14" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" fill="none"/>' +
      '<path d="M10 8.5l.9 2.1 2.1.9-2.1.9-.9 2.1-.9-2.1-2.1-.9 2.1-.9z" fill="currentColor"/>',
    tooltip: t('videoEnhance.nav.tooltip'),
    page: PAGE_MAIN,
  });
  app.ui.addContextMenuItem({
    label: t('videoEnhance.menu.send'),
    actionHook: 'video-enhance:send',
    batchActionHook: 'video-enhance:send-batch',
    mediaType: 'video',
    sortOrder: 61,
  });
  pump();
});
app.hooks.register('video-enhance:send', function (p) { sendToQueue([p && p.mediaId]); });
app.hooks.register('video-enhance:send-batch', function (p) { sendToQueue((p && p.mediaIds) || []); });
