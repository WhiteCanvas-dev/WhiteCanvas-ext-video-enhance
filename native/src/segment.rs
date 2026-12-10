// 区間 1 つの処理。
//
// JS（Task 6）が `segment/start` を呼ぶと、ここが名前付きパイプを 2 本作って返し、JS はその名前を
// デコードの ffmpeg（生の RGB24 を `-in` に書く）とエンコードの ffmpeg（`-out` から読む）に渡す。
// 読む・推論・書くは別々のスレッドで、間は数コマの有限のキュー（4K のコマは 1 枚 25MB あるので溜めない）。
// エラー・取り消しでは両方のパイプを閉じ、両側の ffmpeg を終わらせる。

use crate::infer::{mix, resize_to, Interpolator, RgbFrame, Upscaler};
use crate::models::{self, Io, Kind, ModelDesc};
use crate::pipe::{CancelEvent, Dir, PipeServer, CANCELED};
use crate::runtime;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// パイプの名前の頭。本体の `is_own_pipe` は `\\.\pipe\wc-<Extension の ID>~` の後ろを 64 文字まで通す
/// （区切りは ID に使えない `~`。`-` だと ID の頭が同じ別の Extension と名前が重なる）
const PIPE_PREFIX: &str = r"\\.\pipe\wc-video-enhance~";
/// key の長さの上限（後ろに `-out` を足しても 64 文字に収まる）
const KEY_MAX: usize = 60;
/// スレッドの間のキューの長さ（コマ）
const QUEUE: usize = 3;
/// ffmpeg がつなぐのを待つ時間。JS が起動に失敗したまま待ち続けないため
const CONNECT_TIMEOUT: Duration = Duration::from_secs(120);
/// 終わった区間の状態を覚えておく時間
const KEEP_FINISHED: Duration = Duration::from_secs(600);

// ── 純粋な関数 ─────────────────────────────────────────────────────────

/// 出力の大きさ。高さ = min(max_h, src_h × scale)、幅は比率どおり。どちらも偶数（yuv420p で詰められる）。
/// 元の高さが max_h 以上なら高画質化しない（`too_large`）
pub fn out_size(src_w: u32, src_h: u32, scale: u32, max_h: u32) -> Result<(u32, u32), &'static str> {
    if src_w == 0 || src_h == 0 || scale == 0 || max_h == 0 {
        return Err("invalid_size");
    }
    if src_h >= max_h {
        return Err("too_large");
    }
    let h = (max_h as u64).min(src_h as u64 * scale as u64);
    // 高さは max_h を超えないよう切り捨てで偶数に
    let h = ((h & !1).max(2)) as u32;
    let w = src_w as f64 * h as f64 / src_h as f64;
    let w = (((w / 2.0).round() * 2.0) as u32).max(2);
    Ok((w, h))
}

/// 出力するコマの並び（入力の番号で表す）
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutFrame {
    /// 入力の i を高画質化したもの
    Source(usize),
    /// i と i+1 の間の t（0〜1）の位置を補間したもの
    Mid(usize, f32),
    /// i をもう 1 回（場面の切り替わり・動画の最後。コマ数を元 × 倍数に保つ）
    Dup(usize),
}

/// 出力した Source(i) の後ろに続けるもの。`has_next` = 入力に i+1 がある（skipTail の分も含む）
fn after_source(i: usize, has_next: bool, cut: bool, factor: u32) -> Vec<OutFrame> {
    (1..factor.max(1))
        .map(|k| if has_next && !cut { OutFrame::Mid(i, k as f32 / factor as f32) } else { OutFrame::Dup(i) })
        .collect()
}

/// 区間の出力の並び。出すのは skip_head..frames-skip_tail の入力。`cuts` の i は i と i+1 の間の切り替わり
pub fn plan_output(frames: usize, skip_head: usize, skip_tail: usize, factor: u32, cuts: &[usize]) -> Vec<OutFrame> {
    let mut out = Vec::new();
    for i in skip_head..frames.saturating_sub(skip_tail) {
        out.push(OutFrame::Source(i));
        out.extend(after_source(i, i + 1 < frames, cuts.contains(&i), factor));
    }
    out
}

/// 場面の切り替わりを見る格子（横 × 縦）と、明るさの平均の差（0〜255）の閾値
const CUT_GRID: (u32, u32) = (16, 9);
const CUT_THRESHOLD: f32 = 40.0;

fn luma_grid(f: &RgbFrame) -> Vec<f32> {
    let (gw, gh) = CUT_GRID;
    let mut out = Vec::with_capacity((gw * gh) as usize);
    for gy in 0..gh {
        let y0 = gy * f.height / gh;
        let y1 = ((gy + 1) * f.height / gh).max(y0 + 1).min(f.height);
        for gx in 0..gw {
            let x0 = gx * f.width / gw;
            let x1 = ((gx + 1) * f.width / gw).max(x0 + 1).min(f.width);
            let (mut sum, mut n) = (0f32, 0f32);
            for y in y0..y1 {
                let row = (y * f.width) as usize;
                for x in x0..x1 {
                    let i = (row + x as usize) * 3;
                    sum += 0.299 * f.data[i] as f32 + 0.587 * f.data[i + 1] as f32 + 0.114 * f.data[i + 2] as f32;
                    n += 1.0;
                }
            }
            out.push(if n > 0.0 { sum / n } else { 0.0 });
        }
    }
    out
}

/// 2 コマの間で場面が切り替わったか（縮めた明るさの平均の差が閾値を超える）。
/// 切り替わりの間を補間すると 2 つの場面が溶け合った絵になるので、そこは補間しない
pub fn is_cut(a: &RgbFrame, b: &RgbFrame) -> bool {
    if (a.width, a.height) != (b.width, b.height) || a.width == 0 || a.height == 0 {
        return true;
    }
    let (ga, gb) = (luma_grid(a), luma_grid(b));
    let diff: f32 = ga.iter().zip(&gb).map(|(x, y)| (x - y).abs()).sum::<f32>() / ga.len() as f32;
    diff > CUT_THRESHOLD
}

/// key からパイプの名前（入力, 出力）。key は `[A-Za-z0-9_-]` で 60 文字まで
pub fn pipe_names(key: &str) -> Result<(String, String), String> {
    if key.is_empty() || key.len() > KEY_MAX || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err(format!("segment_key: {key}"));
    }
    Ok((format!("{PIPE_PREFIX}{key}-in"), format!("{PIPE_PREFIX}{key}-out")))
}

// ── コマの流れ（パイプ・モデルから切り離して試せるようにした中身） ─────────

pub(crate) struct StreamPlan {
    pub frames: usize,
    pub skip_head: usize,
    pub skip_tail: usize,
    pub factor: u32,
    /// 拡大の窓の半径（`video` のモデルの窓の大きさ / 2。`frame` だけなら 0）
    pub radius: usize,
}

/// 拡大したコマ 1 つ分の、あとで出すもの。前のコマとの間の補間（`between`）は、次のコマの拡大と同時に作る（T366）
struct Pending {
    /// 前に出したコマ（番号, 拡大したコマ）と、その間で場面が切り替わったか
    between: Option<(usize, Arc<RgbFrame>, bool)>,
    u: Arc<RgbFrame>,
    /// u そのものを出すか（出す範囲の外 = 補間のためだけに拡大したコマなら出さない）
    emit_u: bool,
}

/// `p` の前のコマとの間に入れるコマ（補間か、切り替わりなら前のコマのくり返し）
fn between_frames(
    p: &Pending,
    factor: u32,
    interp: &mut impl FnMut(&RgbFrame, &RgbFrame, f32) -> Result<RgbFrame, String>,
) -> Result<Vec<Arc<RgbFrame>>, String> {
    let Some((i, pu, cut)) = &p.between else { return Ok(Vec::new()) };
    after_source(*i, true, *cut, factor)
        .into_iter()
        .map(|of| match of {
            OutFrame::Mid(_, t) => Ok(Arc::new(interp(pu, &p.u, t)?)),
            _ => Ok(pu.clone()),
        })
        .collect()
}

/// 入力を順に受け、窓（半径 `radius`。区間の端は端のコマをくり返す）を `enhance` に渡し、
/// 出力を `plan_output` と同じ並びで `emit` する。補間は高画質化したコマどうしで行うので、1 コマ先まで拡大しておく。
/// `next_input` が None を返したら入力の終わり（デコードが告げた数より少なくてもよい = 動画の終わり）。
/// 拡大（`enhance`）と、1 つ前のコマとの補間（`interp`）は別のスレッドで同時に動かす。どちらも GPU を使うが、
/// 片方が CPU の作業（貼り合わせ・色の変換）をしている間にもう片方が GPU を使えるので、GPU が待たない（T366）。
/// 出す順は変えない
pub(crate) fn run_stream(
    p: &StreamPlan,
    mut next_input: impl FnMut() -> Result<Option<RgbFrame>, String>,
    mut enhance: impl FnMut(&[&RgbFrame]) -> Result<RgbFrame, String>,
    mut interp: impl FnMut(&RgbFrame, &RgbFrame, f32) -> Result<RgbFrame, String> + Send,
    mut emit: impl FnMut(Arc<RgbFrame>) -> Result<(), String>,
    canceled: impl Fn() -> bool,
) -> Result<(), String> {
    let r = p.radius;
    // 出すのは skip_head..out_end。補間するなら out_end（skipTail の最初）も拡大する（境目の間のコマ用）
    let out_end = p.frames.saturating_sub(p.skip_tail);
    let up_end = if p.factor > 1 { (out_end + 1).min(p.frames) } else { out_end };
    let mut buf: VecDeque<RgbFrame> = VecDeque::new();
    let mut buf_start = 0usize;
    let mut n_read = 0usize;
    let mut eof = false;
    let mut next_up = p.skip_head;
    // 出力した最後の Source（番号, 拡大したコマ）。後ろの補間を次のコマの拡大を待って決める
    let mut prev: Option<(usize, Arc<RgbFrame>)> = None;
    // 拡大は済んだが、まだ出していないもの（間のコマを次の拡大と同時に作る）
    let mut pending: Option<Pending> = None;
    let flush = |q: Pending, mids: Vec<Arc<RgbFrame>>, emit: &mut dyn FnMut(Arc<RgbFrame>) -> Result<(), String>| -> Result<(), String> {
        for m in mids {
            emit(m)?;
        }
        if q.emit_u {
            emit(q.u)?;
        }
        Ok(())
    };

    loop {
        while next_up < up_end && next_up < n_read && (eof || next_up + r < n_read) {
            if canceled() {
                return Err(CANCELED.into());
            }
            let j = next_up;
            let last = n_read - 1;
            let window: Vec<&RgbFrame> = (j as isize - r as isize..=(j + r) as isize)
                .map(|k| &buf[(k.clamp(0, last as isize) as usize) - buf_start])
                .collect();
            let cut = prev.as_ref().map(|(i, _)| is_cut(&buf[i - buf_start], &buf[j - buf_start]));
            let u = match pending.take() {
                // 前のコマの間のコマを、このコマの拡大と同時に作る
                Some(q) => {
                    let factor = p.factor;
                    let interp = &mut interp;
                    let (u, mids) = std::thread::scope(|s| {
                        let h = s.spawn(|| between_frames(&q, factor, interp));
                        let u = enhance(&window);
                        (u, h.join().unwrap_or_else(|_| Err("thread_panic: interp".into())))
                    });
                    flush(q, mids?, &mut emit)?;
                    u?
                }
                None => enhance(&window)?,
            };
            let u = Arc::new(u);
            let between = prev.take().map(|(i, pu)| (i, pu, cut.unwrap_or(true)));
            if j < out_end {
                prev = Some((j, u.clone()));
            }
            let q = Pending { between, u, emit_u: j < out_end };
            if p.factor > 1 {
                pending = Some(q);
            } else {
                // 補間しないなら同時に動かすものが無いので、すぐ出す（次の入力を待たずに出す = 今までと同じ）
                flush(q, Vec::new(), &mut emit)?;
            }
            next_up += 1;
            // 窓と、切り替わりの判定（1 つ前のコマ）に使う分だけ残す
            let keep_from = next_up.saturating_sub(r.max(1));
            while buf_start < keep_from && !buf.is_empty() {
                buf.pop_front();
                buf_start += 1;
            }
        }
        if eof {
            break;
        }
        match next_input()? {
            Some(f) => {
                // どの窓にも入らない後ろのコマ（番号 >= up_end + r）はため込まず、数えるだけ
                if n_read < up_end + r {
                    buf.push_back(f);
                }
                n_read += 1;
                let keep_from = next_up.saturating_sub(r.max(1));
                while buf_start < keep_from && !buf.is_empty() {
                    buf.pop_front();
                    buf_start += 1;
                }
            }
            None => eof = true,
        }
    }
    if let Some(q) = pending.take() {
        let mids = between_frames(&q, p.factor, &mut interp)?;
        flush(q, mids, &mut emit)?;
    }
    // 入力の最後のコマ（動画の終わり）の後ろは、同じコマをくり返してコマ数を保つ
    if let Some((i, pu)) = prev.take() {
        for _ in after_source(i, false, false, p.factor) {
            emit(pu.clone())?;
        }
    }
    Ok(())
}

// ── 区間の状態 ─────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpscaleReq {
    pub models: Vec<String>,
    pub weights: Vec<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InterpolateReq {
    pub model: String,
    pub factor: u32,
}

/// `segment/start` の引数（プランの「Native の JSON-RPC」）
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SegmentRequest {
    pub key: String,
    pub src_width: u32,
    pub src_height: u32,
    pub fps: f64,
    pub frames: usize,
    #[serde(default)]
    pub skip_head: usize,
    #[serde(default)]
    pub skip_tail: usize,
    pub upscale: UpscaleReq,
    pub max_height: u32,
    pub interpolate: Option<InterpolateReq>,
    /// 設定「動かし方」（auto / directml / tensorrt）。無ければ自動
    #[serde(default)]
    pub provider: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Running,
    Done,
    Error,
    Canceled,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            State::Running => "running",
            State::Done => "done",
            State::Error => "error",
            State::Canceled => "canceled",
        }
    }
}

struct Inner {
    state: State,
    error: Option<String>,
    cancel_requested: bool,
    finished_at: Option<Instant>,
    provider: Option<&'static str>,
}

struct Segment {
    cancel: Arc<CancelEvent>,
    frames_in: AtomicU64,
    frames_out: AtomicU64,
    inner: Mutex<Inner>,
}

impl Segment {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // 中身は数個の値だけで、途中で panic しても壊れた状態にはならないので毒は無視する
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 最初のエラーを覚えて全部のスレッドを止める（取り消しの後に起きた「canceled」は覚えない）
    fn fail(&self, e: String) {
        {
            let mut g = self.lock();
            if g.error.is_none() && !g.cancel_requested && e != CANCELED {
                eprintln!("[video-enhance] segment error: {e}");
                g.error = Some(e);
            }
        }
        self.cancel.fire();
    }

    fn finish(&self) {
        let mut g = self.lock();
        g.state = if g.error.is_some() {
            State::Error
        } else if g.cancel_requested {
            State::Canceled
        } else {
            State::Done
        };
        g.finished_at = Some(Instant::now());
    }

    fn status_json(&self) -> Value {
        let g = self.lock();
        json!({
            "state": g.state.as_str(),
            "framesIn": self.frames_in.load(Ordering::SeqCst),
            "framesOut": self.frames_out.load(Ordering::SeqCst),
            "error": g.error,
            "provider": g.provider,
            // TensorRT のエンジンをキャッシュに無いので組み立てている最中（最初のコマを出す前だけ。数分かかることがある）
            "building": runtime::building() && g.state == State::Running && self.frames_out.load(Ordering::SeqCst) == 0,
        })
    }
}

fn registry() -> &'static Mutex<HashMap<String, Arc<Segment>>> {
    static R: OnceLock<Mutex<HashMap<String, Arc<Segment>>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_registry<T>(f: impl FnOnce(&mut HashMap<String, Arc<Segment>>) -> T) -> T {
    let mut g = registry().lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|_, s| s.lock().finished_at.is_none_or(|t| t.elapsed() < KEEP_FINISHED));
    f(&mut g)
}

// ── 準備（引数を確かめる） ──────────────────────────────────────────────

struct Prepared {
    upscalers: Vec<ModelDesc>,
    weights: Vec<f32>,
    interpolator: Option<ModelDesc>,
    factor: u32,
    out_w: u32,
    out_h: u32,
    radius: usize,
    src_w: u32,
    src_h: u32,
}

fn find_model(data_dir: &Path, id: &str) -> Result<ModelDesc, String> {
    models::find(data_dir, id).map(|(d, _)| d).ok_or_else(|| format!("model_unknown: {id}"))
}

fn prepare(data_dir: &Path, req: &SegmentRequest) -> Result<Prepared, String> {
    pipe_names(&req.key)?;
    if req.src_width == 0 || req.src_height == 0 || req.src_width > 16384 || req.src_height > 16384 {
        return Err(format!("segment_size: {}x{}", req.src_width, req.src_height));
    }
    if !req.fps.is_finite() || req.fps <= 0.0 {
        return Err(format!("segment_fps: {}", req.fps));
    }
    if req.frames == 0 || req.skip_head + req.skip_tail >= req.frames {
        return Err(format!("segment_frames: frames {} / skipHead {} / skipTail {}", req.frames, req.skip_head, req.skip_tail));
    }
    let n = req.upscale.models.len();
    if !(1..=2).contains(&n) {
        return Err(format!("segment_models: {n}（1 つか 2 つ）"));
    }
    let w = &req.upscale.weights;
    if w.len() != n || w.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0) || (w.iter().sum::<f32>() - 1.0).abs() > 0.01 {
        return Err(format!("segment_weights: {w:?}"));
    }
    let mut upscalers = Vec::with_capacity(n);
    for id in &req.upscale.models {
        let d = find_model(data_dir, id)?;
        if !matches!(d.kind, Kind::Frame | Kind::Video) {
            return Err(format!("model_not_upscaler: {id}"));
        }
        upscalers.push(d);
    }
    // 2 つの出力を混ぜるので倍率をそろえる（違う倍率を同じ大きさに縮めて混ぜると、片方だけぼける）
    let scale = upscalers[0].scale;
    if upscalers.iter().any(|d| d.scale != scale) {
        return Err("segment_models_scale_mismatch".into());
    }
    let (interpolator, factor) = match &req.interpolate {
        None => (None, 1),
        Some(ip) => {
            if !(2..=4).contains(&ip.factor) {
                return Err(format!("segment_factor: {}", ip.factor));
            }
            let d = find_model(data_dir, &ip.model)?;
            if d.kind != Kind::Interpolate {
                return Err(format!("model_not_interpolator: {}", ip.model));
            }
            (Some(d), ip.factor)
        }
    };
    let (out_w, out_h) = out_size(req.src_width, req.src_height, scale, req.max_height).map_err(str::to_string)?;
    let radius = upscalers.iter().map(|d| if d.kind == Kind::Video { d.frames as usize / 2 } else { 0 }).max().unwrap_or(0);
    Ok(Prepared { upscalers, weights: w.clone(), interpolator, factor, out_w, out_h, radius, src_w: req.src_width, src_h: req.src_height })
}

// ── JSON-RPC ───────────────────────────────────────────────────────────

/// `segment/start`。パイプを 2 本作ってから返す（ffmpeg は返したあとにつなぐ）
pub fn start(data_dir: &Path, req: SegmentRequest) -> Result<Value, String> {
    let prep = prepare(data_dir, &req)?;
    let (name_in, name_out) = pipe_names(&req.key)?;
    with_registry(|reg| {
        if reg.get(&req.key).is_some_and(|s| s.lock().state == State::Running) {
            return Err(format!("segment_running: {}", req.key));
        }
        let cancel = CancelEvent::new()?;
        let pin = PipeServer::create(&name_in, Dir::In, cancel.clone())?;
        let pout = PipeServer::create(&name_out, Dir::Out, cancel.clone())?;
        let seg = Arc::new(Segment {
            cancel,
            frames_in: AtomicU64::new(0),
            frames_out: AtomicU64::new(0),
            inner: Mutex::new(Inner { state: State::Running, error: None, cancel_requested: false, finished_at: None, provider: None }),
        });
        let out_frames = plan_output(req.frames, req.skip_head, req.skip_tail, prep.factor, &[]).len();
        let result = json!({
            "pipeIn": name_in,
            "pipeOut": name_out,
            "outWidth": prep.out_w,
            "outHeight": prep.out_h,
            "outFps": req.fps * prep.factor as f64,
            "outFrames": out_frames,
        });
        spawn(seg.clone(), data_dir.to_path_buf(), &req, prep, pin, pout)?;
        reg.insert(req.key.clone(), seg);
        Ok(result)
    })
}

pub fn status(key: &str) -> Result<Value, String> {
    with_registry(|reg| reg.get(key).map(|s| s.status_json()).ok_or_else(|| format!("segment_unknown: {key}")))
}

/// 動いている区間を取り消す。知らない key・終わったものは ok: false
pub fn cancel(key: &str) -> Value {
    let seg = with_registry(|reg| reg.get(key).cloned());
    let ok = match seg {
        Some(s) => {
            let running = {
                let mut g = s.lock();
                let running = g.state == State::Running;
                if running {
                    g.cancel_requested = true;
                }
                running
            };
            if running {
                s.cancel.fire();
            }
            running
        }
        None => false,
    };
    json!({ "ok": ok })
}

// ── スレッド ───────────────────────────────────────────────────────────

fn spawn_named(name: &str, f: impl FnOnce() + Send + 'static) -> Result<std::thread::JoinHandle<()>, String> {
    std::thread::Builder::new().name(name.to_string()).spawn(f).map_err(|e| format!("thread_spawn: {e}"))
}

fn spawn(seg: Arc<Segment>, data_dir: PathBuf, req: &SegmentRequest, prep: Prepared, pin: PipeServer, pout: PipeServer) -> Result<(), String> {
    let frame_bytes = req.src_width as usize * req.src_height as usize * 3;
    let (src_w, src_h, frames) = (req.src_width, req.src_height, req.frames);
    let plan = StreamPlan { frames: req.frames, skip_head: req.skip_head, skip_tail: req.skip_tail, factor: prep.factor, radius: prep.radius };
    let (tx_in, rx_in) = sync_channel::<RgbFrame>(QUEUE);
    let (tx_out, rx_out) = sync_channel::<Arc<RgbFrame>>(QUEUE);

    let s = seg.clone();
    let reader = spawn_named("ve-read", move || {
        let mut tx = Some(tx_in);
        if let Err(e) = read_loop(&s, &pin, &mut tx, frame_bytes, src_w, src_h, frames) {
            s.fail(e);
        }
        // fail のあとに手放す（推論の側が先に「入力の終わり」と取り違えないように）
        drop(tx);
    })?;
    let s = seg.clone();
    let infer = spawn_named("ve-infer", move || {
        let tx = tx_out;
        if let Err(e) = infer_loop(&s, &data_dir, prep, &plan, &rx_in, &tx) {
            s.fail(e);
        }
        drop(tx);
        // 推論が先に終わっても、読む側が送れずに待ち続けないよう、残りを受けて捨てる
        while rx_in.recv().is_ok() {}
    })?;
    let s = seg.clone();
    let writer = spawn_named("ve-write", move || {
        if let Err(e) = write_loop(&s, &pout, &rx_out) {
            s.fail(e);
        }
        // pout はここで落ちて閉じる（エンコードの ffmpeg は EOF で終わる）
    })?;
    spawn_named("ve-segment", move || {
        for (name, h) in [("read", reader), ("infer", infer), ("write", writer)] {
            if h.join().is_err() {
                seg.fail(format!("thread_panic: {name}"));
            }
        }
        seg.finish();
    })?;
    Ok(())
}

fn read_loop(
    seg: &Segment,
    pin: &PipeServer,
    tx: &mut Option<SyncSender<RgbFrame>>,
    frame_bytes: usize,
    w: u32,
    h: u32,
    frames: usize,
) -> Result<(), String> {
    pin.connect(CONNECT_TIMEOUT)?;
    let mut count = 0usize;
    loop {
        let mut buf = vec![0u8; frame_bytes];
        if !pin.read_exact(&mut buf)? {
            return Ok(());
        }
        count += 1;
        if count > frames {
            // 告げた数より多く来た分は使わない。読まずに閉じるとデコードの ffmpeg がエラーで終わるので読み捨てる
            continue;
        }
        seg.frames_in.fetch_add(1, Ordering::SeqCst);
        let sender = tx.as_ref().ok_or(CANCELED)?;
        sender.send(RgbFrame { width: w, height: h, data: buf }).map_err(|_| CANCELED.to_string())?;
        if count == frames {
            // 入力の終わりを推論の側に伝え、最後のコマの窓を待たせない
            *tx = None;
        }
    }
}

fn infer_loop(
    seg: &Segment,
    data_dir: &Path,
    prep: Prepared,
    plan: &StreamPlan,
    rx: &Receiver<RgbFrame>,
    tx: &SyncSender<Arc<RgbFrame>>,
) -> Result<(), String> {
    let needs_ort = prep.upscalers.iter().any(|d| d.io != Io::BuiltinNearest) || prep.interpolator.is_some();
    if needs_ort {
        // 無ければここで取ってくる（取ってくることは利用者が事前に了承している。プランの Task 4・9）
        runtime::ensure_runtime(data_dir)?;
    }
    let (sw, sh, ow, oh) = (prep.src_w, prep.src_h, prep.out_w, prep.out_h);
    let mut ups: Vec<Upscaler> = prep.upscalers.iter().map(|d| Upscaler::new(d, data_dir, sw, sh)).collect::<Result<_, _>>()?;
    // 補間は出力の大きさのコマで動かす（run_stream が縮めたあとのコマを渡す）
    let mut interpolator = prep.interpolator.as_ref().map(|d| Interpolator::new(d, data_dir, ow, oh)).transpose()?;
    let provider = ups
        .iter()
        .find_map(|u| u.provider())
        .or_else(|| interpolator.as_ref().map(|i| i.provider()))
        .map(|p| p.as_str());
    seg.lock().provider = provider;

    let (out_w, out_h, weights, r) = (prep.out_w, prep.out_h, prep.weights, plan.radius);
    run_stream(
        plan,
        || match rx.recv() {
            Ok(f) => Ok(Some(f)),
            // 読む側が手放した: 取り消し・エラーなら止まり、そうでなければ入力の終わり
            Err(_) if seg.cancel.is_set() => Err(CANCELED.into()),
            Err(_) => Ok(None),
        },
        |window: &[&RgbFrame]| {
            let mut outs = Vec::with_capacity(ups.len());
            for u in ups.iter_mut() {
                // モデルごとの窓は、共通の窓（半径 r）の真ん中から取る
                let half = u.window() as usize / 2;
                let o = u.run(&window[r - half..=r + half])?;
                outs.push(if (o.width, o.height) == (out_w, out_h) { o } else { resize_to(&o, out_w, out_h)? });
            }
            match outs.as_slice() {
                // 1 つなら写さずに返す
                [_] => Ok(outs.pop().ok_or("segment_models")?),
                [a, b] => mix(a, b, weights[0]),
                _ => Err("segment_models".into()),
            }
        },
        |a: &RgbFrame, b: &RgbFrame, t: f32| match interpolator.as_mut() {
            Some(ip) => ip.mid(a, b, t),
            // factor が 1 なら呼ばれない
            None => Err("interpolator_missing".into()),
        },
        |f| tx.send(f).map_err(|_| CANCELED.to_string()),
        || seg.cancel.is_set(),
    )
}

fn write_loop(seg: &Segment, pout: &PipeServer, rx: &Receiver<Arc<RgbFrame>>) -> Result<(), String> {
    pout.connect(CONNECT_TIMEOUT)?;
    loop {
        // 推論が 1 コマに時間をかけている間に取り消されても、すぐ閉じられるように間隔を切って待つ
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(f) => {
                pout.write_all(&f.data)?;
                seg.frames_out.fetch_add(1, Ordering::SeqCst);
            }
            Err(RecvTimeoutError::Timeout) => {
                if seg.cancel.is_set() {
                    return Err(CANCELED.into());
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                if seg.cancel.is_set() {
                    return Err(CANCELED.into());
                }
                return pout.flush();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::RgbFrame;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    #[test]
    fn out_size_cases() {
        assert_eq!(out_size(640, 480, 4, 1080), Ok((1440, 1080)));
        assert_eq!(out_size(1920, 1080, 4, 1080), Err("too_large"));
        let (w, h) = out_size(853, 480, 4, 1080).unwrap();
        assert_eq!(h, 1080);
        assert_eq!(w % 2, 0);
        assert_eq!(w, 1920);
        // 倍率が小さければ高さは src × scale まで
        assert_eq!(out_size(320, 240, 2, 1080), Ok((640, 480)));
    }

    #[test]
    fn plan_with_skips_and_interpolation() {
        let p = plan_output(10, 2, 1, 2, &[]);
        let sources: Vec<usize> = p.iter().filter_map(|o| if let OutFrame::Source(i) = o { Some(*i) } else { None }).collect();
        assert_eq!(sources, (2..=8).collect::<Vec<_>>());
        // 8 の後ろの 9 は skipTail だが入力にあるので、境目の間のコマもこの区間が作る
        let mids: Vec<(usize, f32)> = p.iter().filter_map(|o| if let OutFrame::Mid(i, t) = o { Some((*i, *t)) } else { None }).collect();
        assert_eq!(mids.len(), 7);
        assert!(mids.iter().all(|&(_, t)| (t - 0.5).abs() < 1e-6));
        assert_eq!(p[0], OutFrame::Source(2));
        assert_eq!(p[1], OutFrame::Mid(2, 0.5));
        assert!(!p.iter().any(|o| matches!(o, OutFrame::Dup(_))));

        let p = plan_output(10, 2, 1, 2, &[5]);
        let at = p.iter().position(|o| *o == OutFrame::Source(5)).unwrap();
        assert_eq!(p[at + 1], OutFrame::Dup(5));
        assert_eq!(p[at + 2], OutFrame::Source(6));
    }

    #[test]
    fn plan_at_video_end_duplicates_last() {
        let p = plan_output(4, 0, 0, 2, &[]);
        assert_eq!(
            p,
            vec![
                OutFrame::Source(0),
                OutFrame::Mid(0, 0.5),
                OutFrame::Source(1),
                OutFrame::Mid(1, 0.5),
                OutFrame::Source(2),
                OutFrame::Mid(2, 0.5),
                OutFrame::Source(3),
                OutFrame::Dup(3),
            ]
        );
        // 3 倍は t = 1/3・2/3
        let p = plan_output(2, 0, 0, 3, &[]);
        assert_eq!(p.len(), 6);
        assert_eq!(p[1], OutFrame::Mid(0, 1.0 / 3.0));
        assert_eq!(p[2], OutFrame::Mid(0, 2.0 / 3.0));
        assert_eq!(p[4], OutFrame::Dup(1));
    }

    #[test]
    fn plan_factor_one_is_sources_only() {
        let p = plan_output(10, 2, 1, 1, &[4]);
        assert_eq!(p, (2..=8).map(OutFrame::Source).collect::<Vec<_>>());
    }

    fn solid(w: u32, h: u32, v: u8) -> RgbFrame {
        RgbFrame { width: w, height: h, data: vec![v; (w * h * 3) as usize] }
    }

    fn gradient(w: u32, h: u32, shift: u32) -> RgbFrame {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = (((x + shift) * 255 / w.max(1)) as u8).wrapping_add((y % 7) as u8);
                data.extend_from_slice(&[v, v, v]);
            }
        }
        RgbFrame { width: w, height: h, data }
    }

    #[test]
    fn cut_detection() {
        assert!(!is_cut(&solid(64, 36, 100), &solid(64, 36, 100)));
        assert!(is_cut(&solid(64, 36, 0), &solid(64, 36, 255)));
        // 少し動いただけ（2 画素ずれた）は切り替わりではない
        assert!(!is_cut(&gradient(320, 180, 0), &gradient(320, 180, 2)));
        // 小さいコマでも落ちない
        assert!(!is_cut(&solid(8, 6, 10), &solid(8, 6, 12)));
    }

    #[test]
    fn key_rules() {
        assert!(pipe_names("abc_DEF-1").is_ok());
        let (pin, pout) = pipe_names("k1").unwrap();
        assert_eq!(pin, r"\\.\pipe\wc-video-enhance~k1-in");
        assert_eq!(pout, r"\\.\pipe\wc-video-enhance~k1-out");
        // 本体（is_own_pipe）は `wc-video-enhance~` の後ろを 64 文字までしか通さない。`-out` を足しても収まる長さまで
        let long = "a".repeat(60);
        assert!(pipe_names(&long).is_ok());
        assert!(pipe_names(&"a".repeat(61)).is_err());
        for bad in ["", "a b", "a/b", "a\\b", "..", "a.b", "日本"] {
            assert!(pipe_names(bad).is_err(), "{bad} を通した");
        }
    }

    // ── 流れの中身（パイプ・モデルを差し替える） ──────────────────────────

    struct Recorded {
        windows: Vec<Vec<u8>>,
        out: Vec<Arc<RgbFrame>>,
    }

    /// 1 画素のコマ（値 = 番号 × 10）を流し、拡大は窓の真ん中をそのまま・補間は混ぜる
    fn run_fake(values: &[u8], plan: &StreamPlan) -> Recorded {
        let mut inputs = values.iter().map(|&v| solid(1, 1, v)).collect::<Vec<_>>().into_iter();
        let mut rec = Recorded { windows: Vec::new(), out: Vec::new() };
        let windows = &mut rec.windows;
        let out = &mut rec.out;
        run_stream(
            plan,
            || Ok(inputs.next()),
            |w: &[&RgbFrame]| {
                windows.push(w.iter().map(|f| f.data[0]).collect());
                Ok(w[w.len() / 2].clone())
            },
            |a: &RgbFrame, b: &RgbFrame, t: f32| crate::infer::mix(a, b, 1.0 - t),
            |f: Arc<RgbFrame>| {
                out.push(f);
                Ok(())
            },
            || false,
        )
        .unwrap();
        rec
    }

    #[test]
    fn stream_matches_plan_with_interpolation() {
        let values: Vec<u8> = (0..10).map(|i| i * 10).collect();
        let plan = StreamPlan { frames: 10, skip_head: 2, skip_tail: 1, factor: 2, radius: 0 };
        let rec = run_fake(&values, &plan);
        let got: Vec<u8> = rec.out.iter().map(|f| f.data[0]).collect();
        // 20, 25, 30, ..., 80, 85（8 と 9 の間まで）
        let want: Vec<u8> = (2..=8).flat_map(|i| [i * 10, i * 10 + 5]).collect();
        assert_eq!(got, want);
        assert_eq!(got.len(), plan_output(10, 2, 1, 2, &[]).len());
    }

    #[test]
    fn stream_duplicates_on_cut_and_at_end() {
        // 0〜2 は暗く、3 から明るい（2 と 3 の間で切り替わる）
        let values = [0u8, 0, 0, 255, 255];
        let plan = StreamPlan { frames: 5, skip_head: 0, skip_tail: 0, factor: 2, radius: 0 };
        let rec = run_fake(&values, &plan);
        let got: Vec<u8> = rec.out.iter().map(|f| f.data[0]).collect();
        assert_eq!(got, vec![0, 0, 0, 0, 0, 0, 255, 255, 255, 255]);
        // 切り替わりと最後は同じコマをもう 1 回（作り直さない）
        assert!(Arc::ptr_eq(&rec.out[4], &rec.out[5]));
        assert!(Arc::ptr_eq(&rec.out[8], &rec.out[9]));
    }

    #[test]
    fn stream_windows_use_context_and_clamp_at_edges() {
        let values: Vec<u8> = (0..6).map(|i| i * 10).collect();
        // 窓 3（radius 1）。skipHead 1・skipTail 1 は前後の文脈だけに使う
        let plan = StreamPlan { frames: 6, skip_head: 1, skip_tail: 1, factor: 1, radius: 1 };
        let rec = run_fake(&values, &plan);
        assert_eq!(rec.windows, vec![vec![0, 10, 20], vec![10, 20, 30], vec![20, 30, 40], vec![30, 40, 50]]);
        assert_eq!(rec.out.iter().map(|f| f.data[0]).collect::<Vec<_>>(), vec![10, 20, 30, 40]);
        // 区間の本当の端では端のコマをくり返す
        let plan = StreamPlan { frames: 3, skip_head: 0, skip_tail: 0, factor: 1, radius: 1 };
        let rec = run_fake(&values[..3], &plan);
        assert_eq!(rec.windows, vec![vec![0, 0, 10], vec![0, 10, 20], vec![10, 20, 20]]);
    }

    #[test]
    fn stream_handles_fewer_frames_than_announced() {
        // デコードが 10 と言って 4 で終わった（動画の終わり）: あるだけ出し、最後は複製
        let values: Vec<u8> = (0..4).map(|i| i * 10).collect();
        let plan = StreamPlan { frames: 10, skip_head: 0, skip_tail: 2, factor: 2, radius: 0 };
        let rec = run_fake(&values, &plan);
        assert_eq!(rec.out.iter().map(|f| f.data[0]).collect::<Vec<_>>(), vec![0, 5, 10, 15, 20, 25, 30, 30]);
    }

    // ── 名前付きパイプを通した区間（builtin-nearest。ffmpeg・GPU なし） ──────

    fn temp_data_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wc-ve-seg-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let m = d.join("models").join("dev-nearest");
        std::fs::create_dir_all(&m).unwrap();
        let desc = json!({
            "id": "dev-nearest", "name": "Nearest", "kind": "frame", "scale": 2, "frames": 1,
            "io": "builtin-nearest", "license": "MIT", "dev": true
        });
        std::fs::write(m.join("dev-nearest.json"), desc.to_string()).unwrap();
        d
    }

    fn request(key: &str, frames: usize) -> SegmentRequest {
        serde_json::from_value(json!({
            "key": key, "srcWidth": 8, "srcHeight": 6, "fps": 24.0, "frames": frames,
            "skipHead": 0, "skipTail": 0,
            "upscale": { "models": ["dev-nearest"], "weights": [1.0] },
            "maxHeight": 1080, "interpolate": null
        }))
        .unwrap()
    }

    fn open_pipe(name: &str, write: bool) -> std::fs::File {
        std::fs::OpenOptions::new().read(!write).write(write).open(name).unwrap()
    }

    fn wait_state(key: &str, want: &str) -> serde_json::Value {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            let s = status(key).unwrap();
            if s["state"] == want {
                return s;
            }
            assert!(Instant::now() < until, "{want} にならない: {s}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn frame_bytes(i: u8) -> Vec<u8> {
        (0..8 * 6 * 3).map(|p| (p as u8).wrapping_mul(3).wrapping_add(i * 40)).collect()
    }

    #[test]
    fn nearest_segment_through_pipes() {
        let data = temp_data_dir("nearest");
        let key = format!("t{}-nearest", std::process::id());
        let started = start(&data, request(&key, 4)).unwrap();
        assert_eq!(started["outWidth"], 16);
        assert_eq!(started["outHeight"], 12);
        assert_eq!(started["outFps"], 24.0);
        assert_eq!(started["outFrames"], 4);
        let pin = started["pipeIn"].as_str().unwrap().to_string();
        let pout = started["pipeOut"].as_str().unwrap().to_string();

        let writer = std::thread::spawn(move || {
            let mut f = open_pipe(&pin, true);
            for i in 0..4u8 {
                f.write_all(&frame_bytes(i)).unwrap();
            }
        });
        let mut out = Vec::new();
        open_pipe(&pout, false).read_to_end(&mut out).unwrap();
        writer.join().unwrap();

        assert_eq!(out.len(), 4 * 16 * 12 * 3);
        // 最近傍の 2 倍: 出力 (x, y) = 入力 (x/2, y/2)
        for i in 0..4usize {
            let src = frame_bytes(i as u8);
            let dst = &out[i * 16 * 12 * 3..(i + 1) * 16 * 12 * 3];
            for y in 0..12usize {
                for x in 0..16usize {
                    let s = ((y / 2) * 8 + x / 2) * 3;
                    let d = (y * 16 + x) * 3;
                    assert_eq!(&dst[d..d + 3], &src[s..s + 3]);
                }
            }
        }
        let s = wait_state(&key, "done");
        assert_eq!(s["framesIn"], 4);
        assert_eq!(s["framesOut"], 4);
        assert!(s["error"].is_null());
        // 同じ key が動いている間は断るが、終わったものは置き換えられる
        assert!(start(&data, request(&key, 1)).is_ok());
        assert!(start(&data, request(&key, 1)).is_err());
        assert_eq!(cancel(&key)["ok"], true);
        wait_state(&key, "canceled");
    }

    #[test]
    fn cancel_closes_output_pipe() {
        let data = temp_data_dir("cancel");
        let key = format!("t{}-cancel", std::process::id());
        let started = start(&data, request(&key, 100)).unwrap();
        let pin = started["pipeIn"].as_str().unwrap().to_string();
        let pout = started["pipeOut"].as_str().unwrap().to_string();

        let mut input = open_pipe(&pin, true);
        let mut output = open_pipe(&pout, false);
        input.write_all(&frame_bytes(0)).unwrap();
        input.write_all(&frame_bytes(1)).unwrap();
        // 2 コマ出てくるのを待つ（まだ途中）
        let mut got = vec![0u8; 2 * 16 * 12 * 3];
        output.read_exact(&mut got).unwrap();
        assert_eq!(status(&key).unwrap()["state"], "running");

        assert_eq!(cancel(&key)["ok"], true);
        // 出力のパイプが閉じる（EOF か、壊れたパイプのエラー）
        let mut rest = Vec::new();
        let r = output.read_to_end(&mut rest);
        assert!(r.is_err() || rest.is_empty(), "閉じていない: {r:?} {}", rest.len());
        let s = wait_state(&key, "canceled");
        assert!(s["error"].is_null());
        // 入力の側も閉じている
        let mut failed = false;
        for _ in 0..50 {
            if input.write_all(&frame_bytes(2)).is_err() {
                failed = true;
                break;
            }
        }
        assert!(failed, "入力のパイプが閉じていない");
        // 終わったものをもう一度取り消しても ok: false
        assert_eq!(cancel(&key)["ok"], false);
    }

    #[test]
    fn start_rejects_bad_requests() {
        let data = temp_data_dir("bad");
        let base = |f: &dyn Fn(&mut serde_json::Value)| {
            let mut v = json!({
                "key": format!("t{}-bad", std::process::id()), "srcWidth": 8, "srcHeight": 6, "fps": 24.0, "frames": 4,
                "skipHead": 0, "skipTail": 0,
                "upscale": { "models": ["dev-nearest"], "weights": [1.0] },
                "maxHeight": 1080, "interpolate": null
            });
            f(&mut v);
            start(&data, serde_json::from_value(v).unwrap())
        };
        assert!(base(&|v| v["key"] = json!("a/b")).unwrap_err().starts_with("segment_key"));
        assert!(base(&|v| v["upscale"]["models"] = json!(["nope"])).unwrap_err().starts_with("model_unknown"));
        assert!(base(&|v| v["upscale"]["weights"] = json!([0.5])).unwrap_err().starts_with("segment_weights"));
        assert!(base(&|v| v["upscale"] = json!({ "models": [], "weights": [] })).is_err());
        assert!(base(&|v| {
            v["skipHead"] = json!(2);
            v["skipTail"] = json!(2);
        })
        .unwrap_err()
        .starts_with("segment_frames"));
        assert_eq!(base(&|v| v["maxHeight"] = json!(6)).unwrap_err(), "too_large");
        assert!(base(&|v| v["interpolate"] = json!({ "model": "dev-nearest", "factor": 2 })).unwrap_err().starts_with("model_not_interpolator"));
        assert!(base(&|v| v["fps"] = json!(0)).unwrap_err().starts_with("segment_fps"));
        assert!(status("nobody").is_err());
        assert_eq!(cancel("nobody")["ok"], false);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::infer::{resize_to, Interpolator, RgbFrame, Upscaler};
    use crate::{models, runtime};
    use std::time::Instant;

    /// 区間の流れ（拡大と補間を同時に動かす）を本物のモデルで通し、1 つずつ順に作った場合と同じコマが出るかと、
    /// 元の 1 コマあたりの時間を見る（T366）。852x480 → 4 倍 → 1918x1080 → RIFE で 2 倍。
    /// `VE_DATA_DIR`（モデルとランタイムの置き場）・`VE_PROVIDER`（directml / tensorrt）
    #[test]
    #[ignore]
    fn gpu_stream_matches_sequential_480p() {
        let data = std::env::var_os("VE_DATA_DIR").map(PathBuf::from).expect("VE_DATA_DIR");
        runtime::set_preference(runtime::Pref::parse(std::env::var("VE_PROVIDER").ok().as_deref()));
        runtime::ensure_runtime(&data).expect("ランタイム");
        let desc = |id: &str| models::find(&data, id).expect("記述").0;
        let (w, h, ow, oh, n) = (852u32, 480u32, 1918u32, 1080u32, 12usize);
        let mut up = Upscaler::new(&desc("realesr-general-x4v3"), &data, w, h).expect("Upscaler");
        let mut it = Interpolator::new(&desc("rife-v4"), &data, ow, oh).expect("Interpolator");
        // 少しずつ動く模様（途中で場面を切り替える）
        let src: Vec<RgbFrame> = (0..n as u32)
            .map(|i| {
                let shift = if i < 7 { i * 3 } else { 200 + i };
                let mut data = Vec::with_capacity((w * h * 3) as usize);
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3u32 {
                            data.push((((x + shift) * 255 / w + y * 128 / h + c * 40 + (x * y) % 7) % 256) as u8);
                        }
                    }
                }
                RgbFrame { width: w, height: h, data }
            })
            .collect();
        // 準備（エンジンの読み込み）を外す
        let ua = resize_to(&up.run(&[&src[0]]).unwrap(), ow, oh).unwrap();
        it.mid(&ua, &ua, 0.5).unwrap();

        // 1 つずつ順に作る（直す前と同じ順）
        let plan = StreamPlan { frames: n, skip_head: 0, skip_tail: 0, factor: 2, radius: 0 };
        let mut want: Vec<Arc<RgbFrame>> = Vec::new();
        let t0 = Instant::now();
        let ups: Vec<Arc<RgbFrame>> = src.iter().map(|f| Arc::new(resize_to(&up.run(&[f]).unwrap(), ow, oh).unwrap())).collect();
        for i in 0..n {
            want.push(ups[i].clone());
            if i + 1 < n && !is_cut(&src[i], &src[i + 1]) {
                want.push(Arc::new(it.mid(&ups[i], &ups[i + 1], 0.5).unwrap()));
            } else {
                want.push(ups[i].clone());
            }
        }
        let seq = t0.elapsed();

        // 区間の流れで作る
        let mut got: Vec<Arc<RgbFrame>> = Vec::new();
        let mut inputs = src.clone().into_iter();
        let t1 = Instant::now();
        run_stream(
            &plan,
            || Ok(inputs.next()),
            |win: &[&RgbFrame]| resize_to(&up.run(&[win[0]])?, ow, oh),
            |a: &RgbFrame, b: &RgbFrame, t: f32| it.mid(a, b, t),
            |f| {
                got.push(f);
                Ok(())
            },
            || false,
        )
        .unwrap();
        let par = t1.elapsed();
        eprintln!(
            "[stream] 1 つずつ {:?}/コマ ・ 区間の流れ {:?}/コマ（元のコマ {n} 枚・出力 {} 枚）",
            seq / n as u32,
            par / n as u32,
            got.len()
        );
        assert_eq!(got.len(), want.len());
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.data == w.data, "{k} 枚目が違う");
        }
    }
}
