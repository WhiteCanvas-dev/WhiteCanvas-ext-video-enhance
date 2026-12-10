// 推論の層（タイル分割・合成・モデルごとの入出力の形）。
//
// 区間の流れ（Task 5）はここの `Upscaler` / `Interpolator` / `resize_to` / `mix` だけを使い、
// モデルの入出力の形（`io`）の違いはここで吸収する。

use crate::models::{Io, Kind, ModelDesc};
use crate::runtime::{self, Provider, TrtProfile};
use ort::session::Session;
use rayon::prelude::*;
use std::path::Path;

/// 1 コマ（RGB24 を詰めたもの。`data.len() == width * height * 3`）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbFrame {
    fn check(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 || self.data.len() != (self.width as usize) * (self.height as usize) * 3 {
            return Err(format!("frame_invalid: {}x{} / {} bytes", self.width, self.height, self.data.len()));
        }
        Ok(())
    }
}

/// タイルの重ねる幅（入力の画素）。SR のモデルは端の数画素が崩れるので、重ねて内側を使う
pub const OVERLAP: u32 = 16;

/// 入力の画像の中の矩形
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// 1 軸の (始まり, 長さ)。最後のタイルは端に寄せる（はみ出さず、大きさをそろえる = DirectML が形を作り直さない）
fn axis(len: u32, tile: u32, overlap: u32) -> Vec<(u32, u32)> {
    if tile == 0 || len <= tile {
        return vec![(0, len)];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut s = 0u32;
    loop {
        if s + tile >= len {
            out.push((len - tile, tile));
            break;
        }
        out.push((s, tile));
        s += step;
    }
    out
}

/// 画像を一辺 `tile`（0 = 分けない）のタイルに分ける。隣とは少なくとも `overlap` 画素重なる
pub fn tiles(width: u32, height: u32, tile: u32, overlap: u32) -> Vec<Tile> {
    let xs = axis(width, tile, overlap);
    let ys = axis(height, tile, overlap);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &(y, h) in &ys {
        for &(x, w) in &xs {
            out.push(Tile { x, y, w, h });
        }
    }
    out
}

/// 隣のタイルと接する辺から `feather` 画素で 0→1 に上がる重み（画像の端の辺は 1 のまま）
fn ramp(pos: u32, size: u32, at_start: bool, at_end: bool, feather: f32) -> f32 {
    let mut w = 1.0f32;
    if !at_start {
        w = w.min((pos as f32 + 0.5) / feather);
    }
    if !at_end {
        w = w.min(((size - 1 - pos) as f32 + 0.5) / feather);
    }
    w
}

/// タイルの結果を足し込む先（色ごとの面と重みの和。出力の大きさ）。
/// タイルは来た順に足す。どの画素も前と同じ順に足すので、行を分けて何コアかで回しても結果は同じ（T366）
pub struct Blend {
    width: u32,
    height: u32,
    scale: u32,
    feather: f32,
    acc: [Vec<f32>; 3],
    wsum: Vec<f32>,
}

impl Blend {
    pub fn new(width: u32, height: u32, scale: u32, overlap: u32) -> Self {
        let mut b = Self { width: 0, height: 0, scale: 0, feather: 1.0, acc: [Vec::new(), Vec::new(), Vec::new()], wsum: Vec::new() };
        b.prepare(width, height, scale, overlap);
        b
    }

    /// 次のコマのために 0 に戻す。大きさが同じなら作業領域を使い回す（毎コマ新しく取ると、
    /// 4K 相当の 4 面（約 100MB）でページの割り当てが毎回起き、それだけで何十 ms もかかる。T366）
    pub fn prepare(&mut self, width: u32, height: u32, scale: u32, overlap: u32) {
        let n = (width * scale) as usize * (height * scale) as usize;
        (self.width, self.height, self.scale) = (width, height, scale);
        self.feather = (overlap * scale).max(1) as f32;
        for v in self.acc.iter_mut().chain(std::iter::once(&mut self.wsum)) {
            v.resize(n, 0.0);
            v.par_chunks_mut(1 << 16).for_each(|c| c.fill(0.0));
        }
    }

    /// 1 枚のタイルの結果（planar CHW・0〜1・一辺は入力の `scale` 倍）を足す
    pub fn add(&mut self, t: Tile, plane: &[f32]) {
        let s = self.scale;
        let (tw, th) = ((t.w * s) as usize, (t.h * s) as usize);
        let area = tw * th;
        // 形の合わない結果は混ぜない（Upscaler が先に確かめているので、ここに来るのは呼び間違い）
        if plane.len() < area * 3 || t.x + t.w > self.width || t.y + t.h > self.height {
            return;
        }
        let ow = (self.width * s) as usize;
        let (ox, oy) = ((t.x * s) as usize, (t.y * s) as usize);
        let (width, height, feather) = (self.width, self.height, self.feather);
        let wx: Vec<f32> = (0..tw as u32).map(|x| ramp(x, tw as u32, t.x == 0, t.x + t.w == width, feather)).collect();
        let [a0, a1, a2] = &mut self.acc;
        let rows = a0
            .par_chunks_mut(ow)
            .zip(a1.par_chunks_mut(ow))
            .zip(a2.par_chunks_mut(ow))
            .zip(self.wsum.par_chunks_mut(ow))
            .skip(oy)
            .take(th)
            .enumerate();
        rows.for_each(|(y, (((r0, r1), r2), rw))| {
            let wy = ramp(y as u32, th as u32, t.y == 0, t.y + t.h == height, feather);
            for (ws, &wxv) in rw[ox..ox + tw].iter_mut().zip(&wx) {
                *ws += wxv * wy;
            }
            for (c, row) in [r0, r1, r2].into_iter().enumerate() {
                let src = &plane[c * area + y * tw..c * area + y * tw + tw];
                for ((a, &v), &wxv) in row[ox..ox + tw].iter_mut().zip(src).zip(&wx) {
                    *a += v * wxv * wy;
                }
            }
        });
    }

    /// 重みで割って RGB24 にする
    pub fn finish(&self) -> RgbFrame {
        let (ow, oh) = (self.width * self.scale, self.height * self.scale);
        let w = ow as usize;
        let mut data = vec![0u8; w * oh as usize * 3];
        let [a0, a1, a2] = &self.acc;
        data.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let base = y * w;
            for x in 0..w {
                let i = base + x;
                let ws = self.wsum[i];
                let inv = if ws > 0.0 { 1.0 / ws } else { 0.0 };
                row[x * 3] = to_u8(a0[i] * inv);
                row[x * 3 + 1] = to_u8(a1[i] * inv);
                row[x * 3 + 2] = to_u8(a2[i] * inv);
            }
        });
        RgbFrame { width: ow, height: oh, data }
    }
}

/// planar（CHW・0〜1）の `width` × `height` の面（行の幅は `stride`）を RGB24 にする
fn planar_to_rgb(plane: &[f32], width: u32, height: u32, stride: usize) -> RgbFrame {
    let (w, h) = (width as usize, height as usize);
    let area = stride * h;
    let mut data = vec![0u8; w * h * 3];
    data.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            for c in 0..3 {
                row[x * 3 + c] = to_u8(plane[c * area + y * stride + x]);
            }
        }
    });
    RgbFrame { width, height, data }
}

/// タイルごとの推論の結果（planar CHW・0〜1・一辺は入力の `scale` 倍）を、重なりをなだらかに混ぜて 1 枚にする（試験用。本番は `Blend` に直に足す）
#[cfg(test)]
pub fn blend_tiles(width: u32, height: u32, scale: u32, overlap: u32, parts: &[(Tile, &[f32])]) -> RgbFrame {
    let (ow, oh) = ((width * scale) as usize, (height * scale) as usize);
    // 1 枚で全体を覆うなら混ぜずに並べ替えるだけ（タイルに分けないモデル・小さな動画）
    if let [(t, plane)] = parts {
        if (t.x, t.y, t.w, t.h) == (0, 0, width, height) && plane.len() >= ow * oh * 3 {
            return planar_to_rgb(plane, width * scale, height * scale, ow);
        }
    }
    let mut b = Blend::new(width, height, scale, overlap);
    for (t, plane) in parts {
        b.add(*t, plane);
    }
    b.finish()
}

fn to_u8(v: f32) -> u8 {
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

/// 矩形の部分を planar（CHW・0〜1）で `out` の後ろに足す（行ごとに何コアかで埋める）
fn push_planar(f: &RgbFrame, t: Tile, out: &mut Vec<f32>) {
    let (tw, th) = (t.w as usize, t.h as usize);
    let start = out.len();
    out.resize(start + 3 * tw * th, 0.0);
    let fw = f.width as usize;
    out[start..].par_chunks_mut(tw).enumerate().for_each(|(i, row)| {
        let (c, y) = (i / th, t.y as usize + i % th);
        let base = y * fw + t.x as usize;
        for (x, d) in row.iter_mut().enumerate() {
            *d = f.data[(base + x) * 3 + c] as f32 / 255.0;
        }
    });
}

/// 出力の大きさに合わせて縮める・広げる（Lanczos3）
pub fn resize_to(frame: &RgbFrame, width: u32, height: u32) -> Result<RgbFrame, String> {
    use fast_image_resize::{images::{Image, ImageRef}, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
    frame.check()?;
    if width == 0 || height == 0 {
        return Err(format!("resize_invalid: {width}x{height}"));
    }
    if (frame.width, frame.height) == (width, height) {
        return Ok(frame.clone());
    }
    // 元のコマは写さずにそのまま読む
    let src = ImageRef::new(frame.width, frame.height, &frame.data, PixelType::U8x3).map_err(|e| format!("resize: {e}"))?;
    let mut dst = Image::new(width, height, PixelType::U8x3);
    Resizer::new()
        .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))
        .map_err(|e| format!("resize: {e}"))?;
    Ok(RgbFrame { width, height, data: dst.into_vec() })
}

/// `a * wa + b * (1 - wa)`（ノイズ除去「中」で 2 つのモデルの出力を混ぜる）
pub fn mix(a: &RgbFrame, b: &RgbFrame, wa: f32) -> Result<RgbFrame, String> {
    a.check()?;
    b.check()?;
    if (a.width, a.height) != (b.width, b.height) {
        return Err(format!("mix_size_mismatch: {}x{} / {}x{}", a.width, a.height, b.width, b.height));
    }
    let wa = wa.clamp(0.0, 1.0);
    let data = a.data.par_iter().zip(&b.data).map(|(&x, &y)| (x as f32 * wa + y as f32 * (1.0 - wa)).round().clamp(0.0, 255.0) as u8).collect();
    Ok(RgbFrame { width: a.width, height: a.height, data })
}

// ── TensorRT のエンジンの形の範囲 ─────────────────────────────────────────
//
// TensorRT は入力の形の範囲（min / opt / max）ごとにエンジンを組み立てる（数分かかる）。範囲を動画ごとに変えると
// 動画ごとに組み立て直しになるので、なるべく同じ範囲を使い回す:
// - タイルに分けるモデル: タイルは一辺 `tile` で、端のタイルも同じ大きさにそろえる（`axis`）。小さい動画では短い辺が
//   tile より小さくなるだけなので、範囲を 16〜tile に決めればどの動画でも同じエンジン（モデルごとに 1 つ）
// - 分けないモデル（RIFE など）: 大きさを下の段の上の値に丸めて max・opt にする。1080p の横・縦・4K などの段ごとに
//   1 つのエンジンで、同じ段の動画は使い回す（max が大きいほど VRAM を使うので、全部を 1 つの大きな範囲にはしない）

/// 丸める段（よく出る高さ・幅。どちらの軸にも同じ段を使う）
const TRT_STEPS: [u32; 9] = [544, 736, 1088, 1440, 1920, 2176, 2560, 3840, 4352];
/// 範囲の下限（これより小さいコマは来ない前提。来たら TensorRT が断り、そのコマはエラーになる）
const TRT_MIN: i64 = 16;

fn step_up(v: u32) -> u32 {
    TRT_STEPS.iter().copied().find(|&s| s >= v).unwrap_or(v.div_ceil(64) * 64)
}

/// キャッシュの名前に使える文字だけにする（取り込んだモデルの id は利用者が決める）
fn cache_tag(id: &str) -> String {
    id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(48).collect()
}

/// `desc` のモデルに `w` × `h` のコマを渡すときの範囲
pub fn trt_profile(desc: &ModelDesc, w: u32, h: u32) -> TrtProfile {
    let lead: Vec<i64> = match desc.io {
        Io::RifeV4 => vec![1, 7],
        Io::VsrNtchw => vec![1, desc.frames.max(1) as i64, 3],
        _ => vec![1, 3],
    };
    let tiled = desc.tile > 0 && desc.io != Io::RifeV4;
    let (mh, mw, tag) = if tiled {
        (desc.tile, desc.tile, format!("t{}", desc.tile))
    } else {
        let (sh, sw) = (step_up(h), step_up(w));
        (sh, sw, format!("{sh}x{sw}"))
    };
    let with = |a: i64, b: i64| {
        let mut v = lead.clone();
        v.extend([a, b]);
        v
    };
    TrtProfile {
        min: with(TRT_MIN, TRT_MIN),
        opt: with(mh as i64, mw as i64),
        max: with(mh as i64, mw as i64),
        key: format!("{}_{tag}", cache_tag(&desc.id)),
        fp16: true,
    }
}

// ── ONNX のモデル ───────────────────────────────────────────────────────

struct OnnxModel {
    session: Session,
    input: String,
    output: String,
    fp16: bool,
    /// fp16 のモデルに渡す入力の領域（コマごとに取り直さない。T366）
    in16: Vec<half::f16>,
    provider: Provider,
    /// TensorRT で最初の 1 回を通すまで持つ（trying の印・組み立て中の数え。ORT はエンジンを最初の 1 回で組むことがある）
    pending: Option<runtime::TrtPending>,
    data_dir: std::path::PathBuf,
}

impl OnnxModel {
    /// `w` × `h` はモデルに渡すコマの大きさ（タイルに分けるモデルでは使わない）。TensorRT のエンジンの形の範囲に使う
    fn load(desc: &ModelDesc, data_dir: &Path, w: u32, h: u32) -> Result<Self, String> {
        let path = crate::models::model_file(data_dir, desc).ok_or_else(|| format!("model_no_file: {}", desc.id))?;
        if !path.is_file() {
            return Err(format!("model_not_installed: {}", desc.id));
        }
        let (session, provider, pending) = runtime::create_session(data_dir, &path, &trt_profile(desc, w, h))?;
        let input = session.inputs().first().ok_or("model_invalid: 入力が無い")?.name().to_string();
        let output = session.outputs().first().ok_or("model_invalid: 出力が無い")?.name().to_string();
        Ok(Self { session, input, output, fp16: desc.fp16, in16: Vec::new(), provider, pending, data_dir: data_dir.to_path_buf() })
    }

    /// 1 回通し、出力（形, 値 f32）を `f` に渡す。出力を写さずに読めるので、大きな出力で速い（T366）。
    /// TensorRT の最初の 1 回が通らなければ TensorRT の失敗にする（CPU には落とさない）。`f` が返したエラーは TensorRT の失敗とは見なさない
    fn run_with<R>(&mut self, shape: Vec<i64>, data: &[f32], f: impl FnOnce(&[i64], &[f32]) -> Result<R, String>) -> Result<R, String> {
        let r = self.run_once(shape, data, f);
        if let Some(p) = self.pending.take() {
            match &r {
                Ok(_) => p.succeeded(&self.data_dir),
                Err(e) => {
                    drop(p);
                    return Err(runtime::tensorrt_failed(&self.data_dir, e));
                }
            }
        }
        r?
    }

    /// 外の Result は ORT のエラー、中は `f` のエラー
    fn run_once<R>(&mut self, shape: Vec<i64>, data: &[f32], f: impl FnOnce(&[i64], &[f32]) -> Result<R, String>) -> Result<Result<R, String>, String> {
        // 入力は写さずに借りて渡す（呼ぶ側が領域を使い回せる。T366）
        if self.fp16 {
            self.in16.resize(data.len(), half::f16::ZERO);
            self.in16.par_iter_mut().zip(data.par_iter()).for_each(|(d, &v)| *d = half::f16::from_f32(v));
            let t = ort::value::TensorRef::<half::f16>::from_array_view((shape, &self.in16[..])).map_err(|e| format!("tensor: {e}"))?;
            let outs = self.session.run(ort::inputs![self.input.as_str() => t]).map_err(|e| format!("run: {e}"))?;
            let (s, v) = outs[self.output.as_str()].try_extract_tensor::<half::f16>().map_err(|e| format!("output: {e}"))?;
            let v: Vec<f32> = v.par_iter().map(|x| x.to_f32()).collect();
            Ok(f(s, &v))
        } else {
            let t = ort::value::TensorRef::<f32>::from_array_view((shape, data)).map_err(|e| format!("tensor: {e}"))?;
            let outs = self.session.run(ort::inputs![self.input.as_str() => t]).map_err(|e| format!("run: {e}"))?;
            let (s, v) = outs[self.output.as_str()].try_extract_tensor::<f32>().map_err(|e| format!("output: {e}"))?;
            Ok(f(s, v))
        }
    }
}

enum Backend {
    Nearest,
    Onnx(Box<OnnxModel>),
}

/// 1 コマ（`frame`）か、前後のコマの窓（`video`）から、真ん中のコマを `scale` 倍にする
pub struct Upscaler {
    kind: Kind,
    io: Io,
    scale: u32,
    frames: u32,
    tile: u32,
    backend: Backend,
    /// コマごとに取り直さない作業領域（T366）
    input: Vec<f32>,
    blend: Option<Blend>,
}

impl Upscaler {
    /// `w` × `h` は元のコマの大きさ
    pub fn new(desc: &ModelDesc, data_dir: &Path, w: u32, h: u32) -> Result<Self, String> {
        let ok = matches!((desc.kind, desc.io), (Kind::Frame, Io::SrNchw) | (Kind::Frame, Io::BuiltinNearest) | (Kind::Video, Io::VsrNtchw));
        if !ok {
            return Err(format!("model_not_upscaler: {}", desc.id));
        }
        let backend = match desc.io {
            // ORT を使わない（GPU もダウンロードも要らないので、回帰と区間の流れの確認に使う）
            Io::BuiltinNearest => Backend::Nearest,
            _ => Backend::Onnx(Box::new(OnnxModel::load(desc, data_dir, w, h)?)),
        };
        let frames = if desc.kind == Kind::Frame { 1 } else { desc.frames.max(1) };
        Ok(Self { kind: desc.kind, io: desc.io, scale: desc.scale, frames, tile: desc.tile, backend, input: Vec::new(), blend: None })
    }

    /// 使っているプロバイダー（`builtin-nearest` は None）
    pub fn provider(&self) -> Option<Provider> {
        match &self.backend {
            Backend::Nearest => None,
            Backend::Onnx(m) => Some(m.provider),
        }
    }

    /// 窓の大きさ（`frame` は 1）
    pub fn window(&self) -> u32 {
        self.frames
    }

    pub fn run(&mut self, frames: &[&RgbFrame]) -> Result<RgbFrame, String> {
        if frames.len() != self.frames as usize {
            return Err(format!("frames_count: {} が要るのに {}", self.frames, frames.len()));
        }
        let first = frames[0];
        for f in frames {
            f.check()?;
            if (f.width, f.height) != (first.width, first.height) {
                return Err("frames_size_mismatch".into());
            }
        }
        let center = frames[frames.len() / 2];
        let (w, h, s) = (center.width, center.height, self.scale);
        let model = match &mut self.backend {
            Backend::Nearest => return Ok(nearest(center, s)),
            Backend::Onnx(m) => m,
        };
        let ts = tiles(w, h, self.tile, OVERLAP);
        // 1 枚で全体を覆うなら混ぜずに並べ替えるだけ（タイルに分けないモデル・小さな動画）
        let whole = matches!(ts.as_slice(), [t] if (t.x, t.y, t.w, t.h) == (0, 0, w, h));
        let mut blend = if whole {
            None
        } else {
            let b = self.blend.get_or_insert_with(|| Blend::new(w, h, s, OVERLAP));
            b.prepare(w, h, s, OVERLAP);
            Some(b)
        };
        let mut single: Option<RgbFrame> = None;
        let input = &mut self.input;
        for t in ts {
            input.clear();
            let shape: Vec<i64> = match (self.kind, self.io) {
                (Kind::Video, Io::VsrNtchw) => {
                    for f in frames {
                        push_planar(f, t, input);
                    }
                    vec![1, frames.len() as i64, 3, t.h as i64, t.w as i64]
                }
                _ => {
                    push_planar(center, t, input);
                    vec![1, 3, t.h as i64, t.w as i64]
                }
            };
            let (eh, ew) = ((t.h * s) as i64, (t.w * s) as i64);
            // 出力は写さずに、そのまま貼り合わせ（足し込み）に渡す
            model.run_with(shape, input, |oshape, out| {
                let n = oshape.len();
                if n < 4 || oshape[n - 1] != ew || oshape[n - 2] != eh || oshape[n - 3] != 3 {
                    return Err(format!("model_output_shape: {oshape:?}（{ew}x{eh}x3 のはず）"));
                }
                let plane = (3 * eh * ew) as usize;
                // 窓の全部を返す VSR のモデルなら真ん中のコマを取る
                let out = if n == 5 && oshape[1] > 1 {
                    let mid = (oshape[1] / 2) as usize;
                    out.get(mid * plane..(mid + 1) * plane).ok_or("model_output_short")?
                } else {
                    out
                };
                if out.len() < plane {
                    return Err("model_output_short".into());
                }
                let out = &out[..plane];
                match blend.as_mut() {
                    Some(b) => b.add(t, out),
                    None => single = Some(planar_to_rgb(out, ew as u32, eh as u32, ew as usize)),
                }
                Ok(())
            })?;
        }
        match (blend, single) {
            (Some(b), _) => Ok(b.finish()),
            (None, Some(f)) => Ok(f),
            (None, None) => Err("model_output_short".into()),
        }
    }
}

fn nearest(f: &RgbFrame, s: u32) -> RgbFrame {
    let (ow, oh) = (f.width * s, f.height * s);
    let mut data = Vec::with_capacity((ow * oh * 3) as usize);
    for y in 0..oh {
        let row = ((y / s) * f.width) as usize;
        for x in 0..ow {
            let i = (row + (x / s) as usize) * 3;
            data.extend_from_slice(&f.data[i..i + 3]);
        }
    }
    RgbFrame { width: ow, height: oh, data }
}

/// RIFE v4（vs-mlrt の implementation 2）が求める大きさの倍数。モデルの中で 64 の倍数まで埋めて戻すので 1
const RIFE_MULTIPLE: u32 = 1;

/// 2 コマの間のコマを作る
pub struct Interpolator {
    model: OnnxModel,
    /// コマごとに取り直さない入力の領域（T366）
    input: Vec<f32>,
}

impl Interpolator {
    /// `w` × `h` は補間するコマの大きさ
    pub fn new(desc: &ModelDesc, data_dir: &Path, w: u32, h: u32) -> Result<Self, String> {
        if desc.kind != Kind::Interpolate || desc.io != Io::RifeV4 {
            return Err(format!("model_not_interpolator: {}", desc.id));
        }
        Ok(Self { model: OnnxModel::load(desc, data_dir, w, h)?, input: Vec::new() })
    }

    pub fn provider(&self) -> Provider {
        self.model.provider
    }

    /// `t`（0〜1。0 = a・1 = b）の位置のコマ
    pub fn mid(&mut self, a: &RgbFrame, b: &RgbFrame, t: f32) -> Result<RgbFrame, String> {
        a.check()?;
        b.check()?;
        if (a.width, a.height) != (b.width, b.height) {
            return Err("frames_size_mismatch".into());
        }
        let (w, h) = (a.width, a.height);
        let pw = w.div_ceil(RIFE_MULTIPLE) * RIFE_MULTIPLE;
        let ph = h.div_ceil(RIFE_MULTIPLE) * RIFE_MULTIPLE;
        let area = (pw * ph) as usize;
        // 7 チャンネル = a の RGB・b の RGB・全画素が t の面（vs-mlrt の RIFEMerge と同じ並び）
        let input = &mut self.input;
        input.clear();
        for f in [a, b] {
            push_padded(f, pw, ph, input);
        }
        input.resize(area * 7, t.clamp(0.0, 1.0));
        // 出力は写さずに、そのまま RGB24 に並べ替える
        self.model.run_with(vec![1, 7, ph as i64, pw as i64], &self.input, |oshape, out| {
            if oshape.len() != 4 || oshape[1] != 3 || oshape[2] != ph as i64 || oshape[3] != pw as i64 {
                return Err(format!("model_output_shape: {oshape:?}"));
            }
            if out.len() < area * 3 {
                return Err("model_output_short".into());
            }
            Ok(planar_to_rgb(out, w, h, pw as usize))
        })
    }
}

/// planar で足す。足りない右・下は端の画素をくり返す（0 で埋めると動きの推定が端で崩れる）
fn push_padded(f: &RgbFrame, pw: u32, ph: u32, out: &mut Vec<f32>) {
    let (pw, ph) = (pw as usize, ph as usize);
    let start = out.len();
    out.resize(start + 3 * pw * ph, 0.0);
    let (fw, fh) = (f.width as usize, f.height as usize);
    out[start..].par_chunks_mut(pw).enumerate().for_each(|(i, row)| {
        let (c, y) = (i / ph, i % ph);
        let sy = y.min(fh - 1);
        for (x, d) in row.iter_mut().enumerate() {
            let sx = x.min(fw - 1);
            *d = f.data[(sy * fw + sx) * 3 + c] as f32 / 255.0;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models;

    fn frame(w: u32, h: u32, f: impl Fn(u32, u32, usize) -> u8) -> RgbFrame {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    data.push(f(x, y, c));
                }
            }
        }
        RgbFrame { width: w, height: h, data }
    }

    #[test]
    fn tiles_cover_everything_and_stay_inside() {
        for &(w, h, tile, overlap) in &[(1000u32, 700u32, 256u32, 16u32), (300, 200, 512, 16), (513, 257, 128, 8)] {
            let ts = tiles(w, h, tile, overlap);
            let mut covered = vec![false; (w * h) as usize];
            for t in &ts {
                assert!(t.x + t.w <= w && t.y + t.h <= h, "画面の外: {t:?} ({w}x{h})");
                assert!(t.w <= tile.max(1) || tile == 0);
                for y in t.y..t.y + t.h {
                    for x in t.x..t.x + t.w {
                        covered[(y * w + x) as usize] = true;
                    }
                }
            }
            assert!(covered.iter().all(|&c| c), "覆っていない画素がある ({w}x{h} tile {tile})");
        }
        // 0 は分けない
        assert_eq!(tiles(640, 480, 0, 16), vec![Tile { x: 0, y: 0, w: 640, h: 480 }]);
    }

    #[test]
    fn blend_tiles_of_same_values_is_identity() {
        let (w, h, scale, overlap) = (300u32, 200u32, 2u32, 16u32);
        let src = frame(w * scale, h * scale, |x, y, c| ((x * 7 + y * 3 + c as u32 * 50) % 256) as u8);
        let parts: Vec<(Tile, Vec<f32>)> = tiles(w, h, 96, overlap)
            .into_iter()
            .map(|t| {
                let (ow, oh) = (t.w * scale, t.h * scale);
                let mut plane = vec![0f32; (ow * oh * 3) as usize];
                for c in 0..3usize {
                    for y in 0..oh {
                        for x in 0..ow {
                            let sx = t.x * scale + x;
                            let sy = t.y * scale + y;
                            let v = src.data[((sy * src.width + sx) * 3) as usize + c] as f32 / 255.0;
                            plane[c * (ow * oh) as usize + (y * ow + x) as usize] = v;
                        }
                    }
                }
                (t, plane)
            })
            .collect();
        let refs: Vec<(Tile, &[f32])> = parts.iter().map(|(t, p)| (*t, p.as_slice())).collect();
        let out = blend_tiles(w, h, scale, overlap, &refs);
        assert_eq!(out, src);
    }

    #[test]
    fn builtin_nearest_doubles() {
        let desc = models::parse_descriptor(
            r#"{"id":"t-nearest","name":"n","kind":"frame","scale":2,"frames":1,"io":"builtin-nearest","fp16":false,"tile":0,"license":"x","dev":true}"#,
        )
        .expect("記述");
        let mut up = Upscaler::new(&desc, std::path::Path::new("unused"), 2, 2).expect("ORT なしで作れる");
        let src = RgbFrame { width: 2, height: 2, data: (0..12).collect() };
        let out = up.run(&[&src]).expect("run");
        assert_eq!((out.width, out.height), (4, 4));
        let px = |x: u32, y: u32| &out.data[((y * 4 + x) * 3) as usize..((y * 4 + x) * 3 + 3) as usize];
        assert_eq!(px(0, 0), &[0, 1, 2]);
        assert_eq!(px(1, 1), &[0, 1, 2]);
        assert_eq!(px(2, 0), &[3, 4, 5]);
        assert_eq!(px(3, 3), &[9, 10, 11]);
        assert_eq!(px(0, 3), &[6, 7, 8]);
        // コマの数が違えば断る
        assert!(up.run(&[&src, &src]).is_err());
    }

    #[test]
    fn mix_ratio() {
        let a = RgbFrame { width: 1, height: 1, data: vec![200, 0, 100] };
        let b = RgbFrame { width: 1, height: 1, data: vec![0, 200, 100] };
        assert_eq!(mix(&a, &b, 0.75).unwrap().data, vec![150, 50, 100]);
        assert_eq!(mix(&a, &b, 1.0).unwrap().data, a.data);
        assert_eq!(mix(&a, &b, 0.0).unwrap().data, b.data);
        let c = RgbFrame { width: 2, height: 1, data: vec![0; 6] };
        assert!(mix(&a, &c, 0.5).is_err());
    }

    #[test]
    fn resize_to_size() {
        let src = frame(64, 48, |x, _, _| (x * 4) as u8);
        let out = resize_to(&src, 32, 24).unwrap();
        assert_eq!((out.width, out.height, out.data.len()), (32, 24, 32 * 24 * 3));
        // 同じ大きさならそのまま
        assert_eq!(resize_to(&src, 64, 48).unwrap(), src);
    }

    // ── GPU・ダウンロードを伴う確かめ（`cargo test -- --ignored --nocapture`） ──
    // 置き場は VE_DATA_DIR（無ければ一時フォルダ）。ランタイムとモデルが無ければ取ってくる。
    // VE_PROVIDER（auto / directml / tensorrt）で動かし方を選ぶ（1 つのプロセスで読める組は 1 つなので、
    // DirectML と TensorRT を比べるときは別々に流す）。

    fn gpu_data_dir() -> std::path::PathBuf {
        let d = std::env::var_os("VE_DATA_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("wc-ve-gpu-data"));
        std::fs::create_dir_all(&d).unwrap();
        runtime::set_preference(runtime::Pref::parse(std::env::var("VE_PROVIDER").ok().as_deref()));
        runtime::ensure_runtime(&d).expect("ランタイム");
        d
    }

    fn model_ready(data: &Path, id: &str) -> ModelDesc {
        let (desc, _) = models::find(data, id).expect("記述");
        if !models::model_file(data, &desc).is_some_and(|p| p.is_file()) {
            models::download(data, id, |_, _| {}).expect("モデルを取ってくる");
        }
        desc
    }

    fn gradient(w: u32, h: u32, shift: u32) -> RgbFrame {
        frame(w, h, |x, y, c| (((x + shift) * 255 / w + y * 128 / h + c as u32 * 40) % 256) as u8)
    }

    #[test]
    #[ignore]
    fn gpu_anime_sr_320x240() {
        let data = gpu_data_dir();
        let desc = model_ready(&data, "realesr-animevideov3");
        let mut up = Upscaler::new(&desc, &data, 320, 240).expect("Upscaler");
        let src = gradient(320, 240, 0);
        let t0 = std::time::Instant::now();
        let out = up.run(&[&src]).expect("1 回目");
        let first = t0.elapsed();
        assert_eq!((out.width, out.height), (1280, 960));
        let n = 5;
        let t1 = std::time::Instant::now();
        for _ in 0..n {
            up.run(&[&src]).expect("run");
        }
        let per = t1.elapsed() / n;
        // 滑らかな絵を 4 倍にしたので、縮め戻した結果は元に近いはず（推論の前後処理の取り違えを見つける）
        let back = resize_to(&out, 320, 240).unwrap();
        let diff = back.data.iter().zip(&src.data).map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64).sum::<u64>() as f64
            / src.data.len() as f64;
        eprintln!(
            "[gpu] realesr-animevideov3 320x240→1280x960 provider={:?} 1 回目 {:?} / 以降 {:?} per frame / 平均差 {diff:.2}",
            up.provider(),
            first,
            per
        );
        assert!(diff < 12.0, "結果が元と離れすぎ: {diff}");

        // 1080p 相当をタイル（512）で通したときの速さも出す（区間の流れの見積もり用）
        let big = gradient(960, 540, 3);
        let t2 = std::time::Instant::now();
        let out = up.run(&[&big]).expect("960x540");
        let big_first = t2.elapsed();
        let t3 = std::time::Instant::now();
        up.run(&[&big]).expect("960x540");
        eprintln!("[gpu] realesr-animevideov3 960x540→{}x{} 1 回目 {big_first:?} / 2 回目 {:?}", out.width, out.height, t3.elapsed());
    }

    #[test]
    #[ignore]
    fn gpu_rife_256() {
        let data = gpu_data_dir();
        let desc = model_ready(&data, "rife-v4");
        let mut it = Interpolator::new(&desc, &data, 256, 256).expect("Interpolator");
        let a = gradient(256, 256, 0);
        let b = gradient(256, 256, 8);
        let t0 = std::time::Instant::now();
        let out = it.mid(&a, &b, 0.5).expect("1 回目");
        let first = t0.elapsed();
        assert_eq!((out.width, out.height), (256, 256));
        let t1 = std::time::Instant::now();
        let n = 5;
        for _ in 0..n {
            it.mid(&a, &b, 0.5).expect("mid");
        }
        let per = t1.elapsed() / n;
        // 真ん中のコマは a と b の間の値になるはず（画像の真ん中の辺りで見る）
        let diff_a = a.data.iter().zip(&out.data).map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs() as u64).sum::<u64>();
        let diff_ab = a.data.iter().zip(&b.data).map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs() as u64).sum::<u64>();
        eprintln!(
            "[gpu] rife-v4 256x256 provider={:?} 1 回目 {:?} / 以降 {:?} per frame / |a-out|={diff_a} |a-b|={diff_ab}",
            it.provider(),
            first,
            per
        );
        assert!(diff_a < diff_ab, "中間のコマになっていない");

        // CPU と比べる（DirectML で GridSample が CPU に回っていないかの目安）
        let path = models::model_file(&data, &desc).unwrap();
        let mut cpu = runtime::create_cpu_session(&data, &path).expect("CPU session");
        let input_name = cpu.inputs()[0].name().to_string();
        let mut input = Vec::new();
        push_padded(&a, 256, 256, &mut input);
        push_padded(&b, 256, 256, &mut input);
        input.extend(std::iter::repeat_n(0.5f32, 256 * 256));
        let t3 = std::time::Instant::now();
        let tensor = ort::value::Tensor::<f32>::from_array((vec![1i64, 7, 256, 256], input)).unwrap();
        cpu.run(ort::inputs![input_name.as_str() => tensor]).expect("cpu run");
        eprintln!("[gpu] rife-v4 256x256 CPU {:?}", t3.elapsed());
    }

    /// 外から取ってきた .onnx が DirectML で動くかを、記述を書く前に確かめる（T358 Task 8。動画用モデルの下調べ）。
    /// VE_PROBE_ONNX = .onnx のパス、VE_PROBE_SHAPE = 入力の形（例 `1,6,64,64`。中身は 0.5 で埋める）
    #[test]
    #[ignore]
    fn gpu_probe_onnx() {
        let (Some(path), Some(shape)) = (std::env::var_os("VE_PROBE_ONNX"), std::env::var("VE_PROBE_SHAPE").ok()) else {
            eprintln!("[probe] VE_PROBE_ONNX と VE_PROBE_SHAPE を指定する");
            return;
        };
        let data = gpu_data_dir();
        let shape: Vec<i64> = shape.split(',').map(|s| s.trim().parse().expect("形は数のカンマ区切り")).collect();
        let len = shape.iter().product::<i64>() as usize;
        // TensorRT のときは渡す形ちょうどのエンジンを組む
        let profile = TrtProfile { min: shape.clone(), opt: shape.clone(), max: shape.clone(), key: "probe".into(), fp16: true };
        let (mut session, provider, _pending) = runtime::create_session(&data, Path::new(&path), &profile).expect("セッション");
        let name = session.inputs()[0].name().to_string();
        for i in 0..3 {
            let t = std::time::Instant::now();
            let tensor = ort::value::Tensor::<f32>::from_array((shape.clone(), vec![0.5f32; len])).unwrap();
            let out = session.run(ort::inputs![name.as_str() => tensor]);
            match out {
                Ok(o) => {
                    let (oshape, _) = o[0].try_extract_tensor::<f32>().expect("出力");
                    eprintln!("[probe] {i}: provider={provider:?} 入力 {shape:?} → 出力 {:?} {:?}", &**oshape, t.elapsed());
                }
                Err(e) => {
                    eprintln!("[probe] {i}: provider={provider:?} 失敗: {e}");
                    break;
                }
            }
        }
    }

    /// 出来上がりの指紋（T366: 速くする直しの前後で画素が変わらないことを見る）。
    /// 実写のプリセットの流れ（852x480 → 4 倍 → 1918x1080 → RIFE）と、アニメ（animevideov3）・タイルを使わない大きさを通し、
    /// 出たコマの FNV-1a を出す。`VE_GOLDEN` に前の値を入れると比べる
    #[test]
    #[ignore]
    fn gpu_golden_outputs() {
        fn fnv(acc: &mut u64, d: &[u8]) {
            for &b in d {
                *acc ^= b as u64;
                *acc = acc.wrapping_mul(0x100000001b3);
            }
        }
        // 細かい模様（推論がタイルの端で崩れれば指紋が変わる）
        fn noise(w: u32, h: u32, seed: u32) -> RgbFrame {
            let mut s = seed.wrapping_mul(2654435761).max(1);
            let mut data = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3u32 {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        let base = ((x * 255 / w) + (y * 128 / h) + c * 40) % 256;
                        data.push(((base + (s % 48)) % 256) as u8);
                    }
                }
            }
            RgbFrame { width: w, height: h, data }
        }
        let data = gpu_data_dir();
        let mut acc = 0xcbf29ce484222325u64;
        let (w, h, ow, oh) = (852u32, 480u32, 1918u32, 1080u32);
        let mut up = Upscaler::new(&model_ready(&data, "realesr-general-x4v3"), &data, w, h).expect("Upscaler");
        let mut it = Interpolator::new(&model_ready(&data, "rife-v4"), &data, ow, oh).expect("Interpolator");
        let srcs = [noise(w, h, 1), noise(w, h, 2), gradient(w, h, 3)];
        let ups: Vec<RgbFrame> = srcs.iter().map(|s| resize_to(&up.run(&[s]).unwrap(), ow, oh).unwrap()).collect();
        for u in &ups {
            fnv(&mut acc, &u.data);
        }
        for p in ups.windows(2) {
            fnv(&mut acc, &it.mid(&p[0], &p[1], 0.5).unwrap().data);
        }
        // アニメのモデル・小さな動画（タイル 1 枚で全体を覆う道）
        let mut an = Upscaler::new(&model_ready(&data, "realesr-animevideov3"), &data, 320, 240).expect("Upscaler");
        let small = noise(320, 240, 9);
        fnv(&mut acc, &an.run(&[&small]).unwrap().data);
        // ノイズ除去「中」の混ぜ方
        fnv(&mut acc, &mix(&ups[0], &ups[1], 0.3).unwrap().data);
        eprintln!("[golden] {acc:016x}");
        if let Ok(want) = std::env::var("VE_GOLDEN") {
            assert_eq!(format!("{acc:016x}"), want, "出来上がりが前と違う");
        }
    }

    /// 推論のスレッドが元の 1 コマ（出力 2 コマ）にどこで時間を使っているか（T366）。
    /// 852x480 → 4 倍（タイル 512）→ 1918x1080 に縮める → RIFE で 2 倍、という実写のプリセットの流れ。
    /// 直す前（opt-level "s"・1 コア）は 234ms（CPU の作業が約 7 割。貼り合わせだけで 100ms）
    #[test]
    #[ignore]
    fn gpu_profile_stages_480p() {
        use std::time::{Duration, Instant};
        let data = gpu_data_dir();
        let (w, h, ow, oh) = (852u32, 480u32, 1918u32, 1080u32);
        let mut up = Upscaler::new(&model_ready(&data, "realesr-general-x4v3"), &data, w, h).expect("Upscaler");
        let mut it = Interpolator::new(&model_ready(&data, "rife-v4"), &data, ow, oh).expect("Interpolator");
        let (a, b) = (gradient(w, h, 0), gradient(w, h, 6));
        let ub = resize_to(&up.run(&[&b]).unwrap(), ow, oh).unwrap();
        it.mid(&ub, &ub, 0.5).unwrap();
        let n = 10u32;
        let mut t = [Duration::ZERO; 3];
        for _ in 0..n {
            let s0 = Instant::now();
            let big = up.run(&[&a]).unwrap();
            t[0] += s0.elapsed();
            let s1 = Instant::now();
            let small = resize_to(&big, ow, oh).unwrap();
            t[1] += s1.elapsed();
            let s2 = Instant::now();
            it.mid(&small, &ub, 0.5).unwrap();
            t[2] += s2.elapsed();
        }
        for (name, d) in ["拡大（切り出し・推論・貼り合わせ）", "縮小", "補間（入力・推論・出力）"].iter().zip(t) {
            eprintln!("[stage] {name}: {:?}", d / n);
        }
        eprintln!("[stage] 合計（元の 1 コマ = 出力 2 コマ）: {:?}", t.iter().sum::<Duration>() / n);
    }

    /// 1 回目（セッションの準備を含む）を除いた n 回の平均
    fn per_frame(n: u32, mut f: impl FnMut()) -> std::time::Duration {
        f();
        let t = std::time::Instant::now();
        for _ in 0..n {
            f();
        }
        t.elapsed() / n
    }

    /// 実際の動画の大きさでの 1 コマの時間（README の目安と設計メモの「計測」用。T358 Task 8）。
    /// プリセットの流れと同じく、拡大のあと出力の高さ 1080 に縮め、補間は縮めたあとの大きさで動かす
    #[test]
    #[ignore]
    fn gpu_bench_real_sizes() {
        let data = gpu_data_dir();
        let cases = [("realesr-animevideov3", 640u32, 360u32), ("realesr-general-x4v3", 640, 360), ("realesr-general-x4v3", 1080, 608)];
        for (id, w, h) in cases {
            let desc = model_ready(&data, id);
            let mut up = Upscaler::new(&desc, &data, w, h).expect("Upscaler");
            let src = gradient(w, h, 0);
            let per = per_frame(5, || {
                up.run(&[&src]).expect("run");
            });
            let out = up.run(&[&src]).expect("run");
            let t = std::time::Instant::now();
            resize_to(&out, out.width * 1080 / out.height, 1080).expect("resize");
            eprintln!(
                "[bench] {id} {w}x{h}→{}x{} provider={:?} {per:?}/frame（1080 に縮める {:?}）",
                out.width,
                out.height,
                up.provider(),
                t.elapsed()
            );
        }
        let desc = model_ready(&data, "rife-v4");
        for (w, h) in [(1280u32, 720u32), (1920, 1080)] {
            // 大きさの段ごとに TensorRT のエンジンが違うので、大きさごとに作る
            let mut it = Interpolator::new(&desc, &data, w, h).expect("Interpolator");
            let a = gradient(w, h, 0);
            let b = gradient(w, h, 8);
            let per = per_frame(5, || {
                it.mid(&a, &b, 0.5).expect("mid");
            });
            eprintln!("[bench] rife-v4 {w}x{h} provider={:?} {per:?}/frame", it.provider());
        }
    }
}

#[cfg(test)]
mod cpu_bench {
    use super::*;
    use std::time::Instant;

    /// GPU を使わずに、拡大のあとの CPU の作業だけを測る（T366）
    #[test]
    #[ignore]
    fn cpu_blend_852x480() {
        let (w, h, s) = (852u32, 480u32, 4u32);
        let ts = tiles(w, h, 512, OVERLAP);
        let planes: Vec<Vec<f32>> = ts.iter().map(|t| vec![0.5f32; (t.w * s * t.h * s * 3) as usize]).collect();
        let src = RgbFrame { width: w, height: h, data: vec![128; (w * h * 3) as usize] };
        let mut b = Blend::new(w, h, s, OVERLAP);
        for _ in 0..3 {
            let t0 = Instant::now();
            b.prepare(w, h, s, OVERLAP);
            let t1 = Instant::now();
            for (t, p) in ts.iter().zip(&planes) {
                b.add(*t, p);
            }
            let t2 = Instant::now();
            let f = b.finish();
            let t3 = Instant::now();
            let mut input = Vec::new();
            for t in &ts {
                input.clear();
                push_planar(&src, *t, &mut input);
            }
            let t4 = Instant::now();
            let small = resize_to(&f, 1918, 1080).unwrap();
            let t5 = Instant::now();
            let mut pad = Vec::new();
            push_padded(&small, 1918, 1080, &mut pad);
            push_padded(&small, 1918, 1080, &mut pad);
            let t6 = Instant::now();
            eprintln!(
                "[cpu] prepare {:?} / add {:?} / finish {:?} / 切り出し {:?} / 縮小 {:?} / RIFE の入力 {:?}",
                t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5
            );
        }
    }
}
