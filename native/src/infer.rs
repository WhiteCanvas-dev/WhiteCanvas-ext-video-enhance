// 推論の層（タイル分割・合成・モデルごとの入出力の形）。
//
// 区間の流れ（Task 5）はここの `Upscaler` / `Interpolator` / `resize_to` / `mix` だけを使い、
// モデルの入出力の形（`io`）の違いはここで吸収する。

use crate::models::{Io, Kind, ModelDesc};
use crate::runtime::{self, Provider, TrtProfile};
use ort::session::Session;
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

/// タイルごとの推論の結果（planar CHW・0〜1・一辺は入力の `scale` 倍）を、重なりをなだらかに混ぜて 1 枚にする
pub fn blend_tiles(width: u32, height: u32, scale: u32, overlap: u32, parts: &[(Tile, &[f32])]) -> RgbFrame {
    let (ow, oh) = ((width * scale) as usize, (height * scale) as usize);
    let n = ow * oh;
    // 1 枚で全体を覆うなら混ぜずに並べ替えるだけ（タイルに分けないモデル・小さな動画）
    if let [(t, plane)] = parts {
        if (t.x, t.y, t.w, t.h) == (0, 0, width, height) && plane.len() >= n * 3 {
            let mut data = Vec::with_capacity(n * 3);
            for i in 0..n {
                data.extend([to_u8(plane[i]), to_u8(plane[n + i]), to_u8(plane[2 * n + i])]);
            }
            return RgbFrame { width: width * scale, height: height * scale, data };
        }
    }
    // 色ごとの面で足し込む（1 行ずつの切り出しにして、4K の出力でも速く回す）
    let mut acc = [vec![0f32; n], vec![0f32; n], vec![0f32; n]];
    let mut wsum = vec![0f32; n];
    let feather = (overlap * scale).max(1) as f32;
    for (t, plane) in parts {
        let (tw, th) = ((t.w * scale) as usize, (t.h * scale) as usize);
        let area = tw * th;
        // 形の合わない結果は混ぜない（Upscaler が先に確かめているので、ここに来るのは呼び間違い）
        if plane.len() < area * 3 || t.x + t.w > width || t.y + t.h > height {
            continue;
        }
        let (ox, oy) = ((t.x * scale) as usize, (t.y * scale) as usize);
        let wx: Vec<f32> = (0..tw as u32).map(|x| ramp(x, tw as u32, t.x == 0, t.x + t.w == width, feather)).collect();
        for y in 0..th {
            let wy = ramp(y as u32, th as u32, t.y == 0, t.y + t.h == height, feather);
            let d0 = (oy + y) * ow + ox;
            for (ws, &wxv) in wsum[d0..d0 + tw].iter_mut().zip(&wx) {
                *ws += wxv * wy;
            }
            for (c, acc_c) in acc.iter_mut().enumerate() {
                let src = &plane[c * area + y * tw..c * area + y * tw + tw];
                for ((a, &v), &wxv) in acc_c[d0..d0 + tw].iter_mut().zip(src).zip(&wx) {
                    *a += v * wxv * wy;
                }
            }
        }
    }
    let mut data = Vec::with_capacity(n * 3);
    for i in 0..n {
        let w = wsum[i];
        let inv = if w > 0.0 { 1.0 / w } else { 0.0 };
        data.extend([to_u8(acc[0][i] * inv), to_u8(acc[1][i] * inv), to_u8(acc[2][i] * inv)]);
    }
    RgbFrame { width: width * scale, height: height * scale, data }
}

fn to_u8(v: f32) -> u8 {
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

/// 矩形の部分を planar（CHW・0〜1）で `out` の後ろに足す
fn push_planar(f: &RgbFrame, t: Tile, out: &mut Vec<f32>) {
    for c in 0..3usize {
        for y in t.y..t.y + t.h {
            let row = (y * f.width) as usize;
            for x in t.x..t.x + t.w {
                out.push(f.data[(row + x as usize) * 3 + c] as f32 / 255.0);
            }
        }
    }
}

/// 出力の大きさに合わせて縮める・広げる（Lanczos3）
pub fn resize_to(frame: &RgbFrame, width: u32, height: u32) -> Result<RgbFrame, String> {
    use fast_image_resize::{images::Image, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
    frame.check()?;
    if width == 0 || height == 0 {
        return Err(format!("resize_invalid: {width}x{height}"));
    }
    if (frame.width, frame.height) == (width, height) {
        return Ok(frame.clone());
    }
    let src = Image::from_vec_u8(frame.width, frame.height, frame.data.clone(), PixelType::U8x3).map_err(|e| format!("resize: {e}"))?;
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
    let data = a.data.iter().zip(&b.data).map(|(&x, &y)| (x as f32 * wa + y as f32 * (1.0 - wa)).round().clamp(0.0, 255.0) as u8).collect();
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
        Ok(Self { session, input, output, fp16: desc.fp16, provider, pending, data_dir: data_dir.to_path_buf() })
    }

    /// 1 回通して (出力の形, 値 f32)。TensorRT の最初の 1 回が通らなければ TensorRT の失敗にする（CPU には落とさない）
    fn run(&mut self, shape: Vec<i64>, data: Vec<f32>) -> Result<(Vec<i64>, Vec<f32>), String> {
        let r = self.run_once(shape, data);
        if let Some(p) = self.pending.take() {
            match &r {
                Ok(_) => p.succeeded(&self.data_dir),
                Err(e) => {
                    drop(p);
                    return Err(runtime::tensorrt_failed(&self.data_dir, e));
                }
            }
        }
        r
    }

    fn run_once(&mut self, shape: Vec<i64>, data: Vec<f32>) -> Result<(Vec<i64>, Vec<f32>), String> {
        if self.fp16 {
            let data: Vec<half::f16> = data.into_iter().map(half::f16::from_f32).collect();
            let t = ort::value::Tensor::<half::f16>::from_array((shape, data)).map_err(|e| format!("tensor: {e}"))?;
            let outs = self.session.run(ort::inputs![self.input.as_str() => t]).map_err(|e| format!("run: {e}"))?;
            let (s, v) = outs[self.output.as_str()].try_extract_tensor::<half::f16>().map_err(|e| format!("output: {e}"))?;
            Ok((s.to_vec(), v.iter().map(|x| x.to_f32()).collect()))
        } else {
            let t = ort::value::Tensor::<f32>::from_array((shape, data)).map_err(|e| format!("tensor: {e}"))?;
            let outs = self.session.run(ort::inputs![self.input.as_str() => t]).map_err(|e| format!("run: {e}"))?;
            let (s, v) = outs[self.output.as_str()].try_extract_tensor::<f32>().map_err(|e| format!("output: {e}"))?;
            Ok((s.to_vec(), v.to_vec()))
        }
    }
}

enum Backend {
    Nearest,
    Onnx(OnnxModel),
}

/// 1 コマ（`frame`）か、前後のコマの窓（`video`）から、真ん中のコマを `scale` 倍にする
pub struct Upscaler {
    kind: Kind,
    io: Io,
    scale: u32,
    frames: u32,
    tile: u32,
    backend: Backend,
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
            _ => Backend::Onnx(OnnxModel::load(desc, data_dir, w, h)?),
        };
        let frames = if desc.kind == Kind::Frame { 1 } else { desc.frames.max(1) };
        Ok(Self { kind: desc.kind, io: desc.io, scale: desc.scale, frames, tile: desc.tile, backend })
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
        let mut parts: Vec<(Tile, Vec<f32>)> = Vec::with_capacity(ts.len());
        for t in ts {
            let mut input = Vec::with_capacity((t.w * t.h * 3) as usize * frames.len());
            let shape: Vec<i64> = match (self.kind, self.io) {
                (Kind::Video, Io::VsrNtchw) => {
                    for f in frames {
                        push_planar(f, t, &mut input);
                    }
                    vec![1, frames.len() as i64, 3, t.h as i64, t.w as i64]
                }
                _ => {
                    push_planar(center, t, &mut input);
                    vec![1, 3, t.h as i64, t.w as i64]
                }
            };
            let (oshape, mut out) = model.run(shape, input)?;
            let (eh, ew) = ((t.h * s) as i64, (t.w * s) as i64);
            let n = oshape.len();
            if n < 4 || oshape[n - 1] != ew || oshape[n - 2] != eh || oshape[n - 3] != 3 {
                return Err(format!("model_output_shape: {oshape:?}（{ew}x{eh}x3 のはず）"));
            }
            let plane = (3 * eh * ew) as usize;
            // 窓の全部を返す VSR のモデルなら真ん中のコマを取る
            if n == 5 && oshape[1] > 1 {
                let mid = (oshape[1] / 2) as usize;
                out = out.get(mid * plane..(mid + 1) * plane).ok_or("model_output_short")?.to_vec();
            }
            if out.len() < plane {
                return Err("model_output_short".into());
            }
            out.truncate(plane);
            parts.push((t, out));
        }
        let refs: Vec<(Tile, &[f32])> = parts.iter().map(|(t, p)| (*t, p.as_slice())).collect();
        Ok(blend_tiles(w, h, s, OVERLAP, &refs))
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
}

impl Interpolator {
    /// `w` × `h` は補間するコマの大きさ
    pub fn new(desc: &ModelDesc, data_dir: &Path, w: u32, h: u32) -> Result<Self, String> {
        if desc.kind != Kind::Interpolate || desc.io != Io::RifeV4 {
            return Err(format!("model_not_interpolator: {}", desc.id));
        }
        Ok(Self { model: OnnxModel::load(desc, data_dir, w, h)? })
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
        let mut input = Vec::with_capacity(area * 7);
        for f in [a, b] {
            push_padded(f, pw, ph, &mut input);
        }
        input.extend(std::iter::repeat_n(t.clamp(0.0, 1.0), area));
        let (oshape, out) = self.model.run(vec![1, 7, ph as i64, pw as i64], input)?;
        if oshape.len() != 4 || oshape[1] != 3 || oshape[2] != ph as i64 || oshape[3] != pw as i64 {
            return Err(format!("model_output_shape: {oshape:?}"));
        }
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                for c in 0..3 {
                    data.push(to_u8(out[c * area + y * pw as usize + x]));
                }
            }
        }
        Ok(RgbFrame { width: w, height: h, data })
    }
}

/// planar で足す。足りない右・下は端の画素をくり返す（0 で埋めると動きの推定が端で崩れる）
fn push_padded(f: &RgbFrame, pw: u32, ph: u32, out: &mut Vec<f32>) {
    for c in 0..3usize {
        for y in 0..ph {
            let sy = y.min(f.height - 1);
            for x in 0..pw {
                let sx = x.min(f.width - 1);
                out.push(f.data[((sy * f.width + sx) as usize) * 3 + c] as f32 / 255.0);
            }
        }
    }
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
