// モデルの記述（`<id>.json`）を読み、一覧・取り込み・削除・取ってくるを受け持つ。
//
// 置き場: `<dataDir>/models/<id>/`。同梱の記述（builtin.json）のモデルは取ってきたファイルだけがここに入り、
// 取り込んだモデルは記述（`<id>.json`）とファイルの両方がここに入る（記述があるかで取り込んだものと見分ける）。
// `io` は Native が知っている入出力の形の名前で、知っている `io` ならコードを変えずにモデルを足せる。

use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const BUILTIN_JSON: &str = include_str!("../models/builtin.json");
const USER_AGENT: &str = concat!("WhiteCanvas-video-enhance/", env!("CARGO_PKG_VERSION"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Frame,
    Video,
    Interpolate,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Frame => "frame",
            Kind::Video => "video",
            Kind::Interpolate => "interpolate",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Io {
    SrNchw,
    VsrNtchw,
    RifeV4,
    BuiltinNearest,
}

impl Io {
    pub fn as_str(self) -> &'static str {
        match self {
            Io::SrNchw => "sr-nchw",
            Io::VsrNtchw => "vsr-ntchw",
            Io::RifeV4 => "rife-v4",
            Io::BuiltinNearest => "builtin-nearest",
        }
    }
}

/// 取ってきたものが書庫のとき、その中のどれを使うか
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveRef {
    /// 今は "7z" だけ（vs-mlrt の配布物が 7z のため）
    pub format: String,
    /// 書庫の中のパス（`/` 区切り）
    pub entry: String,
    /// 取り出したファイルの sha256（書けば確かめる）
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDesc {
    pub id: String,
    pub name: String,
    pub kind: Kind,
    /// `builtin-nearest` だけ None（.onnx を持たない）
    pub file: Option<String>,
    pub scale: u32,
    pub frames: u32,
    pub io: Io,
    pub fp16: bool,
    /// タイルの一辺（0 = 分けずに 1 枚で通す）
    pub tile: u32,
    pub license: String,
    pub url: Option<String>,
    /// `url` から取ってきたもの（書庫ならその書庫）の sha256。取り込みで書庫が無ければ `file` の sha256
    pub sha256: Option<String>,
    /// 取ってくる大きさ（Content-Length が無いときの進み具合に使う）
    pub size: Option<u64>,
    pub archive: Option<ArchiveRef>,
    /// 回帰・確かめ用の記述（`builtin-nearest` はこれが無いと断る）
    pub dev: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawArchive {
    format: String,
    entry: String,
    sha256: Option<String>,
}

// 知らない項目は無視する（新しい版の記述を古い Native でも読めるように）
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawDesc {
    id: String,
    name: String,
    kind: String,
    file: Option<String>,
    scale: u32,
    #[serde(default = "one")]
    frames: u32,
    io: String,
    #[serde(default)]
    fp16: bool,
    #[serde(default)]
    tile: u32,
    license: String,
    url: Option<String>,
    sha256: Option<String>,
    size: Option<u64>,
    archive: Option<RawArchive>,
    #[serde(default)]
    dev: bool,
}

fn one() -> u32 {
    1
}

fn bad(reason: impl Into<String>) -> String {
    format!("descriptor_invalid: {}", reason.into())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.starts_with('.')
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_' || b == b'.')
}

/// フォルダの外へ出られる名前を断る（記述は利用者が持ち込むので、`..` や区切りで別の場所に書かせない）
fn valid_file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.contains("..")
        && !name.contains(['/', '\\', ':'])
        && !name.chars().any(|c| c.is_control())
        && name.to_ascii_lowercase().ends_with(".onnx")
}

fn normalize_sha(s: &str, field: &str) -> Result<String, String> {
    let lower = s.trim().to_ascii_lowercase();
    if lower.len() == 64 && lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(lower)
    } else {
        Err(bad(format!("{field} は 64 文字の 16 進数")))
    }
}

pub fn parse_descriptor(text: &str) -> Result<ModelDesc, String> {
    let raw: RawDesc = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
    if !valid_id(&raw.id) {
        return Err(bad(format!("id: {}", raw.id)));
    }
    if raw.name.trim().is_empty() {
        return Err(bad("name が空"));
    }
    let kind = match raw.kind.as_str() {
        "frame" => Kind::Frame,
        "video" => Kind::Video,
        "interpolate" => Kind::Interpolate,
        other => return Err(bad(format!("kind: {other}"))),
    };
    let io = match raw.io.as_str() {
        "sr-nchw" => Io::SrNchw,
        "vsr-ntchw" => Io::VsrNtchw,
        "rife-v4" => Io::RifeV4,
        "builtin-nearest" => Io::BuiltinNearest,
        other => return Err(bad(format!("io: {other}"))),
    };
    let io_ok = match kind {
        Kind::Frame => matches!(io, Io::SrNchw | Io::BuiltinNearest),
        Kind::Video => io == Io::VsrNtchw,
        Kind::Interpolate => io == Io::RifeV4,
    };
    if !io_ok {
        return Err(bad(format!("kind {} に io {} は使えない", kind.as_str(), io.as_str())));
    }
    // 拡大のモデルは 1〜4 倍、補間は大きさを変えない、最近傍は 2 倍に決め打ち
    let scale_ok = match (kind, io) {
        (_, Io::BuiltinNearest) => raw.scale == 2,
        (Kind::Interpolate, _) => raw.scale == 1,
        _ => (1..=4).contains(&raw.scale),
    };
    if !scale_ok {
        return Err(bad(format!("scale: {}", raw.scale)));
    }
    let frames_ok = match kind {
        Kind::Frame => raw.frames == 1,
        // 窓の真ん中のコマを返すので奇数
        Kind::Video => raw.frames >= 3 && raw.frames <= 15 && raw.frames % 2 == 1,
        Kind::Interpolate => raw.frames == 2,
    };
    if !frames_ok {
        return Err(bad(format!("frames: {}", raw.frames)));
    }
    // タイルは重ねる幅（infer::OVERLAP = 16）の 4 倍以上。小さいとほとんど重なりだけになり、タイルの数が膨らむ
    if raw.tile != 0 && !(64..=4096).contains(&raw.tile) {
        return Err(bad(format!("tile: {}", raw.tile)));
    }
    let file = match (io, raw.file) {
        (Io::BuiltinNearest, None) => None,
        (Io::BuiltinNearest, Some(_)) => return Err(bad("builtin-nearest に file は要らない")),
        (_, None) => return Err(bad("file が無い")),
        (_, Some(f)) if !valid_file_name(&f) => return Err(bad(format!("file: {f}"))),
        (_, Some(f)) => Some(f),
    };
    if io == Io::BuiltinNearest && !raw.dev {
        return Err(bad("builtin-nearest は dev: true の記述だけ"));
    }
    let url = match raw.url {
        Some(u) if u.starts_with("https://") || u.starts_with("http://") => Some(u),
        Some(u) => return Err(bad(format!("url: {u}"))),
        None => None,
    };
    let sha256 = raw.sha256.as_deref().map(|s| normalize_sha(s, "sha256")).transpose()?;
    // 取ってきたものを確かめられないまま置かない
    if url.is_some() && sha256.is_none() {
        return Err(bad("url には sha256 が要る"));
    }
    let archive = match raw.archive {
        None => None,
        Some(a) => {
            if a.format != "7z" {
                return Err(bad(format!("archive.format: {}", a.format)));
            }
            if a.entry.is_empty() || a.entry.split(['/', '\\']).any(|p| p == "..") {
                return Err(bad(format!("archive.entry: {}", a.entry)));
            }
            if url.is_none() {
                return Err(bad("archive には url が要る"));
            }
            let sha = a.sha256.as_deref().map(|s| normalize_sha(s, "archive.sha256")).transpose()?;
            Some(ArchiveRef { format: a.format, entry: a.entry.replace('\\', "/"), sha256: sha })
        }
    };
    Ok(ModelDesc {
        id: raw.id,
        name: raw.name,
        kind,
        file,
        scale: raw.scale,
        frames: raw.frames,
        io,
        fp16: raw.fp16,
        tile: raw.tile,
        license: raw.license,
        url,
        sha256,
        size: raw.size,
        archive,
        dev: raw.dev,
    })
}

/// 同梱の記述。壊れていたら（テストで止めるので起きないはずだが）その項目だけ飛ばして知らせる
pub fn builtin() -> &'static [ModelDesc] {
    static B: OnceLock<Vec<ModelDesc>> = OnceLock::new();
    B.get_or_init(|| {
        let items: Vec<Value> = match serde_json::from_str(BUILTIN_JSON) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[video-enhance] builtin.json: {e}");
                return Vec::new();
            }
        };
        items
            .iter()
            .filter_map(|v| match parse_descriptor(&v.to_string()) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!("[video-enhance] builtin.json: {e}");
                    None
                }
            })
            .collect()
    })
}

fn is_builtin(id: &str) -> bool {
    builtin().iter().any(|d| d.id == id)
}

pub fn models_root(data_dir: &Path) -> PathBuf {
    data_dir.join("models")
}

fn model_dir(data_dir: &Path, id: &str) -> PathBuf {
    models_root(data_dir).join(id)
}

fn imported_desc_path(data_dir: &Path, id: &str) -> PathBuf {
    model_dir(data_dir, id).join(format!("{id}.json"))
}

fn read_imported(data_dir: &Path) -> Vec<ModelDesc> {
    let Ok(rd) = std::fs::read_dir(models_root(data_dir)) else { return Vec::new() };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let Some(id) = entry.file_name().to_str().map(str::to_string) else { continue };
        if !valid_id(&id) || is_builtin(&id) {
            continue;
        }
        let path = imported_desc_path(data_dir, &id);
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        match parse_descriptor(&text) {
            // フォルダ名と記述の id が食い違うものは、どちらで消すのか曖昧になるので出さない
            Ok(d) if d.id == id => out.push(d),
            Ok(_) => eprintln!("[video-enhance] {}: id がフォルダ名と違う", path.display()),
            Err(e) => eprintln!("[video-enhance] {}: {e}", path.display()),
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// id から記述を引く（同梱を先に見る）。2 つめは同梱かどうか
pub fn find(data_dir: &Path, id: &str) -> Option<(ModelDesc, bool)> {
    if let Some(d) = builtin().iter().find(|d| d.id == id) {
        return Some((d.clone(), true));
    }
    if !valid_id(id) {
        return None;
    }
    let text = std::fs::read_to_string(imported_desc_path(data_dir, id)).ok()?;
    parse_descriptor(&text).ok().filter(|d| d.id == id).map(|d| (d, false))
}

/// 推論で読む .onnx の場所（`builtin-nearest` は None）
pub fn model_file(data_dir: &Path, desc: &ModelDesc) -> Option<PathBuf> {
    desc.file.as_ref().map(|f| model_dir(data_dir, &desc.id).join(f))
}

fn installed(data_dir: &Path, desc: &ModelDesc) -> bool {
    match model_file(data_dir, desc) {
        None => true,
        Some(p) => p.is_file(),
    }
}

// ── 取ってくる処理の状態（models/list が見せる） ─────────────────────────

#[derive(Debug, Clone, Default)]
struct DlState {
    running: bool,
    done: u64,
    total: u64,
    error: Option<String>,
}

fn downloads() -> &'static Mutex<HashMap<String, DlState>> {
    static D: OnceLock<Mutex<HashMap<String, DlState>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

fn dl_snapshot(id: &str) -> DlState {
    // ロックが壊れても（別スレッドの panic）一覧は出したいので、中身をそのまま使う
    let map = downloads().lock().unwrap_or_else(|p| p.into_inner());
    map.get(id).cloned().unwrap_or_default()
}

fn dl_update(id: &str, f: impl FnOnce(&mut DlState)) {
    let mut map = downloads().lock().unwrap_or_else(|p| p.into_inner());
    f(map.entry(id.to_string()).or_default());
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub kind: Kind,
    pub scale: u32,
    pub frames: u32,
    pub io: Io,
    pub builtin: bool,
    pub installed: bool,
    pub removable: bool,
    pub downloadable: bool,
    pub size: Option<u64>,
    pub license: String,
    pub dev: bool,
    /// 取ってきている途中なら (done, total)
    pub downloading: Option<(u64, u64)>,
    /// 前回取ってきたときの失敗
    pub error: Option<String>,
}

impl ModelInfo {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "kind": self.kind.as_str(),
            "scale": self.scale,
            "frames": self.frames,
            "io": self.io.as_str(),
            "builtin": self.builtin,
            "installed": self.installed,
            "removable": self.removable,
            "downloadable": self.downloadable,
            "size": self.size,
            "license": self.license,
            "dev": self.dev,
            "downloading": self.downloading.map(|(done, total)| json!({ "done": done, "total": total })),
            "error": self.error,
        })
    }
}

fn info(data_dir: &Path, d: &ModelDesc, builtin: bool) -> ModelInfo {
    let st = dl_snapshot(&d.id);
    ModelInfo {
        id: d.id.clone(),
        name: d.name.clone(),
        kind: d.kind,
        scale: d.scale,
        frames: d.frames,
        io: d.io,
        builtin,
        installed: installed(data_dir, d),
        removable: !builtin,
        downloadable: d.url.is_some(),
        size: d.size,
        license: d.license.clone(),
        dev: d.dev,
        downloading: st.running.then_some((st.done, st.total)),
        error: st.error,
    }
}

/// 同梱（builtin.json の順）→ 取り込んだもの（id 順）
pub fn list(data_dir: &Path) -> Vec<ModelInfo> {
    let mut out: Vec<ModelInfo> = builtin().iter().map(|d| info(data_dir, d, true)).collect();
    out.extend(read_imported(data_dir).iter().map(|d| info(data_dir, d, false)));
    out
}

// ── 取り込み・削除 ──────────────────────────────────────────────────────

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn same_name(path: &Path, name: &str) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case(name))
}

/// `.json` 1 つと、その記述の `file` を `<dataDir>/models/<id>/` に写す。同じ id の取り込み済みは置き換える。
/// 記述に `url` があれば `.onnx` は無くてもよい（あとで取ってくる）
pub fn import(data_dir: &Path, paths: &[PathBuf]) -> Result<String, String> {
    let jsons: Vec<&PathBuf> = paths
        .iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")))
        .collect();
    let [json_path] = jsons.as_slice() else {
        return Err("import_needs_one_json".into());
    };
    let text = std::fs::read_to_string(json_path).map_err(|e| format!("import_read: {}: {e}", json_path.display()))?;
    let desc = parse_descriptor(&text)?;
    if is_builtin(&desc.id) {
        return Err(format!("model_builtin: {}", desc.id));
    }
    let model_src = match &desc.file {
        None => None,
        Some(f) => paths.iter().find(|p| same_name(p, f)),
    };
    // 思っていないファイルを黙って捨てない（選び間違いに気づけるように）
    if let Some(extra) = paths.iter().find(|p| p != json_path && Some(*p) != model_src) {
        return Err(format!("import_unexpected_file: {}", extra.display()));
    }
    if let (Some(f), None) = (&desc.file, model_src) {
        if desc.url.is_none() {
            return Err(format!("import_file_missing: {f}"));
        }
    }
    if let Some(src) = model_src {
        // 書庫で配るものは書庫の sha256 なので、取り出したファイルの sha256 があればそちらで確かめる
        let expected = match &desc.archive {
            Some(a) => a.sha256.clone(),
            None => desc.sha256.clone(),
        };
        if let Some(expected) = expected {
            let got = sha256_file(src)?;
            if got != expected {
                return Err(format!("sha256_mismatch: {}", src.display()));
            }
        }
    }

    let root = models_root(data_dir);
    std::fs::create_dir_all(&root).map_err(|e| format!("mkdir {}: {e}", root.display()))?;
    // 途中で失敗しても前の取り込みを壊さないよう、別のフォルダに揃えてから入れ替える（`.` 始まりは id にならない）
    let staging = root.join(format!(".import-{}", desc.id));
    if staging.exists() {
        std::fs::remove_dir_all(&staging).map_err(|e| format!("remove {}: {e}", staging.display()))?;
    }
    let result = (|| -> Result<(), String> {
        std::fs::create_dir_all(&staging).map_err(|e| format!("mkdir {}: {e}", staging.display()))?;
        if let (Some(src), Some(f)) = (model_src, &desc.file) {
            std::fs::copy(src, staging.join(f)).map_err(|e| format!("copy {}: {e}", src.display()))?;
        }
        std::fs::write(staging.join(format!("{}.json", desc.id)), &text).map_err(|e| format!("write: {e}"))?;
        let dest = model_dir(data_dir, &desc.id);
        if dest.exists() {
            std::fs::remove_dir_all(&dest).map_err(|e| format!("remove {}: {e}", dest.display()))?;
        }
        std::fs::rename(&staging, &dest).map_err(|e| format!("rename {}: {e}", dest.display()))
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    result.map(|_| desc.id)
}

/// 取り込んだモデルを消す。同梱は消せない
pub fn remove(data_dir: &Path, id: &str) -> Result<(), String> {
    if is_builtin(id) {
        return Err(format!("model_builtin: {id}"));
    }
    if !valid_id(id) || !imported_desc_path(data_dir, id).is_file() {
        return Err(format!("model_not_found: {id}"));
    }
    if dl_snapshot(id).running {
        return Err(format!("model_busy: {id}"));
    }
    let dir = model_dir(data_dir, id);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("remove {}: {e}", dir.display()))?;
    dl_update(id, |s| *s = DlState::default());
    Ok(())
}

// ── 取ってくる ──────────────────────────────────────────────────────────

/// 受信が何も届かないまま待つ長さ。回線が無応答で止まったとき `read` が返らず、「取っている途中」の印が
/// 残ったまま再試行もできなくなるのを防ぐ。全体の時間には上限を付けない（TensorRT の組は 2GB 近くあり、
/// 遅い回線では何十分もかかるため）
pub(crate) const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) fn http_agent() -> ureq::Agent {
    http_agent_with_idle(IDLE_TIMEOUT)
}

/// テストで短い時間切れを使うために分けてある
pub(crate) fn http_agent_with_idle(idle: Duration) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_global(None)
        // 応答の見出しを待つ長さと、1 回の読み取りで待つ長さ（= 何も届かない時間）だけを区切る
        .timeout_recv_response(Some(idle))
        .timeout_per_read(Some(idle))
        .user_agent(USER_AGENT)
        .build();
    config.into()
}

/// 裏のスレッドで動かす処理を、panic も含めて必ず `Result` にする。
/// panic のまま抜けると、「取っている途中」の印を戻す処理が走らず、アプリを起動し直すまで取り直せなくなる
pub(crate) fn run_catching(f: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            Err(format!("download_panicked: {msg}"))
        }
    }
}

/// url を part に書きながら sha256 を計る。合わなければ part を消して断る
fn fetch_verified(url: &str, part: &Path, expected_sha: &str, expected_size: u64, progress: &impl Fn(u64, u64)) -> Result<(), String> {
    fetch_verified_with(&http_agent(), url, part, expected_sha, expected_size, progress)
}

fn fetch_verified_with(
    agent: &ureq::Agent,
    url: &str,
    part: &Path,
    expected_sha: &str,
    expected_size: u64,
    progress: &impl Fn(u64, u64),
) -> Result<(), String> {
    let result = (|| -> Result<String, String> {
        let mut resp = agent.get(url).call().map_err(|e| format!("download_failed: GET {url}: {e}"))?;
        let total = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(expected_size);
        let mut reader = resp.body_mut().as_reader();
        let mut file = std::fs::File::create(part).map_err(|e| format!("create {}: {e}", part.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut done: u64 = 0;
        let mut last = Instant::now();
        progress(0, total);
        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("download_failed: read {url}: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| format!("write {}: {e}", part.display()))?;
            hasher.update(&buf[..n]);
            done += n as u64;
            if last.elapsed() >= Duration::from_millis(300) {
                progress(done, total);
                last = Instant::now();
            }
        }
        file.flush().map_err(|e| format!("write {}: {e}", part.display()))?;
        progress(done, total);
        Ok(hex(&hasher.finalize()))
    })();
    match result {
        Ok(got) if got == expected_sha => Ok(()),
        Ok(_) => {
            let _ = std::fs::remove_file(part);
            Err("sha256_mismatch".into())
        }
        Err(e) => {
            let _ = std::fs::remove_file(part);
            Err(e)
        }
    }
}

fn extract_7z_entry(archive: &Path, entry: &str, dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive).map_err(|e| format!("open {}: {e}", archive.display()))?;
    let mut reader = sevenz_rust2::ArchiveReader::new(std::io::BufReader::new(file), sevenz_rust2::Password::empty())
        .map_err(|e| format!("archive_invalid: {e}"))?;
    // 7z の中の名前は作った環境で区切りが違うことがあるので、`/` にそろえて探す
    let name = reader
        .archive()
        .files
        .iter()
        .find(|f| !f.is_directory() && f.name().replace('\\', "/") == entry)
        .map(|f| f.name().to_string())
        .ok_or_else(|| format!("archive_entry_missing: {entry}"))?;
    let bytes = reader.read_file(&name).map_err(|e| format!("archive_invalid: {e}"))?;
    std::fs::write(dest, bytes).map_err(|e| format!("write {}: {e}", dest.display()))
}

/// 記述の url から取ってきて `<dataDir>/models/<id>/<file>` に置く（裏のスレッドから呼ぶ。終わるまで返らない）
pub fn download(data_dir: &Path, id: &str, progress: impl Fn(u64, u64)) -> Result<(), String> {
    let (desc, _) = find(data_dir, id).ok_or_else(|| format!("model_not_found: {id}"))?;
    let (Some(url), Some(sha), Some(file)) = (&desc.url, &desc.sha256, &desc.file) else {
        return Err(format!("model_not_downloadable: {id}"));
    };
    let dir = model_dir(data_dir, id);
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let dest = dir.join(file);
    match &desc.archive {
        None => {
            let part = dir.join(format!("{file}.part"));
            fetch_verified(url, &part, sha, desc.size.unwrap_or(0), &progress)?;
            std::fs::rename(&part, &dest).map_err(|e| format!("rename {}: {e}", dest.display()))
        }
        Some(a) => {
            let archive_part = dir.join(format!("{id}.{}.part", a.format));
            fetch_verified(url, &archive_part, sha, desc.size.unwrap_or(0), &progress)?;
            let part = dir.join(format!("{file}.part"));
            let extracted = extract_7z_entry(&archive_part, &a.entry, &part).and_then(|_| match &a.sha256 {
                Some(expected) if sha256_file(&part)? != *expected => Err("sha256_mismatch".to_string()),
                _ => Ok(()),
            });
            let _ = std::fs::remove_file(&archive_part);
            if let Err(e) = extracted {
                let _ = std::fs::remove_file(&part);
                return Err(e);
            }
            std::fs::rename(&part, &dest).map_err(|e| format!("rename {}: {e}", dest.display()))
        }
    }
}

/// 裏のスレッドで取ってくる。進み具合と失敗は `list` の `downloading` / `error` に出る。取ってきている途中なら何もしない
pub fn start_download(data_dir: &Path, id: &str) -> Result<(), String> {
    let (desc, _) = find(data_dir, id).ok_or_else(|| format!("model_not_found: {id}"))?;
    if desc.url.is_none() {
        return Err(format!("model_not_downloadable: {id}"));
    }
    {
        let mut map = downloads().lock().unwrap_or_else(|p| p.into_inner());
        let st = map.entry(id.to_string()).or_default();
        if st.running {
            return Ok(());
        }
        *st = DlState { running: true, done: 0, total: desc.size.unwrap_or(0), error: None };
    }
    let data_dir = data_dir.to_path_buf();
    let id = id.to_string();
    std::thread::spawn(move || {
        // panic（7z の展開など）でも running を戻して error を書く。戻さないと次の start_download が何もせず返り続ける
        let result = run_catching(|| {
            download(&data_dir, &id, |done, total| {
                dl_update(&id, |s| {
                    s.done = done;
                    s.total = total;
                })
            })
        });
        if let Err(e) = &result {
            eprintln!("[video-enhance] download {id}: {e}");
        }
        dl_update(&id, |s| {
            s.running = false;
            s.error = result.err();
        });
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wc-ve-models-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn desc_json(overrides: Value) -> String {
        let mut base = json!({
            "id": "my-model", "name": "My", "kind": "frame", "file": "my.onnx",
            "scale": 4, "frames": 1, "io": "sr-nchw", "fp16": false, "tile": 256, "license": "MIT"
        });
        for (k, v) in overrides.as_object().unwrap() {
            if v.is_null() {
                base.as_object_mut().unwrap().remove(k);
            } else {
                base[k] = v.clone();
            }
        }
        base.to_string()
    }

    fn sha_hex(bytes: &[u8]) -> String {
        hex(&Sha256::digest(bytes))
    }

    /// 1 回だけ応える HTTP サーバー。返す URL を返す
    fn serve_once(body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = Vec::new();
                let mut b = [0u8; 1];
                while !req.ends_with(b"\r\n\r\n") {
                    if s.read(&mut b).unwrap_or(0) == 0 {
                        break;
                    }
                    req.push(b[0]);
                }
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
            }
        });
        format!("http://127.0.0.1:{port}/model")
    }

    #[test]
    fn builtin_json_parses_and_ids_are_fixed() {
        let ids: Vec<&str> = builtin().iter().map(|d| d.id.as_str()).collect();
        let raw: Vec<Value> = serde_json::from_str(BUILTIN_JSON).unwrap();
        assert_eq!(ids.len(), raw.len(), "builtin.json に読めない記述がある");
        for id in ["realesr-animevideov3", "realesr-general-x4v3", "rife-v4"] {
            assert!(ids.contains(&id), "{id} が無い");
        }
        assert!(builtin().iter().all(|d| d.url.is_some() && d.sha256.is_some() && !d.dev));
    }

    #[test]
    fn parse_accepts_valid_descriptor() {
        let d = parse_descriptor(&desc_json(json!({}))).unwrap();
        assert_eq!(d.kind, Kind::Frame);
        assert_eq!(d.io, Io::SrNchw);
        assert_eq!(d.file.as_deref(), Some("my.onnx"));
    }

    #[test]
    fn parse_rejects_unknown_io_and_kind() {
        assert!(parse_descriptor(&desc_json(json!({ "io": "magic" }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "kind": "audio" }))).is_err());
    }

    #[test]
    fn parse_rejects_kind_io_mismatch() {
        assert!(parse_descriptor(&desc_json(json!({ "io": "rife-v4" }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "kind": "video", "frames": 5 }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "kind": "interpolate", "io": "sr-nchw", "scale": 1, "frames": 2 }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "kind": "video", "io": "vsr-ntchw", "frames": 5 }))).is_ok());
    }

    #[test]
    fn parse_rejects_scale_out_of_range() {
        assert!(parse_descriptor(&desc_json(json!({ "scale": 0 }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "scale": 5 }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "scale": 1 }))).is_ok());
    }

    #[test]
    fn parse_rejects_tiny_tiles() {
        // 重ねる幅（16）に近いタイルは、ほとんど重なりだけになってタイルの数が膨らむので断る
        for t in [1, 16, 32, 63, 4097] {
            assert!(parse_descriptor(&desc_json(json!({ "tile": t }))).is_err(), "tile {t} を通した");
        }
        for t in [0, 64, 512, 4096] {
            assert!(parse_descriptor(&desc_json(json!({ "tile": t }))).is_ok(), "tile {t} を断った");
        }
    }

    #[test]
    fn parse_rejects_unsafe_file_names() {
        for f in ["../evil.onnx", "a/b.onnx", "a\\b.onnx", "C:x.onnx", "..onnx", "model.bin", ""] {
            assert!(parse_descriptor(&desc_json(json!({ "file": f }))).is_err(), "{f} を通した");
        }
        assert!(parse_descriptor(&desc_json(json!({ "file": null }))).is_err());
    }

    #[test]
    fn parse_rules_for_builtin_nearest_and_url() {
        let nearest = json!({ "io": "builtin-nearest", "file": null, "scale": 2, "dev": true });
        assert!(parse_descriptor(&desc_json(nearest.clone())).is_ok());
        assert!(parse_descriptor(&desc_json(json!({ "io": "builtin-nearest", "file": null, "scale": 2 }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "io": "builtin-nearest", "file": null, "scale": 4, "dev": true }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "url": "https://example.com/m.onnx" }))).is_err(), "sha256 の無い url");
        assert!(parse_descriptor(&desc_json(json!({ "url": "file:///c/m.onnx", "sha256": "a".repeat(64) }))).is_err());
        assert!(parse_descriptor(&desc_json(json!({ "sha256": "xyz" }))).is_err());
    }

    #[test]
    fn import_copies_and_lists_as_removable() {
        let src = temp_dir("import-src");
        let data = temp_dir("import-data");
        let onnx = b"fake onnx";
        std::fs::write(src.join("my.onnx"), onnx).unwrap();
        std::fs::write(src.join("my.json"), desc_json(json!({ "sha256": sha_hex(onnx) }))).unwrap();
        let id = import(&data, &[src.join("my.json"), src.join("my.onnx")]).unwrap();
        assert_eq!(id, "my-model");
        assert_eq!(std::fs::read(data.join("models/my-model/my.onnx")).unwrap(), onnx);
        let item = list(&data).into_iter().find(|m| m.id == "my-model").unwrap();
        assert!(item.removable && item.installed && !item.builtin);
        // 置き換えもできる
        assert_eq!(import(&data, &[src.join("my.json"), src.join("my.onnx")]).unwrap(), "my-model");
        remove(&data, "my-model").unwrap();
        assert!(!data.join("models/my-model").exists());
        assert!(list(&data).iter().all(|m| m.id != "my-model"));
    }

    #[test]
    fn import_rejects_bad_inputs() {
        let src = temp_dir("import-bad");
        let data = temp_dir("import-bad-data");
        std::fs::write(src.join("my.onnx"), b"x").unwrap();
        std::fs::write(src.join("my.json"), desc_json(json!({}))).unwrap();
        std::fs::write(src.join("b.json"), desc_json(json!({ "id": "realesr-animevideov3" }))).unwrap();
        std::fs::write(src.join("sha.json"), desc_json(json!({ "sha256": "0".repeat(64) }))).unwrap();
        assert!(import(&data, &[src.join("my.onnx")]).unwrap_err().starts_with("import_needs_one_json"));
        assert!(import(&data, &[src.join("my.json")]).unwrap_err().starts_with("import_file_missing"));
        assert!(import(&data, &[src.join("b.json"), src.join("my.onnx")]).unwrap_err().starts_with("model_builtin"));
        assert!(import(&data, &[src.join("sha.json"), src.join("my.onnx")]).unwrap_err().starts_with("sha256_mismatch"));
        assert!(!data.join("models/my-model").exists());
    }

    #[test]
    fn dev_nearest_is_listed_only_after_import() {
        let src = temp_dir("nearest");
        let data = temp_dir("nearest-data");
        assert!(list(&data).iter().all(|m| m.io != Io::BuiltinNearest));
        std::fs::write(
            src.join("n.json"),
            desc_json(json!({ "id": "dev-nearest", "io": "builtin-nearest", "file": null, "scale": 2, "dev": true })),
        )
        .unwrap();
        import(&data, &[src.join("n.json")]).unwrap();
        let item = list(&data).into_iter().find(|m| m.id == "dev-nearest").unwrap();
        assert!(item.installed && item.dev);
    }

    #[test]
    fn remove_rejects_builtin() {
        let data = temp_dir("remove-builtin");
        assert!(remove(&data, "realesr-animevideov3").unwrap_err().starts_with("model_builtin"));
        assert!(remove(&data, "nope").unwrap_err().starts_with("model_not_found"));
    }

    #[test]
    fn download_keeps_only_verified_files() {
        let src = temp_dir("dl-src");
        let data = temp_dir("dl-data");
        let body = b"onnx bytes".to_vec();
        // sha256 が合わない → 何も残さない
        let url = serve_once(body.clone());
        std::fs::write(src.join("bad.json"), desc_json(json!({ "url": url, "sha256": "0".repeat(64) }))).unwrap();
        import(&data, &[src.join("bad.json")]).unwrap();
        assert_eq!(download(&data, "my-model", |_, _| {}).unwrap_err(), "sha256_mismatch");
        let left: Vec<_> = std::fs::read_dir(data.join("models/my-model")).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("my-model.json")]);
        // 合う → 置かれる
        let url = serve_once(body.clone());
        std::fs::write(src.join("good.json"), desc_json(json!({ "url": url, "sha256": sha_hex(&body) }))).unwrap();
        import(&data, &[src.join("good.json")]).unwrap();
        let seen = std::cell::Cell::new(0u64);
        download(&data, "my-model", |d, _| seen.set(d)).unwrap();
        assert_eq!(seen.get(), body.len() as u64);
        assert_eq!(std::fs::read(data.join("models/my-model/my.onnx")).unwrap(), body);
        assert!(!data.join("models/my-model/my.onnx.part").exists());
    }

    #[test]
    fn download_extracts_entry_from_7z() {
        let src = temp_dir("dl7z-src");
        let data = temp_dir("dl7z-data");
        let onnx = b"inner onnx".to_vec();
        let archive = src.join("m.7z");
        {
            let f = std::fs::File::create(&archive).unwrap();
            let mut w = sevenz_rust2::ArchiveWriter::new(f).unwrap();
            w.push_archive_entry(sevenz_rust2::ArchiveEntry::new_file("sub/my.onnx"), Some(onnx.as_slice())).unwrap();
            w.push_archive_entry(sevenz_rust2::ArchiveEntry::new_file("other.onnx"), Some(&b"no"[..])).unwrap();
            w.finish().unwrap();
        }
        let bytes = std::fs::read(&archive).unwrap();
        let url = serve_once(bytes.clone());
        let archive_desc = json!({ "format": "7z", "entry": "sub/my.onnx", "sha256": sha_hex(&onnx) });
        std::fs::write(src.join("a.json"), desc_json(json!({ "url": url, "sha256": sha_hex(&bytes), "archive": archive_desc }))).unwrap();
        import(&data, &[src.join("a.json")]).unwrap();
        download(&data, "my-model", |_, _| {}).unwrap();
        assert_eq!(std::fs::read(data.join("models/my-model/my.onnx")).unwrap(), onnx);
        let names: Vec<_> = std::fs::read_dir(data.join("models/my-model")).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(names.len(), 2, "書庫や .part が残っている: {names:?}");
    }

    #[test]
    fn start_download_reports_error_in_list() {
        let src = temp_dir("bg-src");
        let data = temp_dir("bg-data");
        let url = serve_once(b"zzz".to_vec());
        std::fs::write(src.join("bg.json"), desc_json(json!({ "id": "bg-model", "url": url, "sha256": "1".repeat(64) }))).unwrap();
        import(&data, &[src.join("bg.json")]).unwrap();
        start_download(&data, "bg-model").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let item = list(&data).into_iter().find(|m| m.id == "bg-model").unwrap();
            if item.downloading.is_none() {
                assert_eq!(item.error.as_deref(), Some("sha256_mismatch"));
                assert!(!item.installed);
                break;
            }
            assert!(Instant::now() < deadline, "終わらない");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn run_catching_turns_panic_into_error() {
        let r = run_catching(|| panic!("boom"));
        assert_eq!(r.unwrap_err(), "download_panicked: boom");
        let r = run_catching(|| Err("x".into()));
        assert_eq!(r.unwrap_err(), "x");
        assert!(run_catching(|| Ok(())).is_ok());
    }

    /// 見出しと本文の一部を送ったあと、何も送らずにつなぎっぱなしにするサーバー
    fn serve_stalling(declared: usize, sent: Vec<u8>) -> (String, std::sync::mpsc::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = Vec::new();
                let mut b = [0u8; 1];
                while !req.ends_with(b"\r\n\r\n") {
                    if s.read(&mut b).unwrap_or(0) == 0 {
                        break;
                    }
                    req.push(b[0]);
                }
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n");
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&sent);
                let _ = s.flush();
                // テストが終わるまで閉じない（閉じると read が 0 を返して時間切れを試せない）
                let _ = rx.recv_timeout(Duration::from_secs(30));
            }
        });
        (format!("http://127.0.0.1:{port}/model"), tx)
    }

    #[test]
    fn fetch_fails_when_body_stalls() {
        let dir = temp_dir("stall");
        let (url, stop) = serve_stalling(1000, b"partial".to_vec());
        let part = dir.join("m.part");
        let agent = http_agent_with_idle(Duration::from_millis(500));
        let started = Instant::now();
        let r = fetch_verified_with(&agent, &url, &part, &"0".repeat(64), 1000, &|_, _| {});
        let _ = stop.send(());
        let e = r.unwrap_err();
        assert!(e.starts_with("download_failed"), "{e}");
        assert!(started.elapsed() < Duration::from_secs(10), "時間切れにならない");
        assert!(!part.exists(), "途中の .part が残っている");
    }

    #[test]
    fn idle_timeout_is_set_and_no_global_cap() {
        let cfg = http_agent().config().clone();
        assert_eq!(cfg.timeout_per_read(), Some(IDLE_TIMEOUT));
        assert_eq!(cfg.timeouts().recv_response, Some(IDLE_TIMEOUT));
        assert_eq!(cfg.timeouts().global, None);
        assert_eq!(cfg.timeouts().recv_body, None);
    }

}
