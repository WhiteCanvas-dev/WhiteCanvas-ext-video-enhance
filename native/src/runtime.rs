// ONNX Runtime を取ってきて読み込み、推論のセッションを作る。
//
// 組（stack）は 2 つあり、置き場を分ける（1 つのプロセスに読み込める onnxruntime.dll は 1 つだけなので混ぜない）:
// - DirectML: `<dataDir>/runtime/`（`onnxruntime.dll` と `DirectML.dll`。どの GPU でも動く）
// - TensorRT: `<dataDir>/runtime-trt/`（ONNX Runtime の GPU 版・CUDA・cuBLAS・cuDNN・TensorRT。NVIDIA の GPU だけ。速い）
//
// どちらも公式の配布物（zip / NuGet のパッケージ）から、HTTP の Range で目録と目的のファイルだけを読んで展開する
// （版と取り出したファイルの sha256 は固定）。TensorRT の組はダウンロードで約 1.3GB あるので、利用者が設定で
// TensorRT を選んで処理を始めたときか、画面のボタンを押したときだけ取ってくる（「自動」は自分では取りに行かない）。
//
// どちらの組を読むかは、最初に推論のセッションを作るとき（= そのプロセスで最初の区間）に設定から決め、
// プロセスが終わるまで変えない。設定を変えたら、アプリを起動し直したあとに切り替わる（status の `restartNeeded`）。
//
// DLL の読み込み: 依存する DLL は名前で探されるので、Windows の system32 の古い DirectML.dll や、利用者が入れた別の版の
// CUDA が使われないよう、置き場のものをフルパスで先に読み込んでおく（一度読み込まれた名前は、その後も同じものが使われる）。
// TensorRT が実行時に名前で読む DLL（GPU ごとの部品など）のために、置き場を DLL の探し先にも足す。

use crate::models;
use ort::ep::ExecutionProvider;
use ort::session::Session;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// ort 2.0.0-rc.15 は ORT の API 17 以上を使う。DirectML 版の NuGet は 1.24.4 が最新（DirectML は保守のみになった）
pub const ORT_VERSION: &str = "1.24.4";
/// Microsoft.ML.OnnxRuntime.DirectML 1.24.4 の nuspec が指す版
pub const DML_VERSION: &str = "1.15.4";
/// ONNX Runtime 1.24.4 の GPU 版（CUDA 12）が組まれた版（ORT の CI の setup_env_cuda12.bat・set-winenv.yml）
pub const TRT_VERSION: &str = "10.14.1.48";
pub const CUDA_VERSION: &str = "12.8";
/// TensorRT・CUDA の EP の DLL は cudnn64_9.dll を読み込み時に要る（TensorRT で動かす間は cuDNN の本体は使わない）。cuDNN 9 は版の間で ABI を保つので、
/// CUDA 12.8 と同じ頃の 9.8 にした
pub const CUDNN_VERSION: &str = "9.8.0.87";

pub struct RuntimeFile {
    /// 置き場に置く名前
    pub name: &'static str,
    /// zip（NuGet のパッケージも zip）
    pub url: &'static str,
    /// zip の中のパス
    pub entry: &'static str,
    /// 取り出したファイルの大きさと sha256
    pub size: u64,
    pub sha256: &'static str,
    /// zip の中での（圧縮された）大きさ。取ってくる量の見積もり
    pub packed: u64,
}

/// DirectML の組（読み込む順。DirectML.dll を先に）
pub const FILES: [RuntimeFile; 2] = [
    RuntimeFile {
        name: "DirectML.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
        entry: "bin/x64-win/DirectML.dll",
        size: 18_527_776,
        sha256: "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1",
        packed: 9_332_741,
    },
    RuntimeFile {
        name: "onnxruntime.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
        entry: "runtimes/win-x64/native/onnxruntime.dll",
        size: 17_328_152,
        sha256: "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40",
        packed: 6_039_111,
    },
];

const ORT_GPU_ZIP: &str = "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/onnxruntime-win-x64-gpu-1.24.4.zip";
const CUDART_ZIP: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip";
const CUBLAS_ZIP: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip";
const CUFFT_ZIP: &str =
    "https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.3.83-archive.zip";
const CUDNN_ZIP: &str =
    "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.8.0.87_cuda12-archive.zip";
const TRT_ZIP: &str =
    "https://developer.download.nvidia.com/compute/machine-learning/tensorrt/10.14.1/zip/TensorRT-10.14.1.48.Windows.win10.cuda-12.9.zip";

/// TensorRT の組のうち GPU に関わらず要るもの（onnxruntime の 4 つは ORT が自分のフォルダから読む）。
/// ORT の TensorRT の EP は、メモリーの確保などに CUDA の EP の DLL（onnxruntime_providers_cuda.dll）を使うので、
/// それと、それが読み込み時に要る cuFFT も入れる（無いと「CUDA Provider not available」でセッションを作れない）
pub const TRT_FILES: [RuntimeFile; 12] = [
    RuntimeFile {
        name: "cudart64_12.dll",
        url: CUDART_ZIP,
        entry: "cuda_cudart-windows-x86_64-12.8.90-archive/bin/cudart64_12.dll",
        size: 573_952,
        sha256: "c2c9a9c22a9bcba90e261825968836787b331038047a26770cffb7a583c28344",
        packed: 169_821,
    },
    RuntimeFile {
        name: "cublasLt64_12.dll",
        url: CUBLAS_ZIP,
        entry: "libcublas-windows-x86_64-12.8.4.1-archive/bin/cublasLt64_12.dll",
        size: 674_667_520,
        sha256: "b199d1ff892a81b7fd3d57ba1781549609b41500b36008fef326038393ad46c7",
        packed: 476_493_365,
    },
    RuntimeFile {
        name: "cublas64_12.dll",
        url: CUBLAS_ZIP,
        entry: "libcublas-windows-x86_64-12.8.4.1-archive/bin/cublas64_12.dll",
        size: 113_716_224,
        sha256: "9513540e4ec4c51ee9e7304138c2cc255c29a8c181f9e80c38efa25738becd99",
        packed: 86_788_408,
    },
    RuntimeFile {
        name: "cufft64_11.dll",
        url: CUFFT_ZIP,
        entry: "libcufft-windows-x86_64-11.3.3.83-archive/bin/cufft64_11.dll",
        size: 276_121_600,
        sha256: "f4fea9227b14843894ad5436725f9638b172171142c95291fc6ae7a493248221",
        packed: 190_453_191,
    },
    RuntimeFile {
        name: "cudnn64_9.dll",
        url: CUDNN_ZIP,
        entry: "cudnn-windows-x86_64-9.8.0.87_cuda12-archive/bin/cudnn64_9.dll",
        size: 265_760,
        sha256: "0edb24306db36121137a3150ac55015aee174d4582d5b807bd3220180a7a57db",
        packed: 116_747,
    },
    // CUDA の EP が作る cuDNN のハンドル（cudnnCreate）は、cudnn64_9.dll が名前で読むこれを要る（無いとプロセスごと落ちる）
    RuntimeFile {
        name: "cudnn_graph64_9.dll",
        url: CUDNN_ZIP,
        entry: "cudnn-windows-x86_64-9.8.0.87_cuda12-archive/bin/cudnn_graph64_9.dll",
        size: 2_239_520,
        sha256: "22c21907fb2108259cb25738156f4459c12c0a001715bbb6d5aafac150060e85",
        packed: 826_690,
    },
    RuntimeFile {
        name: "nvinfer_10.dll",
        url: TRT_ZIP,
        entry: "TensorRT-10.14.1.48/bin/nvinfer_10.dll",
        size: 432_108_144,
        sha256: "0cab075337d91a599cec6971f77145c5901656dab3ea18b8352210d62e0cd90e",
        packed: 222_285_394,
    },
    RuntimeFile {
        name: "nvonnxparser_10.dll",
        url: TRT_ZIP,
        entry: "TensorRT-10.14.1.48/bin/nvonnxparser_10.dll",
        size: 3_069_040,
        sha256: "388c70a1d7f8c89e202f00e9d21b63216bf7233b81393366792411ce24d4039e",
        packed: 1_268_605,
    },
    RuntimeFile {
        name: "onnxruntime_providers_shared.dll",
        url: ORT_GPU_ZIP,
        entry: "onnxruntime-win-x64-gpu-1.24.4/lib/onnxruntime_providers_shared.dll",
        size: 22_040,
        sha256: "1bcbad19d14bc8395c1422c752e9e4cdd79e316e2582cdcd767bb8f500cdae99",
        packed: 12_398,
    },
    RuntimeFile {
        name: "onnxruntime_providers_cuda.dll",
        url: ORT_GPU_ZIP,
        entry: "onnxruntime-win-x64-gpu-1.24.4/lib/onnxruntime_providers_cuda.dll",
        size: 275_606_552,
        sha256: "ce1c698cae708fd4ed9ab36eddf256213df40779d0806d20f32132c5d422da72",
        packed: 163_552_351,
    },
    RuntimeFile {
        name: "onnxruntime_providers_tensorrt.dll",
        url: ORT_GPU_ZIP,
        entry: "onnxruntime-win-x64-gpu-1.24.4/lib/onnxruntime_providers_tensorrt.dll",
        size: 833_048,
        sha256: "f22e863b26a69d30004ebb2157a06d9581fa593c74463b2991ba720a3be33608",
        packed: 308_831,
    },
    RuntimeFile {
        name: "onnxruntime.dll",
        url: ORT_GPU_ZIP,
        entry: "onnxruntime-win-x64-gpu-1.24.4/lib/onnxruntime.dll",
        size: 14_430_752,
        sha256: "3b46571d12a9567791a42a2b2967a79c4e2e957aacdba09a2ddb4fb391707baa",
        packed: 5_150_152,
    },
];

/// 先にフルパスで読み込む DLL（依存される順）
const TRT_PRELOAD: [&str; 8] = [
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cufft64_11.dll",
    "cudnn_graph64_9.dll",
    "cudnn64_9.dll",
    "nvinfer_10.dll",
    "nvonnxparser_10.dll",
];

/// エンジンを組み立てるときに TensorRT が読む、GPU の世代ごとの部品（compute capability ごとに 1 つ。全部で 1.6GB あるので
/// 自分の GPU の分だけ取る）。ここに無い世代（Pascal 以前など）は TensorRT 10.14 の対象外として扱う
const fn builder(cc: &'static str, name: &'static str, entry: &'static str, size: u64, sha256: &'static str, packed: u64) -> (&'static str, RuntimeFile) {
    (cc, RuntimeFile { name, url: TRT_ZIP, entry, size, sha256, packed })
}

pub const TRT_BUILDERS: [(&str, RuntimeFile); 6] = [
    builder(
        "7.5",
        "nvinfer_builder_resource_sm75_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm75_10.dll",
        157_635_696,
        "fd0723a034b35a40d1fe4112034d66a0d158ee715f355e9f760e3b54f8b1597a",
        97_767_093,
    ),
    builder(
        "8.0",
        "nvinfer_builder_resource_sm80_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm80_10.dll",
        256_759_408,
        "63b4dbd4bdc7bb31122cb0d58896fd16e8f6459f3f56018fc33c654b866ec5c1",
        171_525_037,
    ),
    builder(
        "8.6",
        "nvinfer_builder_resource_sm86_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm86_10.dll",
        241_579_120,
        "5736e2ac38cf1e0793a64d26a399068a99131c39c2e9fef8d60d868ee013b979",
        159_100_433,
    ),
    builder(
        "8.9",
        "nvinfer_builder_resource_sm89_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm89_10.dll",
        254_356_592,
        "0ce6ca9fb0ba168b46598601b960e3541e06f11d539d5ca25bff639e16a0de0d",
        169_031_182,
    ),
    builder(
        "9.0",
        "nvinfer_builder_resource_sm90_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm90_10.dll",
        661_620_848,
        "7722fa1d3e2c2f86383a3d150decfaaa335f16d597f2c0ae066dcf37cd70d960",
        492_293_877,
    ),
    builder(
        "12.0",
        "nvinfer_builder_resource_sm120_10.dll",
        "TensorRT-10.14.1.48/bin/nvinfer_builder_resource_sm120_10.dll",
        377_526_896,
        "59236b4560fd2c942e1650c64583f8b6c7468e8e58ee80d6fac2c9f738288bd4",
        258_671_244,
    ),
];

/// その GPU の世代の部品
pub fn builder_for(cc: &str) -> Option<&'static RuntimeFile> {
    TRT_BUILDERS.iter().find(|(c, _)| *c == cc).map(|(_, f)| f)
}

// ── 種類 ───────────────────────────────────────────────────────────────

/// 推論を実際に動かしているもの（status に出す）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    DirectMl,
    TensorRt,
    Cpu,
}

impl Provider {
    pub fn as_str(self) -> &'static str {
        match self {
            Provider::DirectMl => "directml",
            Provider::TensorRt => "tensorrt",
            Provider::Cpu => "cpu",
        }
    }
}

/// 読み込む ONNX Runtime の組
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stack {
    DirectMl,
    TensorRt,
}

impl Stack {
    pub fn as_str(self) -> &'static str {
        match self {
            Stack::DirectMl => "directml",
            Stack::TensorRt => "tensorrt",
        }
    }

    pub fn parse(s: &str) -> Option<Stack> {
        match s {
            "directml" => Some(Stack::DirectMl),
            "tensorrt" => Some(Stack::TensorRt),
            _ => None,
        }
    }
}

/// 設定「動かし方」（`provider`）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pref {
    /// NVIDIA の GPU で TensorRT の組が入っていれば TensorRT、そうでなければ DirectML
    #[default]
    Auto,
    DirectMl,
    TensorRt,
}

impl Pref {
    /// 知らない値・無いときは「自動」
    pub fn parse(s: Option<&str>) -> Pref {
        match s {
            Some("directml") => Pref::DirectMl,
            Some("tensorrt") => Pref::TensorRt,
            _ => Pref::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Pref::Auto => "auto",
            Pref::DirectMl => "directml",
            Pref::TensorRt => "tensorrt",
        }
    }
}

/// 設定と状況から、読むべき組を決める（純粋な関数。`resolve` が実際の状況を渡す）
pub fn choose_stack(pref: Pref, trt_supported: bool, trt_installed: bool, trt_failed_before: bool) -> Stack {
    match pref {
        Pref::DirectMl => Stack::DirectMl,
        // 利用者が選んだので、前に失敗していても試す（取ってくるのは JS / ensure_runtime）
        Pref::TensorRt if trt_supported => Stack::TensorRt,
        Pref::TensorRt => Stack::DirectMl,
        // 「自動」は自分では取りに行かない（入っていなければ DirectML）。前の起動で TensorRT のセッションを作れなかったら
        // DirectML にしておく（同じ失敗をくり返して遅い CPU で動かさない）
        Pref::Auto if trt_supported && trt_installed && !trt_failed_before => Stack::TensorRt,
        Pref::Auto => Stack::DirectMl,
    }
}

pub fn runtime_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime")
}

pub fn trt_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime-trt")
}

/// TensorRT のエンジンと計測の記録の置き場（一度組み立てたエンジンを次から使う）
pub fn trt_cache_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("trt-cache")
}

fn all_present(dir: &Path, files: &[&RuntimeFile]) -> bool {
    files.iter().all(|f| std::fs::metadata(dir.join(f.name)).map(|m| m.len() == f.size).unwrap_or(false))
}

/// DirectML の組が置いてあるか（大きさで見る。sha256 は取ってきたときに確かめている）
pub fn installed(data_dir: &Path) -> bool {
    all_present(&runtime_dir(data_dir), &FILES.iter().collect::<Vec<_>>())
}

/// この GPU 向けの TensorRT の組（GPU が対象外なら None）
fn trt_files(gpu: &NvidiaGpu) -> Option<Vec<&'static RuntimeFile>> {
    let b = builder_for(&gpu.compute_cap)?;
    let mut v: Vec<&RuntimeFile> = TRT_FILES.iter().collect();
    v.push(b);
    Some(v)
}

pub fn trt_installed(data_dir: &Path) -> bool {
    match nvidia_gpu().as_ref().and_then(trt_files) {
        Some(files) => all_present(&trt_dir(data_dir), &files),
        None => false,
    }
}

// ── NVIDIA の GPU ───────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaGpu {
    pub name: String,
    /// 例 "8.9"
    pub compute_cap: String,
}

/// `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader` の 1 行目（TensorRT は GPU 0 を使う）
pub fn parse_nvidia_smi(out: &str) -> Option<NvidiaGpu> {
    let line = out.lines().map(str::trim).find(|l| !l.is_empty())?;
    let (name, cc) = line.rsplit_once(',')?;
    let cc = cc.trim();
    let mut parts = cc.split('.');
    let ok = parts.next().is_some_and(|m| m.parse::<u32>().is_ok()) && parts.next().is_some_and(|m| m.parse::<u32>().is_ok());
    if !ok || name.trim().is_empty() {
        return None;
    }
    Some(NvidiaGpu { name: name.trim().to_string(), compute_cap: cc.to_string() })
}

/// NVIDIA の GPU（ドライバーと一緒に入る nvidia-smi で調べる。無ければ NVIDIA ではない）。プロセスの間 1 回だけ調べる
pub fn nvidia_gpu() -> &'static Option<NvidiaGpu> {
    static G: OnceLock<Option<NvidiaGpu>> = OnceLock::new();
    G.get_or_init(|| {
        use std::os::windows::process::CommandExt;
        // 窓を出さない（Native はコンソールを持たないので、出すと黒い窓が一瞬見える）
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut child = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name,compute_cap", "--format=csv,noheader"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .stdin(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .ok()?;
        // ドライバーの具合で返らないことがあるので待つのは 10 秒まで
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(st)) if st.success() => break,
                Ok(Some(_)) | Err(_) => return None,
                Ok(None) if start.elapsed() > Duration::from_secs(10) => {
                    let _ = child.kill();
                    return None;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
        let mut out = String::new();
        child.stdout.take()?.read_to_string(&mut out).ok()?;
        parse_nvidia_smi(&out)
    })
}

// ── 前の起動で TensorRT が動かなかった印 ─────────────────────────────────

fn trt_failed_path(data_dir: &Path) -> PathBuf {
    trt_cache_dir(data_dir).join("failed.txt")
}

/// 印の中身（版が変わったら印は無いものとする。取り直したものなら動くかもしれないので）
fn trt_failed_note(data_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(trt_failed_path(data_dir)).ok()?;
    let (ver, why) = text.split_once('\n')?;
    (ver.trim() == TRT_VERSION).then(|| why.trim().to_string())
}

fn mark_trt_failed(data_dir: &Path, why: &str) {
    let dir = trt_cache_dir(data_dir);
    let _ = std::fs::create_dir_all(&dir);
    if let Err(e) = std::fs::write(trt_failed_path(data_dir), format!("{TRT_VERSION}\n{why}")) {
        eprintln!("[video-enhance] TensorRT の失敗の印を書けない: {e}");
    }
}

fn clear_trt_failed(data_dir: &Path) {
    let _ = std::fs::remove_file(trt_failed_path(data_dir));
}

// TensorRT のセッションを作る前に「試している途中」の印（trying-*.txt）を書き、最初の 1 回を通せたら消す。
// プロセスごと落ちる失敗（開発中に 0xc0000409 が出た）では Err が返らず failed.txt を書けないので、次の起動で
// 残っている trying の印を失敗とみなす。印はセッションごとに別のファイル（同時に 2 つ作ることがあるため）

fn trying_prefix() -> &'static str {
    "trying-"
}

/// 残っている trying の印（このプロセスが書いたものは、まだ見る前に sweep するので含まれない）
fn leftover_trying(data_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(trt_cache_dir(data_dir)) else { return Vec::new() };
    rd.filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(trying_prefix()) && n.ends_with(".txt")))
        .collect()
}

/// 前の起動の trying の印が残っていれば失敗の印に変える（プロセスで 1 回だけ。TensorRT の組を読む前に呼ぶ）
fn sweep_trying(data_dir: &Path) {
    if with_state(|s| std::mem::replace(&mut s.swept, true)) {
        return;
    }
    let left = leftover_trying(data_dir);
    if left.is_empty() {
        return;
    }
    let what = std::fs::read_to_string(&left[0]).unwrap_or_default();
    mark_trt_failed(data_dir, &format!("tensorrt_crashed: 前の起動で TensorRT の準備中にプロセスが終わった ({})", what.trim()));
    for p in left {
        let _ = std::fs::remove_file(p);
    }
}

/// TensorRT のセッションを試している間の印と、エンジンの組み立て中の数え。最初の 1 回を通したら（か失敗で）捨てる
pub struct TrtPending {
    trying: PathBuf,
    building: bool,
}

static BUILDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TRYING_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl TrtPending {
    fn start(data_dir: &Path, model: &Path, key: &str) -> Self {
        let dir = trt_cache_dir(data_dir);
        let _ = std::fs::create_dir_all(&dir);
        let n = TRYING_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let trying = dir.join(format!("{}{}-{n}.txt", trying_prefix(), std::process::id()));
        if let Err(e) = std::fs::write(&trying, format!("{key} {}", model.display())) {
            eprintln!("[video-enhance] TensorRT の trying の印を書けない: {e}");
        }
        // エンジンがキャッシュに無ければ組み立てる（数十秒〜数分）。その間だけ segment/status の building を立てる
        let building = !engine_cached(&dir, key);
        if building {
            BUILDS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Self { trying, building }
    }
}

impl TrtPending {
    /// 最初の 1 回を通せた: 前の失敗の印も消す（取り直した・ドライバを直したなどで動くようになった）
    pub fn succeeded(self, data_dir: &Path) {
        clear_trt_failed(data_dir);
        drop(self);
    }
}

impl Drop for TrtPending {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.trying);
        if self.building {
            BUILDS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// TensorRT のエンジンを組み立てている最中か（segment/status の building）
pub fn building() -> bool {
    BUILDS.load(std::sync::atomic::Ordering::SeqCst) > 0
}

/// キャッシュに `<key>_….engine` があるか（ORT はキャッシュの名前を `<prefix>_<hash>_<n>_<fp16>_<sm>.engine` にする）
fn engine_cached(dir: &Path, key: &str) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    let head = format!("{key}_");
    rd.filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .any(|n| n.starts_with(&head) && n.ends_with(".engine"))
}

/// GPU のセッションを作れなかったときにどうするか
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFailure {
    /// CPU で続ける（DirectML の組: GPU が使えない PC でも動かすため）
    UseCpu,
    /// 区間を失敗にする（TensorRT の組: CPU で何時間も走らせず、起動し直して DirectML にしてもらう）
    Fail,
}

pub fn on_gpu_failure(stack: Stack) -> GpuFailure {
    match stack {
        Stack::DirectMl => GpuFailure::UseCpu,
        Stack::TensorRt => GpuFailure::Fail,
    }
}

/// TensorRT で動かせなかったと記録して、区間を失敗にする理由を返す（セッションを作れない・最初の 1 回が通らない）
pub fn tensorrt_failed(data_dir: &Path, what: &str) -> String {
    let why = format!("tensorrt_session_failed: {what}");
    mark_trt_failed(data_dir, &why);
    with_state(|s| s.trt_error = Some(why.clone()));
    why
}

// ── 状態（runtime/status が見せる） ─────────────────────────────────────

#[derive(Default)]
struct Dl {
    downloading: bool,
    done: u64,
    total: u64,
    error: Option<String>,
}

impl Dl {
    fn progress(&self) -> Option<Value> {
        self.downloading.then(|| json!({ "done": self.done, "total": self.total }))
    }
}

#[derive(Default)]
struct State {
    dml: Dl,
    trt: Dl,
    /// 読み込みの失敗（DirectML の組の）
    load_error: Option<String>,
    /// TensorRT を使えなかった理由（読み込み・セッション）
    trt_error: Option<String>,
    /// 最後に作ったセッションのプロバイダー（作る前は読み込んだ時点の見込み）
    provider: Option<Provider>,
    /// 読み込んだ組
    loaded: Option<Stack>,
    /// 設定（最後に JS から渡された値）
    pref: Pref,
    /// 前の起動の trying の印を片付けた
    swept: bool,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State::default()))
}

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    // 別スレッドの panic でロックが壊れても状態は出したいので、中身をそのまま使う
    let mut s = state().lock().unwrap_or_else(|p| p.into_inner());
    f(&mut s)
}

/// JS から設定を受け取る（runtime/status・segment/start のたび）
pub fn set_preference(pref: Pref) {
    with_state(|s| s.pref = pref);
}

/// 今の状況で読むべき組
pub fn wanted_stack(data_dir: &Path) -> Stack {
    sweep_trying(data_dir);
    let pref = with_state(|s| s.pref);
    let supported = nvidia_gpu().as_ref().is_some_and(|g| builder_for(&g.compute_cap).is_some());
    choose_stack(pref, supported, trt_installed(data_dir), trt_failed_note(data_dir).is_some())
}

fn stack_installed(data_dir: &Path, stack: Stack) -> bool {
    match stack {
        Stack::DirectMl => installed(data_dir),
        Stack::TensorRt => trt_installed(data_dir),
    }
}

pub fn status_json(data_dir: &Path) -> Value {
    // 前の起動の trying の印を先に失敗の印に変えてから見る
    sweep_trying(data_dir);
    let dml_installed = installed(data_dir);
    let gpu = nvidia_gpu().clone();
    let files = gpu.as_ref().and_then(trt_files);
    let trt_inst = files.as_ref().is_some_and(|f| all_present(&trt_dir(data_dir), f));
    let failed = trt_failed_note(data_dir);
    let wanted = wanted_stack(data_dir);
    with_state(|s| {
        json!({
            "installed": dml_installed,
            "version": ORT_VERSION,
            "directmlVersion": DML_VERSION,
            "provider": s.provider.map(|p| p.as_str()),
            "error": s.dml.error.clone().or_else(|| s.load_error.clone()),
            "progress": s.dml.progress(),
            "preference": s.pref.as_str(),
            "wanted": wanted.as_str(),
            "ready": stack_installed(data_dir, wanted),
            "loaded": s.loaded.map(|l| l.as_str()),
            // 読み込んだ組は変えられない（1 つのプロセスに onnxruntime.dll は 1 つ）。設定と違えば起動し直すと切り替わる
            "restartNeeded": s.loaded.is_some_and(|l| l != wanted),
            "tensorrt": {
                "gpu": gpu.as_ref().map(|g| json!({ "name": g.name, "computeCap": g.compute_cap })),
                "supported": files.is_some(),
                "installed": trt_inst,
                "progress": s.trt.progress(),
                "error": s.trt.error.clone().or_else(|| s.trt_error.clone()),
                "failedBefore": failed,
                "downloadBytes": files.as_ref().map(|f| f.iter().map(|x| x.packed).sum::<u64>()),
                "installBytes": files.as_ref().map(|f| f.iter().map(|x| x.size).sum::<u64>()),
                "version": TRT_VERSION,
                "cudaVersion": CUDA_VERSION,
                "cudnnVersion": CUDNN_VERSION,
            },
        })
    })
}

// ── 取ってくる（zip の中の 1 ファイルを Range で） ───────────────────────

fn le16(b: &[u8], at: usize) -> Result<u64, String> {
    b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]]) as u64).ok_or_else(|| "zip_invalid: 短い".to_string())
}

fn le32(b: &[u8], at: usize) -> Result<u64, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64).ok_or_else(|| "zip_invalid: 短い".to_string())
}

/// 末尾の EOCD から (目録の位置, 目録の大きさ)。ZIP64 は使わない（どの配布物も 4GB 未満で、ZIP64 の印も無い）
pub(crate) fn parse_eocd(tail: &[u8]) -> Result<(u64, u64), String> {
    let pos = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("zip_invalid: EOCD が無い")?;
    let size = le32(tail, pos + 12)?;
    let offset = le32(tail, pos + 16)?;
    if offset == 0xffff_ffff || size == 0xffff_ffff {
        return Err("zip_invalid: ZIP64 は扱わない".into());
    }
    Ok((offset, size))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CentralEntry {
    pub method: u16,
    pub compressed: u64,
    pub uncompressed: u64,
    pub local_offset: u64,
}

/// 目録から `entry` を探す
pub(crate) fn find_central(cd: &[u8], entry: &str) -> Result<CentralEntry, String> {
    let mut at = 0usize;
    while at + 46 <= cd.len() {
        if cd[at..at + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("zip_invalid: 目録が壊れている".into());
        }
        let name_len = le16(cd, at + 28)? as usize;
        let extra_len = le16(cd, at + 30)? as usize;
        let comment_len = le16(cd, at + 32)? as usize;
        let name = cd.get(at + 46..at + 46 + name_len).ok_or("zip_invalid: 名前が短い")?;
        if name == entry.as_bytes() {
            return Ok(CentralEntry {
                method: le16(cd, at + 10)? as u16,
                compressed: le32(cd, at + 20)?,
                uncompressed: le32(cd, at + 24)?,
                local_offset: le32(cd, at + 42)?,
            });
        }
        at += 46 + name_len + extra_len + comment_len;
    }
    Err(format!("zip_entry_missing: {entry}"))
}

/// `Content-Range: bytes 0-0/12345` の全体の大きさ
pub(crate) fn content_range_total(v: &str) -> Option<u64> {
    let total = v.trim().strip_prefix("bytes ")?.split_once('/')?.1.trim();
    total.parse().ok()
}

/// Range の要求を送る。206 でなければ断る（200 で全体が来ると数百 MB 読むことになるため）
fn range_request(agent: &ureq::Agent, url: &str, from: u64, to: u64) -> Result<ureq::http::Response<ureq::Body>, String> {
    let resp = agent
        .get(url)
        .header("Range", &format!("bytes={from}-{to}"))
        .call()
        .map_err(|e| format!("download_failed: GET {url}: {e}"))?;
    if resp.status().as_u16() != 206 {
        return Err(format!("download_failed: Range が使えない ({})", resp.status()));
    }
    Ok(resp)
}

fn get_range(agent: &ureq::Agent, url: &str, from: u64, to: u64) -> Result<Vec<u8>, String> {
    let mut resp = range_request(agent, url, from, to)?;
    resp.body_mut()
        .with_config()
        .limit(to - from + 1)
        .read_to_vec()
        .map_err(|e| format!("download_failed: read {url}: {e}"))
}

/// 配布物の全体の大きさ（最初の 1 バイトを頼んで Content-Range から読む。GitHub の Release の置き場は
/// 末尾からの Range（`bytes=-N`）に答えないので、末尾の位置を自分で出す）
fn total_size(agent: &ureq::Agent, url: &str) -> Result<u64, String> {
    let resp = range_request(agent, url, 0, 0)?;
    resp.headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .and_then(content_range_total)
        .ok_or_else(|| format!("download_failed: Content-Range が無い ({url})"))
}

/// zip の `entry` を `dest` に取り出す（`.part` に書いて sha256 が合えば名前を変える）
fn fetch_zip_entry(f: &RuntimeFile, dest: &Path, progress: &dyn Fn(u64)) -> Result<(), String> {
    let agent = models::http_agent();
    let total = total_size(&agent, f.url)?;
    // EOCD は末尾 22 バイト + コメント（最大 65535）の中にある
    let tail = get_range(&agent, f.url, total.saturating_sub(65557), total - 1)?;
    let (cd_off, cd_size) = parse_eocd(&tail)?;
    if cd_size == 0 {
        return Err("zip_invalid: 目録が空".into());
    }
    let cd = get_range(&agent, f.url, cd_off, cd_off + cd_size - 1)?;
    let ent = find_central(&cd, f.entry)?;
    if ent.uncompressed != f.size || ent.compressed == 0 {
        return Err(format!("runtime_size_mismatch: {}", f.name));
    }
    // ローカルヘッダーの拡張の長さは目録と違うことがあるので、ローカルヘッダーを読んで本体の位置を決める
    let lh = get_range(&agent, f.url, ent.local_offset, ent.local_offset + 29)?;
    if lh.get(0..4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
        return Err("zip_invalid: ローカルヘッダーが無い".into());
    }
    let data_off = ent.local_offset + 30 + le16(&lh, 26)? + le16(&lh, 28)?;
    let mut resp = range_request(&agent, f.url, data_off, data_off + ent.compressed - 1)?;
    let raw = resp.body_mut().as_reader();
    let mut reader: Box<dyn Read> = match ent.method {
        0 => Box::new(raw),
        8 => Box::new(flate2::read::DeflateDecoder::new(raw)),
        m => return Err(format!("zip_invalid: 圧縮方式 {m}")),
    };

    let part = dest.with_extension("part");
    let result = (|| -> Result<(), String> {
        let mut file = std::fs::File::create(&part).map_err(|e| format!("create {}: {e}", part.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut done = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("download_failed: read {}: {e}", f.url))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(|e| format!("write {}: {e}", part.display()))?;
            hasher.update(&buf[..n]);
            done += n as u64;
            progress(done);
        }
        file.flush().map_err(|e| format!("write {}: {e}", part.display()))?;
        drop(file);
        if models::hex(&hasher.finalize()) != f.sha256 {
            return Err(format!("sha256_mismatch: {}", f.name));
        }
        std::fs::rename(&part, dest).map_err(|e| format!("rename {}: {e}", dest.display()))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}

/// その組のファイルの一覧（TensorRT は GPU が対象外ならエラー）
fn files_of(stack: Stack) -> Result<Vec<&'static RuntimeFile>, String> {
    match stack {
        Stack::DirectMl => Ok(FILES.iter().collect()),
        Stack::TensorRt => {
            let gpu = nvidia_gpu().as_ref().ok_or("tensorrt_no_nvidia_gpu")?;
            trt_files(gpu).ok_or_else(|| format!("tensorrt_unsupported_gpu: {} (compute capability {})", gpu.name, gpu.compute_cap))
        }
    }
}

fn dir_of(data_dir: &Path, stack: Stack) -> PathBuf {
    match stack {
        Stack::DirectMl => runtime_dir(data_dir),
        Stack::TensorRt => trt_dir(data_dir),
    }
}

/// 足りないファイルを取ってくる（呼んだスレッドで待つ）。`progress(done, total)` は取り出したバイト数
pub fn download_stack(data_dir: &Path, stack: Stack, progress: impl Fn(u64, u64)) -> Result<(), String> {
    let files = files_of(stack)?;
    let dir = dir_of(data_dir, stack);
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut base = 0u64;
    progress(0, total);
    for f in files {
        let dest = dir.join(f.name);
        let ok = std::fs::metadata(&dest).map(|m| m.len() == f.size).unwrap_or(false);
        if !ok {
            let last = std::cell::Cell::new(Instant::now());
            fetch_zip_entry(f, &dest, &|done| {
                if last.get().elapsed() >= Duration::from_millis(300) {
                    progress(base + done, total);
                    last.set(Instant::now());
                }
            })?;
        }
        base += f.size;
        progress(base, total);
    }
    if stack == Stack::TensorRt {
        // 取り直した: 前の失敗は、版の違いか欠けたファイルのせいだったかもしれないので、もう一度試せるようにする
        clear_trt_failed(data_dir);
        for p in leftover_trying(data_dir) {
            let _ = std::fs::remove_file(p);
        }
    }
    Ok(())
}

/// DirectML の組を取ってくる（以前からの口。テストと ensure_runtime が使う）
pub fn download(data_dir: &Path, progress: impl Fn(u64, u64)) -> Result<(), String> {
    download_stack(data_dir, Stack::DirectMl, progress)
}

/// 裏で取ってくる（runtime/download）。進み具合と失敗は runtime/status で見せる
pub fn start_download(data_dir: &Path, stack: Stack) -> Result<(), String> {
    // GPU が対象外なら、裏に回す前に断る（画面に理由を出す）
    files_of(stack)?;
    let already = with_state(|s| {
        let d = match stack {
            Stack::DirectMl => &mut s.dml,
            Stack::TensorRt => &mut s.trt,
        };
        if d.downloading {
            return true;
        }
        *d = Dl { downloading: true, ..Dl::default() };
        false
    });
    if already {
        return Ok(());
    }
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        let set = move |f: &dyn Fn(&mut Dl)| {
            with_state(|s| match stack {
                Stack::DirectMl => f(&mut s.dml),
                Stack::TensorRt => f(&mut s.trt),
            })
        };
        // panic でも downloading を戻して error を書く（戻さないと、起動し直すまで取り直せない）
        let r = models::run_catching(|| {
            download_stack(&dir, stack, |done, total| {
                set(&|d: &mut Dl| {
                    d.done = done;
                    d.total = total;
                })
            })
        });
        set(&|d: &mut Dl| {
            d.downloading = false;
            d.error = r.clone().err();
        });
    });
    Ok(())
}

// ── 読み込み・セッション ─────────────────────────────────────────────────

fn env_slot() -> &'static Mutex<Option<&'static ort::environment::Environment>> {
    static E: OnceLock<Mutex<Option<&'static ort::environment::Environment>>> = OnceLock::new();
    E.get_or_init(|| Mutex::new(None))
}

/// TensorRT の組の依存をフルパスで読み込み、置き場を DLL の探し先に足す
fn prepare_trt_dlls(dir: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: NUL で終わる UTF-16 のパスを渡す。プロセス全体の探し先が変わるが、このプロセスが名前で読む DLL は
    // ORT と TensorRT のものだけ
    let ok = unsafe { windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW(wide.as_ptr()) };
    if ok == 0 {
        return Err(format!("tensorrt_load: SetDllDirectory {}: {}", dir.display(), std::io::Error::last_os_error()));
    }
    for name in TRT_PRELOAD {
        let p = dir.join(name);
        ort::util::preload_dylib(&p).map_err(|e| format!("tensorrt_load: {}: {e}", p.display()))?;
    }
    Ok(())
}

fn init_ort(dll: &Path) -> Result<&'static ort::environment::Environment, String> {
    let env = ort::init_from(dll)
        .map_err(|e| format!("runtime_load: {}: {e}", dll.display()))?
        .with_name("video-enhance")
        .build()
        .map_err(|e| format!("runtime_load: {e}"))?;
    Ok(Box::leak(Box::new(env)))
}

/// ORT を読み込む（1 回だけ。失敗は覚えず、置き直したあとにもう一度試せるようにする）。
/// TensorRT の組を読むはずで依存を読み込めなければ、DirectML の組に戻す（ORT を読む前なので戻せる）
fn environment(data_dir: &Path) -> Result<&'static ort::environment::Environment, String> {
    let mut slot = env_slot().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(env) = *slot {
        return Ok(env);
    }
    let mut stack = wanted_stack(data_dir);
    if stack == Stack::TensorRt {
        if !trt_installed(data_dir) {
            return Err("tensorrt_runtime_missing".into());
        }
        if let Err(e) = prepare_trt_dlls(&trt_dir(data_dir)) {
            eprintln!("[video-enhance] TensorRT の組を読み込めないので DirectML で動かす: {e}");
            mark_trt_failed(data_dir, &e);
            with_state(|s| s.trt_error = Some(e));
            stack = Stack::DirectMl;
        }
    }
    let env = match stack {
        Stack::TensorRt => init_ort(&trt_dir(data_dir).join("onnxruntime.dll"))?,
        Stack::DirectMl => {
            if !installed(data_dir) {
                return Err("runtime_missing".into());
            }
            let dir = runtime_dir(data_dir);
            let dml = dir.join("DirectML.dll");
            ort::util::preload_dylib(&dml).map_err(|e| format!("runtime_load: {}: {e}", dml.display()))?;
            init_ort(&dir.join("onnxruntime.dll"))?
        }
    };
    *slot = Some(env);
    // セッションを作る前の見込み
    let guess = match stack {
        Stack::TensorRt if ort::ep::TensorRT::is_available().unwrap_or(false) => Provider::TensorRt,
        Stack::DirectMl if ort::ep::DirectML::is_available().unwrap_or(false) => Provider::DirectMl,
        _ => Provider::Cpu,
    };
    with_state(|s| {
        s.loaded = Some(stack);
        if s.provider.is_none() {
            s.provider = Some(guess);
        }
    });
    Ok(env)
}

/// 読むべき組が無ければ取ってきて（呼んだスレッドで待つ）、ORT を読み込む。
/// TensorRT の組を取ってくるのは、利用者が設定で TensorRT を選んだときだけ（「自動」は入っていなければ DirectML になる）
pub fn ensure_runtime(data_dir: &Path) -> Result<(), String> {
    let loaded = with_state(|s| s.loaded);
    if loaded.is_none() {
        let stack = wanted_stack(data_dir);
        if !stack_installed(data_dir, stack) {
            download_stack(data_dir, stack, |_, _| {})?;
        }
    }
    match ensure_env(data_dir) {
        // TensorRT の依存を読めずに DirectML に戻したが、DirectML の組が無い
        Err(e) if e == "runtime_missing" => {
            download(data_dir, |_, _| {})?;
            ensure_env(data_dir).map(|_| ())
        }
        r => r.map(|_| ()),
    }
}

fn ensure_env(data_dir: &Path) -> Result<&'static ort::environment::Environment, String> {
    environment(data_dir).inspect_err(|e| with_state(|s| s.load_error = Some(e.clone())))
}

/// TensorRT のエンジンの形の範囲（入力 1 つ。`min` / `opt` / `max` は同じ長さ）。
/// 形ごとにエンジンを組み立て直すと数分かかるので、範囲を決めて 1 つのエンジンで済ませる（infer.rs が決める）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtProfile {
    pub min: Vec<i64>,
    pub opt: Vec<i64>,
    pub max: Vec<i64>,
    /// キャッシュの名前の頭（モデルと範囲ごと。範囲の違うエンジンが同じ名前で上書きし合わないように）
    pub key: String,
    /// fp16 で組み立てるか
    pub fp16: bool,
}

fn dims(v: &[i64]) -> String {
    v.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x")
}

/// ORT の TensorRT の EP の書き方（`入力名:1x3x64x64`）
pub fn profile_shape(input: &str, shape: &[i64]) -> String {
    format!("{input}:{}", dims(shape))
}

fn base_builder(env: &ort::environment::Environment) -> Result<ort::session::builder::SessionBuilder, String> {
    Session::builder(env)
        .map_err(|e| e.to_string())?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| e.to_string())
}

fn build_dml(env: &ort::environment::Environment, model: &Path, dml: bool) -> Result<Session, String> {
    let mut b = base_builder(env)?;
    if dml {
        // DirectML の EP はメモリーの型の使い回しと並列実行に対応しない（ORT の説明）
        b = b
            .with_memory_pattern(false)
            .map_err(|e| e.to_string())?
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .with_execution_providers([ort::ep::DirectML::default()
                .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
                .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
                .build()
                // 黙って CPU に落ちると、status が DirectML のまま遅くなるので失敗として受け取る
                .error_on_failure()])
            .map_err(|e| e.to_string())?;
    }
    b.commit_from_file(model).map_err(|e| e.to_string())
}

/// 入力の名前（形の範囲を書くのに要る）。最適化をせずに CPU で開いて読むだけ
fn first_input(env: &ort::environment::Environment, model: &Path) -> Result<String, String> {
    let s = Session::builder(env)
        .map_err(|e| e.to_string())?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Disable)
        .map_err(|e| e.to_string())?
        .commit_from_file(model)
        .map_err(|e| e.to_string())?;
    Ok(s.inputs().first().ok_or("model_invalid: 入力が無い")?.name().to_string())
}

fn build_trt(env: &ort::environment::Environment, data_dir: &Path, model: &Path, profile: &TrtProfile) -> Result<Session, String> {
    let input = first_input(env, model)?;
    let cache = trt_cache_dir(data_dir);
    std::fs::create_dir_all(&cache).map_err(|e| format!("mkdir {}: {e}", cache.display()))?;
    let cache_s = cache.to_string_lossy().to_string();
    let ep = ort::ep::TensorRT::default()
        .with_device_id(0)
        .with_fp16(profile.fp16)
        .with_engine_cache(true)
        .with_engine_cache_path(&cache_s)
        .with_engine_cache_prefix(&profile.key)
        .with_timing_cache(true)
        .with_timing_cache_path(&cache_s)
        .with_profile_min_shapes(profile_shape(&input, &profile.min))
        .with_profile_opt_shapes(profile_shape(&input, &profile.opt))
        .with_profile_max_shapes(profile_shape(&input, &profile.max))
        .build()
        // 黙って CPU に落ちると、status が TensorRT のまま遅くなるので失敗として受け取る
        .error_on_failure();
    base_builder(env)?
        .with_execution_providers([ep])
        .map_err(|e| e.to_string())?
        .commit_from_file(model)
        .map_err(|e| e.to_string())
}

/// モデルのセッションを作る。使ったものを status に出す。
/// DirectML の組: DirectML → 作れなければ CPU。
/// TensorRT の組: TensorRT → 作れなければ `tensorrt_session_failed` で失敗（CPU には落とさない。同じプロセスで DirectML
/// には戻せないので、印を残して次の起動から「自動」は DirectML にする）。`profile` は TensorRT のエンジンの形の範囲。
/// TensorRT のときは `TrtPending` も返す（呼んだ側が最初の 1 回を通すまで持ち、通したら捨てる）
pub fn create_session(data_dir: &Path, model: &Path, profile: &TrtProfile) -> Result<(Session, Provider, Option<TrtPending>), String> {
    let env = ensure_env(data_dir)?;
    let stack = with_state(|s| s.loaded).unwrap_or(Stack::DirectMl);
    let mut pending = None;
    let first = match stack {
        Stack::DirectMl => build_dml(env, model, true).map(|s| (s, Provider::DirectMl)),
        Stack::TensorRt => {
            pending = Some(TrtPending::start(data_dir, model, &profile.key));
            build_trt(env, data_dir, model, profile).map(|s| (s, Provider::TensorRt))
        }
    };
    let (session, provider) = match first {
        Ok(s) => s,
        Err(gpu_err) => match on_gpu_failure(stack) {
            GpuFailure::Fail => {
                eprintln!("[video-enhance] TensorRT のセッションを作れない: {gpu_err}");
                return Err(tensorrt_failed(data_dir, &gpu_err));
            }
            GpuFailure::UseCpu => {
                eprintln!("[video-enhance] {} のセッションを作れないので CPU で動かす: {gpu_err}", stack.as_str());
                let s = build_dml(env, model, false).map_err(|e| format!("model_load: {}: {e}", model.display()))?;
                (s, Provider::Cpu)
            }
        },
    };
    with_state(|s| s.provider = Some(provider));
    Ok((session, provider, pending))
}

/// 確かめ用: CPU だけのセッション（GPU と速さ・結果を比べる）
#[cfg(test)]
pub fn create_cpu_session(data_dir: &Path, model: &Path) -> Result<Session, String> {
    build_dml(ensure_env(data_dir)?, model, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 無圧縮（stored）の zip を手で組む
    fn stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in files {
            let off = out.len() as u32;
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&0u32.to_le_bytes()); // crc（使わない）
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&3u16.to_le_bytes()); // ローカルだけ拡張を付けて、目録と食い違わせる
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&[0, 0, 0]);
            out.extend_from_slice(data);
            central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&off.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        let cd_len = central.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn zip_central_directory() {
        let zip = stored_zip(&[("a/x.txt", b"hello"), ("bin/x64-win/DirectML.dll", b"dll-bytes")]);
        let (off, size) = parse_eocd(&zip).expect("eocd");
        let cd = &zip[off as usize..(off + size) as usize];
        let e = find_central(cd, "bin/x64-win/DirectML.dll").expect("entry");
        assert_eq!((e.method, e.compressed, e.uncompressed), (0, 9, 9));
        let lh = &zip[e.local_offset as usize..];
        let data_off = 30 + le16(lh, 26).unwrap() as usize + le16(lh, 28).unwrap() as usize;
        assert_eq!(&lh[data_off..data_off + 9], b"dll-bytes");
        assert!(find_central(cd, "nope").is_err());
        assert!(parse_eocd(b"not a zip at all, nothing here").is_err());
    }

    #[test]
    fn content_range() {
        assert_eq!(content_range_total("bytes 0-0/280958859"), Some(280_958_859));
        assert_eq!(content_range_total("bytes 0-0/*"), None);
        assert_eq!(content_range_total("0-0/5"), None);
    }

    #[test]
    fn nvidia_smi_line() {
        assert_eq!(
            parse_nvidia_smi("NVIDIA GeForce RTX 4070 SUPER, 8.9\r\nNVIDIA GeForce GTX 1080, 6.1\r\n"),
            Some(NvidiaGpu { name: "NVIDIA GeForce RTX 4070 SUPER".into(), compute_cap: "8.9".into() })
        );
        assert_eq!(parse_nvidia_smi(""), None);
        assert_eq!(parse_nvidia_smi("No devices were found"), None);
        assert_eq!(parse_nvidia_smi("X, [N/A]"), None);
    }

    fn temp_data(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wc-ve-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(trt_cache_dir(&d)).unwrap();
        d
    }

    #[test]
    fn gpu_failure_never_falls_to_cpu_on_tensorrt() {
        assert_eq!(on_gpu_failure(Stack::TensorRt), GpuFailure::Fail);
        assert_eq!(on_gpu_failure(Stack::DirectMl), GpuFailure::UseCpu);
    }

    #[test]
    fn trying_marker_lifecycle() {
        let d = temp_data("trying");
        // 試している途中の印は書かれ、通せたら消える。組み立ての数えも戻る
        let p = TrtPending::start(&d, Path::new("m.onnx"), "m_t512");
        assert_eq!(leftover_trying(&d).len(), 1);
        assert!(building());
        p.succeeded(&d);
        assert!(leftover_trying(&d).is_empty());
        assert!(trt_failed_note(&d).is_none());
        // プロセスごと落ちた: 印が残る（drop されない）→ 次の起動の sweep で失敗の印になる
        let crashed = TrtPending::start(&d, Path::new("m.onnx"), "m_t512");
        std::mem::forget(crashed);
        BUILDS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(leftover_trying(&d).len(), 1);
        with_state(|s| s.swept = false);
        sweep_trying(&d);
        assert!(leftover_trying(&d).is_empty());
        assert!(trt_failed_note(&d).is_some_and(|w| w.starts_with("tensorrt_crashed")));
        // 2 回目の sweep は何もしない（このプロセスが書いた印を失敗にしない）
        let again = TrtPending::start(&d, Path::new("m.onnx"), "m_t512");
        sweep_trying(&d);
        assert_eq!(leftover_trying(&d).len(), 1);
        drop(again);
        assert!(leftover_trying(&d).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn engine_cache_lookup() {
        let d = temp_data("engine");
        let dir = trt_cache_dir(&d);
        assert!(!engine_cached(&dir, "rife-v4_1088x1920"));
        std::fs::write(dir.join("rife-v4_1088x1920_9296787296483297917_0_fp16_sm89.engine"), b"x").unwrap();
        assert!(engine_cached(&dir, "rife-v4_1088x1920"));
        // 似た名前（大きさの違うもの）は別
        assert!(!engine_cached(&dir, "rife-v4_1088x192"));
        assert!(!engine_cached(&dir, "rife-v4_736x1440"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn stack_choice() {
        use Pref::*;
        // 自動: 対象の GPU で入っていて前に失敗していなければ TensorRT
        assert_eq!(choose_stack(Auto, true, true, false), Stack::TensorRt);
        assert_eq!(choose_stack(Auto, true, false, false), Stack::DirectMl);
        assert_eq!(choose_stack(Auto, true, true, true), Stack::DirectMl);
        assert_eq!(choose_stack(Auto, false, true, false), Stack::DirectMl);
        // TensorRT を選んだ: GPU が対象なら（入っていなくても = 取ってくる・前に失敗していても）TensorRT
        assert_eq!(choose_stack(TensorRt, true, false, true), Stack::TensorRt);
        assert_eq!(choose_stack(TensorRt, false, false, false), Stack::DirectMl);
        assert_eq!(choose_stack(DirectMl, true, true, false), Stack::DirectMl);
        assert_eq!(Pref::parse(Some("tensorrt")), TensorRt);
        assert_eq!(Pref::parse(Some("?")), Auto);
        assert_eq!(Pref::parse(None), Auto);
    }

    #[test]
    fn builder_parts_cover_known_generations() {
        assert_eq!(builder_for("8.9").map(|f| f.name), Some("nvinfer_builder_resource_sm89_10.dll"));
        assert!(builder_for("6.1").is_none());
        // RTX 4070 の組の取ってくる量（README に書く値）
        let gpu = NvidiaGpu { name: "x".into(), compute_cap: "8.9".into() };
        let files = trt_files(&gpu).unwrap();
        let packed: u64 = files.iter().map(|f| f.packed).sum();
        let size: u64 = files.iter().map(|f| f.size).sum();
        assert_eq!(packed, 1_316_457_135);
        assert_eq!(size, 2_048_010_744);
    }

    #[test]
    fn profile_text() {
        assert_eq!(profile_shape("input", &[1, 3, 512, 512]), "input:1x3x512x512");
    }
}
