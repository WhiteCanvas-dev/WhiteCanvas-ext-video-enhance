// video-enhance の Native 側（ひな形）。標準入出力の JSON-RPC（1 行 1 メッセージ）で本体とやり取りする。
// モデル（models）・ONNX Runtime（runtime）・推論（infer）・区間の流れ（segment + pipe）。

mod infer;
mod models;
mod pipe;
mod runtime;
mod segment;
mod usage;

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::OnceLock;

// 本体が `initialize` で渡す、この Extension 専用のデータの置き場（モデルなどを置く）
static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

fn ok(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn err(id: Value, code: i64, message: String) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn write_line(stdout: &mut io::Stdout, v: &Value) {
    let mut line = serde_json::to_string(v).unwrap_or_default();
    line.push('\n');
    // 本体が閉じたあとの書き込み失敗は、次の読み込みで EOF になって抜けるので握りつぶしてよい
    let _ = stdout.write_all(line.as_bytes());
    let _ = stdout.flush();
}

fn data_dir() -> Result<&'static PathBuf, (i64, String)> {
    DATA_DIR.get().ok_or((-32000, "not_initialized".to_string()))
}

fn str_param<'a>(params: &'a Value, key: &str) -> Result<&'a str, (i64, String)> {
    params.get(key).and_then(|v| v.as_str()).ok_or((-32602, format!("{key} が必要です")))
}

// モデルの操作の失敗は、画面が理由を出せるようにコード付きの文で返す
fn app_err(e: String) -> (i64, String) {
    (-32000, e)
}

/// 設定「動かし方」を受け取る（JS は呼ぶたびに今の設定を渡す。無ければ前の値のまま）
fn set_preference(params: &Value) {
    if let Some(p) = params.get("provider").and_then(|v| v.as_str()) {
        runtime::set_preference(runtime::Pref::parse(Some(p)));
    }
}

fn handle(method: &str, params: &Value) -> Result<Value, (i64, String)> {
    match method {
        "runtime/status" => {
            set_preference(params);
            Ok(runtime::status_json(data_dir()?))
        }
        "runtime/download" => {
            set_preference(params);
            let dir = data_dir()?;
            // 組の指定が無ければ、今の設定で読むはずの組（TensorRT を取ってくるのは、設定で選んだか画面のボタンだけ）
            let stack = match params.get("stack").and_then(|v| v.as_str()) {
                Some(s) => runtime::Stack::parse(s).ok_or((-32602, format!("stack: {s}")))?,
                None => runtime::wanted_stack(dir),
            };
            runtime::start_download(dir, stack).map_err(app_err)?;
            Ok(json!({ "started": true }))
        }
        "models/list" => {
            let items: Vec<Value> = models::list(data_dir()?).iter().map(|m| m.to_json()).collect();
            Ok(Value::Array(items))
        }
        "models/download" => {
            models::start_download(data_dir()?, str_param(params, "id")?).map_err(app_err)?;
            Ok(json!({ "started": true }))
        }
        "models/import" => {
            let paths: Vec<PathBuf> = params
                .get("paths")
                .and_then(|v| v.as_array())
                .ok_or((-32602, "paths が必要です".to_string()))?
                .iter()
                .filter_map(|v| v.as_str().map(PathBuf::from))
                .collect();
            let id = models::import(data_dir()?, &paths).map_err(app_err)?;
            Ok(json!({ "id": id }))
        }
        "models/remove" => {
            models::remove(data_dir()?, str_param(params, "id")?).map_err(app_err)?;
            Ok(json!({ "ok": true }))
        }
        "segment/start" => {
            let req: segment::SegmentRequest =
                serde_json::from_value(params.clone()).map_err(|e| (-32602, format!("segment/start の引数: {e}")))?;
            if let Some(p) = req.provider.as_deref() {
                runtime::set_preference(runtime::Pref::parse(Some(p)));
            }
            segment::start(data_dir()?, req).map_err(app_err)
        }
        "segment/status" => segment::status(str_param(params, "key")?).map_err(app_err),
        "segment/cancel" => Ok(segment::cancel(str_param(params, "key")?)),
        "fs/usage" => Ok(usage::usage_json(data_dir()?, params.get("root").and_then(|v| v.as_str()))),
        "fs/sizes" => {
            let paths: Vec<String> = params
                .get("paths")
                .and_then(|v| v.as_array())
                .ok_or((-32602, "paths が必要です".to_string()))?
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            Ok(usage::sizes_json(&paths))
        }
        "initialize" => {
            if let Some(dir) = params.get("dataDir").and_then(|v| v.as_str()) {
                let _ = DATA_DIR.set(PathBuf::from(dir));
            }
            Ok(json!({ "ok": true, "pluginVersion": env!("CARGO_PKG_VERSION") }))
        }
        // 知らない method は、黙って成功にせず JSON-RPC の「method が無い」で返す（呼び間違いに気づけるように）
        other => Err((-32601, format!("method not found: {other}"))),
    }
}

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[video-enhance] JSON parse error: {e}");
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let Some(method) = req.get("method").and_then(|m| m.as_str()) else {
            // method の無い行は本体の応答。ひな形はこちらから本体へ依頼しないので無視する
            continue;
        };
        if method == "shutdown" {
            write_line(&mut stdout, &ok(id, json!({ "ok": true })));
            break;
        }
        let params = req.get("params").cloned().unwrap_or(Value::Null);
        let response = match handle(method, &params) {
            Ok(r) => ok(id, r),
            Err((code, message)) => err(id, code, message),
        };
        write_line(&mut stdout, &response);
    }
}
