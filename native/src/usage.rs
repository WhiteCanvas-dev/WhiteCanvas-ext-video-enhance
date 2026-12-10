// 使っている容量を数える（ページの「使っている容量」。T358 Task 7）。
// QuickJS の台本にはファイルの大きさを知る口が無い（app.thumb は有る無しだけ）ので、Native が数える。
// 数えるのは台本が渡した場所（この Extension のキャッシュの置き場）と、Native 自身のデータの置き場（モデル・ONNX Runtime）。

use serde_json::{json, Value};
use std::path::Path;

/// フォルダの中のファイルの大きさの合計と数。無いフォルダは 0。シンボリックリンクはたどらない（置き場の外を数えない）
pub fn dir_usage(root: &Path) -> (u64, u64) {
    let mut bytes = 0u64;
    let mut files = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                if let Ok(m) = entry.metadata() {
                    bytes += m.len();
                    files += 1;
                }
            }
        }
    }
    (bytes, files)
}

/// `fs/usage`: `{ root? }` → `{ cacheBytes, cacheFiles, dataBytes, dataFiles }`。root が無ければキャッシュは 0
pub fn usage_json(data_dir: &Path, root: Option<&str>) -> Value {
    let (cache_bytes, cache_files) = match root {
        Some(r) if !r.is_empty() => dir_usage(Path::new(r)),
        _ => (0, 0),
    };
    let (data_bytes, data_files) = dir_usage(data_dir);
    json!({ "cacheBytes": cache_bytes, "cacheFiles": cache_files, "dataBytes": data_bytes, "dataFiles": data_files })
}

/// `fs/sizes`: `{ paths }` → 同じ順の大きさ（無いファイル・フォルダは null）
pub fn sizes_json(paths: &[String]) -> Value {
    Value::Array(
        paths
            .iter()
            .map(|p| match std::fs::metadata(p) {
                Ok(m) if m.is_file() => json!(m.len()),
                _ => Value::Null,
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_nested_files_and_missing_dir() {
        let base = std::env::temp_dir().join(format!("ve-usage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("a/b")).unwrap();
        std::fs::write(base.join("x.bin"), [0u8; 10]).unwrap();
        std::fs::write(base.join("a/b/y.bin"), [0u8; 32]).unwrap();
        assert_eq!(dir_usage(&base), (42, 2));
        assert_eq!(dir_usage(&base.join("nope")), (0, 0));
        let s = sizes_json(&[base.join("x.bin").display().to_string(), base.join("nope").display().to_string()]);
        assert_eq!(s, json!([10, null]));
        let _ = std::fs::remove_dir_all(&base);
    }
}
