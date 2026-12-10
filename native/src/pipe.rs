// 区間の生のコマを ffmpeg と受け渡す名前付きパイプ（サーバーの側）。
//
// 入出力はどれも overlapped で行い、「I/O の終わり」と「取り消し」のどちらかを待つ。
// 同期の ReadFile / WriteFile は別のスレッドから止められず、取り消し・エラーのときに
// ffmpeg の側が待ち続けるため。

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, LocalFree, ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_NO_DATA, ERROR_PIPE_CONNECTED, HANDLE, INVALID_HANDLE_VALUE,
    WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Storage::FileSystem::{
    FlushFileBuffers, ReadFile, WriteFile, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, PIPE_ACCESS_INBOUND, PIPE_ACCESS_OUTBOUND,
};
use windows_sys::Win32::System::Pipes::{ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT};
use windows_sys::Win32::Security::Authorization::{ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
use windows_sys::Win32::Security::{GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess, OpenProcessToken, ResetEvent, SetEvent, WaitForMultipleObjects, INFINITE};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};

/// パイプのバッファ（目安。1 コマより小さくてよい）
const PIPE_BUFFER: u32 = 1 << 20;

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

/// 今のプロセスの利用者の SID（`S-1-5-21-…`）
fn current_user_sid() -> Result<String, String> {
    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(format!("token_open: {}", GetLastError()));
        }
        let mut len = 0u32;
        GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut len);
        // TOKEN_USER は中にポインタを持つので、u64 の並びで揃えた置き場に受ける
        let mut buf = vec![0u64; (len as usize).div_ceil(8).max(1)];
        let ok = GetTokenInformation(token, TokenUser, buf.as_mut_ptr().cast(), (buf.len() * 8) as u32, &mut len);
        let err = GetLastError();
        CloseHandle(token);
        if ok == 0 {
            return Err(format!("token_user: {err}"));
        }
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let mut text: windows_sys::core::PWSTR = std::ptr::null_mut();
        if ConvertSidToStringSidW(user.User.Sid, &mut text) == 0 || text.is_null() {
            return Err(format!("sid_text: {}", GetLastError()));
        }
        let mut n = 0usize;
        while *text.add(n) != 0 {
            n += 1;
        }
        let sid = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
        LocalFree(text.cast());
        Ok(sid)
    }
}

/// 今の利用者だけに全部の権限を与える DACL（ほかの利用者・anonymous は読むこともできない）の SDDL
fn owner_only_sddl(sid: &str) -> String {
    format!("D:P(A;;GA;;;{sid})")
}

/// パイプに付けるセキュリティ記述子。既定の DACL は Everyone / anonymous に読み取りを許すので、
/// 同じ PC の別の利用者が ffmpeg より先に出力のパイプにつないでコマを読めてしまう。
/// 1 回だけ作ってプロセスの終わりまで使う（LocalFree しない）
fn pipe_security_descriptor() -> Result<usize, String> {
    static SD: OnceLock<Result<usize, String>> = OnceLock::new();
    SD.get_or_init(|| {
        let sddl = wide(&owner_only_sddl(&current_user_sid()?));
        let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        let ok = unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.as_ptr(), SDDL_REVISION_1, &mut sd, std::ptr::null_mut()) };
        if ok == 0 || sd.is_null() {
            return Err(format!("sddl: {}", unsafe { GetLastError() }));
        }
        Ok(sd as usize)
    })
    .clone()
}

/// 手動リセットのイベント（区間の取り消し）。1 回上げたら下ろさない
pub struct CancelEvent {
    handle: HANDLE,
    fired: AtomicBool,
}

// HANDLE はただの値で、イベントはどのスレッドから待っても上げてもよい
unsafe impl Send for CancelEvent {}
unsafe impl Sync for CancelEvent {}

impl CancelEvent {
    pub fn new() -> Result<Arc<Self>, String> {
        let handle = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if handle.is_null() {
            return Err(format!("event_create: {}", unsafe { GetLastError() }));
        }
        Ok(Arc::new(Self { handle, fired: AtomicBool::new(false) }))
    }

    pub fn fire(&self) {
        self.fired.store(true, Ordering::SeqCst);
        unsafe { SetEvent(self.handle) };
    }

    pub fn is_set(&self) -> bool {
        self.fired.load(Ordering::SeqCst)
    }
}

impl Drop for CancelEvent {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.handle) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    /// ffmpeg（デコード）が書き、こちらが読む
    In,
    /// こちらが書き、ffmpeg（エンコード）が読む
    Out,
}

enum IoErr {
    Canceled,
    Timeout,
    Win(u32),
}

pub const CANCELED: &str = "canceled";

/// 1 本の名前付きパイプのサーバー。落とすと閉じる（相手の ffmpeg は EOF か壊れたパイプで終わる）
pub struct PipeServer {
    handle: HANDLE,
    io_event: HANDLE,
    cancel: Arc<CancelEvent>,
    name: String,
}

unsafe impl Send for PipeServer {}

impl PipeServer {
    /// 作るだけ（相手のつなぎは `connect` で待つ）。同じ名前がすでにあれば断る
    pub fn create(name: &str, dir: Dir, cancel: Arc<CancelEvent>) -> Result<Self, String> {
        let access = match dir {
            Dir::In => PIPE_ACCESS_INBOUND,
            Dir::Out => PIPE_ACCESS_OUTBOUND,
        };
        let sd = pipe_security_descriptor()?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd as *mut core::ffi::c_void,
            bInheritHandle: 0,
        };
        let wname = wide(name);
        let handle = unsafe {
            CreateNamedPipeW(
                wname.as_ptr(),
                access | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                // 同じ PC の ffmpeg だけがつなぐ
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                PIPE_BUFFER,
                PIPE_BUFFER,
                0,
                &sa,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(format!("pipe_create: {name}: {}", unsafe { GetLastError() }));
        }
        let io_event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if io_event.is_null() {
            let e = unsafe { GetLastError() };
            unsafe { CloseHandle(handle) };
            return Err(format!("event_create: {e}"));
        }
        Ok(Self { handle, io_event, cancel, name: name.to_string() })
    }

    /// 始めた overlapped の I/O の終わりを待つ。取り消し・時間切れなら I/O を取り消して終わりまで待ってから返す
    /// （`ov` を手放す前に終わらせないと、カーネルが手放したメモリーに書く）
    fn complete(&self, ov: &mut OVERLAPPED, started: i32, timeout_ms: u32) -> Result<u32, IoErr> {
        unsafe {
            if started == 0 {
                let e = GetLastError();
                if e != ERROR_IO_PENDING {
                    return Err(IoErr::Win(e));
                }
                let handles = [self.io_event, self.cancel.handle];
                let w = WaitForMultipleObjects(2, handles.as_ptr(), 0, timeout_ms);
                if w != WAIT_OBJECT_0 {
                    CancelIoEx(self.handle, ov);
                    let mut n = 0u32;
                    GetOverlappedResult(self.handle, ov, &mut n, 1);
                    return Err(if w == WAIT_OBJECT_0 + 1 {
                        IoErr::Canceled
                    } else if w == WAIT_TIMEOUT {
                        IoErr::Timeout
                    } else {
                        IoErr::Win(GetLastError())
                    });
                }
            }
            let mut n = 0u32;
            if GetOverlappedResult(self.handle, ov, &mut n, 0) == 0 {
                return Err(IoErr::Win(GetLastError()));
            }
            Ok(n)
        }
    }

    fn new_overlapped(&self) -> OVERLAPPED {
        // 前の I/O の合図が残っていると、待たずに終わったと読んでしまう
        unsafe { ResetEvent(self.io_event) };
        // SAFETY: OVERLAPPED は全部 0 で正しい初期値
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        ov.hEvent = self.io_event;
        ov
    }

    /// ffmpeg がつなぐのを待つ（起動に失敗したときに待ち続けないよう時間を切る）
    pub fn connect(&self, timeout: Duration) -> Result<(), String> {
        if self.cancel.is_set() {
            return Err(CANCELED.into());
        }
        let mut ov = self.new_overlapped();
        let started = unsafe { ConnectNamedPipe(self.handle, &mut ov) };
        if started == 0 {
            // つないだあと（短い入力なら書き終えて閉じたあと）に待ち始めた。バッファの中身はまだ読める
            let e = unsafe { GetLastError() };
            if e == ERROR_PIPE_CONNECTED || e == ERROR_NO_DATA {
                return Ok(());
            }
        }
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(INFINITE - 1);
        match self.complete(&mut ov, started, ms) {
            Ok(_) => Ok(()),
            Err(IoErr::Canceled) => Err(CANCELED.into()),
            Err(IoErr::Timeout) => Err(format!("pipe_connect_timeout: {}", self.name)),
            Err(IoErr::Win(e)) => Err(format!("pipe_connect: {}: {e}", self.name)),
        }
    }

    /// `buf` を埋める。最初の 1 バイトも来ずに相手が閉じたら Ok(false)（入力の終わり）
    pub fn read_exact(&self, buf: &mut [u8]) -> Result<bool, String> {
        let mut off = 0usize;
        while off < buf.len() {
            if self.cancel.is_set() {
                return Err(CANCELED.into());
            }
            let want = u32::try_from(buf.len() - off).unwrap_or(u32::MAX);
            let mut ov = self.new_overlapped();
            let started = unsafe { ReadFile(self.handle, buf[off..].as_mut_ptr(), want, std::ptr::null_mut(), &mut ov) };
            match self.complete(&mut ov, started, INFINITE) {
                Ok(0) | Err(IoErr::Win(ERROR_BROKEN_PIPE)) => {
                    if off == 0 {
                        return Ok(false);
                    }
                    return Err(format!("frame_truncated: {off} / {} bytes", buf.len()));
                }
                Ok(n) => off += n as usize,
                Err(IoErr::Canceled) | Err(IoErr::Timeout) => return Err(CANCELED.into()),
                Err(IoErr::Win(e)) => return Err(format!("pipe_read: {}: {e}", self.name)),
            }
        }
        Ok(true)
    }

    pub fn write_all(&self, buf: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < buf.len() {
            if self.cancel.is_set() {
                return Err(CANCELED.into());
            }
            let want = u32::try_from(buf.len() - off).unwrap_or(u32::MAX);
            let mut ov = self.new_overlapped();
            let started = unsafe { WriteFile(self.handle, buf[off..].as_ptr(), want, std::ptr::null_mut(), &mut ov) };
            match self.complete(&mut ov, started, INFINITE) {
                Ok(0) => return Err(format!("pipe_write: {}: 0 bytes", self.name)),
                Ok(n) => off += n as usize,
                Err(IoErr::Win(ERROR_BROKEN_PIPE)) | Err(IoErr::Win(ERROR_NO_DATA)) => {
                    return Err(format!("pipe_closed: {}（エンコードの ffmpeg が先に終わった）", self.name))
                }
                Err(IoErr::Canceled) | Err(IoErr::Timeout) => return Err(CANCELED.into()),
                Err(IoErr::Win(e)) => return Err(format!("pipe_write: {}: {e}", self.name)),
            }
        }
        Ok(())
    }

    /// 書いたものを相手が読み終えるまで待つ（閉じると読まれていない分が捨てられることがあるため）
    pub fn flush(&self) -> Result<(), String> {
        if unsafe { FlushFileBuffers(self.handle) } == 0 {
            let e = unsafe { GetLastError() };
            // 相手が読み終えて先に閉じた場合は、渡し終えているのでよい
            if e != ERROR_BROKEN_PIPE && e != ERROR_NO_DATA {
                return Err(format!("pipe_flush: {}: {e}", self.name));
            }
        }
        Ok(())
    }
}

impl Drop for PipeServer {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.handle);
            CloseHandle(self.io_event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn dacl_is_current_user_only() {
        let sid = current_user_sid().unwrap();
        assert!(sid.starts_with("S-1-"), "{sid}");
        assert_eq!(owner_only_sddl(&sid), format!("D:P(A;;GA;;;{sid})"));
        assert!(pipe_security_descriptor().is_ok());
    }

    /// DACL を付けても、同じ利用者のクライアント（ffmpeg と同じ開き方）はつなげる
    #[test]
    fn same_user_can_open_pipe() {
        let name = format!(r"\\.\pipe\wc-video-enhance~ptest{}-out", std::process::id());
        let cancel = CancelEvent::new().unwrap();
        let server = PipeServer::create(&name, Dir::Out, cancel).unwrap();
        let n2 = name.clone();
        let client = std::thread::spawn(move || {
            let mut f = std::fs::OpenOptions::new().read(true).open(&n2).unwrap();
            let mut got = Vec::new();
            f.read_to_end(&mut got).unwrap();
            got
        });
        server.connect(Duration::from_secs(5)).unwrap();
        server.write_all(b"hello").unwrap();
        server.flush().unwrap();
        drop(server);
        assert_eq!(client.join().unwrap(), b"hello");
        let _ = std::io::stdout().flush();
    }
}
