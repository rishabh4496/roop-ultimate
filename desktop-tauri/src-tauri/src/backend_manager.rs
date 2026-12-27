use serde::Serialize;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_API_PORT: u16 = 8001;
const HEALTH_PATH: &str = "/api/ui/status";
const STARTUP_TIMEOUT: Duration = Duration::from_secs(90);
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const HEALTH_IO_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub running: bool,
    pub url: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub attached: bool,
    pub desktop_token: Option<String>,
}

struct OwnedBackend {
    #[cfg(windows)]
    process: windows_impl::JobBoundProcess,
    #[cfg(unix)]
    process: unix_impl::GroupBoundProcess,
    pid: u32,
}

impl OwnedBackend {
    fn is_alive(&mut self) -> bool {
        self.process.is_alive()
    }

    fn stop(&mut self) {
        self.process.stop();
    }
}

struct ManagerInner {
    info: Option<BackendInfo>,
    owned: Option<OwnedBackend>,
}

pub struct BackendManager {
    inner: Mutex<ManagerInner>,
}

impl Default for BackendManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendManager {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(ManagerInner {
                info: None,
                owned: None,
            }),
        }
    }

    pub fn current_info(&self) -> BackendInfo {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let info = match guard.info.clone() {
            Some(mut current) => {
                let alive = if let Some(owned) = guard.owned.as_mut() {
                    owned.is_alive()
                } else {
                    probe_health(current.port, HEALTH_IO_TIMEOUT)
                };
                current.running = alive;
                current
            }
            None => BackendInfo {
                running: false,
                url: format!("http://127.0.0.1:{}", configured_port()),
                port: configured_port(),
                pid: None,
                attached: false,
                desktop_token: None,
            },
        };
        guard.info = if guard.info.is_some() {
            Some(info.clone())
        } else {
            None
        };
        info
    }

    pub fn ensure_started(&self) -> Result<BackendInfo, String> {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(info) = guard.info.clone() {
                let alive = if let Some(owned) = guard.owned.as_mut() {
                    owned.is_alive() && probe_health(info.port, HEALTH_IO_TIMEOUT)
                } else {
                    probe_health(info.port, HEALTH_IO_TIMEOUT)
                };
                if alive {
                    let mut out = info;
                    out.running = true;
                    guard.info = Some(out.clone());
                    return Ok(out);
                }
            }
        }

        let preferred_port = configured_port();

        // Attach mode: reuse an already-running backend on the configured port.
        // We did not start it, so we do NOT have its ROOP_DESKTOP_TOKEN; native
        // path intake stays disabled and the UI falls back to browser uploads.
        if probe_health(preferred_port, HEALTH_IO_TIMEOUT) {
            let info = BackendInfo {
                running: true,
                url: format!("http://127.0.0.1:{preferred_port}"),
                port: preferred_port,
                pid: None,
                attached: true,
                desktop_token: None,
            };
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.owned = None;
            guard.info = Some(info.clone());
            return Ok(info);
        }

        let port = pick_loopback_port(Some(preferred_port))?;
        let token = generate_desktop_token()?;
        let (repo_root, app_dir, python) = locate_backend_runtime()?;
        let mut env_vars = environment_file_vars(
            &std::fs::read_to_string(repo_root.join("ENVIRONMENT")).unwrap_or_default(),
            |key| std::env::var_os(key).is_some(),
        );
        env_vars.extend(build_backend_env(port, &token));

        let mut owned = spawn_backend_process(&python, &app_dir, &repo_root, &env_vars)?;
        let pid = owned.pid;

        let deadline = Instant::now() + STARTUP_TIMEOUT;
        while Instant::now() < deadline {
            if !owned.is_alive() {
                return Err(format!(
                    "Backend process (pid {pid}) exited before answering {HEALTH_PATH} on port {port}"
                ));
            }
            if probe_health(port, HEALTH_IO_TIMEOUT) {
                let info = BackendInfo {
                    running: true,
                    url: format!("http://127.0.0.1:{port}"),
                    port,
                    pid: Some(pid),
                    attached: false,
                    desktop_token: Some(token),
                };
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                guard.owned = Some(owned);
                guard.info = Some(info.clone());
                return Ok(info);
            }
            std::thread::sleep(HEALTH_POLL_INTERVAL);
        }

        owned.stop();
        Err(format!(
            "Timed out after {}s waiting for backend on http://127.0.0.1:{port}{HEALTH_PATH}",
            STARTUP_TIMEOUT.as_secs()
        ))
    }

    pub fn restart(&self) -> Result<BackendInfo, String> {
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut owned) = guard.owned.take() {
                owned.stop();
            }
            guard.info = None;
        }
        self.ensure_started()
    }

    pub fn stop(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut owned) = guard.owned.take() {
            owned.stop();
        }
        if let Some(info) = guard.info.as_mut() {
            info.running = false;
        }
    }
}

impl Drop for BackendManager {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn configured_port() -> u16 {
    std::env::var("ROOP_API_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(DEFAULT_API_PORT)
}

pub fn generate_desktop_token() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| format!("CSPRNG failure: {e}"))?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(out)
}

pub fn pick_loopback_port(preferred: Option<u16>) -> Result<u16, String> {
    if let Some(port) = preferred {
        if port > 0 && TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to allocate free loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read allocated port: {e}"))?
        .port();
    Ok(port)
}

pub fn probe_health(port: u16, timeout: Duration) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req = format!(
        "GET {HEALTH_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return false,
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

fn build_backend_env(port: u16, token: &str) -> Vec<(String, String)> {
    // Mirrors start_react.js so backend startup matches the Pinokio launcher.
    let gradio_port = port.saturating_add(1);
    vec![
        ("ROOP_API_PORT".to_string(), port.to_string()),
        ("ROOP_GRADIO_PORT".to_string(), gradio_port.to_string()),
        ("ROOP_REACT_CLIENT".to_string(), "1".to_string()),
        ("NO_ALBUMENTATIONS_UPDATE".to_string(), "1".to_string()),
        ("ROOP_TEMPORAL_STEP".to_string(), "1".to_string()),
        ("PYTHONUNBUFFERED".to_string(), "1".to_string()),
        ("ROOP_DESKTOP_TOKEN".to_string(), token.to_string()),
    ]
}

/// The app's own `ROOP_*` lines from Pinokio's ENVIRONMENT file, such as the owner's model approval.
/// Pinokio loads that file itself; an app opened from Explorer does not. Variables already set win.
fn environment_file_vars(text: &str, is_set: impl Fn(&str) -> bool) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| line.trim().split_once('='))
        .map(|(key, value)| (key.trim(), value.trim()))
        .filter(|(key, value)| key.starts_with("ROOP_") && !value.is_empty() && !is_set(key))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

fn locate_backend_runtime() -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let mut candidates = Vec::new();
    if let Ok(root) = std::env::var("ROOP_ROOT") {
        let p = PathBuf::from(root);
        if p.is_dir() {
            candidates.push(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(parent) = cwd.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..6 {
            if let Some(d) = dir {
                candidates.push(d.clone());
                dir = d.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }

    for root in candidates {
        let app_dir = root.join("app");
        if app_dir.join("run.py").is_file() {
            let python = resolve_python(&app_dir)?;
            return Ok((root, app_dir, python));
        }
    }
    Err("Could not locate app/run.py (set ROOP_ROOT to the repository root)".to_string())
}

fn resolve_python(app_dir: &Path) -> Result<PathBuf, String> {
    if let Ok(override_py) = std::env::var("ROOP_PYTHON") {
        let p = PathBuf::from(override_py);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("ROOP_PYTHON does not exist: {}", p.display()));
    }
    #[cfg(windows)]
    let venv_py = app_dir.join("env").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let venv_py = app_dir.join("env").join("bin").join("python");

    if venv_py.is_file() {
        return Ok(venv_py);
    }
    Err(format!(
        "Python venv executable not found at {} (set ROOP_PYTHON to override)",
        venv_py.display()
    ))
}

pub fn validate_reveal_path(raw: &str) -> Result<PathBuf, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("path is empty".to_string());
    }
    if text.contains('\0') {
        return Err("path contains a null byte".to_string());
    }
    let normalized = text.replace('/', "\\");
    let lower = normalized.to_ascii_lowercase();
    if normalized.starts_with("\\\\")
        || lower.starts_with("\\\\?\\unc\\")
        || lower.starts_with("\\\\.\\")
        || lower.starts_with("\\\\?\\")
    {
        return Err("UNC and device paths are not allowed".to_string());
    }
    let path = Path::new(text);
    if !path.is_absolute() {
        return Err("path must be absolute".to_string());
    }
    if !path.exists() {
        return Err("path does not exist".to_string());
    }
    let canonical = std::fs::canonicalize(path)
        .map_err(|e| format!("failed to canonicalize path: {e}"))?;
    let canon_str = canonical.to_string_lossy();
    let canon_lower = canon_str.to_ascii_lowercase();
    if canon_lower.starts_with("\\\\?\\unc\\") || canon_lower.starts_with("//?/unc/") {
        return Err("canonical path is a UNC path".to_string());
    }
    // Explorer rejects verbatim \\?\C:\... paths, so strip the local verbatim
    // prefix after verifying it is not a UNC path.
    #[cfg(windows)]
    if let Some(stripped) = canon_str.strip_prefix("\\\\?\\") {
        if stripped.len() >= 2 && stripped.as_bytes()[1] == b':' {
            return Ok(PathBuf::from(stripped));
        }
    }
    Ok(canonical)
}

pub fn reveal_path_in_os(raw: &str) -> Result<bool, String> {
    let target = validate_reveal_path(raw)?;
    #[cfg(windows)]
    {
        let mut cmd = std::process::Command::new("explorer.exe");
        if target.is_file() {
            cmd.arg("/select,").arg(&target);
        } else {
            cmd.arg(&target);
        }
        cmd.spawn()
            .map_err(|e| format!("failed to launch explorer: {e}"))?;
        Ok(true)
    }
    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        if target.is_file() {
            cmd.arg("-R").arg(&target);
        } else {
            cmd.arg(&target);
        }
        cmd.spawn()
            .map_err(|e| format!("failed to launch Finder: {e}"))?;
        Ok(true)
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dir = if target.is_file() {
            target.parent().unwrap_or(&target)
        } else {
            &target
        };
        std::process::Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| format!("failed to launch file manager: {e}"))?;
        Ok(true)
    }
}

fn spawn_backend_process(
    python: &Path,
    app_dir: &Path,
    _repo_root: &Path,
    env_vars: &[(String, String)],
) -> Result<OwnedBackend, String> {
    #[cfg(windows)]
    {
        let args = ["run.py", "--ui", "react"];
        let process = windows_impl::spawn_in_job(python, &args, app_dir, env_vars)?;
        let pid = process.pid();
        Ok(OwnedBackend { process, pid })
    }
    #[cfg(unix)]
    {
        let args = ["run.py", "--ui", "react"];
        let process = unix_impl::spawn_in_group(python, &args, app_dir, env_vars)?;
        let pid = process.pid();
        Ok(OwnedBackend { process, pid })
    }
}

#[cfg(windows)]
pub mod windows_impl {
    use std::collections::BTreeMap;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::null;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, FALSE, HANDLE, STILL_ACTIVE,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, GetExitCodeProcess, ResumeThread, TerminateProcess, WaitForSingleObject,
        CREATE_NO_WINDOW, CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, PROCESS_INFORMATION,
        STARTUPINFOW,
    };

    /// Child process bound to a Windows Job Object with KILL_ON_JOB_CLOSE before
    /// its main thread is resumed, preventing escaped grandchildren.
    pub struct JobBoundProcess {
        job: HANDLE,
        process: HANDLE,
        pid: u32,
        closed: bool,
    }

    // Handles are exclusively owned behind a Mutex and closed on drop.
    unsafe impl Send for JobBoundProcess {}

    impl JobBoundProcess {
        pub fn pid(&self) -> u32 {
            self.pid
        }

        pub fn is_alive(&mut self) -> bool {
            if self.closed {
                return false;
            }
            let mut exit_code: u32 = 0;
            let ok = unsafe { GetExitCodeProcess(self.process, &mut exit_code) };
            ok != FALSE && exit_code == STILL_ACTIVE as u32
        }

        pub fn stop(&mut self) {
            if self.closed {
                return;
            }
            self.closed = true;
            unsafe {
                // Closing the job handle terminates all processes inside it via
                // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
                CloseHandle(self.job);
                let _ = TerminateProcess(self.process, 1);
                let _ = WaitForSingleObject(self.process, 5_000);
                CloseHandle(self.process);
            }
        }
    }

    impl Drop for JobBoundProcess {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    fn quote_windows_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.chars().any(|c| c == ' ' || c == '\t' || c == '"') {
            return arg.to_string();
        }
        let mut out = String::from("\"");
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            if ch == '\\' {
                backslashes += 1;
            } else if ch == '"' {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            } else {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push('\\');
        }
        out.push('"');
        out
    }

    fn build_env_block(overrides: &[(String, String)]) -> Vec<u16> {
        // Windows expects a case-insensitively sorted, double-NUL terminated UTF-16 block.
        let mut map: BTreeMap<String, (String, String)> = BTreeMap::new();
        for (k, v) in std::env::vars() {
            map.insert(k.to_ascii_uppercase(), (k, v));
        }
        for (k, v) in overrides {
            map.insert(k.to_ascii_uppercase(), (k.clone(), v.clone()));
        }
        let mut wide = Vec::new();
        for (k, v) in map.into_values() {
            wide.extend(OsStr::new(&k).encode_wide());
            wide.push(b'=' as u16);
            wide.extend(OsStr::new(&v).encode_wide());
            wide.push(0);
        }
        wide.push(0);
        wide
    }

    pub fn spawn_in_job(
        program: &Path,
        args: &[&str],
        cwd: &Path,
        env_overrides: &[(String, String)],
    ) -> Result<JobBoundProcess, String> {
        let job = unsafe { CreateJobObjectW(null(), null()) };
        if job.is_null() {
            return Err(format!(
                "CreateJobObjectW failed (error {})",
                unsafe { GetLastError() }
            ));
        }

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let set_ok = unsafe {
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if set_ok == FALSE {
            let err = unsafe { GetLastError() };
            unsafe { CloseHandle(job) };
            return Err(format!("SetInformationJobObject failed (error {err})"));
        }

        let exe_str = program.to_string_lossy();
        let mut cmdline = quote_windows_arg(&exe_str);
        for arg in args {
            cmdline.push(' ');
            cmdline.push_str(&quote_windows_arg(arg));
        }
        let app_w = to_wide_null(&exe_str);
        let mut cmd_w = to_wide_null(&cmdline);
        let cwd_w = to_wide_null(&cwd.to_string_lossy());
        let env_w = build_env_block(env_overrides);

        let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

        // CREATE_SUSPENDED ensures the child cannot execute or spawn any
        // grandchild before AssignProcessToJobObject succeeds.
        let flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW;
        let created = unsafe {
            CreateProcessW(
                app_w.as_ptr(),
                cmd_w.as_mut_ptr(),
                null(),
                null(),
                FALSE,
                flags,
                env_w.as_ptr() as *const _,
                cwd_w.as_ptr(),
                &si,
                &mut pi,
            )
        };
        if created == FALSE {
            let err = unsafe { GetLastError() };
            unsafe { CloseHandle(job) };
            return Err(format!(
                "CreateProcessW failed for {} (error {err})",
                program.display()
            ));
        }

        let assigned = unsafe { AssignProcessToJobObject(job, pi.hProcess) };
        if assigned == FALSE {
            let err = unsafe { GetLastError() };
            unsafe {
                let _ = TerminateProcess(pi.hProcess, 1);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                CloseHandle(job);
            }
            return Err(format!("AssignProcessToJobObject failed (error {err})"));
        }

        let resumed = unsafe { ResumeThread(pi.hThread) };
        unsafe { CloseHandle(pi.hThread) };
        if resumed == u32::MAX {
            let err = unsafe { GetLastError() };
            unsafe {
                CloseHandle(job);
                let _ = TerminateProcess(pi.hProcess, 1);
                CloseHandle(pi.hProcess);
            }
            return Err(format!("ResumeThread failed (error {err})"));
        }

        Ok(JobBoundProcess {
            job,
            process: pi.hProcess,
            pid: pi.dwProcessId,
            closed: false,
        })
    }
}

#[cfg(unix)]
mod unix_impl {
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};

    pub struct GroupBoundProcess {
        child: Child,
        pid: u32,
    }

    impl GroupBoundProcess {
        pub fn pid(&self) -> u32 {
            self.pid
        }

        pub fn is_alive(&mut self) -> bool {
            matches!(self.child.try_wait(), Ok(None))
        }

        pub fn stop(&mut self) {
            unsafe {
                let _ = libc::kill(-(self.pid as i32), libc::SIGTERM);
            }
            let _ = self.child.wait();
        }
    }

    impl Drop for GroupBoundProcess {
        fn drop(&mut self) {
            self.stop();
        }
    }

    pub fn spawn_in_group(
        program: &Path,
        args: &[&str],
        cwd: &Path,
        env_overrides: &[(String, String)],
    ) -> Result<GroupBoundProcess, String> {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);
        for (k, v) in env_overrides {
            cmd.env(k, v);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", program.display()))?;
        let pid = child.id();
        Ok(GroupBoundProcess { child, pid })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_is_random_hex_64_chars() {
        let t1 = generate_desktop_token().expect("token 1");
        let t2 = generate_desktop_token().expect("token 2");
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_ne!(t1, t2);
    }

    #[test]
    fn environment_file_passes_only_unset_roop_lines() {
        let text = "# ROOP_COMMENT=1\r\nPINOKIO_PORT=1\r\n ROOP_RIGHTS = G:/a=b.json \r\nROOP_EMPTY=\r\nROOP_SET=file\r\n";
        let vars = environment_file_vars(text, |key| key == "ROOP_SET");
        assert_eq!(vars, vec![("ROOP_RIGHTS".to_string(), "G:/a=b.json".to_string())]);
    }

    #[test]
    fn port_choice_returns_nonzero_loopback_port() {
        let p = pick_loopback_port(None).expect("ephemeral port");
        assert!(p > 0);
        let held = TcpListener::bind(("127.0.0.1", 0)).expect("bind held");
        let held_port = held.local_addr().expect("addr").port();
        let fallback = pick_loopback_port(Some(held_port)).expect("fallback port");
        assert_ne!(fallback, held_port);
        assert!(fallback > 0);
        drop(held);
    }

    #[test]
    fn reveal_path_validation_rejects_unsafe_inputs() {
        assert!(validate_reveal_path("").is_err());
        assert!(validate_reveal_path("relative/file.mp4").is_err());
        assert!(validate_reveal_path("foo\0bar").is_err());
        assert!(validate_reveal_path(r"\\server\share\clip.mp4").is_err());
        assert!(validate_reveal_path("//server/share/clip.mp4").is_err());
        assert!(validate_reveal_path(r"\\?\UNC\server\share\clip.mp4").is_err());
        assert!(validate_reveal_path(r"\\.\COM1").is_err());
        assert!(validate_reveal_path(r"\\?\C:\Windows\win.ini").is_err());

        let tmp = std::env::temp_dir().join(format!("roop-reveal-test-{}.txt", std::process::id()));
        std::fs::write(&tmp, b"ok").expect("write temp file");
        let validated = validate_reveal_path(&tmp.to_string_lossy()).expect("valid local file");
        assert!(validated.exists());
        assert!(validated.is_absolute());
        #[cfg(windows)]
        assert!(!validated.to_string_lossy().starts_with(r"\\?\"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[cfg(windows)]
    #[test]
    fn windows_job_object_kills_child_on_drop() {
        use windows_sys::Win32::Foundation::{CloseHandle, FALSE, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, WaitForSingleObject, PROCESS_QUERY_LIMITED_INFORMATION,
            PROCESS_SYNCHRONIZE,
        };

        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".to_string());
        let cwd = std::env::temp_dir();
        let mut child = windows_impl::spawn_in_job(
            Path::new(&comspec),
            &["/C", "ping -n 30 127.0.0.1 >nul"],
            &cwd,
            &[],
        )
        .expect("spawn child in job");
        let pid = child.pid();
        std::thread::sleep(Duration::from_millis(250));
        assert!(child.is_alive(), "child should be running before job drop");

        // Open an independent handle solely to observe exit after dropping the job.
        let observer = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                FALSE,
                pid,
            )
        };
        assert!(!observer.is_null(), "observer handle must open");

        drop(child);

        unsafe {
            let wait_res = WaitForSingleObject(observer, 5_000);
            assert_eq!(wait_res, 0, "process must exit when job object drops");
            let mut exit_code: u32 = 0;
            assert_ne!(GetExitCodeProcess(observer, &mut exit_code), FALSE);
            assert_ne!(exit_code, STILL_ACTIVE as u32);
            CloseHandle(observer);
        }
    }
}
