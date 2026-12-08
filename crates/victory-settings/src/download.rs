//! Pinned in-source component manifests and resumable SHA-256 downloader
//! (`PLAN_UX.md` Step 6 D0).

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use arc_swap::ArcSwap;
use parking_lot::Mutex;

use crate::sha256::{Sha256, hash_file};

/// Pinned in-source component specification (never read from a remote manifest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentManifest {
    pub name: &'static str,
    pub version: &'static str,
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size_bytes: u64,
    pub licence_url: &'static str,
    pub min_driver_version: &'static str,
}

/// Pinned NVIDIA DLSS Super Resolution (`libnvidia-ngx-dlss.so`) release metadata.
pub static DLSS_SDK: ComponentManifest = ComponentManifest {
    name: "dlss",
    version: "310.9.16",
    file_name: "libnvidia-ngx-dlss.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16",
    sha256: "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6",
    size_bytes: 59_481_944,
    licence_url: "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt",
    min_driver_version: "570.00",
};

/// Pinned NVIDIA DLSS Ray Reconstruction (`libnvidia-ngx-dlssd.so`) release metadata.
pub static DLSS_RR_SDK: ComponentManifest = ComponentManifest {
    name: "dlss-rr",
    version: "310.9.16",
    file_name: "libnvidia-ngx-dlssd.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16",
    sha256: "a5d59de18841f15779039dda567a15dd723ba737915f489271fdb5f109fbfb96",
    size_bytes: 48_238_232,
    licence_url: "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt",
    min_driver_version: "570.00",
};

/// Pinned NVIDIA DLSS Frame Generation / MFG (`libnvidia-ngx-dlssg.so`) release metadata.
pub static DLSS_FG_SDK: ComponentManifest = ComponentManifest {
    name: "dlss-fg",
    version: "310.9.16",
    file_name: "libnvidia-ngx-dlssg.so.310.9.16",
    url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Linux_x86_64/rel/libnvidia-ngx-dlssg.so.310.9.16",
    sha256: "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7",
    size_bytes: 7_391_232,
    licence_url: "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt",
    min_driver_version: "570.00",
};

/// All pinned NVIDIA DLSS v310.9.16 Linux component manifests.
pub static ALL_DLSS_MANIFESTS: &[&ComponentManifest] = &[&DLSS_SDK, &DLSS_RR_SDK, &DLSS_FG_SDK];

/// Lifecycle state reported via [`DownloadStatus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadState {
    Idle,
    Downloading,
    Retrying,
    Verifying,
    Done,
    Failed(String),
}

/// Lock-free status snapshot published for overlay status lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadStatus {
    pub bytes_done: u64,
    pub total_bytes: u64,
    pub state: DownloadState,
}

impl Default for DownloadStatus {
    fn default() -> Self {
        Self {
            bytes_done: 0,
            total_bytes: 0,
            state: DownloadState::Idle,
        }
    }
}

impl DownloadStatus {
    /// Human-readable status line for the overlay, empty when idle or complete.
    pub fn format_line(&self, component_name: &str) -> String {
        let pct = if self.total_bytes > 0 {
            ((self.bytes_done.min(self.total_bytes) * 100) / self.total_bytes) as u64
        } else {
            0
        };
        match &self.state {
            DownloadState::Idle | DownloadState::Done => String::new(),
            DownloadState::Downloading => format!("Downloading {component_name} · {pct}%"),
            DownloadState::Retrying => format!("Retrying {component_name} · {pct}%"),
            DownloadState::Verifying => format!("Verifying {component_name}…"),
            DownloadState::Failed(why) => format!("{component_name} failed: {why}"),
        }
    }
}

/// Retry and backoff policy for transient network or mismatch failures.
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    pub max_attempts: u32,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 4,
            base_backoff: Duration::from_millis(250),
            max_backoff: Duration::from_secs(8),
        }
    }
}

/// Resolves `<data_dir>/components/<name>/<version>/<file_name>`.
pub fn component_final_path(data_dir: &Path, manifest: &ComponentManifest) -> PathBuf {
    data_dir
        .join("components")
        .join(manifest.name)
        .join(manifest.version)
        .join(manifest.file_name)
}

/// Resolves `<data_dir>/components/<name>/<version>/<file_name>.part`.
pub fn component_part_path(data_dir: &Path, manifest: &ComponentManifest) -> PathBuf {
    let final_path = component_final_path(data_dir, manifest);
    let mut os = final_path.into_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Background-thread resumable SHA-256 component downloader.
pub struct ComponentDownloader {
    manifest: ComponentManifest,
    data_dir: PathBuf,
    policy: RetryPolicy,
    status: Arc<ArcSwap<DownloadStatus>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ComponentDownloader {
    pub fn new(manifest: ComponentManifest, data_dir: PathBuf, policy: RetryPolicy) -> Self {
        Self {
            manifest,
            data_dir,
            policy,
            status: Arc::new(ArcSwap::from_pointee(DownloadStatus {
                bytes_done: 0,
                total_bytes: manifest.size_bytes,
                state: DownloadState::Idle,
            })),
            worker: Mutex::new(None),
        }
    }

    pub fn status(&self) -> arc_swap::Guard<Arc<DownloadStatus>> {
        self.status.load()
    }

    /// Starts (or retries) downloading in a background thread.
    pub fn start(&self) {
        let mut guard = self.worker.lock();
        if let Some(handle) = guard.take() {
            if !handle.is_finished() {
                *guard = Some(handle);
                return;
            }
            let _ = handle.join();
        }
        let manifest = self.manifest;
        let data_dir = self.data_dir.clone();
        let policy = self.policy;
        let status = Arc::clone(&self.status);
        let handle = std::thread::Builder::new()
            .name(format!("dl-{}", manifest.name))
            .spawn(move || run_download(&manifest, &data_dir, policy, &status))
            .ok();
        *guard = handle;
    }

    /// Waits for the background download thread (if running) to finish.
    pub fn join(&self) {
        let handle = self.worker.lock().take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

fn publish(status: &ArcSwap<DownloadStatus>, bytes_done: u64, total_bytes: u64, state: DownloadState) {
    status.store(Arc::new(DownloadStatus {
        bytes_done,
        total_bytes,
        state,
    }));
}

fn run_download(
    manifest: &ComponentManifest,
    data_dir: &Path,
    policy: RetryPolicy,
    status: &ArcSwap<DownloadStatus>,
) {
    let final_path = component_final_path(data_dir, manifest);
    let part_path = component_part_path(data_dir, manifest);
    if let Some(parent) = final_path.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        publish(status, 0, manifest.size_bytes, DownloadState::Failed(e.to_string()));
        return;
    }
    if final_path.exists()
        && let Ok((len, hasher)) = hash_file(&final_path)
        && hasher.finalize_hex().eq_ignore_ascii_case(manifest.sha256)
    {
        publish(status, len, manifest.size_bytes.max(len), DownloadState::Done);
        return;
    }

    let mut attempt = 0u32;
    let mut last_err = String::new();
    while attempt < policy.max_attempts.max(1) {
        if attempt > 0 {
            publish(status, part_len(&part_path), manifest.size_bytes, DownloadState::Retrying);
            let exp = 1u32.checked_shl(attempt - 1).unwrap_or(u32::MAX);
            let delay = policy.base_backoff.saturating_mul(exp).min(policy.max_backoff);
            std::thread::sleep(delay);
        }
        attempt += 1;
        match try_download_once(manifest, &part_path, &final_path, status) {
            Ok(bytes) => {
                publish(status, bytes, manifest.size_bytes.max(bytes), DownloadState::Done);
                return;
            }
            Err(AttemptError::HashMismatch(msg)) => {
                // Corrupt payload: delete `.part` so the next attempt restarts cleanly from 0.
                let _ = std::fs::remove_file(&part_path);
                last_err = msg;
            }
            Err(AttemptError::Io(msg)) => {
                // Transient/offline/disk-full: keep `.part` so Resume/Retry picks up here.
                last_err = msg;
            }
        }
    }
    publish(
        status,
        part_len(&part_path),
        manifest.size_bytes,
        DownloadState::Failed(last_err),
    );
}

enum AttemptError {
    HashMismatch(String),
    Io(String),
}

fn part_len(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

fn try_download_once(
    manifest: &ComponentManifest,
    part_path: &Path,
    final_path: &Path,
    status: &ArcSwap<DownloadStatus>,
) -> std::result::Result<u64, AttemptError> {
    let (mut offset, mut hasher) = if part_path.exists() {
        let (len, h) = hash_file(part_path).map_err(|e| AttemptError::Io(e.to_string()))?;
        if manifest.size_bytes > 0 && len > manifest.size_bytes {
            let _ = std::fs::remove_file(part_path);
            (0, Sha256::new())
        } else {
            (len, h)
        }
    } else {
        (0, Sha256::new())
    };

    if manifest.size_bytes > 0 && offset == manifest.size_bytes {
        return verify_and_commit(manifest, hasher, offset, part_path, final_path);
    }

    publish(status, offset, manifest.size_bytes, DownloadState::Downloading);
    let mut stream = open_http_stream(manifest.url, offset).map_err(|e| AttemptError::Io(e.to_string()))?;

    let (mut file, mut written, mut hasher) = if stream.is_partial && offset > 0 {
        let f = OpenOptions::new()
            .append(true)
            .open(part_path)
            .map_err(|e| AttemptError::Io(e.to_string()))?;
        (f, offset, hasher)
    } else {
        // Server returned `200 OK` instead of `206`: restart cleanly from byte 0.
        let f = File::create(part_path).map_err(|e| AttemptError::Io(e.to_string()))?;
        offset = 0;
        let _ = offset;
        (f, 0, Sha256::new())
    };
    let total = stream.total_bytes.unwrap_or(manifest.size_bytes);
    publish(status, written, total, DownloadState::Downloading);

    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = stream
            .reader
            .read(&mut buf)
            .map_err(|e| AttemptError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| AttemptError::Io(e.to_string()))?;
        hasher.update(&buf[..n]);
        written += n as u64;
        publish(status, written, total, DownloadState::Downloading);
    }
    file.sync_all().map_err(|e| AttemptError::Io(e.to_string()))?;
    drop(file);

    if let Some(expected_chunk) = stream.content_length
        && (stream.is_partial && written < offset + expected_chunk
            || !stream.is_partial && written < expected_chunk)
    {
        return Err(AttemptError::Io(format!(
            "truncated stream: got {written} bytes"
        )));
    }
    if manifest.size_bytes > 0 && written != manifest.size_bytes {
        if written < manifest.size_bytes {
            return Err(AttemptError::Io(format!(
                "incomplete download: {written} of {} bytes",
                manifest.size_bytes
            )));
        }
        return Err(AttemptError::HashMismatch(format!(
            "size mismatch: got {written}, expected {}",
            manifest.size_bytes
        )));
    }

    publish(status, written, manifest.size_bytes.max(written), DownloadState::Verifying);
    verify_and_commit(manifest, hasher, written, part_path, final_path)
}

fn verify_and_commit(
    manifest: &ComponentManifest,
    hasher: Sha256,
    written: u64,
    part_path: &Path,
    final_path: &Path,
) -> std::result::Result<u64, AttemptError> {
    let digest = hasher.finalize_hex();
    if !digest.eq_ignore_ascii_case(manifest.sha256) {
        return Err(AttemptError::HashMismatch(format!(
            "SHA-256 mismatch: got {digest}, expected {}",
            manifest.sha256
        )));
    }
    std::fs::rename(part_path, final_path).map_err(|e| AttemptError::Io(e.to_string()))?;
    Ok(written)
}

struct HttpBody {
    is_partial: bool,
    content_length: Option<u64>,
    total_bytes: Option<u64>,
    reader: Box<dyn Read + Send>,
}

fn open_http_stream(url: &str, offset: u64) -> Result<HttpBody> {
    if let Some(rest) = url.strip_prefix("http://") {
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let mut sock = TcpStream::connect(host_port)
            .with_context(|| format!("connecting to {host_port}"))?;
        let _ = sock.set_read_timeout(Some(Duration::from_secs(30)));
        let range_hdr = if offset > 0 {
            format!("Range: bytes={offset}-\r\n")
        } else {
            String::new()
        };
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_port}\r\n{range_hdr}Connection: close\r\n\r\n"
        );
        sock.write_all(req.as_bytes())?;

        let mut reader = BufReader::new(sock);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .context("invalid HTTP status line")?;
        if code != 200 && code != 206 {
            bail!("HTTP status {code}");
        }
        let mut content_length = None;
        let mut total_bytes = None;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line)?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.trim().parse::<u64>().ok();
                } else if k.eq_ignore_ascii_case("content-range")
                    && let Some((_, total)) = v.trim().split_once('/')
                {
                    total_bytes = total.trim().parse::<u64>().ok();
                }
            }
        }
        let is_partial = code == 206;
        if total_bytes.is_none() && !is_partial {
            total_bytes = content_length;
        }
        return Ok(HttpBody {
            is_partial,
            content_length,
            total_bytes,
            reader: Box::new(reader),
        });
    }

    if url.starts_with("https://") {
        let mut cmd = std::process::Command::new("curl");
        cmd.args(["-sSL", "--fail-with-body", "--connect-timeout", "15", "-D", "-"]);
        if offset > 0 {
            cmd.args(["--range", &format!("{offset}-")]);
        }
        cmd.arg(url);
        let out = cmd.output().context("spawning curl for HTTPS download")?;
        if !out.status.success() {
            bail!("curl exited with {}", out.status);
        }
        let split = out
            .stdout
            .windows(4)
            .rposition(|w| w == b"\r\n\r\n")
            .map(|p| p + 4)
            .unwrap_or(0);
        let headers = String::from_utf8_lossy(&out.stdout[..split]);
        let is_partial = headers.lines().any(|l| l.contains(" 206 "));
        let body = out.stdout[split..].to_vec();
        let len = body.len() as u64;
        return Ok(HttpBody {
            is_partial,
            content_length: Some(len),
            total_bytes: if is_partial { Some(offset + len) } else { Some(len) },
            reader: Box::new(std::io::Cursor::new(body)),
        });
    }

    bail!("unsupported component URL scheme: {url}");
}
