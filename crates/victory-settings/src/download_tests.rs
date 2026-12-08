//! Local `TcpListener` HTTP tests for resumable SHA-256 component downloads.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tempfile::tempdir;

use crate::download::{
    ComponentDownloader, ComponentManifest, DownloadState, RetryPolicy, component_final_path,
    component_part_path,
};
use crate::sha256::sha256_hex;

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn manifest_for(url: String, payload: &[u8]) -> ComponentManifest {
    ComponentManifest {
        name: "dlss-test",
        version: "1.0.0",
        file_name: "payload.bin",
        url: leak_str(url),
        sha256: leak_str(sha256_hex(payload)),
        size_bytes: payload.len() as u64,
        licence_url: "https://example.invalid/license",
        min_driver_version: "550.00",
    }
}

fn read_request(stream: &mut TcpStream) -> String {
    let mut buf = [0u8; 2048];
    let n = stream.read(&mut buf).unwrap_or(0);
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

fn spawn_server(
    handler: impl Fn(usize, TcpStream) + Send + Sync + 'static,
) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}/payload.bin");
    let count = Arc::new(AtomicUsize::new(0));
    let handler = Arc::new(handler);
    let handle = std::thread::spawn(move || {
        while let Ok((sock, _)) = listener.accept() {
            let idx = count.fetch_add(1, Ordering::SeqCst);
            handler(idx, sock);
            if idx >= 10 {
                break;
            }
        }
    });
    (url, handle)
}

#[test]
fn sha256_matches_standard_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn full_download_and_sha256_verify() {
    let payload = b"victory-dlss-test-payload-0123456789abcdef".to_vec();
    let expected_len = payload.len();
    let p_clone = payload.clone();
    let (url, _) = spawn_server(move |_idx, mut sock| {
        let _ = read_request(&mut sock);
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            p_clone.len()
        );
        let _ = sock.write_all(hdr.as_bytes());
        let _ = sock.write_all(&p_clone);
    });

    let dir = tempdir().unwrap();
    let manifest = manifest_for(url, &payload);
    let dl = ComponentDownloader::new(manifest, dir.path().to_path_buf(), RetryPolicy::default());
    dl.start();
    dl.join();

    let status = dl.status();
    assert_eq!(status.state, DownloadState::Done);
    assert_eq!(status.bytes_done, expected_len as u64);
    assert_eq!(
        std::fs::read(component_final_path(dir.path(), &manifest)).unwrap(),
        payload
    );
    assert!(!component_part_path(dir.path(), &manifest).exists());
}

#[test]
fn interrupted_download_resumes_with_range_header_and_verifies() {
    let payload: Vec<u8> = (0..128u8).collect();
    let p_clone = payload.clone();
    let seen_range = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let ranges = Arc::clone(&seen_range);

    let (url, _) = spawn_server(move |idx, mut sock| {
        let req = read_request(&mut sock);
        let range = req
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("range:"))
            .map(str::to_owned);
        ranges.lock().push(range);
        if idx == 0 {
            // Send only the first 24 bytes and drop the TCP stream mid-transfer.
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                p_clone.len()
            );
            let _ = sock.write_all(hdr.as_bytes());
            let _ = sock.write_all(&p_clone[..24]);
        } else {
            let tail = &p_clone[24..];
            let hdr = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 24-{}/{}\r\nConnection: close\r\n\r\n",
                tail.len(),
                p_clone.len() - 1,
                p_clone.len()
            );
            let _ = sock.write_all(hdr.as_bytes());
            let _ = sock.write_all(tail);
        }
    });

    let dir = tempdir().unwrap();
    let manifest = manifest_for(url, &payload);
    let policy = RetryPolicy {
        max_attempts: 3,
        base_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(20),
    };
    let dl = ComponentDownloader::new(manifest, dir.path().to_path_buf(), policy);
    dl.start();
    dl.join();

    assert_eq!(dl.status().state, DownloadState::Done);
    let captured = seen_range.lock();
    assert_eq!(captured[0], None);
    assert_eq!(
        captured[1].as_deref().map(str::trim),
        Some("Range: bytes=24-")
    );
    assert_eq!(
        std::fs::read(component_final_path(dir.path(), &manifest)).unwrap(),
        payload
    );
}

#[test]
fn range_ignored_with_200_restarts_cleanly_from_zero() {
    let payload = b"server-ignored-range-and-sent-everything-cleanly".to_vec();
    let p_clone = payload.clone();
    let (url, _) = spawn_server(move |_idx, mut sock| {
        let _ = read_request(&mut sock);
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            p_clone.len()
        );
        let _ = sock.write_all(hdr.as_bytes());
        let _ = sock.write_all(&p_clone);
    });

    let dir = tempdir().unwrap();
    let manifest = manifest_for(url, &payload);
    let part = component_part_path(dir.path(), &manifest);
    std::fs::create_dir_all(part.parent().unwrap()).unwrap();
    std::fs::write(&part, b"stale-prefix").unwrap();

    let dl = ComponentDownloader::new(manifest, dir.path().to_path_buf(), RetryPolicy::default());
    dl.start();
    dl.join();

    assert_eq!(dl.status().state, DownloadState::Done);
    assert_eq!(
        std::fs::read(component_final_path(dir.path(), &manifest)).unwrap(),
        payload
    );
}

#[test]
fn sha256_mismatch_deletes_part_and_recovers_on_retry() {
    let payload = b"authentic-verified-component-bytes-here".to_vec();
    let mut bad = payload.clone();
    bad[0] ^= 0xff;
    let p_clone = payload.clone();
    let saw_range_after_corrupt = Arc::new(AtomicUsize::new(0));
    let saw_flag = Arc::clone(&saw_range_after_corrupt);

    let (url, _) = spawn_server(move |idx, mut sock| {
        let req = read_request(&mut sock);
        if idx == 1 && req.to_ascii_lowercase().contains("range:") {
            saw_flag.fetch_add(1, Ordering::SeqCst);
        }
        let body = if idx == 0 { &bad } else { &p_clone };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = sock.write_all(hdr.as_bytes());
        let _ = sock.write_all(body);
    });

    let dir = tempdir().unwrap();
    let manifest = manifest_for(url, &payload);
    let policy = RetryPolicy {
        max_attempts: 3,
        base_backoff: Duration::from_millis(5),
        max_backoff: Duration::from_millis(20),
    };
    let dl = ComponentDownloader::new(manifest, dir.path().to_path_buf(), policy);
    dl.start();
    dl.join();

    assert_eq!(dl.status().state, DownloadState::Done);
    assert_eq!(
        saw_range_after_corrupt.load(Ordering::SeqCst),
        0,
        "corrupt .part must be deleted before retry so retry starts at 0"
    );
    assert_eq!(
        std::fs::read(component_final_path(dir.path(), &manifest)).unwrap(),
        payload
    );
}

#[test]
fn pinned_dlss_manifests_have_real_sha256_and_nonzero_sizes() {
    assert_eq!(crate::constants::ALL_DLSS_MANIFESTS.len(), 6);
    for m in crate::constants::ALL_DLSS_MANIFESTS {
        assert_eq!(m.version, "310.9.16", "manifest {} must pin 310.9.16", m.name);
        assert!(m.size_bytes > 1_000_000, "manifest {} must have real byte size", m.name);
        assert_eq!(m.sha256.len(), 64, "manifest {} sha256 must be 64 hex chars", m.name);
        assert!(
            m.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "manifest {} sha256 must be hex",
            m.name
        );
        assert!(
            !m.sha256.bytes().all(|b| b == b'0'),
            "manifest {} must never ship a zero placeholder sha256",
            m.name
        );
    }
}
