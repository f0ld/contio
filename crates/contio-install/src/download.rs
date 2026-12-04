//! Resumable, verified downloads (spec §6 step 3).
//!
//! Data goes to `<dest>.part` and is renamed only after the size and SHA-256
//! match. A `.part` file left by an interrupted run is resumed with an HTTP
//! Range request. Dropped connections and server hiccups are resumed the same
//! way within one run, with a backoff, until a while passes with no progress.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, RANGE};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::jobs::JobCtx;

/// What to fetch and how to check it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remote {
    pub url: String,
    /// Lowercase hex SHA-256, when the source publishes one.
    pub sha256: Option<String>,
    pub size: Option<u64>,
    /// Bearer token (gated Hugging Face repos).
    pub token: Option<String>,
}

pub fn hf_url(repo: &str, file: &str, revision: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/{revision}/{file}")
}

/// Look up size and SHA-256 of a Hugging Face file. LFS files report both via
/// `x-linked-size` / `x-linked-etag` on the (redirecting) resolve URL.
pub async fn hf_remote(
    http: &reqwest::Client,
    base: &str,
    repo: &str,
    file: &str,
    revision: &str,
    token: Option<String>,
) -> Result<Remote, String> {
    let url = format!("{base}/{repo}/resolve/{revision}/{file}");
    let mut req = http.head(&url);
    if let Some(t) = &token {
        req = req.header(AUTHORIZATION, format!("Bearer {t}"));
    }
    let res = req.send().await.map_err(|e| format!("contacting Hugging Face: {e}"))?;
    match res.status() {
        s if s.is_success() || s.is_redirection() => {}
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            return Err(format!("{repo} is gated or private: accept its license on huggingface.co and set HF_TOKEN"));
        }
        StatusCode::NOT_FOUND => return Err(format!("{file} not found in {repo}@{revision}")),
        s => return Err(format!("Hugging Face answered HTTP {s} for {url}")),
    }
    let header = |name: &str| res.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let sha256 = header("x-linked-etag")
        .map(|e| e.trim_matches('"').to_ascii_lowercase())
        .filter(|e| e.len() == 64 && e.bytes().all(|b| b.is_ascii_hexdigit()));
    let size = header("x-linked-size")
        .or_else(|| header(CONTENT_LENGTH.as_str()))
        .and_then(|s| s.parse().ok());
    Ok(Remote { url, sha256, size, token })
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

/// Download `remote` to `dest`, resuming a previous `.part` file.
pub async fn fetch(http: &reqwest::Client, remote: &Remote, dest: &Path, ctx: &JobCtx) -> Result<(), String> {
    if let Some(dir) = dest.parent() {
        tokio::fs::create_dir_all(dir).await.map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    if dest.is_file() && verify(dest, remote, ctx).await.is_ok() {
        ctx.step("already downloaded");
        return Ok(());
    }

    let part = part_path(dest);
    let mut failures = 0;
    loop {
        let before = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
        match transfer(http, remote, &part, ctx).await {
            Ok(()) => break,
            Err(Attempt::Fatal(e)) => return Err(e),
            Err(Attempt::Transient(e)) => {
                let after = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
                // only attempts that got nowhere count against the limit
                failures = if after > before { 1 } else { failures + 1 };
                if failures > MAX_STALLED_ATTEMPTS {
                    return Err(format!("{e} ({MAX_STALLED_ATTEMPTS} retries without progress; resumes on retry)"));
                }
                let wait = retry_delay(failures);
                ctx.log(&format!("{e}; resuming in {}s", wait.as_secs().max(1)));
                ctx.step("connection lost, resuming");
                sleep_unless_cancelled(wait, ctx).await?;
            }
        }
    }

    if let Err(e) = verify(&part, remote, ctx).await {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(e);
    }
    tokio::fs::rename(&part, dest).await.map_err(|e| format!("moving into place: {e}"))?;
    Ok(())
}

/// Retries in a row without a single new byte before a download fails.
const MAX_STALLED_ATTEMPTS: u32 = 10;

enum Attempt {
    /// Connection trouble or a server hiccup: resume.
    Transient(String),
    /// Retrying won't help (4xx, disk, cancelled).
    Fatal(String),
}

/// 2 s, 4 s, 8 s, … capped at a minute.
fn retry_delay(failures: u32) -> Duration {
    let base = if cfg!(test) { Duration::from_millis(5) } else { Duration::from_secs(2) };
    (base * 2u32.saturating_pow(failures.saturating_sub(1).min(10))).min(Duration::from_secs(60))
}

async fn sleep_unless_cancelled(wait: Duration, ctx: &JobCtx) -> Result<(), String> {
    let until = Instant::now() + wait;
    while Instant::now() < until {
        ctx.check_cancelled().map_err(|_| "cancelled (partial download kept for resuming)".to_string())?;
        tokio::time::sleep((until - Instant::now()).min(Duration::from_millis(250))).await;
    }
    Ok(())
}

/// One request: fetch whatever `part` is missing and append it.
async fn transfer(http: &reqwest::Client, remote: &Remote, part: &Path, ctx: &JobCtx) -> Result<(), Attempt> {
    let mut have = tokio::fs::metadata(part).await.map(|m| m.len()).unwrap_or(0);
    if remote.size.is_some_and(|s| have > s) {
        have = 0; // stale/foreign file: start over
    }
    if remote.size == Some(have) {
        return Ok(());
    }
    ctx.step(if have > 0 { "resuming download" } else { "downloading" });
    let mut req = http.get(&remote.url);
    if let Some(t) = &remote.token {
        req = req.header(AUTHORIZATION, format!("Bearer {t}"));
    }
    if have > 0 {
        req = req.header(RANGE, format!("bytes={have}-"));
    }
    let res = req.send().await.map_err(|e| Attempt::Transient(format!("download failed: {e}")))?;
    let append = match res.status() {
        StatusCode::PARTIAL_CONTENT => true,
        s if s.is_success() => false, // server ignored the range
        s if s.is_server_error() || s == StatusCode::TOO_MANY_REQUESTS => {
            return Err(Attempt::Transient(format!("download failed: HTTP {s}")));
        }
        s => return Err(Attempt::Fatal(format!("download failed: HTTP {s}"))),
    };
    if !append {
        have = 0;
    }
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(part)
        .await
        .map_err(|e| Attempt::Fatal(format!("opening {}: {e}", part.display())))?;

    let mut stream = res.bytes_stream();
    let mut last_report = Instant::now();
    ctx.progress(have, remote.size);
    while let Some(chunk) = stream.next().await {
        if ctx.is_cancelled() {
            file.flush().await.ok();
            return Err(Attempt::Fatal("cancelled (partial download kept for resuming)".into()));
        }
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                file.flush().await.ok();
                return Err(Attempt::Transient(format!("download interrupted: {e}")));
            }
        };
        let written = file.write_all(&chunk).await;
        written.map_err(|e| Attempt::Fatal(format!("writing {}: {e}", part.display())))?;
        have += chunk.len() as u64;
        if last_report.elapsed() > Duration::from_millis(250) {
            ctx.progress(have, remote.size);
            last_report = Instant::now();
        }
    }
    file.flush().await.map_err(|e| Attempt::Fatal(e.to_string()))?;
    ctx.progress(have, remote.size);
    // a stream that ends early without an error: resume the rest
    if remote.size.is_some_and(|s| have < s) {
        return Err(Attempt::Transient(format!("download ended early at {have} bytes")));
    }
    Ok(())
}

async fn verify(path: &Path, remote: &Remote, ctx: &JobCtx) -> Result<(), String> {
    let len = tokio::fs::metadata(path).await.map_err(|e| e.to_string())?.len();
    if let Some(size) = remote.size
        && len != size
    {
        return Err(format!("size mismatch: got {len} bytes, expected {size}"));
    }
    let Some(expected) = &remote.sha256 else { return Ok(()) };
    ctx.step("verifying sha256");
    let actual = sha256_file(path.to_owned(), ctx.clone()).await?;
    if &actual != expected {
        return Err(format!("sha256 mismatch: got {actual}, expected {expected} (file deleted)"));
    }
    Ok(())
}

/// Hash a file on the blocking pool, reporting progress.
pub async fn sha256_file(path: PathBuf, ctx: JobCtx) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(&path).map_err(|e| e.to_string())?;
        let total = f.metadata().map(|m| m.len()).ok();
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 4 << 20];
        let mut done = 0u64;
        loop {
            ctx.check_cancelled()?;
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            done += n as u64;
            ctx.progress(done, total);
        }
        Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Router;
    use axum::http::{HeaderMap, StatusCode as S};
    use axum::response::IntoResponse;
    use axum::routing::get;

    use super::*;
    use crate::jobs::{JobState, Jobs};

    const BODY: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

    fn sha(data: &[u8]) -> String {
        Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Serves BODY with Range support, plus HF-style HEAD metadata.
    async fn server(range_requests: Arc<AtomicUsize>) -> String {
        let hits = range_requests.clone();
        let app = Router::new()
            .route(
                "/file",
                get(move |headers: HeaderMap| {
                    let hits = hits.clone();
                    async move {
                        if let Some(r) = headers.get("range").and_then(|v| v.to_str().ok()) {
                            hits.fetch_add(1, Ordering::SeqCst);
                            let from: usize = r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap();
                            return (S::PARTIAL_CONTENT, BODY[from..].to_vec()).into_response();
                        }
                        BODY.to_vec().into_response()
                    }
                }),
            )
            .route(
                "/org/repo/resolve/main/m.gguf",
                axum::routing::head(|| async {
                    let mut h = HeaderMap::new();
                    h.insert("x-linked-etag", format!("\"{}\"", sha(BODY).to_uppercase()).parse().unwrap());
                    h.insert("x-linked-size", BODY.len().to_string().parse().unwrap());
                    (S::FOUND, h)
                }),
            )
            .route("/org/gated/resolve/main/m.gguf", axum::routing::head(|| async { S::UNAUTHORIZED }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    async fn run(jobs: &Jobs, remote: Remote, dest: PathBuf) -> crate::jobs::JobInfo {
        let id = jobs.spawn("download", "t", None, move |ctx| async move {
            fetch(&reqwest::Client::new(), &remote, &dest, &ctx).await.map(|_| serde_json::Value::Null)
        });
        loop {
            let j = jobs.get(id).unwrap();
            if j.state != JobState::Running {
                return j;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn hf_metadata_from_head() {
        let base = server(Arc::default()).await;
        let http = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().unwrap();
        let r = hf_remote(&http, &base, "org/repo", "m.gguf", "main", None).await.unwrap();
        assert_eq!(r.sha256.as_deref(), Some(sha(BODY).as_str()), "lowercased, quotes stripped");
        assert_eq!(r.size, Some(BODY.len() as u64));
        let err = hf_remote(&http, &base, "org/gated", "m.gguf", "main", None).await.unwrap_err();
        assert!(err.contains("HF_TOKEN"), "{err}");
    }

    #[tokio::test]
    async fn downloads_verifies_and_resumes() {
        let ranges = Arc::new(AtomicUsize::new(0));
        let base = server(ranges.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("sub/m.gguf");
        let remote = Remote {
            url: format!("{base}/file"),
            sha256: Some(sha(BODY)),
            size: Some(BODY.len() as u64),
            token: None,
        };
        let jobs = Jobs::default();

        // simulate an interrupted earlier run
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(part_path(&dest), &BODY[..10]).unwrap();
        let j = run(&jobs, remote.clone(), dest.clone()).await;
        assert_eq!(j.state, JobState::Done, "{:?}", j.error);
        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
        assert!(!part_path(&dest).exists());
        assert_eq!(ranges.load(Ordering::SeqCst), 1, "resumed with a Range request");

        // second run: nothing to do
        let j = run(&jobs, remote, dest.clone()).await;
        assert_eq!(j.step.as_deref(), Some("already downloaded"));
    }

    /// Serves BODY with Range support, but the first `drops` responses break
    /// off after 5 bytes, like a connection reset mid-body.
    async fn flaky_server(drops: usize, requests: Arc<AtomicUsize>) -> String {
        let app = Router::new()
            .route(
                "/file",
                get(move |headers: HeaderMap| {
                    let n = requests.fetch_add(1, Ordering::SeqCst);
                    async move {
                        let from: usize = headers
                            .get("range")
                            .and_then(|v| v.to_str().ok())
                            .map_or(0, |r| r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap());
                        let status = if from > 0 { S::PARTIAL_CONTENT } else { S::OK };
                        let rest = &BODY[from..];
                        if n >= drops {
                            return (status, rest.to_vec()).into_response();
                        }
                        let chunks: Vec<Result<axum::body::Bytes, std::io::Error>> = vec![
                            Ok(axum::body::Bytes::copy_from_slice(&rest[..5])),
                            Err(std::io::Error::other("reset")),
                        ];
                        let body = axum::body::Body::from_stream(futures_util::stream::iter(chunks));
                        (status, [("content-length", rest.len().to_string())], body).into_response()
                    }
                }),
            )
            .route("/missing", get(|| async { S::NOT_FOUND }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn resumes_after_dropped_connections() {
        let requests = Arc::new(AtomicUsize::new(0));
        let base = flaky_server(2, requests.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let remote =
            Remote { url: format!("{base}/file"), sha256: Some(sha(BODY)), size: Some(BODY.len() as u64), token: None };
        let j = run(&Jobs::default(), remote, dest.clone()).await;
        assert_eq!(j.state, JobState::Done, "{:?}", j.error);
        assert_eq!(std::fs::read(&dest).unwrap(), BODY, "pieces joined in order");
        assert_eq!(requests.load(Ordering::SeqCst), 3, "two drops, then the rest");
        assert!(j.log.iter().any(|l| l.contains("resuming in")), "{:?}", j.log);
    }

    #[tokio::test]
    async fn client_errors_are_not_retried() {
        let requests = Arc::new(AtomicUsize::new(0));
        let base = flaky_server(0, requests).await;
        let dir = tempfile::tempdir().unwrap();
        let remote = Remote { url: format!("{base}/missing"), sha256: None, size: Some(3), token: None };
        let j = run(&Jobs::default(), remote, dir.path().join("m.gguf")).await;
        assert_eq!(j.state, JobState::Failed);
        assert!(j.error.unwrap().contains("404"));
        assert!(!j.log.iter().any(|l| l.contains("resuming in")));
    }

    #[tokio::test]
    async fn checksum_mismatch_deletes_partial_file() {
        let base = server(Arc::default()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let remote = Remote { url: format!("{base}/file"), sha256: Some("0".repeat(64)), size: None, token: None };
        let j = run(&Jobs::default(), remote, dest.clone()).await;
        assert_eq!(j.state, JobState::Failed);
        assert!(j.error.unwrap().contains("sha256 mismatch"));
        assert!(!dest.exists() && !part_path(&dest).exists());
    }
}
